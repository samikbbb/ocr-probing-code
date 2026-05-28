#!/usr/bin/env python3
"""
Unit test runner: DeepSeek-OCR attention sink analysis on 10 local test images.

Mirrors the full OmniDocBench pipeline exactly (same deepencoder, same
aggregation, same sink-token zeroing, same grid-cell analysis) but runs
on a small hand-curated set of images with manually created ground truth.

Expected file layout
--------------------
tests/
    unit_test_images/
        unit_test1.png
        unit_test2.png
        ...
        unit_test10.png
    unit_test_ground_truth.json   (OmniDocBench format – see below)
    test_output/                  (created automatically)
        001_unit_test1_aggregate.png
        ...
        010_unit_test10_aggregate.png
        summary.csv

Ground truth format (same as OmniDocBench)
------------------------------------------
[
  {
    "page_info": {
      "image_path": "unit_test1.png",
      "page_size": [width, height]
    },
    "layout_dets": [
      {
        "category_type": "text_block",
        "poly": [x1, y1, x2, y2, x3, y3, x4, y4]
      },
      {
        "category_type": "title",
        "poly": [x1, y1, x2, y2, x3, y3, x4, y4]
      }
    ]
  },
  ...
]

The "poly" field is four corner points (8 numbers): top-left, top-right,
bottom-right, bottom-left.  For axis-aligned rectangles this is simply:
    [x_min, y_min, x_max, y_min, x_max, y_max, x_min, y_max]

Usage
-----
    python src/run_unit_tests.py
    python src/run_unit_tests.py --images-dir /path/to/images
    python src/run_unit_tests.py --ground-truth /path/to/gt.json
"""

import argparse
import os
import sys
import time

# ---------------------------------------------------------------------------
# Ensure src/ is on the import path.
# ---------------------------------------------------------------------------
_src_dir = os.path.dirname(os.path.abspath(__file__))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from visualize_attention_with_bboxes import (       # noqa: E402
    AttentionExtractor,
    AttentionAnalyzer,
    AttentionVisualizer,
    GroundTruthLoader,
    SummaryTableGenerator,
    CONFIG,
)
import torch                                         # noqa: E402


# ---------------------------------------------------------------------------
# Defaults – relative to the repo root (assumes cwd is ML/)
# ---------------------------------------------------------------------------
DEFAULT_IMAGES_DIR = os.path.join("tests", "unit_test_images")
DEFAULT_GROUND_TRUTH = os.path.join("tests", "unit_test_ground_truth.json")
DEFAULT_OUTPUT_DIR = os.path.join("tests", "test_output")
NUM_IMAGES = 10


def run_unit_tests(images_dir: str, ground_truth: str, output_dir: str):
    print("=" * 70)
    print("DeepSeek-OCR  –  Unit Test  (10 images, full results)")
    print("=" * 70)

    # ------------------------------------------------------------------
    # Verify files exist
    # ------------------------------------------------------------------
    missing = []
    if not os.path.isfile(ground_truth):
        missing.append(f"Ground truth JSON not found: {ground_truth}")
    for i in range(1, NUM_IMAGES + 1):
        p = os.path.join(images_dir, f"unit_test{i}.png")
        if not os.path.isfile(p):
            missing.append(f"Image not found: {p}")

    if missing:
        print("\nMissing files:")
        for m in missing:
            print(f"  - {m}")
        print("\nSee docstring at the top of this script for the expected layout.")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Ground truth (OmniDocBench format)
    # ------------------------------------------------------------------
    print("\n[1/3] Loading ground truth …")
    gt_loader = GroundTruthLoader(ground_truth)

    # ------------------------------------------------------------------
    # 2. Model
    # ------------------------------------------------------------------
    print("\n[2/3] Loading DeepSeek-OCR deepencoder …")
    device = "cuda"
    extractor = AttentionExtractor(CONFIG["model_name"], device=device)
    analyzer = AttentionAnalyzer(gt_loader)
    summary_gen = SummaryTableGenerator()

    # ------------------------------------------------------------------
    # 3. Process every image (full results for all 10)
    # ------------------------------------------------------------------
    image_paths = [
        os.path.join(images_dir, f"unit_test{i}.png")
        for i in range(1, NUM_IMAGES + 1)
    ]
    total = len(image_paths)
    print(f"\n[3/3] Processing {total} images …\n")

    for idx, image_path in enumerate(image_paths):
        image_name = os.path.basename(image_path)
        image_base = os.path.splitext(image_name)[0]
        print(f"[{idx + 1}/{total}] {image_name}")
        t0 = time.time()

        try:
            # --- extract attention from all deepencoder layers -------------
            layer_attentions, image = extractor.extract_all_layers_attention(
                image_path,
            )
            if layer_attentions is None:
                print("  SKIP – no attention captured")
                continue

            num_layers = len(layer_attentions)

            # --- aggregate across layers ----------------------------------
            aggregated = extractor.aggregate_attention(
                layer_attentions, method=CONFIG["aggregation_method"],
            )

            # --- zero CLS + first sink tokens -----------------------------
            analysis_attn = extractor.zero_sink_token_attention(
                aggregated, n_sink_tokens=CONFIG["n_sink_tokens"],
            )

            # --- analyze vs ground-truth bboxes ---------------------------
            results = analyzer.analyze(
                analysis_attn,
                image_path,
                image.size,
                blur_sigma=CONFIG["blur_sigma"],
                cell_subdivision=CONFIG["cell_subdivision"],
            )
            results["num_layers"] = num_layers

            if "error" in results:
                print(f"  WARN: {results['error']}")
                continue

            # --- save full visualization ----------------------------------
            out_png = os.path.join(
                output_dir,
                f"{idx + 1:03d}_{image_base}_aggregate.png",
            )
            AttentionVisualizer.visualize_aggregated_with_bboxes(
                image,
                results["attention_grid"],
                results["regions"],
                results,
                out_png,
            )

            summary_gen.add_result(image_name, results)

            elapsed = time.time() - t0
            cov = results["coverage_stats"]["coverage_pct"]
            lab = results["labeled_pct"]
            wst = results["wasted_pct"]
            print(
                f"  layers={num_layers}  coverage={cov:.1f}%"
                f"  labeled={lab:.1f}%  wasted={wst:.1f}%"
                f"  [{elapsed:.1f}s]"
            )

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

        finally:
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. Summary
    # ------------------------------------------------------------------
    csv_path = os.path.join(output_dir, "summary.csv")
    summary_gen.save_table(csv_path)
    summary_gen.print_summary()

    print(f"\nFull results:  {output_dir}/")
    print(f"Summary CSV:   {csv_path}")


# ======================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Unit test: attention sink analysis on 10 local images",
    )
    parser.add_argument(
        "--images-dir", type=str, default=DEFAULT_IMAGES_DIR,
        help=f"Directory with unit_test1.png … unit_test10.png  "
             f"(default: {DEFAULT_IMAGES_DIR})",
    )
    parser.add_argument(
        "--ground-truth", type=str, default=DEFAULT_GROUND_TRUTH,
        help=f"Ground truth JSON in OmniDocBench format  "
             f"(default: {DEFAULT_GROUND_TRUTH})",
    )
    parser.add_argument(
        "--output-dir", type=str, default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for PNGs and CSV  "
             f"(default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()
    run_unit_tests(
        images_dir=args.images_dir,
        ground_truth=args.ground_truth,
        output_dir=args.output_dir,
    )
