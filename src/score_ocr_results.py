#!/usr/bin/env python3
"""
Score pre-existing DeepSeek-OCR predictions against OmniDocBench ground truth.

Reads predictions from src/deepseek_ocr_results/*.md (one file per image,
filename matches OmniDocBench image basename) and compares against
ground-truth text from OmniDocBench.json.  No model loading or inference.

Produces a per-image CSV with columns:
    image, ocr_accuracy, n_regions, gt_char_count, pred_char_count

Usage:
    python src/score_ocr_results.py
    python src/score_ocr_results.py --results-dir src/deepseek_ocr_results
    python src/score_ocr_results.py --output-dir ./scored_results
"""

import argparse
import csv
import json
import os
import Levenshtein
import numpy as np
from huggingface_hub import hf_hub_download


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------
TEXT_CATEGORIES = (
    "text_block", "title", "header", "footer",
    "figure_caption", "table_caption",
    "page_number", "reference", "code_txt",
)


def load_ground_truth():
    """Download OmniDocBench.json and return (gt_by_basename, raw_entries).

    gt_by_basename maps image basename (no ext) → concatenated GT text.
    """
    json_path = hf_hub_download(
        "opendatalab/OmniDocBench", "OmniDocBench.json", repo_type="dataset"
    )
    with open(json_path) as f:
        data = json.load(f)

    gt_by_basename = {}
    for entry in data:
        img_name = entry["page_info"]["image_path"]
        basename = os.path.splitext(img_name)[0]
        texts = []
        for det in entry["layout_dets"]:
            if det.get("text") and det["category_type"] in TEXT_CATEGORIES:
                texts.append(det["text"])
        if texts:
            gt_by_basename[basename] = "\n".join(texts)

    return gt_by_basename, data


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def load_predictions(results_dir):
    """Load all .md files from results_dir.

    Returns dict mapping basename → prediction text.
    """
    preds = {}
    for fname in os.listdir(results_dir):
        if not fname.endswith(".md"):
            continue
        basename = fname[:-3]  # strip .md
        path = os.path.join(results_dir, fname)
        with open(path) as f:
            text = f.read()
        preds[basename] = text.strip()
    return preds


# ---------------------------------------------------------------------------
# Accuracy metric (same as run_ocr_accuracy.py)
# ---------------------------------------------------------------------------
def normalized_edit_similarity(pred: str, gt: str) -> float:
    """1 - CER where CER = Levenshtein(pred, gt) / max(len(pred), len(gt))."""
    if not gt:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0
    edit_dist = Levenshtein.distance(pred, gt)
    return 1.0 - (edit_dist / max(len(pred), len(gt)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(results_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Ground truth
    print("[1/3] Loading OmniDocBench ground truth …")
    gt_by_basename, gt_data = load_ground_truth()
    print(f"  {len(gt_data)} total entries, {len(gt_by_basename)} with text annotations")

    # 2. Predictions
    print(f"[2/3] Loading predictions from {results_dir}/ …")
    preds = load_predictions(results_dir)
    print(f"  {len(preds)} .md files loaded")

    # 3. Score
    print("[3/3] Scoring …\n")
    rows = []
    skipped_no_gt = 0
    skipped_no_pred = 0

    for basename in sorted(preds.keys()):
        gt = gt_by_basename.get(basename, "")
        pred = preds[basename]

        if not gt:
            skipped_no_gt += 1
            continue
        if not pred:
            skipped_no_pred += 1
            continue

        acc = normalized_edit_similarity(pred, gt)
        rows.append({
            "image": basename,
            "ocr_accuracy": round(acc, 4),
            "n_regions": gt.count("\n") + 1,
            "gt_char_count": len(gt),
            "pred_char_count": len(pred),
        })
        print(f"  [{len(rows):4d}] {basename:60s}  acc={acc:.3f}  "
              f"gt={len(gt):5d}  pred={len(pred):5d}")

    print(f"\nScored:     {len(rows)}")
    print(f"Skipped (no GT text):    {skipped_no_gt}")
    print(f"Skipped (no prediction): {skipped_no_pred}")

    if not rows:
        print("\nNo images to score — nothing to write.")
        return

    # Save CSV
    csv_path = os.path.join(output_dir, "ocr_accuracy.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {csv_path}")

    # Summary
    accs = np.array([r["ocr_accuracy"] for r in rows])
    print(f"\n{'='*40}")
    print(f"  OCR Accuracy  ({len(accs)} images)")
    print(f"{'='*40}")
    print(f"  Mean:   {accs.mean():.3f}")
    print(f"  Median: {np.median(accs):.3f}")
    print(f"  Std:    {accs.std():.3f}")
    print(f"  Min:    {accs.min():.3f}")
    print(f"  Max:    {accs.max():.3f}")
    print(f"{'='*40}")


if __name__ == "__main__":
    default_results = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "deepseek_ocr_results",
    )

    parser = argparse.ArgumentParser(
        description="Score pre-existing DeepSeek-OCR predictions against OmniDocBench GT"
    )
    parser.add_argument(
        "--results-dir", type=str, default=default_results,
        help=f"Directory of .md prediction files (default: {default_results})",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./scored_ocr_results",
        help="Output directory for CSV (default: ./scored_ocr_results)",
    )
    args = parser.parse_args()
    run(args.results_dir, args.output_dir)
