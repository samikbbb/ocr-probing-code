#!/usr/bin/env python3
"""
Run DeepSeek-OCR attention benchmark on OmniDocBench.

Processes N sample images through the deepencoder (SAM + CLIP vision model),
extracts attention from all 24 CLIP transformer layers, aggregates, zeroes
sink tokens, and compares against ground-truth bounding boxes.

Saves only the aggregate visualization per image (no per-layer output)
and a summary CSV.

Usage:
    python src/run_benchmark.py                     # 10 samples (default)
    python src/run_benchmark.py --num-samples 0     # ALL samples
    python src/run_benchmark.py --num-samples 50    # 50 samples
    python src/run_benchmark.py --output-dir ./out  # custom output dir
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Ensure src/ is on the import path so we can import the main module.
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


def _run_significance_tests(csv_path, output_dir):
    """Run one-sample t-tests on per-category density and save results.

    Returns a DataFrame with one row per category containing t-stat,
    Bonferroni-corrected p-value, Cohen's d, etc.
    """
    df = pd.read_csv(csv_path)
    df = df[df["image"] != "AVERAGE"].copy()
    n_images = len(df)

    density_cols = sorted([c for c in df.columns if c.endswith("_density")])
    n_tests = len(density_cols)

    rows = []
    for col in density_cols:
        cat = col.replace("_density", "")
        pct_col = f"{cat}_pct"

        densities = df[col].dropna()
        densities = densities[densities > 0]
        n = len(densities)
        mean_mass = df[pct_col].fillna(0).mean() if pct_col in df.columns else np.nan

        if n < 3:
            rows.append(dict(category=cat, n=n, mean_density=np.nan,
                             std=np.nan, mean_mass_pct=mean_mass,
                             t_stat=np.nan, t_p=np.nan, t_bonf_p=np.nan,
                             cohens_d=np.nan, significant="too few"))
            continue

        mean_d = densities.mean()
        std_d = densities.std()
        t_stat, t_p = stats.ttest_1samp(densities, 1.0)
        t_bonf_p = min(t_p * n_tests, 1.0)
        cohens_d = (mean_d - 1.0) / std_d if std_d > 0 else 0.0

        sig = "***" if t_bonf_p < 0.001 else "**" if t_bonf_p < 0.01 else "*" if t_bonf_p < 0.05 else ""
        rows.append(dict(category=cat, n=n, mean_density=mean_d, std=std_d,
                         mean_mass_pct=mean_mass, t_stat=t_stat, t_p=t_p,
                         t_bonf_p=t_bonf_p, cohens_d=cohens_d,
                         significant=sig))

    res = pd.DataFrame(rows)
    res.sort_values("mean_mass_pct", ascending=False, na_position="last", inplace=True)

    # Save to CSV
    out_csv = os.path.join(output_dir, "significance_tests.csv")
    res.to_csv(out_csv, index=False, float_format="%.4f")

    # Print table
    print("\n" + "=" * 100)
    print("ONE-SAMPLE T-TEST  (H0: mean density = 1.0, Bonferroni-corrected)")
    print("=" * 100)
    print(f"{'Category':<25} {'n':>4} {'Mass%':>7} {'Density':>8} {'Std':>7} "
          f"{'t':>8} {'Bonf p':>12} {'Cohen d':>8} {'Sig':>5}")
    print("-" * 100)
    for _, r in res.iterrows():
        if r["significant"] == "too few":
            print(f"{r['category']:<25} {r['n']:>4} {r.get('mean_mass_pct',0):>7.2f} "
                  f"{'':>8} {'':>7} {'':>8} {'':>12} {'':>8} {'few':>5}")
            continue
        print(f"{r['category']:<25} {r['n']:>4} {r['mean_mass_pct']:>7.2f} "
              f"{r['mean_density']:>8.3f} {r['std']:>7.3f} "
              f"{r['t_stat']:>8.2f} {r['t_bonf_p']:>12.2e} "
              f"{r['cohens_d']:>8.3f} {r['significant']:>5}")
    print("=" * 100)

    return res


def _generate_figure2(csv_path, output_dir):
    """Generate Figure 2: (a) component efficiency bar chart,
    (b) wasted attention vs OCR accuracy scatter plot.
    """
    df = pd.read_csv(csv_path)
    df = df[df["image"] != "AVERAGE"].copy()

    # ---- Identify density columns ----
    density_cols = sorted([c for c in df.columns if c.endswith("_density")])
    cats, means, sems, directions = [], [], [], []
    for col in density_cols:
        cat = col.replace("_density", "")
        vals = df[col].dropna()
        vals = vals[vals > 0]
        if len(vals) < 3:
            continue
        m = vals.mean()
        se = vals.sem()
        cats.append(cat)
        means.append(m)
        sems.append(se)
        directions.append("over" if m > 1.0 else "under")

    # Sort by mean density descending
    order = sorted(range(len(means)), key=lambda i: means[i], reverse=True)
    cats = [cats[i] for i in order]
    means = [means[i] for i in order]
    sems = [sems[i] for i in order]
    directions = [directions[i] for i in order]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # ---- Panel (a): Component Efficiency bar chart ----
    ax = axes[0]
    y_pos = np.arange(len(cats))
    colors = ["#e74c3c" if d == "over" else "#3498db" for d in directions]
    ax.barh(y_pos, means, xerr=sems, color=colors, edgecolor="white",
            height=0.6, capsize=3)
    ax.axvline(x=1.0, color="black", linestyle="--", linewidth=1, label="Uniform (1.0)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats, fontsize=10)
    ax.set_xlabel("Density Ratio (attention share / area share)", fontsize=11)
    ax.set_title("(a) Component Efficiency", fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    # Legend
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(facecolor="#e74c3c", label="Over-attended (>1)"),
        Patch(facecolor="#3498db", label="Under-attended (<1)"),
    ], loc="lower right", fontsize=9)

    # ---- Panel (b): Wasted attention vs OCR accuracy ----
    ax = axes[1]
    has_ocr = "ocr_accuracy" in df.columns and df["ocr_accuracy"].notna().any()
    if has_ocr:
        plot_df = df.dropna(subset=["ocr_accuracy", "wasted_pct"])
        x = plot_df["wasted_pct"].values
        y = plot_df["ocr_accuracy"].values

        ax.scatter(x, y, c="#2c3e50", alpha=0.6, s=40, edgecolors="white",
                   linewidths=0.5)

        # Linear regression
        if len(x) >= 3:
            slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, slope * x_line + intercept, color="#e74c3c",
                    linewidth=2, linestyle="-")
            ax.annotate(f"R² = {r_val**2:.3f}\np = {p_val:.2e}",
                        xy=(0.05, 0.05), xycoords="axes fraction",
                        fontsize=11, fontfamily="monospace",
                        bbox=dict(boxstyle="round,pad=0.4", facecolor="wheat",
                                  alpha=0.9))

        ax.set_xlabel("Wasted Attention (%)", fontsize=11)
        ax.set_ylabel("OCR Accuracy", fontsize=11)
        ax.set_title("(b) Wasted Attention vs OCR Accuracy", fontsize=13,
                      fontweight="bold")
    else:
        ax.text(0.5, 0.5, "No OCR accuracy data available",
                ha="center", va="center", transform=ax.transAxes, fontsize=13)
        ax.set_title("(b) Wasted Attention vs OCR Accuracy", fontsize=13,
                      fontweight="bold")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "figure2.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Figure 2 saved to: {out_path}")
    return out_path


def _load_ocr_accuracy(ocr_csv):
    """Load per-image OCR accuracy from the scored results CSV.

    Returns dict mapping image basename (no extension) → accuracy float.
    """
    acc = {}
    if not os.path.isfile(ocr_csv):
        return acc
    with open(ocr_csv) as f:
        for row in csv.DictReader(f):
            acc[row["image"]] = float(row["ocr_accuracy"])
    return acc


def run_benchmark(num_samples: int = 10,
                  output_dir: str = "./benchmark_results",
                  ocr_csv: str = None):
    print("=" * 70)
    print("DeepSeek-OCR  –  Attention Sink Benchmark")
    print("=" * 70)

    # Timestamped subdirectory so runs never overwrite each other
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(output_dir, run_id)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output: {output_dir}")

    # ------------------------------------------------------------------
    # 0. OCR accuracy lookup
    # ------------------------------------------------------------------
    if ocr_csv is None:
        ocr_csv = os.path.join(_src_dir, "..", "scored_ocr_results", "ocr_accuracy.csv")
    ocr_acc = _load_ocr_accuracy(ocr_csv)
    if ocr_acc:
        print(f"Loaded OCR accuracy for {len(ocr_acc)} images from {ocr_csv}")
    else:
        print(f"No OCR accuracy file found at {ocr_csv} – column will be empty")

    # ------------------------------------------------------------------
    # 1. Ground truth
    # ------------------------------------------------------------------
    print("\n[1/3] Loading ground truth …")
    gt_loader = GroundTruthLoader(CONFIG["ground_truth_json"])

    # ------------------------------------------------------------------
    # 2. Model
    # ------------------------------------------------------------------
    print("\n[2/3] Loading model …")
    device = "cuda"
    extractor = AttentionExtractor(CONFIG["model_name"], device=device)
    analyzer = AttentionAnalyzer(gt_loader)
    summary_gen = SummaryTableGenerator()

    # ------------------------------------------------------------------
    # 3. Select images
    # ------------------------------------------------------------------
    max_n = 999_999 if num_samples == 0 else num_samples
    all_images = gt_loader.get_sample_images(max_n, CONFIG["images_dir"])
    total = len(all_images)
    print(f"\n[3/3] Processing {total} images …\n")

    # ------------------------------------------------------------------
    # 4. Process each image
    # ------------------------------------------------------------------
    for idx, image_path in enumerate(all_images):
        image_name = os.path.basename(image_path)
        image_base = os.path.splitext(image_name)[0]
        print(f"[{idx + 1}/{total}] {image_name}")
        t0 = time.time()

        try:
            # --- extract attention from all vision encoder layers ----------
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

            # --- zero sink tokens (GT-aware + renormalized) ---------------
            regions = gt_loader.get_regions(image_path)
            analysis_attn = extractor.zero_sink_token_attention(
                aggregated, n_sink_tokens=CONFIG["n_sink_tokens"],
                regions=regions, image_size=image.size,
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

            # --- save non-blurred visualization ----------------------------
            results_noblur = analyzer.analyze(
                analysis_attn,
                image_path,
                image.size,
                blur_sigma=0,
                cell_subdivision=CONFIG["cell_subdivision"],
            )
            results_noblur["num_layers"] = num_layers
            out_png = os.path.join(
                output_dir,
                f"{idx + 1:03d}_{image_base}.png",
            )
            AttentionVisualizer.visualize_aggregated_with_bboxes(
                image,
                results_noblur["attention_grid"],
                results_noblur["regions"],
                results_noblur,
                out_png,
            )

            # Look up OCR accuracy by image stem (no extension)
            results["ocr_accuracy"] = ocr_acc.get(image_base)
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
    # 5. Summary CSV
    # ------------------------------------------------------------------
    csv_path = os.path.join(output_dir, "summary.csv")
    summary_gen.save_table(csv_path)
    summary_gen.print_summary()

    # ------------------------------------------------------------------
    # 6. Significance tests + Figure 2
    # ------------------------------------------------------------------
    _run_significance_tests(csv_path, output_dir)
    _generate_figure2(csv_path, output_dir)

    print(f"\nResults saved to:  {output_dir}")
    print(f"Summary CSV:       {csv_path}")


# ======================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DeepSeek-OCR attention sink benchmark on OmniDocBench",
    )
    parser.add_argument(
        "--num-samples", type=int, default=10,
        help="Number of images to process (0 = all). Default: 10",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./benchmark_results",
        help="Directory for output PNGs and summary CSV. Default: ./benchmark_results",
    )
    parser.add_argument(
        "--ocr-csv", type=str, default=None,
        help="Path to scored OCR accuracy CSV. Default: scored_ocr_results/ocr_accuracy.csv",
    )
    args = parser.parse_args()
    run_benchmark(num_samples=args.num_samples, output_dir=args.output_dir,
                  ocr_csv=args.ocr_csv)
