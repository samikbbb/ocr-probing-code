#!/usr/bin/env python3
"""
Run significance tests on an attention_summary_table.csv.

Can be called standalone or imported by the extraction scripts.

Usage:
    python src/run_significance_tests.py path/to/attention_summary_table.csv
    python src/run_significance_tests.py path/to/attention_summary_table.csv --ocr-csv scored_ocr_results/ocr_accuracy.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats


def run_significance_tests(csv_path, ocr_csv_path=None, output_dir=None):
    """
    Run t-test + Wilcoxon significance tests on density columns,
    plus content efficiency correlations if OCR accuracy is available.

    Args:
        csv_path: path to attention_summary_table.csv
        ocr_csv_path: optional path to ocr_accuracy.csv for correlation analysis
        output_dir: where to save results (defaults to same dir as csv_path)

    Returns:
        results_text: formatted string with all results
    """
    if output_dir is None:
        output_dir = os.path.dirname(csv_path)

    raw = pd.read_csv(csv_path)
    df = raw[raw['image'] != 'AVERAGE'].copy()
    n_images = len(df)

    density_cols = sorted([c for c in df.columns if c.endswith('_density')])
    categories = [c.replace('_density', '') for c in density_cols]
    n_tests = len(density_cols)

    lines = []
    lines.append(f"Images: {n_images}")
    lines.append("")

    # ══════════════════════════════════════════════════════════════
    # ONE-SAMPLE T-TEST
    # ══════════════════════════════════════════════════════════════
    lines.append("=" * 110)
    lines.append("ONE-SAMPLE T-TEST  (H0: mean density = 1.0)")
    lines.append("=" * 110)
    header = (f"{'Category':<30} {'n':>4} {'Mass%':>7} {'Mean':>7} {'Std':>7} "
              f"{'t':>10} {'p':>12} {'Bonf p':>10} {'Cohen d':>9} {'Sig?':>6}")
    lines.append(header)
    lines.append("-" * 110)

    sig_results = []
    for cat in categories:
        col = f'{cat}_density'
        pct_col = f'{cat}_pct'
        densities = df[col].dropna()
        densities = densities[densities > 0]
        n = len(densities)
        mass = df[pct_col].fillna(0).mean() if pct_col in df.columns else 0

        row = {'category': cat, 'n': n, 'mass_pct': mass}

        if n < 10:
            lines.append(f"{cat:<30} {n:>4} {mass:>6.2f} {'':>7} {'':>7} "
                         f"{'':>10} {'':>12} {'':>10} {'':>9} {'few':>6}")
            row.update({'mean': np.nan, 'std': np.nan, 't_p': np.nan,
                        't_bonf': np.nan, 'cohens_d': np.nan, 'sig': 'few'})
            sig_results.append(row)
            continue

        mean_d = densities.mean()
        std_d = densities.std()
        t_stat, t_p = stats.ttest_1samp(densities, 1.0)
        t_bonf = min(t_p * n_tests, 1.0)
        cohens_d = (mean_d - 1.0) / std_d if std_d > 0 else 0

        if t_bonf < 0.001:
            sig = "***"
        elif t_bonf < 0.01:
            sig = "**"
        elif t_bonf < 0.05:
            sig = "*"
        else:
            sig = ""

        lines.append(f"{cat:<30} {n:>4} {mass:>6.2f} {mean_d:>7.3f} {std_d:>7.3f} "
                      f"{t_stat:>10.2f} {t_p:>12.2e} {t_bonf:>10.2e} {cohens_d:>9.3f} {sig:>6}")

        row.update({'mean': mean_d, 'std': std_d, 't_stat': t_stat,
                    't_p': t_p, 't_bonf': t_bonf, 'cohens_d': cohens_d, 'sig': sig})
        sig_results.append(row)

    # ══════════════════════════════════════════════════════════════
    # WILCOXON SIGNED-RANK TEST
    # ══════════════════════════════════════════════════════════════
    lines.append("")
    lines.append("=" * 110)
    lines.append("WILCOXON SIGNED-RANK TEST  (H0: median density = 1.0)")
    lines.append("=" * 110)
    header_w = (f"{'Category':<30} {'n':>4} {'Mass%':>7} {'Median':>7} {'IQR':>7} "
                f"{'W':>12} {'p':>12} {'Bonf p':>10} {'Effect r':>9} {'Sig?':>6}")
    lines.append(header_w)
    lines.append("-" * 110)

    for i, cat in enumerate(categories):
        col = f'{cat}_density'
        pct_col = f'{cat}_pct'
        densities = df[col].dropna()
        densities = densities[densities > 0]
        n = len(densities)
        mass = df[pct_col].fillna(0).mean() if pct_col in df.columns else 0

        if n < 10:
            lines.append(f"{cat:<30} {n:>4} {mass:>6.2f} {'':>7} {'':>7} "
                         f"{'':>12} {'':>12} {'':>10} {'':>9} {'few':>6}")
            continue

        median_d = densities.median()
        iqr = densities.quantile(0.75) - densities.quantile(0.25)

        shifted = densities - 1.0
        try:
            w_stat, w_p = stats.wilcoxon(shifted, alternative='two-sided')
        except ValueError:
            w_stat, w_p = 0, 1.0
        w_bonf = min(w_p * n_tests, 1.0)

        n_nz = len(shifted[shifted != 0])
        effect_r = 1 - (2 * w_stat) / (n_nz * (n_nz + 1) / 2) if n_nz > 0 else 0

        if w_bonf < 0.001:
            sig = "***"
        elif w_bonf < 0.01:
            sig = "**"
        elif w_bonf < 0.05:
            sig = "*"
        else:
            sig = ""

        lines.append(f"{cat:<30} {n:>4} {mass:>6.2f} {median_d:>7.3f} {iqr:>7.3f} "
                      f"{w_stat:>12.0f} {w_p:>12.2e} {w_bonf:>10.2e} {effect_r:>9.3f} {sig:>6}")

        # Update sig_results with Wilcoxon data
        sig_results[i]['w_stat'] = w_stat
        sig_results[i]['w_p'] = w_p
        sig_results[i]['w_bonf'] = w_bonf
        sig_results[i]['effect_r'] = effect_r
        sig_results[i]['median'] = median_d

    # ══════════════════════════════════════════════════════════════
    # SUMMARY
    # ══════════════════════════════════════════════════════════════
    testable = [r for r in sig_results if r.get('sig') != 'few']
    t_sig = sum(1 for r in testable if r.get('t_bonf', 1) < 0.05)
    w_sig = sum(1 for r in testable if r.get('w_bonf', 1) < 0.05)
    either_sig = sum(1 for r in testable
                     if r.get('t_bonf', 1) < 0.05 or r.get('w_bonf', 1) < 0.05)

    lines.append("")
    lines.append("=" * 70)
    lines.append("SUMMARY")
    lines.append("=" * 70)
    lines.append(f"Bonferroni correction: alpha = 0.05/{n_tests} = {0.05/n_tests:.4f}")
    lines.append(f"T-test significant:    {t_sig}/{len(testable)} categories")
    lines.append(f"Wilcoxon significant:  {w_sig}/{len(testable)} categories")
    lines.append(f"Either significant:    {either_sig}/{len(testable)} categories")

    # Sorted by |Cohen's d|
    lines.append("")
    lines.append("Significant categories (by |Cohen's d|):")
    sig_cats = [r for r in sig_results
                if (r.get('t_bonf', 1) < 0.05 or r.get('w_bonf', 1) < 0.05)
                and not np.isnan(r.get('cohens_d', np.nan))]
    sig_cats.sort(key=lambda r: abs(r['cohens_d']), reverse=True)

    for r in sig_cats:
        d = r['cohens_d']
        ad = abs(d)
        if ad >= 0.8:
            size = "large"
        elif ad >= 0.5:
            size = "medium"
        elif ad >= 0.2:
            size = "small"
        else:
            size = "negligible"
        direction = "OVER" if d > 0 else "UNDER"
        er = r.get('effect_r', 0)
        lines.append(f"  {r['category']:<26} density={r['mean']:.3f}x  "
                      f"d={d:+.3f} ({size})  r={er:.3f}  {direction}  (n={r['n']})")

    # ══════════════════════════════════════════════════════════════
    # CORRELATION ANALYSIS (if OCR accuracy available)
    # ══════════════════════════════════════════════════════════════
    if ocr_csv_path and os.path.isfile(ocr_csv_path):
        try:
            acc_df = pd.read_csv(ocr_csv_path)
            df['image_stem'] = df['image'].str.replace(r'\.(jpg|png|jpeg)$', '', regex=True)
            acc_df['image_stem'] = acc_df['image'].str.replace(r'\.(jpg|png|jpeg)$', '', regex=True)
            # Drop ocr_accuracy from attention df if it exists to avoid _x/_y suffix conflict
            merge_left = df.drop(columns=['ocr_accuracy'], errors='ignore')
            joined = merge_left.merge(acc_df[['image_stem', 'ocr_accuracy', 'gt_char_count',
                                       'pred_char_count', 'n_regions']],
                              on='image_stem', how='inner')

            if len(joined) < 10:
                lines.append("\nToo few joined images for correlation analysis")
            else:
                from numpy.linalg import lstsq as np_lstsq

                def corr_line(name, x, y, indent=4):
                    """Compute Pearson + Spearman and return formatted lines."""
                    mask = np.isfinite(x) & np.isfinite(y)
                    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
                    if len(x) < 10:
                        return [f"{' '*indent}{name}: n={len(x)} (too few)"]
                    r_p, p_p = stats.pearsonr(x, y)
                    r_s, p_s = stats.spearmanr(x, y)
                    sig = ""
                    if p_p < 0.001:
                        sig = " ***"
                    elif p_p < 0.01:
                        sig = " **"
                    elif p_p < 0.05:
                        sig = " *"
                    return [
                        f"{' '*indent}{name}  (n={len(x)})",
                        f"{' '*indent}  Pearson  r={r_p:+.4f}  p={p_p:.2e}{sig}",
                        f"{' '*indent}  Spearman r={r_s:+.4f}  p={p_s:.2e}",
                    ]

                def partial_corr(x, y, covariates, names=None):
                    """Partial correlation of x,y controlling for covariates."""
                    mask = np.isfinite(x) & np.isfinite(y)
                    for c in covariates:
                        mask &= np.isfinite(c)
                    x, y = np.asarray(x)[mask], np.asarray(y)[mask]
                    covs = [np.asarray(c)[mask] for c in covariates]
                    if len(x) < 10:
                        return None, None, len(x)
                    X = np.column_stack(covs + [np.ones(len(x))])
                    cx = np_lstsq(X, x, rcond=None)[0]
                    cy = np_lstsq(X, y, rcond=None)[0]
                    rx, ry = x - X @ cx, y - X @ cy
                    r, p = stats.pearsonr(rx, ry)
                    return r, p, len(x)

                # --- Semantic groups ---
                content_types = ['text_block', 'table', 'figure', 'equation_isolated', 'code_txt']
                text_types = ['text_block', 'title', 'header', 'footer', 'figure_caption',
                              'table_caption', 'page_number', 'reference', 'code_txt',
                              'table_footnote', 'page_footnote', 'figure_footnote',
                              'equation_caption', 'equation_explanation']
                peripheral_types = ['header', 'footer', 'page_number']
                noise_types = ['abandon', 'text_mask', 'table_mask', 'need_mask']

                # --- Derived per-image metrics ---
                def safe_sum_pct(types_list):
                    return sum(joined[f'{t}_pct'].fillna(0)
                               for t in types_list if f'{t}_pct' in joined.columns)

                def safe_sum_area(types_list):
                    area = 0
                    for t in types_list:
                        if f'{t}_pct' not in joined.columns:
                            continue
                        p = joined[f'{t}_pct'].fillna(0)
                        d = joined[f'{t}_density'].fillna(0)
                        area += np.where(d > 0, p / d, 0)
                    return area

                joined['content_attn'] = safe_sum_pct(content_types)
                joined['content_area'] = safe_sum_area(content_types)
                joined['text_attn'] = safe_sum_pct(text_types)
                joined['text_area'] = safe_sum_area(text_types)
                joined['peripheral_attn'] = safe_sum_pct(peripheral_types)
                joined['peripheral_area'] = safe_sum_area(peripheral_types)
                joined['noise_attn'] = safe_sum_pct(noise_types)

                joined['content_efficiency'] = np.where(
                    joined['content_area'] > 0,
                    joined['content_attn'] / joined['content_area'], np.nan)
                joined['text_efficiency'] = np.where(
                    joined['text_area'] > 0,
                    joined['text_attn'] / joined['text_area'], np.nan)
                joined['noncontent_area'] = 100 - joined['content_area']
                joined['token_utilization'] = joined['content_attn'] / 100.0
                joined['content_noise_ratio'] = joined['content_attn'] / (joined['wasted_pct'] + 1)
                joined['wasted_ratio'] = joined['wasted_pct'] / 100.0

                # Weighted mean density across content types
                numer = 0
                denom = 0
                for t in content_types:
                    if f'{t}_pct' not in joined.columns:
                        continue
                    p = joined[f'{t}_pct'].fillna(0)
                    d = joined[f'{t}_density'].fillna(0)
                    a = np.where(d > 0, p / d, 0)
                    numer += d * a
                    denom += a
                joined['weighted_content_density'] = np.where(denom > 0, numer / denom, np.nan)

                # KL divergence: attention distribution vs area distribution
                all_types = [c for c in categories if f'{c}_pct' in joined.columns]
                kl_vals = []
                for _, row in joined.iterrows():
                    attn_dist, area_dist = [], []
                    for t in all_types:
                        a = max(row.get(f'{t}_pct', 0) or 0, 0)
                        d_val = row.get(f'{t}_density', 0) or 0
                        ar = a / d_val if d_val > 0 else 0
                        attn_dist.append(a)
                        area_dist.append(ar)
                    attn_dist.append(max(row.get('wasted_pct', 0) or 0, 0))
                    area_dist.append(max(100 - sum(area_dist), 0))
                    attn_s = sum(attn_dist)
                    area_s = sum(area_dist)
                    if attn_s > 0 and area_s > 0:
                        an = np.array(attn_dist) / attn_s + 1e-10
                        arn = np.array(area_dist) / area_s + 1e-10
                        kl_vals.append(float(np.sum(an * np.log(an / arn))))
                    else:
                        kl_vals.append(np.nan)
                joined['kl_divergence'] = kl_vals

                # Char-level metrics
                joined['char_ratio'] = joined['pred_char_count'] / (joined['gt_char_count'] + 1)

                # Doc type from filename
                DOC_TYPE_MAP = {
                    'eastmoney': 'Financial', 'yanbaopptmerge': 'Report',
                    'allcombined': 'Academic', 'form': 'Form', 'exam': 'Academic',
                    'textbook': 'Academic', 'paper': 'Academic',
                    'invoice': 'Financial', 'receipt': 'Financial',
                }
                def infer_doc_type(fn):
                    fn = str(fn).lower()
                    for prefix, dtype in DOC_TYPE_MAP.items():
                        if fn.startswith(prefix):
                            return dtype
                    return 'Other'
                joined['doc_type'] = joined['image'].apply(infer_doc_type)

                acc = joined['ocr_accuracy']

                # ════════════════════════════════════════════════════
                # A. GLOBAL METRICS vs ACCURACY
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("=" * 110)
                lines.append(f"CORRELATION ANALYSIS  (n={len(joined)} joined images)")
                lines.append("=" * 110)

                lines.append("")
                lines.append("--- A. Global attention metrics vs OCR accuracy ---")
                for name, col in [
                    ("Coverage %", joined['coverage_pct']),
                    ("Labeled %", joined['labeled_pct']),
                    ("Wasted %", joined['wasted_pct']),
                    ("Wasted ratio", joined['wasted_ratio']),
                    ("Content attention %", joined['content_attn']),
                    ("Content area %", joined['content_area']),
                    ("Non-content area %", joined['noncontent_area']),
                    ("Content efficiency (attn/area)", joined['content_efficiency']),
                    ("Text efficiency (text_attn/text_area)", joined['text_efficiency']),
                    ("Token utilization (content_attn/100)", joined['token_utilization']),
                    ("Content-to-noise ratio", joined['content_noise_ratio']),
                    ("Weighted content density", joined['weighted_content_density']),
                    ("KL divergence (attn vs area)", joined['kl_divergence']),
                    ("Peripheral attention %", joined['peripheral_attn']),
                    ("Noise attention %", joined['noise_attn']),
                ]:
                    lines.extend(corr_line(name, col.values, acc.values))

                # ════════════════════════════════════════════════════
                # B. PER-TYPE DENSITY vs ACCURACY (all types)
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- B. Per-type density vs OCR accuracy (images where type present) ---")
                type_corrs = []
                for cat in categories:
                    dcol = f'{cat}_density'
                    if dcol not in joined.columns:
                        continue
                    mask = joined[dcol].fillna(0) > 0
                    subset = joined[mask]
                    if len(subset) < 20:
                        continue
                    r_p, p_p = stats.pearsonr(subset[dcol], subset['ocr_accuracy'])
                    r_s, p_s = stats.spearmanr(subset[dcol], subset['ocr_accuracy'])
                    type_corrs.append((cat, len(subset), r_p, p_p, r_s, p_s))

                type_corrs.sort(key=lambda x: abs(x[2]), reverse=True)
                hdr = f"  {'Category':<28} {'n':>5} {'Pearson r':>10} {'p':>11} {'Spearman':>10} {'p':>11}"
                lines.append(hdr)
                lines.append("  " + "-" * 78)
                for cat, n, rp, pp, rs, ps in type_corrs:
                    sig = "***" if pp < 0.001 else ("**" if pp < 0.01 else ("*" if pp < 0.05 else ""))
                    lines.append(f"  {cat:<28} {n:>5} {rp:>+10.4f} {pp:>11.2e} {rs:>+10.4f} {ps:>11.2e} {sig}")

                # ════════════════════════════════════════════════════
                # C. PER-TYPE ATTENTION % vs ACCURACY (all types)
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- C. Per-type attention % vs OCR accuracy ---")
                pct_corrs = []
                for cat in categories:
                    pcol = f'{cat}_pct'
                    if pcol not in joined.columns:
                        continue
                    mask = joined[pcol].fillna(0) > 0
                    subset = joined[mask]
                    if len(subset) < 20:
                        continue
                    r_p, p_p = stats.pearsonr(subset[pcol], subset['ocr_accuracy'])
                    r_s, p_s = stats.spearmanr(subset[pcol], subset['ocr_accuracy'])
                    pct_corrs.append((cat, len(subset), r_p, p_p, r_s, p_s))

                pct_corrs.sort(key=lambda x: abs(x[2]), reverse=True)
                lines.append(hdr)
                lines.append("  " + "-" * 78)
                for cat, n, rp, pp, rs, ps in pct_corrs:
                    sig = "***" if pp < 0.001 else ("**" if pp < 0.01 else ("*" if pp < 0.05 else ""))
                    lines.append(f"  {cat:<28} {n:>5} {rp:>+10.4f} {pp:>11.2e} {rs:>+10.4f} {ps:>11.2e} {sig}")

                # ════════════════════════════════════════════════════
                # D. GT / PREDICTION METRICS vs ACCURACY
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- D. Document complexity metrics vs OCR accuracy ---")
                for name, col in [
                    ("GT char count", joined['gt_char_count']),
                    ("Predicted char count", joined['pred_char_count']),
                    ("Char ratio (pred/gt)", joined['char_ratio']),
                    ("N regions (GT)", joined['n_regions']),
                ]:
                    lines.extend(corr_line(name, col.values, acc.values))

                # ════════════════════════════════════════════════════
                # E. PARTIAL CORRELATIONS (controlling for confounds)
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- E. Partial correlations (controlling for confounds) ---")

                partials = [
                    ("Content efficiency | coverage",
                     joined['content_efficiency'], [joined['coverage_pct']]),
                    ("Content efficiency | coverage + gt_chars",
                     joined['content_efficiency'], [joined['coverage_pct'], joined['gt_char_count']]),
                    ("Wasted % | coverage",
                     joined['wasted_pct'], [joined['coverage_pct']]),
                    ("Wasted % | coverage + n_regions",
                     joined['wasted_pct'], [joined['coverage_pct'], joined['n_regions']]),
                    ("Weighted content density | coverage",
                     joined['weighted_content_density'], [joined['coverage_pct']]),
                    ("KL divergence | coverage",
                     joined['kl_divergence'], [joined['coverage_pct']]),
                    ("Token utilization | coverage",
                     joined['token_utilization'], [joined['coverage_pct']]),
                    ("Text efficiency | coverage + gt_chars",
                     joined['text_efficiency'], [joined['coverage_pct'], joined['gt_char_count']]),
                ]
                for name, x, covs in partials:
                    r, p, n = partial_corr(x.values, acc.values,
                                           [c.values for c in covs])
                    if r is not None:
                        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
                        lines.append(f"    {name}:  r={r:+.4f}  p={p:.2e}  n={n} {sig}")
                    else:
                        lines.append(f"    {name}:  n={n} (too few)")

                # ════════════════════════════════════════════════════
                # F. TYPE-HEAVY SUBSETS (density vs accuracy within type-dominant docs)
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- F. Type-heavy subsets: density vs accuracy for docs where type > 5% area ---")
                for cat in ['text_block', 'table', 'figure', 'equation_isolated', 'title']:
                    dcol = f'{cat}_density'
                    pcol = f'{cat}_pct'
                    if dcol not in joined.columns or pcol not in joined.columns:
                        continue
                    subset = joined[joined[pcol] > 5]
                    if len(subset) < 20:
                        lines.append(f"    {cat}: n={len(subset)} (too few with >5% area)")
                        continue
                    r_p, p_p = stats.pearsonr(subset[dcol], subset['ocr_accuracy'])
                    r_s, p_s = stats.spearmanr(subset[dcol], subset['ocr_accuracy'])
                    sig = "***" if p_p < 0.001 else ("**" if p_p < 0.01 else ("*" if p_p < 0.05 else ""))
                    lines.append(f"    {cat:<25} n={len(subset):>4}  "
                                 f"Pearson r={r_p:+.4f} p={p_p:.2e}  "
                                 f"Spearman r={r_s:+.4f} p={p_s:.2e} {sig}")

                # ════════════════════════════════════════════════════
                # G. BY DOCUMENT TYPE
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- G. Correlations by document type ---")
                for dtype in ['Financial', 'Academic', 'Report', 'Other']:
                    subset = joined[joined['doc_type'] == dtype]
                    if len(subset) < 15:
                        lines.append(f"  [{dtype}] n={len(subset)} (too few)")
                        continue
                    lines.append(f"  [{dtype}] n={len(subset)}  mean_acc={subset['ocr_accuracy'].mean():.3f}")
                    for name, col in [
                        ("Content efficiency", subset['content_efficiency']),
                        ("Wasted %", subset['wasted_pct']),
                        ("Weighted content density", subset['weighted_content_density']),
                        ("KL divergence", subset['kl_divergence']),
                    ]:
                        mask = np.isfinite(col.values) & np.isfinite(subset['ocr_accuracy'].values)
                        if mask.sum() < 10:
                            continue
                        r_p, p_p = stats.pearsonr(col.values[mask], subset['ocr_accuracy'].values[mask])
                        sig = "***" if p_p < 0.001 else ("**" if p_p < 0.01 else ("*" if p_p < 0.05 else ""))
                        lines.append(f"    {name:<35} r={r_p:+.4f}  p={p_p:.2e} {sig}")

                # ════════════════════════════════════════════════════
                # H. ACCURACY QUINTILE ANALYSIS
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- H. Mean metrics by accuracy quintile ---")
                joined['acc_quintile'] = pd.qcut(joined['ocr_accuracy'], 5,
                                                  labels=['Q1(low)', 'Q2', 'Q3', 'Q4', 'Q5(high)'],
                                                  duplicates='drop')
                qcols = ['ocr_accuracy', 'coverage_pct', 'wasted_pct', 'content_efficiency',
                         'weighted_content_density', 'content_attn', 'kl_divergence',
                         'gt_char_count', 'n_regions']
                qcols = [c for c in qcols if c in joined.columns]
                qtable = joined.groupby('acc_quintile', observed=True)[qcols].mean()
                lines.append(qtable.round(3).to_string())

                # ════════════════════════════════════════════════════
                # I. TOKEN UTILIZATION QUINTILE ANALYSIS
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- I. Mean metrics by token utilization quintile ---")
                joined['util_quintile'] = pd.qcut(joined['token_utilization'], 5,
                                                   labels=['Q1(low)', 'Q2', 'Q3', 'Q4', 'Q5(high)'],
                                                   duplicates='drop')
                ucols = ['ocr_accuracy', 'token_utilization', 'wasted_pct',
                         'content_efficiency', 'coverage_pct', 'gt_char_count']
                ucols = [c for c in ucols if c in joined.columns]
                utable = joined.groupby('util_quintile', observed=True)[ucols].mean()
                lines.append(utable.round(3).to_string())

                # ════════════════════════════════════════════════════
                # J. NONLINEAR CHECKS
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- J. Nonlinear checks (quadratic R^2 vs linear R^2) ---")
                for name, col in [
                    ("Content efficiency", joined['content_efficiency']),
                    ("Wasted %", joined['wasted_pct']),
                    ("KL divergence", joined['kl_divergence']),
                    ("Token utilization", joined['token_utilization']),
                ]:
                    mask = np.isfinite(col.values) & np.isfinite(acc.values)
                    x, y = col.values[mask], acc.values[mask]
                    if len(x) < 20:
                        continue
                    # Linear
                    X_lin = np.column_stack([x, np.ones(len(x))])
                    c_lin = np_lstsq(X_lin, y, rcond=None)[0]
                    ss_res_lin = np.sum((y - X_lin @ c_lin) ** 2)
                    ss_tot = np.sum((y - y.mean()) ** 2)
                    r2_lin = 1 - ss_res_lin / ss_tot if ss_tot > 0 else 0
                    # Quadratic
                    X_quad = np.column_stack([x**2, x, np.ones(len(x))])
                    c_quad = np_lstsq(X_quad, y, rcond=None)[0]
                    ss_res_quad = np.sum((y - X_quad @ c_quad) ** 2)
                    r2_quad = 1 - ss_res_quad / ss_tot if ss_tot > 0 else 0
                    lines.append(f"    {name:<30}  linear R2={r2_lin:.4f}  "
                                 f"quadratic R2={r2_quad:.4f}  "
                                 f"delta={r2_quad - r2_lin:+.4f}")

                # ════════════════════════════════════════════════════
                # K. ATTENTION DISTRIBUTION STATISTICS
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- K. Attention distribution statistics vs OCR accuracy ---")

                # Gini coefficient of attention across types
                def gini(arr):
                    arr = np.sort(np.abs(arr))
                    n = len(arr)
                    if n == 0 or arr.sum() == 0:
                        return 0.0
                    idx = np.arange(1, n + 1)
                    return (2 * np.sum(idx * arr) - (n + 1) * arr.sum()) / (n * arr.sum())

                gini_vals = []
                entropy_vals = []
                max_type_vals = []
                n_active_types_vals = []
                for _, row in joined.iterrows():
                    pcts = []
                    for t in all_types:
                        p = row.get(f'{t}_pct', 0) or 0
                        pcts.append(max(p, 0))
                    pcts.append(max(row.get('wasted_pct', 0) or 0, 0))
                    pcts = np.array(pcts)
                    total = pcts.sum()
                    if total > 0:
                        pcts_norm = pcts / total
                        gini_vals.append(gini(pcts_norm))
                        # Shannon entropy
                        pcts_pos = pcts_norm[pcts_norm > 0]
                        entropy_vals.append(-np.sum(pcts_pos * np.log2(pcts_pos)))
                        max_type_vals.append(pcts_norm.max() * 100)
                        n_active_types_vals.append(np.sum(pcts > 0.5))
                    else:
                        gini_vals.append(np.nan)
                        entropy_vals.append(np.nan)
                        max_type_vals.append(np.nan)
                        n_active_types_vals.append(np.nan)

                joined['attn_gini'] = gini_vals
                joined['attn_entropy'] = entropy_vals
                joined['max_type_pct'] = max_type_vals
                joined['n_active_types'] = n_active_types_vals

                for name, col in [
                    ("Attention Gini coefficient", joined['attn_gini']),
                    ("Attention entropy (bits)", joined['attn_entropy']),
                    ("Max single-type attention %", joined['max_type_pct']),
                    ("N active types (>0.5%)", joined['n_active_types']),
                ]:
                    lines.extend(corr_line(name, col.values, acc.values))

                # ════════════════════════════════════════════════════
                # L. INTERACTION TERMS & RATIO METRICS
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- L. Interaction terms and ratio metrics vs OCR accuracy ---")

                joined['eff_x_coverage'] = joined['content_efficiency'] * joined['coverage_pct'] / 100
                joined['eff_x_gt_chars'] = joined['content_efficiency'] * np.log1p(joined['gt_char_count'])
                joined['waste_per_region'] = joined['wasted_pct'] / (joined['n_regions'] + 1)
                joined['density_spread'] = np.nan
                for idx_r, row in joined.iterrows():
                    d_vals = [row.get(f'{t}_density', np.nan) for t in all_types
                              if pd.notna(row.get(f'{t}_density', np.nan))
                              and row.get(f'{t}_density', 0) > 0]
                    if len(d_vals) >= 2:
                        joined.at[idx_r, 'density_spread'] = np.std(d_vals)

                # Text-block to figure density ratio (for docs with both)
                if 'text_block_density' in joined.columns and 'figure_density' in joined.columns:
                    mask_both = (joined['text_block_density'] > 0) & (joined['figure_density'] > 0)
                    joined['text_fig_density_ratio'] = np.where(
                        mask_both,
                        joined['text_block_density'] / joined['figure_density'],
                        np.nan)
                else:
                    joined['text_fig_density_ratio'] = np.nan

                for name, col in [
                    ("Efficiency × Coverage", joined['eff_x_coverage']),
                    ("Efficiency × log(GT chars)", joined['eff_x_gt_chars']),
                    ("Wasted % per region", joined['waste_per_region']),
                    ("Density spread (std across types)", joined['density_spread']),
                    ("Text-block / Figure density ratio", joined['text_fig_density_ratio']),
                ]:
                    lines.extend(corr_line(name, col.values, acc.values))

                # ════════════════════════════════════════════════════
                # M. MULTIPLE REGRESSION (which metrics jointly predict accuracy)
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- M. Multiple regression: metrics jointly predicting accuracy ---")

                reg_features = {
                    'content_efficiency': joined['content_efficiency'],
                    'wasted_pct': joined['wasted_pct'],
                    'coverage_pct': joined['coverage_pct'],
                    'kl_divergence': joined['kl_divergence'],
                    'log_gt_chars': np.log1p(joined['gt_char_count']),
                    'n_regions': joined['n_regions'],
                    'attn_entropy': joined['attn_entropy'],
                    'token_utilization': joined['token_utilization'],
                }

                # Build matrix with only finite values
                feat_names = list(reg_features.keys())
                feat_cols = np.column_stack([reg_features[k].values for k in feat_names])
                reg_mask = np.all(np.isfinite(feat_cols), axis=1) & np.isfinite(acc.values)
                X_reg = feat_cols[reg_mask]
                y_reg = acc.values[reg_mask]

                if len(y_reg) >= 30:
                    # Standardize for comparable coefficients
                    X_mean = X_reg.mean(axis=0)
                    X_std = X_reg.std(axis=0)
                    X_std[X_std == 0] = 1
                    X_norm = (X_reg - X_mean) / X_std

                    X_design = np.column_stack([X_norm, np.ones(len(X_norm))])
                    betas = np_lstsq(X_design, y_reg, rcond=None)[0]
                    y_pred = X_design @ betas
                    ss_res = np.sum((y_reg - y_pred) ** 2)
                    ss_tot = np.sum((y_reg - y_reg.mean()) ** 2)
                    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
                    adj_r2 = 1 - (1 - r2) * (len(y_reg) - 1) / (len(y_reg) - len(feat_names) - 1)

                    lines.append(f"    n={len(y_reg)}  R²={r2:.4f}  Adjusted R²={adj_r2:.4f}")
                    lines.append(f"    {'Feature':<30} {'Std Beta':>10} {'Direction':>10}")
                    lines.append(f"    {'-'*52}")
                    # Sort by |beta|
                    beta_pairs = list(zip(feat_names, betas[:-1]))
                    beta_pairs.sort(key=lambda x: abs(x[1]), reverse=True)
                    for fname, beta in beta_pairs:
                        direction = "+" if beta > 0 else "-"
                        lines.append(f"    {fname:<30} {beta:>+10.4f} {direction:>10}")
                else:
                    lines.append(f"    n={len(y_reg)} (too few for regression)")

                # ════════════════════════════════════════════════════
                # N. PAIRWISE TYPE DENSITY CORRELATIONS
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- N. Pairwise correlations between type densities ---")
                # Which types tend to co-occur with high/low density?
                dense_types = [cat for cat in categories
                               if f'{cat}_density' in joined.columns
                               and (joined[f'{cat}_density'] > 0).sum() >= 30]
                if len(dense_types) >= 2:
                    lines.append(f"    Types with >=30 observations: {', '.join(dense_types)}")
                    pair_corrs = []
                    for i_t, t1 in enumerate(dense_types):
                        for t2 in dense_types[i_t+1:]:
                            d1 = joined[f'{t1}_density']
                            d2 = joined[f'{t2}_density']
                            mask_pair = (d1 > 0) & (d2 > 0)
                            n_pair = mask_pair.sum()
                            if n_pair >= 15:
                                r_p, p_p = stats.pearsonr(d1[mask_pair], d2[mask_pair])
                                pair_corrs.append((t1, t2, n_pair, r_p, p_p))
                    pair_corrs.sort(key=lambda x: abs(x[3]), reverse=True)
                    lines.append(f"    {'Type 1':<20} {'Type 2':<20} {'n':>5} {'r':>8} {'p':>11}")
                    lines.append(f"    {'-'*66}")
                    for t1, t2, n_p, r_p, p_p in pair_corrs:
                        sig = "***" if p_p < 0.001 else ("**" if p_p < 0.01 else ("*" if p_p < 0.05 else ""))
                        lines.append(f"    {t1:<20} {t2:<20} {n_p:>5} {r_p:>+8.4f} {p_p:>11.2e} {sig}")

                # ════════════════════════════════════════════════════
                # O. BOOTSTRAP CONFIDENCE INTERVALS FOR KEY CORRELATIONS
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- O. Bootstrap 95% CI for key correlations (1000 resamples) ---")
                n_boot = 1000
                boot_metrics = [
                    ("Content efficiency vs accuracy", joined['content_efficiency'], acc),
                    ("Wasted % vs accuracy", joined['wasted_pct'], acc),
                    ("KL divergence vs accuracy", joined['kl_divergence'], acc),
                    ("Token utilization vs accuracy", joined['token_utilization'], acc),
                    ("Coverage % vs accuracy", joined['coverage_pct'], acc),
                ]
                rng = np.random.RandomState(42)
                for bname, bx, by in boot_metrics:
                    bmask = np.isfinite(bx.values) & np.isfinite(by.values)
                    bxv, byv = bx.values[bmask], by.values[bmask]
                    if len(bxv) < 20:
                        continue
                    boot_rs = []
                    for _ in range(n_boot):
                        idx = rng.randint(0, len(bxv), len(bxv))
                        r_b, _ = stats.pearsonr(bxv[idx], byv[idx])
                        boot_rs.append(r_b)
                    boot_rs = np.array(boot_rs)
                    ci_lo, ci_hi = np.percentile(boot_rs, [2.5, 97.5])
                    r_obs, p_obs = stats.pearsonr(bxv, byv)
                    lines.append(f"    {bname:<40} r={r_obs:+.4f}  "
                                 f"95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]  p={p_obs:.2e}")

                # ════════════════════════════════════════════════════
                # P. THRESHOLD ANALYSIS (accuracy above/below density thresholds)
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- P. Threshold analysis: accuracy by content efficiency groups ---")
                ce = joined['content_efficiency']
                ce_mask = np.isfinite(ce)
                if ce_mask.sum() >= 40:
                    thresholds = [0.8, 1.0, 1.2, 1.5, 2.0]
                    prev_t = 0
                    for t in thresholds:
                        group = joined[(ce >= prev_t) & (ce < t) & ce_mask]
                        if len(group) >= 5:
                            lines.append(f"    CE [{prev_t:.1f}, {t:.1f}):  n={len(group):>4}  "
                                         f"mean_acc={group['ocr_accuracy'].mean():.4f}  "
                                         f"std_acc={group['ocr_accuracy'].std():.4f}")
                        prev_t = t
                    # Last bucket
                    group = joined[(ce >= prev_t) & ce_mask]
                    if len(group) >= 5:
                        lines.append(f"    CE [{prev_t:.1f}, inf):  n={len(group):>4}  "
                                     f"mean_acc={group['ocr_accuracy'].mean():.4f}  "
                                     f"std_acc={group['ocr_accuracy'].std():.4f}")

                    # Mann-Whitney U: high CE (>1.2) vs low CE (<0.8)
                    high_ce = joined[(ce >= 1.2) & ce_mask]['ocr_accuracy']
                    low_ce = joined[(ce < 0.8) & ce_mask]['ocr_accuracy']
                    if len(high_ce) >= 10 and len(low_ce) >= 10:
                        u_stat, u_p = stats.mannwhitneyu(high_ce, low_ce, alternative='two-sided')
                        lines.append(f"    Mann-Whitney U (CE>=1.2 vs CE<0.8): "
                                     f"U={u_stat:.0f}  p={u_p:.2e}  "
                                     f"n_high={len(high_ce)} n_low={len(low_ce)}")
                        lines.append(f"    Mean acc:  high={high_ce.mean():.4f}  low={low_ce.mean():.4f}  "
                                     f"diff={high_ce.mean() - low_ce.mean():+.4f}")

                # ════════════════════════════════════════════════════
                # Q. INFORMATION-ATTENTION MISMATCH PER TYPE
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- Q. Information-attention mismatch per semantic type ---")
                lines.append("    (GT text chars are proxy for information content)")
                lines.append("    Text-bearing types carry information; visual types don't.")
                lines.append("")

                # Per-image: compute info_fraction and attn_fraction for each type
                # Then mismatch = |attn_fraction - info_fraction|
                # Types with GT text content
                text_bearing = ['text_block', 'title', 'header', 'footer',
                                'figure_caption', 'table_caption', 'page_number',
                                'reference', 'code_txt', 'table_footnote',
                                'page_footnote', 'figure_footnote',
                                'equation_caption', 'equation_explanation']
                visual_only = ['figure', 'table', 'equation_isolated']

                # Compute per-type attention share means
                type_stats = []
                for cat in categories:
                    pcol = f'{cat}_pct'
                    dcol = f'{cat}_density'
                    if pcol not in joined.columns:
                        continue
                    mean_attn = joined[pcol].fillna(0).mean()
                    present_n = (joined[pcol].fillna(0) > 0).sum()
                    if present_n < 20:
                        continue
                    mean_density = joined.loc[joined[dcol].fillna(0) > 0, dcol].mean() \
                        if dcol in joined.columns else np.nan
                    info_type = "text" if cat in text_bearing else (
                        "visual" if cat in visual_only else "other")
                    type_stats.append({
                        'category': cat,
                        'mean_attn_pct': mean_attn,
                        'mean_density': mean_density,
                        'n_present': present_n,
                        'info_type': info_type,
                    })

                if type_stats:
                    lines.append(f"    {'Category':<25} {'Info type':<8} {'Mean attn%':>10} "
                                 f"{'Mean density':>12} {'n':>5} {'Optimal direction':>20}")
                    lines.append(f"    {'-'*82}")
                    total_text_attn = sum(s['mean_attn_pct'] for s in type_stats
                                          if s['info_type'] == 'text')
                    total_visual_attn = sum(s['mean_attn_pct'] for s in type_stats
                                            if s['info_type'] == 'visual')
                    total_other_attn = sum(s['mean_attn_pct'] for s in type_stats
                                           if s['info_type'] == 'other')

                    for s in sorted(type_stats, key=lambda x: x['mean_attn_pct'], reverse=True):
                        # For text types: density>1 is good (model already focuses here)
                        # For visual types: density<1 means model under-attends (good for token saving)
                        if s['info_type'] == 'text':
                            direction = "↑ INCREASE tokens" if s['mean_density'] > 1.0 else "↑ NEEDS MORE"
                        elif s['info_type'] == 'visual':
                            direction = "↓ DECREASE tokens" if s['mean_density'] < 1.0 else "↓ OVER-ALLOCATED"
                        else:
                            direction = "↓ DECREASE tokens"
                        lines.append(f"    {s['category']:<25} {s['info_type']:<8} "
                                     f"{s['mean_attn_pct']:>9.2f}% "
                                     f"{s['mean_density']:>11.3f}x "
                                     f"{s['n_present']:>5} {direction:>20}")

                    lines.append("")
                    lines.append(f"    Text-bearing types total attention:  {total_text_attn:.1f}%")
                    lines.append(f"    Visual-only types total attention:   {total_visual_attn:.1f}%")
                    lines.append(f"    Other/noise types total attention:   {total_other_attn:.1f}%")
                    mean_wasted = joined['wasted_pct'].mean()
                    lines.append(f"    Wasted (no region) attention:        {mean_wasted:.1f}%")
                    lines.append(f"    → {total_visual_attn + total_other_attn + mean_wasted:.1f}% "
                                 f"of tokens encode ≤0% of text information")

                # ════════════════════════════════════════════════════
                # R. PER-TYPE ATTENTION ROI (accuracy gain per attention %)
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- R. Per-type attention ROI: accuracy gain per +1% attention ---")
                lines.append("    (Regression slope of accuracy on type attention %)")
                lines.append("")

                roi_results = []
                for cat in categories:
                    pcol = f'{cat}_pct'
                    if pcol not in joined.columns:
                        continue
                    mask_p = joined[pcol].fillna(0) > 0
                    subset = joined[mask_p]
                    if len(subset) < 30:
                        continue
                    x = subset[pcol].values
                    y = subset['ocr_accuracy'].values
                    # Simple linear regression: accuracy = a + b * type_pct
                    slope, intercept = np.polyfit(x, y, 1)
                    r_p, p_p = stats.pearsonr(x, y)
                    roi_results.append({
                        'category': cat,
                        'slope': slope,
                        'r': r_p,
                        'p': p_p,
                        'n': len(subset),
                        'info_type': "text" if cat in text_bearing else (
                            "visual" if cat in visual_only else "other"),
                    })

                roi_results.sort(key=lambda x: x['slope'], reverse=True)
                lines.append(f"    {'Category':<25} {'Type':<7} {'Slope':>8} "
                             f"{'r':>8} {'p':>11} {'n':>5} {'Interpretation'}")
                lines.append(f"    {'-'*90}")
                for r in roi_results:
                    sig = "***" if r['p'] < 0.001 else ("**" if r['p'] < 0.01 else (
                        "*" if r['p'] < 0.05 else ""))
                    if r['slope'] > 0.001:
                        interp = "More tokens → better accuracy"
                    elif r['slope'] < -0.001:
                        interp = "More tokens → WORSE accuracy"
                    else:
                        interp = "No effect"
                    lines.append(f"    {r['category']:<25} {r['info_type']:<7} "
                                 f"{r['slope']:>+8.4f} {r['r']:>+8.4f} {r['p']:>11.2e} "
                                 f"{r['n']:>5} {interp} {sig}")

                # ════════════════════════════════════════════════════
                # S. MISMATCH SCORE vs ACCURACY
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- S. Attention-information mismatch score vs accuracy ---")
                lines.append("    (Higher mismatch = attention poorly aligned with information)")
                lines.append("")

                # Per-image mismatch: sum of |type_attn_frac - type_info_frac|
                # Info fraction: text types get info proportional to their area,
                # visual/other types get 0 info fraction
                mismatch_vals = []
                text_efficiency_gap = []
                for _, row in joined.iterrows():
                    type_attn = {}
                    type_area = {}
                    for t in all_types:
                        p = row.get(f'{t}_pct', 0) or 0
                        d = row.get(f'{t}_density', 0) or 0
                        type_attn[t] = max(p, 0)
                        type_area[t] = p / d if d > 0 else 0

                    wasted = max(row.get('wasted_pct', 0) or 0, 0)
                    total_attn = sum(type_attn.values()) + wasted

                    # Info-bearing area (only text types)
                    text_area = sum(type_area.get(t, 0) for t in text_bearing)
                    total_area = sum(type_area.values()) + (100 - sum(type_area.values()))

                    if total_attn > 0 and total_area > 0:
                        mismatch = 0
                        for t in all_types:
                            attn_frac = type_attn[t] / total_attn
                            if t in text_bearing:
                                # Info fraction proportional to text type's area share
                                info_frac = type_area.get(t, 0) / total_area if text_area > 0 else 0
                            else:
                                info_frac = 0  # No text info in visual types
                            mismatch += abs(attn_frac - info_frac)
                        # Wasted attention is pure mismatch
                        mismatch += wasted / total_attn
                        mismatch_vals.append(mismatch)

                        # Text efficiency gap: how much attention text types *should* get
                        # minus how much they actually get
                        text_attn_frac = sum(type_attn.get(t, 0) for t in text_bearing) / total_attn
                        text_efficiency_gap.append(1.0 - text_attn_frac)  # gap from ideal=100% on text
                    else:
                        mismatch_vals.append(np.nan)
                        text_efficiency_gap.append(np.nan)

                joined['mismatch_score'] = mismatch_vals
                joined['text_efficiency_gap'] = text_efficiency_gap

                for name, col in [
                    ("Mismatch score (|attn - info| summed)", joined['mismatch_score']),
                    ("Text efficiency gap (1 - text_attn_frac)", joined['text_efficiency_gap']),
                ]:
                    lines.extend(corr_line(name, col.values, acc.values))

                # Partial: mismatch | coverage
                r_m, p_m, n_m = partial_corr(
                    joined['mismatch_score'].values, acc.values,
                    [joined['coverage_pct'].values])
                if r_m is not None:
                    sig = "***" if p_m < 0.001 else ("**" if p_m < 0.01 else (
                        "*" if p_m < 0.05 else ""))
                    lines.append(f"    Mismatch | coverage: r={r_m:+.4f} p={p_m:.2e} n={n_m} {sig}")

                # ════════════════════════════════════════════════════
                # T. SIMULATED TOKEN REALLOCATION BENEFIT
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- T. Simulated token reallocation potential ---")
                lines.append("    Tokens currently spent on non-text regions that could be")
                lines.append("    reallocated to text-bearing content regions.")
                lines.append("")

                # Per-image: what fraction of tokens are on non-text, non-content regions?
                realloc_vals = []
                for _, row in joined.iterrows():
                    text_attn = sum(max(row.get(f'{t}_pct', 0) or 0, 0) for t in text_bearing)
                    visual_attn = sum(max(row.get(f'{t}_pct', 0) or 0, 0) for t in visual_only)
                    noise_attn = sum(max(row.get(f'{t}_pct', 0) or 0, 0) for t in noise_types)
                    wasted = max(row.get('wasted_pct', 0) or 0, 0)
                    realloc_vals.append(visual_attn + noise_attn + wasted)

                joined['reallocatable_pct'] = realloc_vals

                lines.extend(corr_line("Reallocatable % vs accuracy",
                                       joined['reallocatable_pct'].values, acc.values))

                # Quintile analysis
                joined['realloc_quintile'] = pd.qcut(
                    joined['reallocatable_pct'], 5,
                    labels=['Q1(low waste)', 'Q2', 'Q3', 'Q4', 'Q5(high waste)'],
                    duplicates='drop')
                rcols = ['ocr_accuracy', 'reallocatable_pct', 'content_efficiency',
                         'wasted_pct', 'gt_char_count']
                rcols = [c for c in rcols if c in joined.columns]
                rtable = joined.groupby('realloc_quintile', observed=True)[rcols].mean()
                lines.append("")
                lines.append("    Mean metrics by reallocatable-token quintile:")
                lines.append(rtable.round(3).to_string())

                # Summary stat
                mean_realloc = joined['reallocatable_pct'].mean()
                lines.append(f"\n    Average reallocatable tokens: {mean_realloc:.1f}%")
                lines.append(f"    → In a {856}-token Gundam budget, "
                             f"~{int(856 * mean_realloc / 100)} tokens could be saved or "
                             f"reallocated per image")

                # ════════════════════════════════════════════════════
                # U. TYPE-CONDITIONAL ACCURACY ANALYSIS
                # ════════════════════════════════════════════════════
                lines.append("")
                lines.append("--- U. Type-conditional accuracy: does type presence affect accuracy? ---")
                lines.append("    (Compare accuracy when type is present vs absent)")
                lines.append("")

                lines.append(f"    {'Category':<25} {'n_with':>6} {'acc_with':>9} "
                             f"{'n_without':>9} {'acc_without':>11} {'diff':>8} {'p (MW)':>11}")
                lines.append(f"    {'-'*82}")

                for cat in categories:
                    pcol = f'{cat}_pct'
                    if pcol not in joined.columns:
                        continue
                    mask_has = joined[pcol].fillna(0) > 0
                    with_type = joined[mask_has]['ocr_accuracy']
                    without_type = joined[~mask_has]['ocr_accuracy']
                    if len(with_type) < 20 or len(without_type) < 20:
                        continue
                    u_stat, u_p = stats.mannwhitneyu(with_type, without_type, alternative='two-sided')
                    diff = with_type.mean() - without_type.mean()
                    sig = "***" if u_p < 0.001 else ("**" if u_p < 0.01 else (
                        "*" if u_p < 0.05 else ""))
                    lines.append(f"    {cat:<25} {len(with_type):>6} {with_type.mean():>9.4f} "
                                 f"{len(without_type):>9} {without_type.mean():>11.4f} "
                                 f"{diff:>+8.4f} {u_p:>11.2e} {sig}")

        except Exception as e:
            import traceback
            lines.append(f"\nWARNING: Could not run correlation analysis: {e}")
            lines.append(traceback.format_exc())

    results_text = "\n".join(lines)

    # Save to file
    out_path = os.path.join(output_dir, f"significance_results_n{n_images}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(results_text)
    print(f"\nSignificance results saved to: {out_path}")

    return results_text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run significance tests on attention summary CSV")
    parser.add_argument("csv_path", help="Path to attention_summary_table.csv")
    parser.add_argument("--ocr-csv", default=None,
                        help="Path to ocr_accuracy.csv for correlation analysis")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    text = run_significance_tests(args.csv_path, args.ocr_csv, args.output_dir)
    print(text)
