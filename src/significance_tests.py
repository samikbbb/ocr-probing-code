#!/usr/bin/env python3
"""
Significance tests for per-category attention density.

For each semantic category, runs:
  1. One-sample t-test against H0: mean density = 1.0
  2. Wilcoxon signed-rank test against H0: median density = 1.0

Both with Bonferroni correction for multiple comparisons.

Usage:
    python src/significance_tests.py <path_to_summary.csv>

Example:
    python src/significance_tests.py benchmark_results/20260222_095447/summary.csv
"""

import sys
import pandas as pd
import numpy as np
from scipy import stats


def run_significance_tests(csv_path: str):
    df = pd.read_csv(csv_path)

    # Drop the AVERAGE row
    df = df[df['image'] != 'AVERAGE'].copy()
    n_images = len(df)
    print(f"Images: {n_images}")
    print()

    # Find all density columns
    density_cols = sorted([c for c in df.columns if c.endswith('_density')])
    n_tests = len(density_cols)

    results = []
    for col in density_cols:
        category = col.replace('_density', '')
        pct_col = f'{category}_pct'

        # Get per-image density values, dropping NaN/zero (category absent)
        densities = df[col].dropna()
        densities = densities[densities > 0]
        n = len(densities)

        mean_mass = df[pct_col].fillna(0).mean() if pct_col in df.columns else np.nan

        if n < 10:
            results.append({
                'category': category,
                'n': n,
                'mean_density': densities.mean() if n > 0 else np.nan,
                'median_density': densities.median() if n > 0 else np.nan,
                'std': densities.std() if n > 0 else np.nan,
                'iqr': np.nan,
                'mean_mass_pct': mean_mass,
                # t-test
                't_stat': np.nan, 't_p': np.nan, 't_bonf_p': np.nan,
                'cohens_d': np.nan,
                # Wilcoxon
                'w_stat': np.nan, 'w_p': np.nan, 'w_bonf_p': np.nan,
                'effect_r': np.nan,
                'significant': 'too few',
            })
            continue

        mean_d = densities.mean()
        median_d = densities.median()
        std_d = densities.std()
        iqr_d = densities.quantile(0.75) - densities.quantile(0.25)

        # ---- One-sample t-test: H0 = mean density = 1.0 ----
        t_stat, t_p = stats.ttest_1samp(densities, 1.0)
        t_bonf_p = min(t_p * n_tests, 1.0)
        cohens_d = (mean_d - 1.0) / std_d if std_d > 0 else 0.0

        # ---- Wilcoxon signed-rank test: H0 = median density = 1.0 ----
        shifted = densities - 1.0
        try:
            w_stat, w_p = stats.wilcoxon(shifted, alternative='two-sided')
        except ValueError:
            w_stat, w_p = 0.0, 1.0
        w_bonf_p = min(w_p * n_tests, 1.0)

        n_nonzero = len(shifted[shifted != 0])
        effect_r = 1 - (2 * w_stat) / (n_nonzero * (n_nonzero + 1) / 2) if n_nonzero > 0 else 0.0

        results.append({
            'category': category,
            'n': n,
            'mean_density': mean_d,
            'median_density': median_d,
            'std': std_d,
            'iqr': iqr_d,
            'mean_mass_pct': mean_mass,
            # t-test
            't_stat': t_stat, 't_p': t_p, 't_bonf_p': t_bonf_p,
            'cohens_d': cohens_d,
            # Wilcoxon
            'w_stat': w_stat, 'w_p': w_p, 'w_bonf_p': w_bonf_p,
            'effect_r': effect_r,
            'significant': 'YES' if (t_bonf_p < 0.05 or w_bonf_p < 0.05) else 'no',
        })

    # Sort by mass (most impactful first)
    results.sort(key=lambda x: x.get('mean_mass_pct', 0), reverse=True)

    # ====== T-TEST TABLE ======
    print("=" * 110)
    print("ONE-SAMPLE T-TEST  (H0: mean density = 1.0)")
    print("=" * 110)
    print(f"{'Category':<25} {'n':>5} {'Mass%':>7} {'Mean':>7} {'Std':>7} "
          f"{'t':>8} {'p':>12} {'Bonf p':>12} {'Cohen d':>9} {'Sig?':>8}")
    print("-" * 110)

    for r in results:
        if r['significant'] == 'too few':
            print(f"{r['category']:<25} {r['n']:>5} {r.get('mean_mass_pct', 0):>7.2f} "
                  f"{r.get('mean_density', 0):>7.3f} {'':>7} "
                  f"{'':>8} {'':>12} {'':>12} {'':>9} {'few':>8}")
            continue

        sig = ''
        if r['t_bonf_p'] < 0.001:
            sig = '***'
        elif r['t_bonf_p'] < 0.01:
            sig = '**'
        elif r['t_bonf_p'] < 0.05:
            sig = '*'

        print(f"{r['category']:<25} {r['n']:>5} {r['mean_mass_pct']:>7.2f} "
              f"{r['mean_density']:>7.3f} {r['std']:>7.3f} "
              f"{r['t_stat']:>8.2f} {r['t_p']:>12.2e} {r['t_bonf_p']:>12.2e} "
              f"{r['cohens_d']:>9.3f} {sig:>8}")

    # ====== WILCOXON TABLE ======
    print()
    print("=" * 110)
    print("WILCOXON SIGNED-RANK TEST  (H0: median density = 1.0)")
    print("=" * 110)
    print(f"{'Category':<25} {'n':>5} {'Mass%':>7} {'Median':>7} {'IQR':>7} "
          f"{'W':>10} {'p':>12} {'Bonf p':>12} {'Effect r':>9} {'Sig?':>8}")
    print("-" * 110)

    for r in results:
        if r['significant'] == 'too few':
            print(f"{r['category']:<25} {r['n']:>5} {r.get('mean_mass_pct', 0):>7.2f} "
                  f"{r.get('median_density', 0):>7.3f} {'':>7} "
                  f"{'':>10} {'':>12} {'':>12} {'':>9} {'few':>8}")
            continue

        sig = ''
        if r['w_bonf_p'] < 0.001:
            sig = '***'
        elif r['w_bonf_p'] < 0.01:
            sig = '**'
        elif r['w_bonf_p'] < 0.05:
            sig = '*'

        print(f"{r['category']:<25} {r['n']:>5} {r['mean_mass_pct']:>7.2f} "
              f"{r['median_density']:>7.3f} {r['iqr']:>7.3f} "
              f"{r['w_stat']:>10.0f} {r['w_p']:>12.2e} {r['w_bonf_p']:>12.2e} "
              f"{r['effect_r']:>9.3f} {sig:>8}")

    # ====== SUMMARY ======
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    testable = [r for r in results if r['significant'] != 'too few']
    t_sig = [r for r in testable if r['t_bonf_p'] < 0.05]
    w_sig = [r for r in testable if r['w_bonf_p'] < 0.05]
    either_sig = [r for r in testable if r['t_bonf_p'] < 0.05 or r['w_bonf_p'] < 0.05]

    print(f"Bonferroni correction: alpha = 0.05/{n_tests} = {0.05/n_tests:.4f}")
    print(f"T-test significant:    {len(t_sig)}/{len(testable)} categories")
    print(f"Wilcoxon significant:  {len(w_sig)}/{len(testable)} categories")
    print(f"Either significant:    {len(either_sig)}/{len(testable)} categories")

    if either_sig:
        print(f"\nSignificant categories (by |Cohen's d|):")
        either_sig.sort(key=lambda x: abs(x.get('cohens_d', 0)), reverse=True)
        for r in either_sig:
            direction = "OVER" if r['mean_density'] > 1.0 else "UNDER"
            d_abs = abs(r['cohens_d'])
            magnitude = 'large' if d_abs >= 0.8 else 'medium' if d_abs >= 0.5 else 'small' if d_abs >= 0.2 else 'negligible'
            print(f"  {r['category']:<25} density={r['mean_density']:.3f}x  "
                  f"d={r['cohens_d']:+.3f} ({magnitude})  r={r['effect_r']:.3f}  "
                  f"{direction}  (n={r['n']})")


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <summary.csv>")
        sys.exit(1)
    run_significance_tests(sys.argv[1])
