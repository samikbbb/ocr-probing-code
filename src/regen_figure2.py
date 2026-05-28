#!/usr/bin/env python3
"""Regenerate Figure 2 with only panel (a): per-component attention efficiency."""
import glob as _glob
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

plt.rcParams.update({
    'figure.dpi': 150,
    'font.family': 'serif',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10,
})

# Load data
_candidates = sorted(_glob.glob('../attention_bbox_results/*_gundam_*/attention_summary_table_raw.csv'))
ATTENTION_CSV = _candidates[-1]
print(f'Using: {ATTENTION_CSV}')
raw = pd.read_csv(ATTENTION_CSV)
df = raw[raw['image'] != 'AVERAGE'].copy()

# Identify density columns / categories
density_cols = [c for c in df.columns if c.endswith('_density')]
categories = [c.replace('_density', '') for c in density_cols]

# Compute background density
bg_density_valid = []
for _, row in df.iterrows():
    bg = row.get('background_density', np.nan)
    if pd.notna(bg) and bg > 0:
        bg_density_valid.append(bg)
    else:
        labeled_share = sum(row[c] for c in density_cols if pd.notna(row[c]) and row[c] > 0)
        if labeled_share < 1.0:
            bg_density_valid.append(1.0)

# Build category stats
cat_rows = []
for cat in categories:
    col = f'{cat}_density'
    vals = df[col].dropna()
    vals = vals[vals > 0]
    if len(vals) >= 3:
        cat_rows.append({'category': cat, 'mean_density': vals.mean(), 'n': len(vals)})
if len(bg_density_valid) >= 3:
    cat_rows.append({'category': 'background', 'mean_density': np.mean(bg_density_valid),
                     'n': len(bg_density_valid)})
cat_df = pd.DataFrame(cat_rows)

# Semantic colors
TEXT_BEARING = {'text_block', 'title', 'header', 'footer', 'reference',
                'figure_caption', 'table_caption', 'table_footnote',
                'equation_caption', 'equation_explanation', 'page_number', 'page_footnote'}
NON_TEXT = {'figure', 'table', 'table_mask', 'text_mask', 'abandon',
            'background', 'equation_isolated'}

def semantic_color(cat):
    if cat in TEXT_BEARING: return '#4285F4'
    if cat in NON_TEXT:     return '#EA4335'
    return '#9AA0A6'

# Significance (Wilcoxon + Bonferroni)
n_tests = len(density_cols) + 1
density_sig = {}
for cat in categories:
    col = f'{cat}_density'
    vals = df[col].dropna()
    vals = vals[vals > 0]
    if len(vals) < 10:
        density_sig[cat] = ''
        continue
    try:
        _, w_p = stats.wilcoxon(vals - 1.0, alternative='two-sided')
    except ValueError:
        w_p = 1.0
    p_bonf = min(w_p * n_tests, 1.0)
    if p_bonf < 0.001:   density_sig[cat] = '***'
    elif p_bonf < 0.01:  density_sig[cat] = '**'
    elif p_bonf < 0.05:  density_sig[cat] = '*'
    else:                density_sig[cat] = ''

bg_shifted = pd.Series(bg_density_valid) - 1.0
try:
    _, bg_wp = stats.wilcoxon(bg_shifted, alternative='two-sided')
except ValueError:
    bg_wp = 1.0
bg_p_bonf = min(bg_wp * n_tests, 1.0)
if bg_p_bonf < 0.001:   density_sig['background'] = '***'
elif bg_p_bonf < 0.01:  density_sig['background'] = '**'
elif bg_p_bonf < 0.05:  density_sig['background'] = '*'
else:                    density_sig['background'] = ''

# 95% CI
cat_ci = {}
for _, row in cat_df.iterrows():
    cat = row['category']
    if cat == 'background':
        vals = np.array(bg_density_valid)
    else:
        col = f'{cat}_density'
        vals = df[col].dropna()
        vals = vals[vals > 0].values
    n = len(vals)
    if n >= 3:
        se = np.std(vals, ddof=1) / np.sqrt(n)
        t_crit = stats.t.ppf(0.975, df=n-1)
        cat_ci[cat] = (np.mean(vals) - t_crit * se, np.mean(vals) + t_crit * se)
    else:
        cat_ci[cat] = (row['mean_density'], row['mean_density'])

# ── Single-panel figure ──
fig, ax1 = plt.subplots(1, 1, figsize=(8, 8))

cat_df_sorted = cat_df.sort_values('mean_density', ascending=True).reset_index(drop=True)
cats = cat_df_sorted['category'].values
means = cat_df_sorted['mean_density'].values
bar_colors = [semantic_color(c) for c in cats]

ci_lo = np.array([cat_ci[c][0] for c in cats])
ci_hi = np.array([cat_ci[c][1] for c in cats])
xerr_lo = means - ci_lo
xerr_hi = ci_hi - means

bars = ax1.barh(range(len(cats)), means, color=bar_colors, edgecolor='white',
                linewidth=0.5, height=0.7, zorder=2, alpha=0.85,
                xerr=[xerr_lo, xerr_hi], error_kw=dict(ecolor='black', capsize=2,
                                                        linewidth=0.8, capthick=0.8))

ax1.axvline(x=1.0, color='black', linestyle='--', linewidth=1.5, zorder=3,
            label='Proportional allocation')

for i, (d, cat) in enumerate(zip(means, cats)):
    star = density_sig.get(cat, '')
    x_pos = ci_hi[i] + 0.015
    ax1.text(x_pos, i, f'{d:.2f}{star}', va='center', ha='left', fontsize=9, fontweight='bold')

ax1.set_yticks(range(len(cats)))
ax1.set_yticklabels([c.replace('_', ' ').title() for c in cats], fontsize=10)
ax1.set_xlabel('Attention Efficiency = (% Attention) / (% Area)\nDashed line = proportional allocation',
               fontsize=10)
ax1.set_title('Per-Component Attention Efficiency', fontsize=12, fontweight='bold')
ax1.set_xlim(0, max(ci_hi) * 1.20)
ax1.grid(axis='x', alpha=0.2, zorder=0)

legend_patches = [
    mpatches.Patch(color='#4285F4', label='Text-bearing', alpha=0.85),
    mpatches.Patch(color='#EA4335', label='Non-text / mask', alpha=0.85),
    mpatches.Patch(color='#9AA0A6', label='Ambiguous', alpha=0.85),
]
ax1.legend(handles=legend_patches, loc='lower right', fontsize=9, framealpha=0.9)

plt.tight_layout()
plt.savefig('figure2_attention_inefficiency.png', dpi=300, bbox_inches='tight')
plt.savefig('figure2_attention_inefficiency.pdf', bbox_inches='tight')
print('Saved figure2_attention_inefficiency.png/.pdf')
