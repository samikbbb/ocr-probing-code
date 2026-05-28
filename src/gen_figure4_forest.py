#!/usr/bin/env python3
"""Generate Figure 4: Forest plot of partial correlations (complexity-controlled)."""
import os, json, sys, glob as _glob
from collections import defaultdict
import pandas as pd
import numpy as np
from scipy import stats
from numpy.linalg import lstsq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
raw = pd.read_csv(ATTENTION_CSV)
df = raw[raw['image'] != 'AVERAGE'].copy()
if 'ocr_accuracy' in df.columns:
    df = df.drop(columns=['ocr_accuracy'])
density_cols = sorted([c for c in df.columns if c.endswith('_density')])
categories = [c.replace('_density', '') for c in density_cols]

# Load OCR accuracy
acc_df = pd.read_csv('../../ocr_accuracy_gundam/ocr_accuracy_official_compat.csv')
df['image_stem'] = df['image'].str.replace(r'\.(jpg|png|jpeg)$', '', regex=True)
acc_df['image_stem'] = acc_df['image'].str.replace(r'\.(jpg|png|jpeg)$', '', regex=True)
joined = df.merge(acc_df[['image_stem', 'ocr_accuracy', 'gt_char_count']], on='image_stem', how='inner')

# Count categories present per image
n_region_cols = [c for c in joined.columns if c.endswith('_density')]
joined['n_cat_present'] = joined[n_region_cols].gt(0).sum(axis=1)

# Compute partial correlations for all categories with n>=20
results = []
for cat in categories:
    col = f'{cat}_density'
    mask = joined[col].notna() & (joined[col] > 0) & joined['ocr_accuracy'].notna()
    sub = joined[mask].copy()
    if len(sub) < 20:
        continue

    # Partial correlation: control for gt_char_count + n_cat_present
    X = sub[['gt_char_count', 'n_cat_present']].values
    X_aug = np.column_stack([X, np.ones(len(X))])
    coef_y = lstsq(X_aug, sub['ocr_accuracy'].values, rcond=None)[0]
    resid_y = sub['ocr_accuracy'].values - X_aug @ coef_y
    coef_x = lstsq(X_aug, sub[col].values, rcond=None)[0]
    resid_x = sub[col].values - X_aug @ coef_x
    r_part, p_part = stats.pearsonr(resid_x, resid_y)

    # Permutation test for partial correlation
    rng = np.random.default_rng(42)
    count = 0
    n_perms = 10000
    for _ in range(n_perms):
        r_perm = np.corrcoef(resid_x, rng.permutation(resid_y))[0, 1]
        if abs(r_perm) >= abs(r_part):
            count += 1
    p_perm = (count + 1) / (n_perms + 1)

    results.append({
        'category': cat, 'n': len(sub),
        'r_partial': r_part, 'p_partial': p_perm,
    })

# Add background
bg_area_img = 100 - joined['coverage_pct']
bg_attn_img = joined['wasted_pct']
bg_dens_img = np.where(bg_area_img > 0, bg_attn_img / bg_area_img, np.nan)
mask_bg = np.isfinite(bg_dens_img) & joined['ocr_accuracy'].notna()
sub_bg = joined[mask_bg].copy()
sub_bg['bg_dens'] = bg_dens_img[mask_bg]
X = sub_bg[['gt_char_count', 'n_cat_present']].values
X_aug = np.column_stack([X, np.ones(len(X))])
coef_y = lstsq(X_aug, sub_bg['ocr_accuracy'].values, rcond=None)[0]
resid_y = sub_bg['ocr_accuracy'].values - X_aug @ coef_y
coef_x = lstsq(X_aug, sub_bg['bg_dens'].values, rcond=None)[0]
resid_x = sub_bg['bg_dens'].values - X_aug @ coef_x
r_bg, p_bg = stats.pearsonr(resid_x, resid_y)
rng = np.random.default_rng(42)
count = 0
for _ in range(10000):
    r_perm = np.corrcoef(resid_x, rng.permutation(resid_y))[0, 1]
    if abs(r_perm) >= abs(r_bg):
        count += 1
p_bg_perm = (count + 1) / (10000 + 1)
results.append({'category': 'background', 'n': len(sub_bg),
                'r_partial': r_bg, 'p_partial': p_bg_perm})

res_df = pd.DataFrame(results).sort_values('r_partial').reset_index(drop=True)

# ============================================================
# Forest plot (same style as figure3 panel a)
# ============================================================
cats = res_df['category'].values
rs = res_df['r_partial'].values
ns = res_df['n'].values
ps = res_df['p_partial'].values

# 95% Fisher-z CIs
ci_lo, ci_hi = [], []
for r, n in zip(rs, ns):
    if n < 4 or np.isnan(r):
        ci_lo.append(np.nan); ci_hi.append(np.nan)
        continue
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    ci_lo.append(np.tanh(z - 1.96 * se))
    ci_hi.append(np.tanh(z + 1.96 * se))
ci_lo, ci_hi = np.array(ci_lo), np.array(ci_hi)

colors = []
for r, p in zip(rs, ps):
    if p < 0.05 and r > 0:
        colors.append('#2ECC71')   # green = sig positive
    elif p < 0.05 and r < 0:
        colors.append('#E74C3C')   # red = sig negative
    else:
        colors.append('#95A5A6')   # grey = n.s.

fig, ax = plt.subplots(figsize=(8, max(5, len(cats) * 0.38)))

y_pos = np.arange(len(cats))
ax.hlines(y_pos, ci_lo, ci_hi, colors=colors, linewidth=1.5, alpha=0.7)
ax.scatter(rs, y_pos, c=colors, s=50, zorder=5, edgecolors='white', linewidth=0.5)
ax.axvline(x=0, color='black', linewidth=0.8, linestyle='-')

# Annotate n and significance
for i, (cat, r, n, p) in enumerate(zip(cats, rs, ns, ps)):
    sig = ''
    if p < 0.001: sig = '***'
    elif p < 0.01: sig = '**'
    elif p < 0.05: sig = '*'
    label = f'n={n}'
    if sig:
        label += sig
    x_text = max(ci_hi[i] if not np.isnan(ci_hi[i]) else r, r) + 0.01
    ax.text(x_text, i, label, va='center', ha='left', fontsize=7.5,
            color=colors[i], fontstyle='italic')

ax.set_yticks(y_pos)
ax.set_yticklabels([c.replace('_', ' ') for c in cats], fontsize=9)
ax.set_xlabel('Partial Pearson r  (attention density vs. OCR accuracy)\n'
              'controlling for character count + number of component types',
              fontsize=9)
ax.set_title('Per-Component Partial Correlations with OCR Accuracy\n'
             '(After Controlling for Document Complexity)',
             fontsize=11, fontweight='bold')
ax.grid(axis='x', alpha=0.2)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#2ECC71',
           markersize=8, label='Sig. positive (perm. p < 0.05)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#E74C3C',
           markersize=8, label='Sig. negative (perm. p < 0.05)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#95A5A6',
           markersize=8, label='Not significant'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=8, framealpha=0.9)

plt.tight_layout()
plt.savefig('figure4_partial_forest.png', dpi=300, bbox_inches='tight')
plt.savefig('figure4_partial_forest.pdf', bbox_inches='tight')
print('Saved figure4_partial_forest.png/.pdf')

# Print results
for _, row in res_df.sort_values('r_partial', ascending=False).iterrows():
    sig = ''
    if row['p_partial'] < 0.001: sig = '***'
    elif row['p_partial'] < 0.01: sig = '**'
    elif row['p_partial'] < 0.05: sig = '*'
    print(f"  {row['category']:25s}  r_partial={row['r_partial']:+.3f}  p={row['p_partial']:.4f} {sig:4s}  n={row['n']}")
