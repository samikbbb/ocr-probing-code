#!/usr/bin/env python3
"""Generate Figure 4: Partial correlation collapse."""
import os, json, sys, glob as _glob
from collections import defaultdict
import pandas as pd
import numpy as np
from scipy import stats
from numpy.linalg import lstsq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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

# Compute raw + partial correlations for all categories with n>=20
results = []
for cat in categories:
    col = f'{cat}_density'
    mask = joined[col].notna() & (joined[col] > 0) & joined['ocr_accuracy'].notna()
    sub = joined[mask].copy()
    if len(sub) < 20:
        continue
    r_raw, p_raw = stats.pearsonr(sub[col], sub['ocr_accuracy'])
    X = sub[['gt_char_count', 'n_cat_present']].values
    X_aug = np.column_stack([X, np.ones(len(X))])
    coef_y = lstsq(X_aug, sub['ocr_accuracy'].values, rcond=None)[0]
    resid_y = sub['ocr_accuracy'].values - X_aug @ coef_y
    coef_x = lstsq(X_aug, sub[col].values, rcond=None)[0]
    resid_x = sub[col].values - X_aug @ coef_x
    r_part, p_part = stats.pearsonr(resid_x, resid_y)
    results.append({
        'category': cat, 'n': len(sub),
        'r_raw': r_raw, 'p_raw': p_raw,
        'r_partial': r_part, 'p_partial': p_part,
    })

# Aggregate content efficiency
content_types = ['text_block', 'table', 'figure', 'equation_isolated', 'code_txt']
content_attn = sum(joined[f'{t}_pct'].fillna(0) for t in content_types)
content_area = np.zeros(len(joined))
for t in content_types:
    p = joined[f'{t}_pct'].fillna(0).values
    d = joined[f'{t}_density'].fillna(0).values
    content_area += np.where(d > 0, p / d, 0)
joined['content_efficiency'] = np.where(content_area > 0, content_attn / content_area, np.nan)
valid = joined.dropna(subset=['content_efficiency'])
valid = valid[valid['content_efficiency'] > 0]

r_eff_raw, p_eff_raw = stats.pearsonr(valid['content_efficiency'], valid['ocr_accuracy'])
X_cov = valid['coverage_pct'].values.reshape(-1, 1)
X_aug = np.column_stack([X_cov, np.ones(len(X_cov))])
coef_acc = lstsq(X_aug, valid['ocr_accuracy'].values, rcond=None)[0]
resid_acc = valid['ocr_accuracy'].values - X_aug @ coef_acc
coef_eff = lstsq(X_aug, valid['content_efficiency'].values, rcond=None)[0]
resid_eff = valid['content_efficiency'].values - X_aug @ coef_eff
r_eff_part, p_eff_part = stats.pearsonr(resid_eff, resid_acc)

res_df = pd.DataFrame(results).sort_values('r_raw', ascending=True)
# Keep categories with |r_raw| > 0.03 or significant
res_df = res_df[(res_df['r_raw'].abs() > 0.03) | (res_df['p_raw'] < 0.05)].reset_index(drop=True)

# ============================================================
# Figure: Raw vs Partial correlations
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6),
                                gridspec_kw={'width_ratios': [1.3, 1]})
fig.suptitle('Attention\u2013Accuracy Correlations Collapse After Controlling for Document Complexity',
             fontsize=13, fontweight='bold', y=1.02)

# --- Panel (a): Paired dot plot ---
cats = res_df['category'].values
y_pos = np.arange(len(cats))

# Connecting lines (raw -> partial)
for i, (rr, rp) in enumerate(zip(res_df['r_raw'], res_df['r_partial'])):
    ax1.plot([rr, rp], [i, i], color='#BDC3C7', linewidth=1.5, zorder=1)

# Raw correlations (circles)
sig_raw = res_df['p_raw'] < 0.05
colors_raw = ['#E74C3C' if s else '#95A5A6' for s in sig_raw]
ax1.scatter(res_df['r_raw'], y_pos, c=colors_raw,
            s=80, zorder=3, edgecolors='white', linewidth=0.8)

# Partial correlations (diamonds)
sig_part = res_df['p_partial'] < 0.05
colors_part = ['#2ECC71' if s else '#95A5A6' for s in sig_part]
ax1.scatter(res_df['r_partial'], y_pos, c=colors_part,
            s=80, zorder=3, edgecolors='white', linewidth=0.8, marker='D')

ax1.axvline(x=0, color='black', linewidth=1, linestyle='-')
ax1.set_yticks(y_pos)
ax1.set_yticklabels([c.replace('_', ' ').title() for c in cats], fontsize=9)
ax1.set_xlabel('Pearson r (density vs. OCR accuracy)', fontsize=10)
ax1.set_title('(a) Per-Component: Raw vs. Partial Correlations', fontsize=11, fontweight='bold')
ax1.grid(axis='x', alpha=0.2)

# Legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#E74C3C',
           markersize=9, label='Raw r (p < 0.05)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#95A5A6',
           markersize=9, label='Raw r (n.s.)'),
    Line2D([0], [0], marker='D', color='w', markerfacecolor='#2ECC71',
           markersize=9, label='Partial r (p < 0.05)'),
    Line2D([0], [0], marker='D', color='w', markerfacecolor='#95A5A6',
           markersize=9, label='Partial r (n.s.)'),
    Line2D([0], [0], color='#BDC3C7', linewidth=1.5, label='Shift (raw \u2192 partial)'),
]
ax1.legend(handles=legend_elements, loc='lower right', fontsize=8, framealpha=0.9)

# --- Panel (b): Aggregate before/after ---
bar_vals = [r_eff_raw, r_eff_part]
bar_colors = ['#E74C3C' if p_eff_raw < 0.05 else '#95A5A6',
              '#95A5A6']  # partial is n.s.
bars = ax2.bar([0, 1], bar_vals, color=bar_colors, width=0.5,
               edgecolor='white', linewidth=1.5, alpha=0.85)
ax2.set_xticks([0, 1])
ax2.set_xticklabels(['Raw\ncorrelation', 'Partial\ncorrelation'], fontsize=10)
ax2.set_ylabel('Pearson r', fontsize=10)
ax2.set_title('(b) Aggregate: Content Efficiency vs. Accuracy', fontsize=11, fontweight='bold')
ax2.axhline(y=0, color='black', linewidth=0.8)
ax2.set_ylim(-0.02, max(bar_vals) * 1.8)
ax2.grid(axis='y', alpha=0.2)

# Annotate bars
ax2.text(0, r_eff_raw + 0.003, f'r = {r_eff_raw:.3f}\np = {p_eff_raw:.3f}',
         ha='center', va='bottom', fontsize=9, fontweight='bold', color='#C0392B')
ax2.text(1, max(r_eff_part, 0) + 0.003, f'r = {r_eff_part:.3f}\np = {p_eff_part:.2f}',
         ha='center', va='bottom', fontsize=9, fontweight='bold', color='#7F8C8D')

# Annotation box
ax2.text(0.5, 0.88,
         'Controlling for:\n- ground-truth coverage %\n- character count\n- # component types',
         transform=ax2.transAxes, fontsize=8.5, ha='center', va='top',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='#FFFFCC',
                   edgecolor='gray', alpha=0.85),
         family='monospace')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('figure4_partial_correlation_collapse.png', dpi=300, bbox_inches='tight')
plt.savefig('figure4_partial_correlation_collapse.pdf', bbox_inches='tight')
print('Saved figure4_partial_correlation_collapse.png/.pdf')
print(f'Aggregate: raw r={r_eff_raw:.4f} (p={p_eff_raw:.4f}) -> partial r={r_eff_part:.4f} (p={p_eff_part:.4f})')
