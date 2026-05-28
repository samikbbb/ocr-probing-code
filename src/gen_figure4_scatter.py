#!/usr/bin/env python3
"""Figure 4: Partial-correlation scatter plots for all significant categories."""
import glob as _glob
import numpy as np
import pandas as pd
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

acc_df = pd.read_csv('../../ocr_accuracy_gundam/ocr_accuracy_official_compat.csv')
df['image_stem'] = df['image'].str.replace(r'\.(jpg|png|jpeg)$', '', regex=True)
acc_df['image_stem'] = acc_df['image'].str.replace(r'\.(jpg|png|jpeg)$', '', regex=True)
joined = df.merge(acc_df[['image_stem', 'ocr_accuracy', 'gt_char_count']], on='image_stem', how='inner')

n_region_cols = [c for c in joined.columns if c.endswith('_density')]
joined['n_cat_present'] = joined[n_region_cols].gt(0).sum(axis=1)


def residualize(sub, col):
    X = sub[['gt_char_count', 'n_cat_present']].values
    X_aug = np.column_stack([X, np.ones(len(X))])
    coef_y = lstsq(X_aug, sub['ocr_accuracy'].values, rcond=None)[0]
    resid_y = sub['ocr_accuracy'].values - X_aug @ coef_y
    coef_x = lstsq(X_aug, sub[col].values, rcond=None)[0]
    resid_x = sub[col].values - X_aug @ coef_x
    return resid_x, resid_y


# Categories that survive partial correlation at p < 0.05
panels = [
    ('header',  'header_density',  '#2ECC71', 'darkgreen'),
    ('title',   'title_density',   '#E74C3C', 'darkred'),
    ('figure',  'figure_density',  '#E74C3C', 'darkred'),
]

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

for ax, (cat, col, dot_color, line_color) in zip(axes, panels):
    mask = joined[col].notna() & (joined[col] > 0)
    sub = joined[mask].copy()
    rx, ry = residualize(sub, col)
    r_part, p_part = stats.pearsonr(rx, ry)

    sig = ''
    if p_part < 0.001: sig = '***'
    elif p_part < 0.01: sig = '**'
    elif p_part < 0.05: sig = '*'

    ax.scatter(rx, ry, alpha=0.3, s=15, c=dot_color, edgecolors='none')
    z = np.polyfit(rx, ry, 1)
    x_line = np.linspace(rx.min(), rx.max(), 100)
    ax.plot(x_line, np.polyval(z, x_line), color=line_color, linewidth=2.5)
    ax.set_xlabel(f'{cat} density (residualized)', fontsize=9)
    ax.set_ylabel('OCR accuracy (residualized)', fontsize=9)
    ax.set_title(f'{cat}:  r = {r_part:+.2f}{sig}  (n = {len(sub)})',
                 fontsize=11, fontweight='bold',
                 color='green' if r_part > 0 else 'red')
    ax.grid(alpha=0.2)

fig.suptitle('Partial correlations surviving complexity control '
             '(controlling for character count + # component types)',
             fontsize=10, fontstyle='italic', y=0.02, color='#555555')

plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig('figure4_partial_scatter.png', dpi=300, bbox_inches='tight')
plt.savefig('figure4_partial_scatter.pdf', bbox_inches='tight')
print('Saved figure4_partial_scatter.png/.pdf')
