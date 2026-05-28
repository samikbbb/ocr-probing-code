#!/usr/bin/env python3
"""Figure A2: Per-document efficiency distributions for 6 components. Lines in black."""
import glob as _glob
import numpy as np
import pandas as pd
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
print(f'Using: {ATTENTION_CSV}')
raw = pd.read_csv(ATTENTION_CSV)
df = raw[raw['image'] != 'AVERAGE'].copy()

density_cols = [c for c in df.columns if c.endswith('_density')]

# Background density
bg_density_valid = []
for _, row in df.iterrows():
    bg = row.get('background_density', np.nan)
    if pd.notna(bg) and bg > 0:
        bg_density_valid.append(bg)
    else:
        labeled_share = sum(row[c] for c in density_cols if pd.notna(row[c]) and row[c] > 0)
        if labeled_share < 1.0:
            bg_density_valid.append(1.0)

REPR_COMPONENTS = [
    ('table_caption', 'Table Caption', '#4285F4'),
    ('text_block',    'Text Block',    '#4285F4'),
    ('title',         'Title',         '#4285F4'),
    ('background',    'Background',    '#9AA0A6'),
    ('figure',        'Figure',        '#EA4335'),
    ('table_mask',    'Table Mask',    '#EA4335'),
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for idx, (cat, label, color) in enumerate(REPR_COMPONENTS):
    ax = axes[idx // 3, idx % 3]

    if cat == 'background':
        vals = np.array(bg_density_valid)
    else:
        col = f'{cat}_density'
        vals = df[col].dropna()
        vals = vals[vals > 0].values

    n = len(vals)
    mean_val = np.mean(vals)

    ax.hist(vals, bins=min(40, max(15, n // 10)), color=color, alpha=0.7,
            edgecolor='white', linewidth=0.5, density=True)

    ax.axvline(x=1.0, color='black', linestyle='--', linewidth=1.5,
               label='Proportional (1.0)')
    ax.axvline(x=mean_val, color='black', linestyle='-', linewidth=2,
               label=f'Mean = {mean_val:.2f}')

    ax.set_title(f'{label}  (n = {n})', fontsize=11, fontweight='bold')
    ax.set_xlabel('Attention Efficiency', fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.legend(fontsize=7.5, loc='upper right')
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig('figure_A2_efficiency_distributions.png', dpi=300, bbox_inches='tight')
plt.savefig('figure_A2_efficiency_distributions.pdf', bbox_inches='tight')
print('Saved figure_A2_efficiency_distributions.png/.pdf')
