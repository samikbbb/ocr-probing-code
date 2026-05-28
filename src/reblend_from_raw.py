#!/usr/bin/env python3
"""
Reblend attention composites from saved raw tile grids (.npz files).

This lets you test different global/crop blend weights WITHOUT re-running
the model. Load the raw per-tile attention grids saved by the modified
run_attention_gundam.py and recomposite with arbitrary weights.

Usage:
    # Token-proportional (default — same as the modified pipeline)
    python src/reblend_from_raw.py --raw-dir results/raw_tile_grids --weight-mode token

    # Original 50/50
    python src/reblend_from_raw.py --raw-dir results/raw_tile_grids --weight-mode equal

    # Crop-only (ablation)
    python src/reblend_from_raw.py --raw-dir results/raw_tile_grids --weight-mode crop-only

    # Global-only (ablation)
    python src/reblend_from_raw.py --raw-dir results/raw_tile_grids --weight-mode global-only

    # Custom weights
    python src/reblend_from_raw.py --raw-dir results/raw_tile_grids --weight-mode custom --w-global 0.3 --w-crop 0.7
"""

import argparse
import os
import glob

import cv2
import numpy as np


def reblend_single(npz_path, weight_mode="token", w_global=None, w_crop=None):
    """Load raw grids from .npz and reblend with specified weights.

    Returns:
        composite: 2D numpy array (composite_h, composite_w) normalized to sum=1
        metadata: dict with blend info
    """
    data = np.load(npz_path, allow_pickle=True)

    global_grid = data['global_grid']
    n_crops = int(data['n_crops'])
    crop_grids = [data[f'crop_grid_{i}'] for i in range(n_crops)]
    crop_ratio_w = int(data['crop_ratio_w'])
    crop_ratio_h = int(data['crop_ratio_h'])
    global_tokens = int(data['global_tokens'])
    crop_tokens = int(data['crop_tokens'])
    total_tokens = int(data['total_tokens'])

    if not crop_grids:
        return global_grid / (global_grid.sum() + 1e-10), {
            'w_global': 1.0, 'w_crop': 0.0, 'mode': weight_mode}

    crop_gs = crop_grids[0].shape[0]
    composite_h = crop_ratio_h * crop_gs
    composite_w = crop_ratio_w * crop_gs

    # Upsample global to composite resolution
    global_upsampled = cv2.resize(
        global_grid.astype(np.float32),
        (composite_w, composite_h),
        interpolation=cv2.INTER_LINEAR,
    )

    # Tile crops
    crop_composite = np.zeros((composite_h, composite_w), dtype=np.float32)
    for idx, cg in enumerate(crop_grids):
        row = idx // crop_ratio_w
        col = idx % crop_ratio_w
        r0, c0 = row * crop_gs, col * crop_gs
        crop_composite[r0:r0+crop_gs, c0:c0+crop_gs] = cg

    # Normalize each to sum=1
    global_norm = global_upsampled / (global_upsampled.sum() + 1e-10)
    crop_norm = crop_composite / (crop_composite.sum() + 1e-10)

    # Determine weights
    if weight_mode == "token":
        wg = global_tokens / total_tokens
        wc = crop_tokens / total_tokens
    elif weight_mode == "equal":
        wg, wc = 0.5, 0.5
    elif weight_mode == "crop-only":
        wg, wc = 0.0, 1.0
    elif weight_mode == "global-only":
        wg, wc = 1.0, 0.0
    elif weight_mode == "custom":
        wg = w_global if w_global is not None else 0.5
        wc = w_crop if w_crop is not None else 0.5
    else:
        raise ValueError(f"Unknown weight_mode: {weight_mode}")

    composite = wg * global_norm + wc * crop_norm
    composite = composite / (composite.sum() + 1e-10)

    return composite, {'w_global': wg, 'w_crop': wc, 'mode': weight_mode}


def main():
    parser = argparse.ArgumentParser(description="Reblend attention from raw tile grids")
    parser.add_argument("--raw-dir", required=True, help="Directory with .npz files")
    parser.add_argument("--weight-mode", default="token",
                        choices=["token", "equal", "crop-only", "global-only", "custom"])
    parser.add_argument("--w-global", type=float, default=None)
    parser.add_argument("--w-crop", type=float, default=None)
    parser.add_argument("--output-dir", default=None,
                        help="Save reblended composites as .npy (default: print summary only)")
    args = parser.parse_args()

    npz_files = sorted(glob.glob(os.path.join(args.raw_dir, "*.npz")))
    print(f"Found {len(npz_files)} raw grid files in {args.raw_dir}")
    print(f"Blend mode: {args.weight_mode}")

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    for i, npz_path in enumerate(npz_files):
        stem = os.path.splitext(os.path.basename(npz_path))[0]
        composite, meta = reblend_single(
            npz_path, args.weight_mode, args.w_global, args.w_crop)

        if i == 0:
            print(f"  Weights: global={meta['w_global']:.3f}, crop={meta['w_crop']:.3f}")

        if args.output_dir:
            np.save(os.path.join(args.output_dir, f"{stem}.npy"), composite)

        if i < 3:
            print(f"  [{i+1}] {stem}: shape={composite.shape}, "
                  f"sum={composite.sum():.4f}, max={composite.max():.4f}")

    print(f"\nProcessed {len(npz_files)} images")
    if args.output_dir:
        print(f"Saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
