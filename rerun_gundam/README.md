# Gundam Attention Re-extraction (Token-Proportional Blending)

Modified pipeline that:
1. **Saves raw per-tile attention grids** (global 16x16 + crop 10x10s) as `.npz` before blending
2. **Uses token-proportional weights** instead of fixed 50/50 blending
3. Includes a **reblend script** to test different weights without re-running the model

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Make sure OmniDocBench data is available
#    The pipeline expects these relative to where you run from:
#      ../OmniDocBench/OmniDocBench.json
#      ../OmniDocBench/images/
#    Adjust CONFIG in src/visualize_attention_with_bboxes.py if needed.

# 3. Run the full pipeline (all 1355 images)
python src/run_attention_gundam.py --num-samples 0

# Or test with a few images first:
python src/run_attention_gundam.py --num-samples 10
```

## Output

```
attention_bbox_results/<run_id>_gundam_1024+640/
  attention_summary_table_raw.csv     # Per-image stats (same format as original)
  attention_summary_table_blurred.csv
  raw_tile_grids/                     # NEW: raw per-tile tensors
    <image_stem>.npz                  # One per image
  viz_raw/                            # Visualizations
  viz_blurred/
```

Each `.npz` contains:
- `global_grid`: 16x16 array (256 tokens, pre-blend)
- `crop_grid_0` .. `crop_grid_N`: 10x10 arrays (100 tokens each, pre-blend)
- `n_crops`, `crop_ratio_w`, `crop_ratio_h`: tiling layout
- `global_tokens`, `crop_tokens`, `total_tokens`: token counts
- `blend_weight_global`, `blend_weight_crop`: weights actually used

## Reblend with different weights

```bash
# Original 50/50 (for comparison)
python src/reblend_from_raw.py \
  --raw-dir attention_bbox_results/<run_id>/raw_tile_grids \
  --weight-mode equal \
  --output-dir reblended_equal/

# Crop-only ablation
python src/reblend_from_raw.py \
  --raw-dir attention_bbox_results/<run_id>/raw_tile_grids \
  --weight-mode crop-only \
  --output-dir reblended_crop_only/

# Global-only ablation
python src/reblend_from_raw.py \
  --raw-dir attention_bbox_results/<run_id>/raw_tile_grids \
  --weight-mode global-only \
  --output-dir reblended_global_only/

# Custom weights
python src/reblend_from_raw.py \
  --raw-dir attention_bbox_results/<run_id>/raw_tile_grids \
  --weight-mode custom --w-global 0.2 --w-crop 0.8 \
  --output-dir reblended_custom/
```

## Hardware requirements

- GPU: RTX 2070 (8GB) or better — only the CLIP ViT encoder runs on GPU (~2GB VRAM)
- RAM: 16GB+ recommended
- Disk: ~2GB for raw grids (1355 images x ~1.5KB each)
- Time: ~30-60 min for all 1355 images on RTX 2070

## What changed from the original

| Aspect | Original | Modified |
|--------|----------|----------|
| Blend weights | 50/50 fixed | Token-proportional (~30/70) |
| Raw grids | Discarded after blend | Saved as .npz |
| Reblend capability | Must re-run model | Numpy post-processing |
