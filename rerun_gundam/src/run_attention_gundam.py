#!/usr/bin/env python3
"""
Attention extraction with Gundam config (crop_mode=True).
** MODIFIED: saves raw per-tile tensors + uses token-proportional blending **

Global view at base_size (1024x1024 = 16x16 = 256 tokens) PLUS
local crops at image_size (640x640 = 10x10 = 100 tokens each).
Total tokens = 256 + N_crops * 100.

For a typical 3:4 document: 6 crops → 256 + 600 = 856 tokens.
Max 6 crops → 256 + 600 = 856 tokens.

Changes from original:
  1. Saves raw global_grid and crop_grids as .npz BEFORE blending
  2. Blends using token-proportional weights (global_tokens / total_tokens)
     instead of fixed 50/50
  3. Also saves the old 50/50 composite for comparison

Usage:
    python src/run_attention_gundam.py --num-samples 0    # ALL images
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from visualize_attention_with_bboxes import (
    CONFIG,
    GroundTruthLoader,
    AttentionExtractor,
    AttentionAnalyzer,
    AttentionVisualizer,
    SummaryTableGenerator,
)


# ---------------------------------------------------------------------------
# Gundam-specific image preprocessing (mirrors modeling_deepseekocr.py)
# ---------------------------------------------------------------------------
def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=2, max_num=6, image_size=640):
    """Split image into crops matching the model's Gundam preprocessing.

    Default max_num=6 matches DeepSeek-OCR's MAX_CROPS=6 (verified from source).
    """
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1)
        for i in range(1, n + 1) for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))

    return processed_images, target_aspect_ratio


def _get_rel_pos(q_size, k_size, rel_pos):
    """Get relative positional embeddings (inlined from SAM's deepencoder)."""
    import torch.nn.functional as F
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        dtype = rel_pos.dtype
        rel_pos_f = rel_pos.to(torch.float32)
        rel_pos_resized = F.interpolate(
            rel_pos_f.reshape(1, rel_pos_f.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist, mode="linear",
        ).to(dtype)
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos
    q_coords = torch.arange(q_size, device=rel_pos.device)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size, device=rel_pos.device)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.long()]


def _add_decomposed_rel_pos(q, rel_pos_h, rel_pos_w, q_size, k_size):
    """Compute decomposed relative positional bias (inlined from SAM)."""
    q_h, q_w = q_size
    k_h, k_w = k_size
    Rh = _get_rel_pos(q_h, k_h, rel_pos_h)
    Rw = _get_rel_pos(q_w, k_w, rel_pos_w)
    B, _, dim = q.shape
    r_q = q.reshape(B, q_h, q_w, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
    rel_h = rel_h.unsqueeze(-1).reshape(B, q_h * q_w, k_h, 1)
    rel_w = rel_w.unsqueeze(-2).reshape(B, q_h * q_w, 1, k_w)
    return rel_h, rel_w


def run_sam_and_capture(sam_model, pixel_values):
    """
    Hook SAM encoder's global attention blocks to capture spatial attention
    at native patch resolution (40×40 for 640 input, 64×64 for 1024 input).

    SAM has no CLS token. We measure per-position 'attention received' =
    column-mean of attention matrix, averaged across heads and global layers.

    Only hooks global attention layers (indices 2, 5, 8, 11) which see the
    full spatial context. Windowed layers (window_size=14) are skipped.

    Returns dict {block_idx: np.array [H, W]} of spatial attention maps.
    """
    global_attn_indices = [2, 5, 8, 11]
    spatial_attentions = {}
    original_forwards = {}

    for block_idx in global_attn_indices:
        block = sam_model.blocks[block_idx]
        attn_mod = block.attn
        original_forwards[block_idx] = attn_mod.forward

        def make_hook(idx, mod):
            def hooked_forward(x):
                B, H, W, _ = x.shape
                N = H * W

                # QKV projection
                qkv = mod.qkv(x).reshape(B, N, 3, mod.num_heads, -1).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.reshape(3, B * mod.num_heads, N, -1).unbind(0)

                # Reshape for multi-head attention
                q = q.view(B, mod.num_heads, N, -1)
                k = k.view(B, mod.num_heads, N, -1)
                v = v.view(B, mod.num_heads, N, -1)

                # Attention scores with scaling
                head_dim = q.size(-1)
                scale = head_dim ** -0.5
                attn_weights = torch.matmul(q * scale, k.transpose(-2, -1))

                # Add relative position bias if used
                if mod.use_rel_pos:
                    q_flat = q.reshape(B * mod.num_heads, N, -1)
                    rel_h, rel_w = _add_decomposed_rel_pos(
                        q_flat, mod.rel_pos_h, mod.rel_pos_w, (H, W), (H, W)
                    )
                    rel_h = rel_h.view(B, mod.num_heads, N, H, 1)
                    rel_w = rel_w.view(B, mod.num_heads, N, 1, W)
                    attn_bias = (rel_h + rel_w).view(B, mod.num_heads, N, N)
                    attn_weights = attn_weights + attn_bias

                attn_probs = torch.nn.functional.softmax(attn_weights, dim=-1)

                # Capture: attention received per position (column mean across queries)
                attn_received = attn_probs.mean(dim=-2)  # [B, nHead, N]
                attn_received = attn_received.mean(dim=1)  # [B, N] avg across heads
                spatial_attentions[idx] = attn_received[0].view(H, W).detach().cpu().float().numpy()

                # Compute output (same as original, preserving model behavior)
                output = torch.matmul(attn_probs, v)
                output = output.view(B, mod.num_heads, H, W, -1)
                output = output.permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
                output = mod.proj(output)
                return output
            return hooked_forward

        attn_mod.forward = make_hook(block_idx, attn_mod)

    try:
        with torch.no_grad():
            _ = sam_model(pixel_values)
    finally:
        for block_idx in global_attn_indices:
            sam_model.blocks[block_idx].attn.forward = original_forwards[block_idx]

    return spatial_attentions


def extract_sam_spatial_attention(spatial_attentions):
    """
    Aggregate SAM spatial attention maps across global attention layers.
    Returns (2D grid, grid_size) matching the interface of extract_cls_attention.
    """
    if not spatial_attentions:
        return None, 0

    maps = list(spatial_attentions.values())
    stacked = np.stack(maps, axis=0)
    # Average across layers
    agg = stacked.mean(axis=0)
    # Normalize to sum to 1
    agg = agg / (agg.sum() + 1e-10)
    grid_size = agg.shape[0]  # H (may differ from W for non-square)
    return agg, grid_size


def run_encoder_and_capture(extractor, pixel_values):
    """
    Run the vision encoder on pixel_values and capture per-layer attention.
    Returns dict {layer_idx: np.array [num_heads, seq_len, seq_len]}.
    NOTE: This captures post-compression CLIP ViT attention (10×10 per crop).
    For native-resolution SAM attention (40×40), use run_sam_and_capture.
    """
    layer_attentions = {}
    original_forwards = {}
    vision_layers = extractor.model.model.vision_model.transformer.layers

    def make_capture_forward(layer_idx, attn_module, orig_forward):
        def capture_forward(hidden_states, attention_mask=None, **kwargs):
            batch_size, seq_len, embed_dim = hidden_states.shape
            if hasattr(attn_module, 'qkv_proj'):
                qkv = attn_module.qkv_proj(hidden_states)
                qkv = qkv.reshape(batch_size, seq_len, 3, attn_module.num_heads, -1)
                qkv = qkv.permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
            elif hasattr(attn_module, 'q_proj'):
                q = attn_module.q_proj(hidden_states)
                k = attn_module.k_proj(hidden_states)
                v = attn_module.v_proj(hidden_states)
                head_dim = embed_dim // attn_module.num_heads
                q = q.view(batch_size, seq_len, attn_module.num_heads, head_dim).transpose(1, 2)
                k = k.view(batch_size, seq_len, attn_module.num_heads, head_dim).transpose(1, 2)
                v = v.view(batch_size, seq_len, attn_module.num_heads, head_dim).transpose(1, 2)
            else:
                return orig_forward(hidden_states, attention_mask, **kwargs)

            scale = q.size(-1) ** -0.5
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            attn_probs = torch.nn.functional.softmax(attn_weights, dim=-1)
            layer_attentions[layer_idx] = attn_probs.detach().cpu()

            attn_output = torch.matmul(attn_probs, v)
            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.reshape(batch_size, seq_len, embed_dim)
            if hasattr(attn_module, 'out_proj'):
                attn_output = attn_module.out_proj(attn_output)
            return attn_output
        return capture_forward

    for layer_idx, layer in enumerate(vision_layers):
        attn_module = layer.self_attn
        original_forwards[layer_idx] = attn_module.forward
        attn_module.forward = make_capture_forward(
            layer_idx, attn_module, original_forwards[layer_idx]
        )

    try:
        with torch.no_grad():
            sam_features = extractor.model.model.sam_model(pixel_values)
            _ = extractor.model.model.vision_model(pixel_values, sam_features)
    finally:
        for layer_idx, layer in enumerate(vision_layers):
            layer.self_attn.forward = original_forwards[layer_idx]

    # Convert to numpy
    result = {}
    for layer_idx in layer_attentions:
        attn = layer_attentions[layer_idx].float().numpy()
        if attn.ndim == 4:
            attn = attn[0]
        result[layer_idx] = attn

    return result


def preprocess_to_tensor(pil_image, target_size, device):
    """Resize, pad, normalize a PIL image → tensor ready for the encoder."""
    padded = ImageOps.pad(
        pil_image.resize((target_size, target_size)),
        (target_size, target_size),
        color=(128, 128, 128),
    )
    from torchvision import transforms as _T
    transform = _T.Compose([
        _T.ToTensor(),
        _T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])
    return transform(padded).to(torch.bfloat16).unsqueeze(0).to(device)


def extract_cls_attention(layer_attentions, aggregation="mean", n_sink_tokens=2):
    """From per-layer attention, get aggregated CLS→patch attention as 2D grid.

    Sink tokens (first n_sink_tokens patch positions) are zeroed and attention
    is renormalized BEFORE compositing, so the composite grid never sees
    inflated sink values.
    """
    stacked = np.stack(
        [layer_attentions[i] for i in sorted(layer_attentions.keys())], axis=0
    )
    if aggregation == "mean":
        agg = stacked.mean(axis=0)
    elif aggregation == "max":
        agg = stacked.max(axis=0)
    else:
        agg = stacked.sum(axis=0)

    # Average across heads, take CLS (row 0) → patches (skip col 0 = CLS)
    if agg.ndim == 3:
        cls_attn = agg.mean(axis=0)[0, 1:]
    else:
        cls_attn = agg[0, 1:]

    # Zero sink tokens and renormalize (per-crop, before compositing)
    if n_sink_tokens > 0 and len(cls_attn) > n_sink_tokens:
        orig_sum = cls_attn.sum()
        cls_attn[:n_sink_tokens] = 0.0
        new_sum = cls_attn.sum()
        if new_sum > 0:
            cls_attn = cls_attn * (orig_sum / new_sum)

    grid_size = int(np.sqrt(len(cls_attn)))
    cls_attn = cls_attn[:grid_size * grid_size]
    return cls_attn.reshape(grid_size, grid_size), grid_size


def gundam_extract_and_composite(extractor, image_path, base_size=1024,
                                  crop_size=640, aggregation="mean",
                                  n_sink_tokens=2):
    """
    Run Gundam-style CLIP ViT CLS attention extraction:
      - Global 1024×1024 → 16×16 grid (256 tokens)
      - Crop 640×640 → 10×10 grid (100 tokens) each
      - Composite for 2×3 layout: 20×30 grid (600 cells)

    Captures CLS→patch attention from the 24-layer CLIP ViT, which operates
    on the tokens that actually get projected into the LLM. This directly
    measures token allocation — which visual tokens the model prioritizes.

    Sink tokens are zeroed per-crop BEFORE compositing so the composite
    grid never contains inflated sink attention values.

    Returns:
        composite_attention: 2D numpy array (composite_h, composite_w) normalized
        image: PIL image
        metadata: dict with token counts, crop layout, etc.
    """
    image = Image.open(image_path).convert('RGB')
    w, h = image.size

    # --- Global view ---
    global_tensor = preprocess_to_tensor(image, base_size, extractor.device)
    global_layers = run_encoder_and_capture(extractor, global_tensor)
    global_grid, global_gs = extract_cls_attention(global_layers, aggregation,
                                                    n_sink_tokens=n_sink_tokens)
    global_tokens = global_gs * global_gs

    torch.cuda.empty_cache()

    # --- Local crops (if image is large enough) ---
    crop_grids = []
    crop_ratio = (1, 1)

    if w > 640 or h > 640:
        crops, crop_ratio = dynamic_preprocess(image, image_size=crop_size)
        width_crops, height_crops = crop_ratio

        for crop_img in crops:
            crop_tensor = preprocess_to_tensor(crop_img, crop_size, extractor.device)
            crop_layers = run_encoder_and_capture(extractor, crop_tensor)
            crop_grid, crop_gs = extract_cls_attention(crop_layers, aggregation,
                                                        n_sink_tokens=n_sink_tokens)
            crop_grids.append(crop_grid)
            torch.cuda.empty_cache()
    else:
        width_crops, height_crops = 1, 1

    n_crops = len(crop_grids)
    crop_tokens = n_crops * (crop_grids[0].shape[0] ** 2 if crop_grids else 0)
    total_tokens = global_tokens + crop_tokens

    # --- Composite attention map ---
    # Strategy: upsample global view to crop-grid resolution, then blend with
    # crop-level detail using TOKEN-PROPORTIONAL weights.

    if crop_grids:
        crop_gs = crop_grids[0].shape[0]  # e.g., 10 for 640
        composite_h = height_crops * crop_gs
        composite_w = width_crops * crop_gs

        # Upsample global attention to composite resolution
        import cv2
        global_upsampled = cv2.resize(
            global_grid.astype(np.float32),
            (composite_w, composite_h),
            interpolation=cv2.INTER_LINEAR,
        )

        # Tile crop attentions into composite grid
        crop_composite = np.zeros((composite_h, composite_w), dtype=np.float32)
        for idx, crop_grid in enumerate(crop_grids):
            row = idx // width_crops
            col = idx % width_crops
            r0, c0 = row * crop_gs, col * crop_gs
            crop_composite[r0:r0+crop_gs, c0:c0+crop_gs] = crop_grid

        # Normalize each to sum=1 before blending
        global_norm = global_upsampled / (global_upsampled.sum() + 1e-10)
        crop_norm = crop_composite / (crop_composite.sum() + 1e-10)

        # Token-proportional blending (instead of fixed 50/50)
        w_global = global_tokens / total_tokens   # ~0.30 for 256/(256+600)
        w_crop = crop_tokens / total_tokens        # ~0.70
        composite = w_global * global_norm + w_crop * crop_norm
        composite = composite / (composite.sum() + 1e-10)
    else:
        composite = global_grid / (global_grid.sum() + 1e-10)
        composite_h = composite_w = global_gs

    metadata = {
        'global_grid_size': global_gs,
        'global_tokens': global_tokens,
        'crop_ratio': crop_ratio,
        'n_crops': n_crops,
        'crop_tokens': crop_tokens,
        'total_tokens': total_tokens,
        'composite_shape': (composite_h, composite_w),
        'blend_weight_global': global_tokens / total_tokens if total_tokens > 0 else 1.0,
        'blend_weight_crop': crop_tokens / total_tokens if total_tokens > 0 else 0.0,
    }

    # Pack raw grids for saving (before any blending)
    raw_grids = {
        'global_grid': global_grid,
        'crop_grids': crop_grids,  # list of 2D arrays
        'crop_ratio': crop_ratio,
    }

    return composite, image, metadata, global_grid, raw_grids


def patch_extractor_for_gundam(extractor, base_size, crop_size, aggregation,
                               n_sink_tokens=2, raw_grids_dir=None):
    """
    Replace extract_all_layers_attention so the existing pipeline
    (aggregate → zero sinks → analyze) works with Gundam output.

    Sink tokens are zeroed per-crop inside gundam_extract_and_composite,
    so the pipeline's zero_sink_token_attention is set to n_sink_tokens=0
    to avoid double-zeroing on the composite grid.

    The composite attention is returned as a fake [1, seq_len, seq_len] array
    where seq_len = composite_h * composite_w + 1 (for CLS), with the CLS row
    containing the composite attention. This lets the existing analyzer work.

    If raw_grids_dir is set, saves per-tile attention grids as .npz before blending.
    """
    def gundam_extract(image_path):
        composite, image, meta, global_grid, raw_grids = gundam_extract_and_composite(
            extractor, image_path, base_size, crop_size, aggregation,
            n_sink_tokens=n_sink_tokens,
        )

        # Save raw per-tile grids before any blending
        if raw_grids_dir is not None:
            image_stem = os.path.splitext(os.path.basename(image_path))[0]
            npz_path = os.path.join(raw_grids_dir, f"{image_stem}.npz")
            save_dict = {
                'global_grid': raw_grids['global_grid'],
                'crop_ratio_w': raw_grids['crop_ratio'][0],
                'crop_ratio_h': raw_grids['crop_ratio'][1],
                'global_tokens': meta['global_tokens'],
                'crop_tokens': meta['crop_tokens'],
                'total_tokens': meta['total_tokens'],
                'blend_weight_global': meta['blend_weight_global'],
                'blend_weight_crop': meta['blend_weight_crop'],
            }
            for i, cg in enumerate(raw_grids['crop_grids']):
                save_dict[f'crop_grid_{i}'] = cg
            save_dict['n_crops'] = len(raw_grids['crop_grids'])
            np.savez_compressed(npz_path, **save_dict)


        ch, cw = meta['composite_shape']
        n_patches = ch * cw
        seq_len = n_patches + 1  # +1 for CLS

        # Build a synthetic attention matrix where:
        # - Row 0 (CLS) has the composite attention over patches
        # - Other rows are identity (not used by the analyzer)
        fake_attn = np.zeros((1, seq_len, seq_len), dtype=np.float32)
        fake_attn[0, 0, 1:] = composite.flatten()
        fake_attn[0, 0, 0] = 0.0  # CLS→CLS = 0
        # Make each patch row a delta on itself (keeps renormalization stable)
        for i in range(1, seq_len):
            fake_attn[0, i, i] = 1.0

        # Return as single-layer dict so aggregate_attention just passes through
        layer_attentions = {0: fake_attn}
        return layer_attentions, image

    extractor.extract_all_layers_attention = gundam_extract


def process_images(extractor, gt_loader, analyzer, sample_images, output_dir,
                    blur_sigma, label):
    """
    Run attention analysis on all sample images with the given blur_sigma.
    Returns the summary CSV path.
    """
    summary_gen = SummaryTableGenerator()
    viz_limit = CONFIG["full_viz_limit"]
    total = len(sample_images)

    viz_dir = os.path.join(output_dir, f"viz_{label}")
    os.makedirs(viz_dir, exist_ok=True)

    print(f"\n--- Processing {total} images [{label}, blur_sigma={blur_sigma}] ---")

    for idx, image_path in enumerate(sample_images):
        image_name = os.path.basename(image_path)
        image_base = os.path.splitext(image_name)[0]
        print(f"[{idx+1}/{total}] {image_name} ({label})")
        t0 = time.time()

        try:
            layer_attentions, image = extractor.extract_all_layers_attention(
                image_path,
            )
            if layer_attentions is None:
                print("  SKIP - no attention captured")
                continue

            num_layers = len(layer_attentions)

            aggregated_attention = extractor.aggregate_attention(
                layer_attentions, method=CONFIG["aggregation_method"],
            )

            regions = gt_loader.get_regions(image_path)
            # Sink tokens already zeroed per-crop in extract_cls_attention,
            # so pass n_sink_tokens=0 to avoid double-zeroing on composite.
            analysis_attention = extractor.zero_sink_token_attention(
                aggregated_attention, n_sink_tokens=0,
                regions=regions, image_size=image.size,
            )

            # Gundam composite is high-res (e.g. 20x30 cells) but use
            # cell_subdivision=4 for finer coverage analysis.
            results = analyzer.analyze(
                analysis_attention, image_path, image.size,
                blur_sigma=blur_sigma,
                cell_subdivision=4,
            )
            results['num_layers'] = num_layers

            # Add Gundam-specific metadata
            seq_len = aggregated_attention.shape[-1]
            n_patches = seq_len - 1
            grid_size = int(np.sqrt(n_patches)) if n_patches > 0 else 0
            results['grid_size'] = grid_size
            results['n_tokens'] = n_patches

            if 'error' in results:
                print(f"  ERROR: {results['error']}")
                continue

            if idx < viz_limit:
                out_png = os.path.join(
                    viz_dir,
                    f"{idx+1:03d}_{image_base}_{label}.png",
                )
                AttentionVisualizer.visualize_aggregated_with_bboxes(
                    image,
                    results["attention_grid"],
                    results["regions"],
                    results,
                    out_png,
                )

            summary_gen.add_result(image_name, results)

            elapsed = time.time() - t0
            cov = results["coverage_stats"]["coverage_pct"]
            lab = results["labeled_pct"]
            wst = results["wasted_pct"]
            print(f"  {grid_size}x{grid_size}={n_patches}tok | "
                  f"cov={cov:.1f}% lab={lab:.1f}% wst={wst:.1f}% [{elapsed:.1f}s]")

            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue

    summary_csv = os.path.join(output_dir, f"attention_summary_table_{label}.csv")
    summary_gen.save_table(summary_csv)
    print(f"\n[{label}] Summary saved: {summary_csv}")
    summary_gen.print_summary()
    return summary_csv


def main():
    parser = argparse.ArgumentParser(
        description="Gundam attention extraction (global + crops)"
    )
    parser.add_argument("--base-size", type=int, default=1024,
                        help="Global view size (default: 1024 → 16x16 = 256 tokens)")
    parser.add_argument("--crop-size", type=int, default=640,
                        help="Crop size (default: 640 → 10x10 = 100 tokens/crop)")
    parser.add_argument("--num-samples", type=int, default=10,
                        help="Number of images (0=all)")
    parser.add_argument("--blur-sigma", type=float, default=15.0,
                        help="Gaussian blur sigma for blurred pass (default: 15)")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    # CLIP ViT token resolution (post SAM compression via stride-2 convs)
    base_gs = (args.base_size // 16) // 4   # 1024→16
    crop_gs = (args.crop_size // 16) // 4   # 640→10

    print("=" * 80)
    print(f"DeepSeek-OCR Gundam Attention Extraction (CLIP ViT CLS attention)")
    print(f"  Global: {args.base_size}x{args.base_size} → {base_gs}x{base_gs} = {base_gs**2} tokens")
    print(f"  Crops:  {args.crop_size}x{args.crop_size} → {crop_gs}x{crop_gs} = {crop_gs**2} tokens/crop")
    print(f"  Max crops: 6 → max total = {base_gs**2} + 6*{crop_gs**2} = {base_gs**2 + 6*crop_gs**2} tokens")
    print(f"  num_samples = {args.num_samples or 'ALL'}")
    print(f"  Dual output: raw (blur=0) + blurred (blur={args.blur_sigma})")
    print("=" * 80)

    from datetime import datetime
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(
            CONFIG["output_dir"],
            f"{run_id}_gundam_{args.base_size}+{args.crop_size}"
        )
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output: {output_dir}")

    CONFIG["output_dir"] = output_dir
    CONFIG["num_samples"] = args.num_samples

    print("\n[1/4] Loading ground truth...")
    gt_loader = GroundTruthLoader(CONFIG["ground_truth_json"])

    print("\n[2/4] Loading model...")
    extractor = AttentionExtractor(CONFIG["model_name"], CONFIG["device"])

    # Create directory for raw per-tile attention tensors
    raw_grids_dir = os.path.join(output_dir, "raw_tile_grids")
    os.makedirs(raw_grids_dir, exist_ok=True)
    print(f"  Raw tile grids will be saved to: {raw_grids_dir}")

    print(f"\n  Patching extractor for Gundam mode "
          f"(base={args.base_size}, crop={args.crop_size})")
    patch_extractor_for_gundam(
        extractor, args.base_size, args.crop_size,
        CONFIG["aggregation_method"],
        n_sink_tokens=CONFIG["n_sink_tokens"],
        raw_grids_dir=raw_grids_dir,
    )

    analyzer = AttentionAnalyzer(gt_loader)

    sample_images = gt_loader.get_sample_images(
        args.num_samples, CONFIG["images_dir"],
    )
    if not sample_images:
        print("ERROR: No images found!")
        return

    # --- Pass 1: Raw attention (blur_sigma=0) ---
    print("\n" + "=" * 80)
    print("[3/4] Pass 1: RAW attention (no blur)")
    print("=" * 80)
    raw_csv = process_images(
        extractor, gt_loader, analyzer, sample_images, output_dir,
        blur_sigma=0, label="raw",
    )

    # --- Pass 2: Gaussian-blurred attention ---
    print("\n" + "=" * 80)
    print(f"[3/4] Pass 2: BLURRED attention (sigma={args.blur_sigma})")
    print("=" * 80)
    blur_csv = process_images(
        extractor, gt_loader, analyzer, sample_images, output_dir,
        blur_sigma=args.blur_sigma, label="blurred",
    )

    # --- Run significance tests on both ---
    print("\n" + "=" * 80)
    print("[4/4] Running significance tests on both raw and blurred results...")
    print("=" * 80)
    from run_significance_tests import run_significance_tests
    # Prefer Gundam OCR accuracy, fall back to Small
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gundam_ocr = os.path.join(base_dir, "ocr_accuracy_gundam", "ocr_accuracy.csv")
    small_ocr = os.path.join(base_dir, "scored_ocr_results", "ocr_accuracy.csv")
    if os.path.isfile(gundam_ocr):
        ocr_csv = gundam_ocr
        print(f"  Using Gundam OCR accuracy: {ocr_csv}")
    elif os.path.isfile(small_ocr):
        ocr_csv = small_ocr
        print(f"  Using Small OCR accuracy (fallback): {ocr_csv}")
    else:
        ocr_csv = None
        print("  No OCR accuracy CSV found — skipping correlation analysis")

    for csv_path, label in [(raw_csv, "RAW"), (blur_csv, "BLURRED")]:
        print(f"\n{'─'*40} {label} {'─'*40}")
        text = run_significance_tests(csv_path, ocr_csv, output_dir)
        print(text)

    n_saved = len([f for f in os.listdir(raw_grids_dir) if f.endswith('.npz')])
    print(f"\nDone. Results in: {output_dir}")
    print(f"  Raw CSV:     {raw_csv}")
    print(f"  Blurred CSV: {blur_csv}")
    print(f"  Raw tile grids: {raw_grids_dir}/ ({n_saved} .npz files)")
    print(f"  Visualizations: {output_dir}/viz_raw/ and {output_dir}/viz_blurred/")
    print(f"  To use in notebook, set:")
    print(f"    ATTENTION_CSV = '{os.path.relpath(raw_csv, 'src')}'")
    print(f"\n  Each .npz contains:")
    print(f"    global_grid: 16x16 array (256 tokens)")
    print(f"    crop_grid_0..N: 10x10 arrays (100 tokens each)")
    print(f"    blend_weight_global/crop: token-proportional weights used")
    print(f"\n  Blending: token-proportional (global={256}/total, crop=rest/total)")
    print(f"  To reblend with different weights, load .npz and recompute.")


if __name__ == "__main__":
    main()
