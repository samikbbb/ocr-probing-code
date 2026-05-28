#!/usr/bin/env python3
"""
Attention extraction at Large resolution (1280x1280 = 20x20 = 400 visual tokens).

Test run on 10 documents to validate the pipeline before scaling up.
Reuses the full analysis pipeline from visualize_attention_with_bboxes.py
but overrides the image preprocessing to use 1280x1280 input.

Usage:
    python src/run_attention_large.py                    # 10 images (default)
    python src/run_attention_large.py --num-samples 0    # ALL images
    python src/run_attention_large.py --image-size 1024  # Base config (16x16=256 tok)
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Import the existing pipeline components
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from visualize_attention_with_bboxes import (
    CONFIG,
    GroundTruthLoader,
    AttentionExtractor,
    AttentionAnalyzer,
    AttentionVisualizer,
    SummaryTableGenerator,
)


def patch_extractor_image_size(extractor, image_size):
    """
    Monkey-patch AttentionExtractor.extract_all_layers_attention to use
    a different image_size instead of the hardcoded 640.
    """
    original_method = extractor.extract_all_layers_attention

    def extract_at_size(image_path):
        """Extract attention with custom image_size."""
        image = Image.open(image_path).convert('RGB')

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

        # Resize to the target image_size (not hardcoded 640)
        resized = image.resize((image_size, image_size))
        pad_color = tuple(int(0.5 * 255) for _ in range(3))
        padded = ImageOps.pad(resized, (image_size, image_size), color=pad_color)

        from torchvision import transforms as _T
        img_transform = _T.Compose([
            _T.ToTensor(),
            _T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ])
        pixel_values = (
            img_transform(padded)
            .to(torch.bfloat16)
            .unsqueeze(0)
            .to(extractor.device)
        )

        try:
            with torch.no_grad():
                sam_features = extractor.model.model.sam_model(pixel_values)
                _ = extractor.model.model.vision_model(pixel_values, sam_features)
        finally:
            for layer_idx, layer in enumerate(vision_layers):
                layer.self_attn.forward = original_forwards[layer_idx]

        if not layer_attentions:
            return None, image

        for layer_idx in layer_attentions:
            attn = layer_attentions[layer_idx].float().numpy()
            if attn.ndim == 4:
                attn = attn[0]
            layer_attentions[layer_idx] = attn

        return layer_attentions, image

    extractor.extract_all_layers_attention = extract_at_size


def main():
    parser = argparse.ArgumentParser(
        description="Attention extraction at configurable resolution"
    )
    parser.add_argument("--image-size", type=int, default=1280,
                        help="Input image size (1280=Large/20x20, 1024=Base/16x16)")
    parser.add_argument("--num-samples", type=int, default=10,
                        help="Number of images to process (0=all)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (auto-generated if not set)")
    args = parser.parse_args()

    image_size = args.image_size
    patch_size = 16
    downsample_ratio = 4
    grid_size = (image_size // patch_size) // downsample_ratio
    n_tokens = grid_size * grid_size

    print("=" * 80)
    print(f"DeepSeek-OCR Attention Extraction")
    print(f"  image_size = {image_size}  =>  {grid_size}x{grid_size} = {n_tokens} visual tokens")
    print(f"  num_samples = {args.num_samples or 'ALL'}")
    print("=" * 80)

    # Configure output directory
    from datetime import datetime
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(
            CONFIG["output_dir"],
            f"{run_id}_size{image_size}_{grid_size}x{grid_size}"
        )
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output: {output_dir}")

    # Update CONFIG
    CONFIG["output_dir"] = output_dir
    CONFIG["num_samples"] = args.num_samples

    # Load ground truth
    print("\n[1/4] Loading ground truth...")
    gt_loader = GroundTruthLoader(CONFIG["ground_truth_json"])

    # Load model
    print("\n[2/4] Loading model...")
    extractor = AttentionExtractor(CONFIG["model_name"], CONFIG["device"])

    # Patch the extractor to use our image_size
    print(f"\n  Patching extractor for image_size={image_size} "
          f"({grid_size}x{grid_size} = {n_tokens} tokens)")
    patch_extractor_image_size(extractor, image_size)

    analyzer = AttentionAnalyzer(gt_loader)
    summary_gen = SummaryTableGenerator()

    # Get images
    sample_images = gt_loader.get_sample_images(
        args.num_samples, CONFIG["images_dir"],
    )
    if not sample_images:
        print("ERROR: No images found with ground truth!")
        return

    total = len(sample_images)
    viz_limit = CONFIG["full_viz_limit"]
    print(f"\n[3/4] Processing {total} images "
          f"(full visualizations for first {viz_limit})...")
    print(f"  Aggregation: {CONFIG['aggregation_method']}  |  "
          f"Sink tokens zeroed: {CONFIG['n_sink_tokens']}")
    print(f"  Grid: {grid_size}x{grid_size} = {n_tokens} tokens  |  "
          f"Subdivision: {CONFIG['cell_subdivision']}\n")

    for idx, image_path in enumerate(sample_images):
        image_name = os.path.basename(image_path)
        image_base = os.path.splitext(image_name)[0]
        print(f"[{idx+1}/{total}] {image_name}")
        t0 = time.time()

        try:
            # 1. Extract attention
            layer_attentions, image = extractor.extract_all_layers_attention(
                image_path,
            )
            if layer_attentions is None:
                print("  SKIP - no attention captured")
                continue

            num_layers = len(layer_attentions)

            # Verify grid size
            first_layer = layer_attentions[sorted(layer_attentions.keys())[0]]
            seq_len = first_layer.shape[-1]
            actual_grid = int(np.sqrt(seq_len - 1))
            if actual_grid != grid_size:
                print(f"  WARNING: expected {grid_size}x{grid_size} but got "
                      f"{actual_grid}x{actual_grid} ({seq_len-1} patches)")

            # 2. Aggregate across layers
            aggregated_attention = extractor.aggregate_attention(
                layer_attentions, method=CONFIG["aggregation_method"],
            )

            # 3. Zero sink tokens
            regions = gt_loader.get_regions(image_path)
            analysis_attention = extractor.zero_sink_token_attention(
                aggregated_attention, n_sink_tokens=CONFIG["n_sink_tokens"],
                regions=regions, image_size=image.size,
            )

            # 4. Analyze vs ground-truth bounding boxes
            results = analyzer.analyze(
                analysis_attention, image_path, image.size,
                blur_sigma=CONFIG["blur_sigma"],
                cell_subdivision=CONFIG["cell_subdivision"],
            )
            results['num_layers'] = num_layers
            results['image_size'] = image_size
            results['grid_size'] = actual_grid
            results['n_tokens'] = actual_grid * actual_grid

            if 'error' in results:
                print(f"  ERROR: {results['error']}")
                continue

            # 5. Save visualization (for first N images)
            if idx < viz_limit:
                out_png = os.path.join(
                    output_dir,
                    f"{idx+1:03d}_{image_base}_aggregate.png",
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
            print(f"  {num_layers}L | {actual_grid}x{actual_grid}={actual_grid**2}tok | "
                  f"cov={cov:.1f}% lab={lab:.1f}% wst={wst:.1f}% [{elapsed:.1f}s]")

            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Save summary CSV
    print(f"\n[4/4] Saving summary...")
    summary_csv = os.path.join(output_dir, "attention_summary_table.csv")
    summary_gen.save_table(summary_csv)
    print(f"Summary table saved to: {summary_csv}")
    summary_gen.print_summary()

    # Run significance tests automatically
    print("\n" + "=" * 80)
    print("[5/5] Running significance tests...")
    print("=" * 80)
    from run_significance_tests import run_significance_tests
    ocr_csv = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "scored_ocr_results", "ocr_accuracy.csv"
    )
    if not os.path.isfile(ocr_csv):
        ocr_csv = None
    text = run_significance_tests(summary_csv, ocr_csv, output_dir)
    print(text)

    print(f"\nDone. Results in: {output_dir}")
    print(f"  Summary CSV: {summary_csv}")
    print(f"  To use in notebook, set:")
    print(f"    ATTENTION_CSV = '{os.path.relpath(summary_csv, 'src')}'")



if __name__ == "__main__":
    main()
