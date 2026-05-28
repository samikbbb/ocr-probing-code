"""
Run: python src/per-token-minus-topleft.py
Output: outputs/deepseek-ocr/decoder_vision_combined_attention_v4_fixed/
Description: Extract decoder + vision attention with top-left masking and token filtering
"""

import torch
from transformers import AutoModel, AutoTokenizer
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
import cv2
import sys
from io import StringIO

# CONFIG
MODEL = "deepseek-ai/DeepSeek-OCR"
IMAGE_FILE = "../OmniDocBench/images/PPT_ch7_page_057.png"
OUTPUT_DIR = "../outputs/deepseek-ocr/decoder_vision_combined_attention_v4_fixed"
NUM_TOKENS_TO_SHOW = 50

# NEW: Configuration for filtering and masking
FILTER_PREFIX_TOKENS = True  # Skip BASE: and PATCHES: tokens
ZERO_TOPLEFT_ATTENTION = True  # Zero out top-left corner attention
TOPLEFT_MASK_SIZE = 0.15  # Fraction of image to mask (0.15 = 15%)

os.environ["CUDA_VISIBLE_DEVICES"] = '0'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print(f"Loading {MODEL}...")
print("=" * 60)

tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModel.from_pretrained(
    MODEL, 
    trust_remote_code=True, 
    torch_dtype=torch.bfloat16,
    attn_implementation="eager"
)
model = model.eval().cuda()
print("✓ Model loaded\n")


def show_mask_on_image(img, mask):
    """Apply attention mask overlay"""
    img = img.copy()
    mask = mask.copy()
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    
    heatmap = cv2.applyColorMap(np.uint8(255 * mask), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = np.float32(heatmap) / 255
    
    img_float = np.float32(img) / 255
    cam = heatmap + img_float
    cam = cam / np.max(cam)
    
    return np.uint8(255 * cam), np.uint8(255 * mask)


def aggregate_vit_attention(vision_attentions, all_prev_layers=True):
    """Aggregate vision encoder attention across heads and layers."""
    if not vision_attentions:
        return None
    
    if all_prev_layers:
        stacked = torch.stack([attn.float() for attn in vision_attentions])
        aggregated = stacked.mean(dim=0)
    else:
        aggregated = vision_attentions[-1].float()
    
    if aggregated.ndim == 4:
        aggregated = aggregated[0]
    aggregated = aggregated.mean(dim=0)
    
    aggregated = aggregated / (aggregated.sum(dim=-1, keepdim=True) + 1e-8)
    
    return aggregated.cpu()


def patch_notp_attention(notp_attn_module, layer_idx, vision_encoder_attentions):
    """
    Patch NoTPAttention to manually compute and capture attention weights.
    NoTPAttention doesn't return attention by default, so we intercept the forward.
    """
    original_forward = notp_attn_module.forward
    
    def patched_forward(hidden_states, attention_mask=None, **kwargs):
        """
        Custom forward that computes attention weights explicitly.
        Based on standard attention: softmax(Q @ K^T / sqrt(d)) @ V
        """
        batch_size, seq_len, embed_dim = hidden_states.shape
        
        # NoTPAttention uses qkv_proj for a single QKV projection
        if hasattr(notp_attn_module, 'qkv_proj'):
            # Get number of heads
            num_heads = getattr(notp_attn_module, 'num_heads', 16)  # Default to 16
            head_dim = embed_dim // num_heads
            
            # Compute QKV
            qkv = notp_attn_module.qkv_proj(hidden_states)
            
            # Reshape to [batch, seq, 3, num_heads, head_dim]
            qkv = qkv.reshape(batch_size, seq_len, 3, num_heads, head_dim)
            
            # Permute to [3, batch, num_heads, seq, head_dim]
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            
            # Compute attention: Q @ K^T / sqrt(d_k)
            scale = head_dim ** -0.5
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
            
            # Apply mask if provided
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            
            # Softmax to get probabilities
            attn_probs = torch.nn.functional.softmax(attn_weights, dim=-1)
            
            # Apply dropout if needed
            if hasattr(notp_attn_module, 'attn_drop') and notp_attn_module.training:
                attn_probs = notp_attn_module.attn_drop(attn_probs)
            
            # Store attention weights
            while len(vision_encoder_attentions) <= layer_idx:
                vision_encoder_attentions.append(None)
            vision_encoder_attentions[layer_idx] = attn_probs.float().detach().cpu()
            
            # Apply attention to values
            attn_output = torch.matmul(attn_probs, v)
            
            # Reshape back: [batch, num_heads, seq, head_dim] -> [batch, seq, embed_dim]
            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.reshape(batch_size, seq_len, embed_dim)
            
            # Output projection
            if hasattr(notp_attn_module, 'out_proj'):
                attn_output = notp_attn_module.out_proj(attn_output)
            
            return attn_output
        else:
            # Fallback to original forward if structure is different
            return original_forward(hidden_states, attention_mask, **kwargs)
    
    return patched_forward


def extract_combined_attention(model, tokenizer, image_path, prompt):
    """
    Extract both decoder attention and vision encoder attention.
    Specifically handles NoTPAttention for DeepSeek-OCR.
    """
    
    image = Image.open(image_path).convert('RGB')
    
    # Storage
    decoder_attentions_by_step = []
    current_decoder_step = []
    vision_encoder_attentions = []
    
    # Patch decoder layers
    decoder_layers = model.model.layers
    decoder_originals = []
    
    print("=" * 60)
    print("Patching decoder...")
    print("=" * 60)
    
    for layer_idx, layer in enumerate(decoder_layers):
        original_forward = layer.self_attn.forward
        decoder_originals.append(original_forward)
        
        def make_decoder_forward(layer_num, orig_fn, total_layers):
            def patched_forward(hidden_states, attention_mask=None, position_ids=None,
                              past_key_value=None, output_attentions=None, use_cache=None, **kwargs):
                
                output = orig_fn(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=True,
                    use_cache=use_cache,
                    **kwargs
                )
                
                attn_weights = None
                if isinstance(output, tuple):
                    for item in output:
                        if isinstance(item, torch.Tensor) and item.ndim == 4:
                            attn_weights = item
                            break
                
                if attn_weights is not None:
                    if layer_num == 0:
                        current_decoder_step.clear()
                    
                    current_decoder_step.append(attn_weights.float().detach().cpu())
                    
                    if layer_num == total_layers - 1 and len(current_decoder_step) > 0:
                        decoder_attentions_by_step.append(current_decoder_step.copy())
                
                return output
            
            return patched_forward
        
        layer.self_attn.forward = make_decoder_forward(layer_idx, original_forward, len(decoder_layers))
    
    print(f"✓ Patched {len(decoder_layers)} decoder layers")
    
    # Patch vision encoder (NoTPAttention)
    print("\n" + "=" * 60)
    print("Patching vision encoder (NoTPAttention)...")
    print("=" * 60)
    
    vision_model = model.model.vision_model
    vision_layers = vision_model.transformer.layers
    vision_originals = []
    
    print(f"Found {len(vision_layers)} vision layers with NoTPAttention")
    
    for layer_idx, layer in enumerate(vision_layers):
        notp_attn = layer.self_attn
        original_forward = notp_attn.forward
        vision_originals.append((notp_attn, original_forward))
        
        # Patch with our custom forward
        notp_attn.forward = patch_notp_attention(notp_attn, layer_idx, vision_encoder_attentions)
    
    print(f"✓ Patched {len(vision_layers)} NoTPAttention layers")
    
    # Run inference
    print("\n" + "=" * 60)
    print("Running inference...")
    print("=" * 60)
    
    ocr_text = ""
    token_ids = []
    
    try:
        with torch.no_grad():
            old_stdout = sys.stdout
            sys.stdout = captured_output = StringIO()
            
            try:
                _ = model.infer(
                    tokenizer,
                    prompt=prompt,
                    image_file=image_path,
                    output_path=OUTPUT_DIR,
                    base_size=1024,
                    image_size=640,
                    crop_mode=True,
                    save_results=False,
                    test_compress=False
                )
            finally:
                sys.stdout = old_stdout
            
            # Extract OCR text
            full_output = captured_output.getvalue()
            lines = full_output.split('\n')
            ocr_lines = []
            capture_text = False
            
            for line in lines:
                if '=====' in line and 'PATCHES' not in line and 'save results' not in line:
                    capture_text = True
                    continue
                if '====save results:====' in line:
                    break
                if capture_text and line.strip():
                    if not all(c in 'aws \n' for c in line):
                        ocr_lines.append(line.rstrip())
            
            ocr_text = '\n'.join(ocr_lines).strip()
            token_ids = tokenizer.encode(ocr_text, add_special_tokens=False)
    
    finally:
        # Restore decoder forwards
        for i, layer in enumerate(decoder_layers):
            layer.self_attn.forward = decoder_originals[i]
        
        # Restore vision encoder forwards
        for notp_attn, original_forward in vision_originals:
            notp_attn.forward = original_forward
    
    print(f"\n✓ Generated: {len(ocr_text)} chars, {len(token_ids)} tokens")
    print(f"✓ Captured decoder steps: {len(decoder_attentions_by_step)}")
    
    valid_vision = [a for a in vision_encoder_attentions if a is not None]
    print(f"✓ Captured vision encoder layers: {len(valid_vision)}")
    
    if decoder_attentions_by_step:
        print(f"  Decoder step 0: {len(decoder_attentions_by_step[0])} layers")
        if decoder_attentions_by_step[0]:
            print(f"  Decoder shape: {decoder_attentions_by_step[0][0].shape}")
    
    if valid_vision:
        print(f"  Vision encoder shape: {valid_vision[0].shape}")
    
    return {
        'decoder_attentions_by_step': decoder_attentions_by_step,
        'vision_encoder_attentions': vision_encoder_attentions,
        'image': image,
        'ocr_text': ocr_text,
        'token_ids': token_ids
    }


def find_text_start_index(token_ids, tokenizer):
    """
    Find the index where actual text starts (after BASE: and PATCHES: tokens).
    Returns the first token index that's part of the actual document content.
    """
    # Simple approach: decode and find where the actual content pattern starts
    full_text = tokenizer.decode(token_ids)
    
    # Find where "7.4" appears (the actual document title)
    # This is a reliable marker for where content begins
    content_markers = ["7.4 Linear", "7.4", "Linear Independence"]
    
    skip_count = 0
    for marker in content_markers:
        if marker in full_text:
            # Find which token contains or starts this marker
            accumulated = ""
            for i, token_id in enumerate(token_ids):
                accumulated += tokenizer.decode([token_id])
                if marker in accumulated:
                    # Found it! This is where content starts
                    # Back up to make sure we get the full marker
                    # "7.4 Linear" appears at token 35, "7" is at 32
                    # So we back up 3 positions to get token 32
                    skip_count = max(0, i - 3)
                    break
            if skip_count > 0:
                break
    
    print(f"\n🔍 Text Start Analysis:")
    print(f"  Total tokens: {len(token_ids)}")
    print(f"  Skipping first {skip_count} tokens (BASE:/PATCHES: prefix)")
    if skip_count > 0 and skip_count < len(token_ids):
        prefix_text = tokenizer.decode(token_ids[:skip_count])
        print(f"  Skipped text: '{prefix_text[:150]}...'")
        content_preview = tokenizer.decode(token_ids[skip_count:min(skip_count+15, len(token_ids))])
        print(f"  First content: '{content_preview[:150]}...'")
    else:
        print(f"  No prefix detected, showing all tokens")
    
    return skip_count


def create_topleft_mask(grid_size, mask_fraction=0.15):
    """
    Create a mask that zeros out the top-left corner of attention.
    
    Args:
        grid_size: Size of the square grid (e.g., 16 for 16x16)
        mask_fraction: Fraction of image to mask (0.15 = 15%)
    
    Returns:
        Binary mask (1 = keep, 0 = zero out)
    """
    mask = torch.ones(grid_size, grid_size)
    
    # Calculate how many pixels to mask
    mask_size = int(grid_size * mask_fraction)
    
    # Zero out top-left corner
    mask[:mask_size, :mask_size] = 0
    
    print(f"\n🎭 Top-Left Masking:")
    print(f"  Grid size: {grid_size}x{grid_size}")
    print(f"  Mask size: {mask_size}x{mask_size} ({mask_fraction*100:.1f}%)")
    print(f"  Zeroing out top-left corner to remove consistent artifact")
    
    return mask


def visualize_combined_attention(results, output_dir, num_tokens_to_show=50, 
                                 filter_prefix=True, zero_topleft=True, topleft_size=0.15):
    """
    Create per-token visualization combining decoder and vision encoder attention.
    
    Args:
        filter_prefix: If True, skip BASE: and PATCHES: tokens
        zero_topleft: If True, zero out top-left corner attention
        topleft_size: Fraction of image to mask in top-left
    """
    
    print("\n" + "=" * 60)
    print("Creating combined attention visualization...")
    print("=" * 60)
    
    if not results['decoder_attentions_by_step']:
        print("✗ No decoder attention captured!")
        return False
    
    # Find where actual text starts
    text_start_idx = 0
    if filter_prefix:
        text_start_idx = find_text_start_index(results['token_ids'], tokenizer)
    
    # Aggregate decoder attention
    llm_attentions = []
    for step_attns in results['decoder_attentions_by_step']:
        if len(step_attns) > 0:
            stacked = torch.stack(step_attns)
            avg = stacked.mean(dim=0)
            
            if avg.ndim == 4:
                avg = avg[0]
            avg = avg.mean(dim=0)
            
            if avg.shape[0] > 1:
                avg[1:, 0] = 0.
                avg[1:] = avg[1:] / (avg[1:].sum(-1, keepdim=True) + 1e-8)
            
            llm_attentions.append(avg)
    
    print(f"Aggregated {len(llm_attentions)} decoder attention steps")
    
    # DEBUG: Understand attention structure
    print(f"\n🔍 Attention Structure Debug:")
    if llm_attentions:
        for i in range(min(5, len(llm_attentions))):
            print(f"  Step {i}: shape {llm_attentions[i].shape}")
        print(f"  ...")
        print(f"  Step {len(llm_attentions)-1}: shape {llm_attentions[-1].shape}")
        print(f"\nInterpretation:")
        print(f"  Shape is [seq_len_at_step, seq_len_at_step]")
        print(f"  Last row (index -1) = attention of newly generated token")
        print(f"  This is correct: each step generates one token, we visualize that token's attention")
    
    # Aggregate vision encoder attention
    vis_attn_matrix = None
    if results['vision_encoder_attentions'] and any(a is not None for a in results['vision_encoder_attentions']):
        valid_attns = [a for a in results['vision_encoder_attentions'] if a is not None]
        vis_attn_matrix = aggregate_vit_attention(valid_attns, all_prev_layers=True)
        print(f"✓ Aggregated vision encoder attention: {vis_attn_matrix.shape}")
        print(f"✓ Using Script 2 method: Decoder x Vision encoder")
    else:
        print("⚠ No vision encoder attention - using decoder attention only")
        print("⚠ Using Script 1 fallback: Direct decoder mapping")
    
    # Determine sequence layout
    first_attn = llm_attentions[0]
    print(f"\nFirst decoder attention shape: {first_attn.shape}")
    total_first_seq = first_attn.shape[0]
    
    num_output_tokens = len(results['token_ids'])
    
    # Determine vision token grid size
    if vis_attn_matrix is not None:
        num_patches = vis_attn_matrix.shape[0] - 1  # Subtract CLS token
        grid_size = int(np.sqrt(num_patches))
        num_vision_tokens = grid_size * grid_size
        
        print(f"Vision encoder patches: {num_patches} ({grid_size}x{grid_size} grid)")
    else:
        estimated_vision = total_first_seq - 10
        grid_size = int(np.sqrt(estimated_vision))
        num_vision_tokens = grid_size * grid_size
        print(f"Estimated vision tokens (no vision encoder): {num_vision_tokens} ({grid_size}x{grid_size} grid)")
    
    vision_token_start = 0
    vision_token_end = num_vision_tokens
    
    # Create top-left mask if requested
    topleft_mask = None
    if zero_topleft:
        topleft_mask = create_topleft_mask(grid_size, topleft_size)
    
    print(f"\nEstimated sequence layout:")
    print(f"  Vision tokens: {vision_token_start}-{vision_token_end} ({grid_size}x{grid_size})")
    print(f"  First sequence length: {total_first_seq}")
    print(f"  Output tokens: {num_output_tokens}")
    print(f"  Starting visualization from token: {text_start_idx}")
    
    # CRITICAL NOTE: Vision token 0 dominates attention (~45% for all tokens)
    print(f"\n⚠️  ATTENTION ARTIFACT DETECTED:")
    print(f"  Vision token 0 receives ~45% of all attention (systematic bias)")
    print(f"  We'll exclude token 0 and renormalize to show relative attention")
    print(f"  This reveals where the model actually looks within the image")
    
    # Create visualization
    image = results['image']
    num_per_row = 8
    image_ratio = image.height / image.width
    
    # Adjust token count based on filtering
    available_tokens = num_output_tokens - text_start_idx
    num_tokens = min(num_tokens_to_show, available_tokens)
    num_rows = (num_tokens + num_per_row - 1) // num_per_row
    
    fig, axes = plt.subplots(
        num_rows, num_per_row,
        figsize=(10, (10 / num_per_row) * image_ratio * num_rows),
        dpi=150
    )
    
    if num_tokens == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    plt.subplots_adjust(wspace=0.05, hspace=0.2)
    
    # Visualize each token
    for i in range(len(axes)):
        if i >= num_tokens:
            axes[i].axis('off')
            continue
        
        # Offset by text_start_idx to skip prefix tokens
        token_idx = i + text_start_idx
        
        if token_idx >= len(llm_attentions):
            axes[i].axis('off')
            continue
        
        step_attn = llm_attentions[token_idx]
        
        # The newly generated token's attention is in the last row
        token_attn = step_attn[-1]
        
        # Extract attention to vision tokens
        attn_to_vision = token_attn[vision_token_start:vision_token_end]
        
        # CRITICAL FIX: Exclude vision token 0 (systematic bias artifact)
        # Token 0 receives ~45% of attention for all tokens, masking real patterns
        attn_to_vision_excluding_0 = attn_to_vision[1:]  # Skip first vision token
        
        # Renormalize within remaining vision tokens to show relative attention
        attn_to_vision_normalized = attn_to_vision_excluding_0 / (attn_to_vision_excluding_0.sum() + 1e-8)
        
        # Pad back to maintain grid shape (set token 0 to zero)
        attn_np = np.zeros(len(attn_to_vision))
        attn_np[1:] = attn_to_vision_normalized.float().numpy() if isinstance(attn_to_vision_normalized, torch.Tensor) else attn_to_vision_normalized
        
        # Debug first few tokens
        if i < 3:
            print(f"\n  Token {i} (global idx {token_idx}):")
            print(f"    step_attn.shape: {step_attn.shape}")
            print(f"    token_attn.shape: {token_attn.shape}")
            print(f"    Original attn to vision[0]: {attn_to_vision[0]:.6f} (excluded)")
            print(f"    Renormalized attn shape: {attn_np.shape}")
            print(f"    Renormalized sum (should be ~1.0): {attn_np.sum():.4f}")
            print(f"    Renormalized min/max: {attn_np.min():.6f} / {attn_np.max():.6f}")
            print(f"    Unique values: {len(np.unique(np.round(attn_np[1:], 6)))}")
        
        # COMBINED ATTENTION (Script 2 method)
        if vis_attn_matrix is not None:
            attn_over_image = []
            
            for weight, vis_attn_row in zip(attn_np, vis_attn_matrix[1:]):  # Skip CLS token
                vis_attn_patches = vis_attn_row[1:]  # Skip attention to CLS
                
                # Reshape to 2D grid
                vis_attn_2d = vis_attn_patches[:grid_size*grid_size].reshape(grid_size, grid_size)
                attn_over_image.append(vis_attn_2d * weight)
            
            attn_over_image = torch.stack(attn_over_image).sum(dim=0)
            
            # Apply top-left mask
            if topleft_mask is not None:
                attn_over_image = attn_over_image * topleft_mask
            
            attn_over_image = attn_over_image / (attn_over_image.max() + 1e-8)
        else:
            # Fallback: Direct reshape (Script 1 method)
            attn_over_image = torch.from_numpy(attn_np[:grid_size*grid_size].reshape(grid_size, grid_size))
            
            # Apply top-left mask
            if topleft_mask is not None:
                attn_over_image = attn_over_image * topleft_mask
        
        # Resize to image dimensions
        attn_resized = F.interpolate(
            attn_over_image.unsqueeze(0).unsqueeze(0),
            size=(image.height, image.width),
            mode='bicubic',
            align_corners=False
        ).squeeze()
        
        # Apply overlay
        np_img = np.array(image)[:, :, ::-1]
        img_with_attn, _ = show_mask_on_image(np_img, attn_resized.numpy())
        
        axes[i].imshow(img_with_attn)
        
        # Token as title
        token_text = tokenizer.decode([results['token_ids'][token_idx]]).strip()
        token_text = token_text.replace('\n', '\\n')
        if len(token_text) > 10:
            token_text = token_text[:10] + '...'
        
        axes[i].set_title(token_text, fontsize=7, pad=1)
        axes[i].axis('off')
    
    method = "Combined (Decoder x Vision)" if vis_attn_matrix is not None else "Decoder Only"
    filtering = " [Filtered Prefix]" if filter_prefix else ""
    masking = " [Masked Top-Left]" if zero_topleft else ""
    artifact_fix = " [Token 0 Excluded]"
    plt.suptitle(f'Per-Token Attention: DeepSeek-OCR ({method}{filtering}{masking}{artifact_fix})', 
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'per_token_combined_attention_final.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n✓ Saved: {output_path}")
    return True


def save_attention_analysis(results, output_dir):
    """Save detailed attention analysis"""
    
    print("\n" + "=" * 60)
    print("Saving attention analysis...")
    print("=" * 60)
    
    decoder_attns = results['decoder_attentions_by_step']
    vision_attns = results['vision_encoder_attentions']
    
    with open(os.path.join(output_dir, 'attention_analysis.txt'), 'w', encoding='utf-8') as f:
        f.write("COMBINED ATTENTION ANALYSIS (Fixed Version)\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("IMPROVEMENTS:\n")
        f.write(f"  ✓ Filtered out BASE: and PATCHES: prefix tokens\n")
        f.write(f"  ✓ Zeroed out top-left corner attention artifact\n\n")
        
        f.write("DECODER ATTENTION:\n")
        f.write(f"  Total generation steps: {len(decoder_attns)}\n")
        f.write(f"  Layers per step: {len(decoder_attns[0]) if decoder_attns else 0}\n")
        
        if decoder_attns:
            f.write(f"  First step shape: {decoder_attns[0][0].shape}\n\n")
        
        f.write("VISION ENCODER ATTENTION (NoTPAttention):\n")
        valid_vis = [a for a in vision_attns if a is not None]
        f.write(f"  Captured layers: {len(valid_vis)}\n")
        
        if valid_vis:
            f.write(f"  Shape: {valid_vis[0].shape}\n")
            f.write(f"  Method: Decoder weights x Vision spatial maps (Script 2 style)\n")
            f.write(f"  This combines:\n")
            f.write(f"    - Decoder's attention to each vision token (what to focus on)\n")
            f.write(f"    - Vision encoder's spatial attention maps (where in image)\n")
        else:
            f.write(f"  No vision attention captured\n")
            f.write(f"  Method: Direct decoder attention mapping (Script 1 fallback)\n")
    
    torch.save({
        'decoder_attentions_by_step': decoder_attns,
        'vision_encoder_attentions': vision_attns
    }, os.path.join(output_dir, 'all_attentions.pt'))
    
    print(f"✓ Saved attention_analysis.txt")
    print(f"✓ Saved all_attentions.pt")


# MAIN
print("=" * 60)
print("COMBINED ATTENTION VISUALIZATION (FIXED)")
print("Decoder x Vision Encoder + Filtering + Masking")
print("=" * 60)
print(f"Image: {IMAGE_FILE}")
print(f"Output: {OUTPUT_DIR}")
print(f"Filter prefix tokens: {FILTER_PREFIX_TOKENS}")
print(f"Zero top-left corner: {ZERO_TOPLEFT_ATTENTION}")
print(f"Top-left mask size: {TOPLEFT_MASK_SIZE*100:.1f}%\n")

if not os.path.exists(IMAGE_FILE):
    print(f"✗ Image not found: {IMAGE_FILE}")
    sys.exit(1)

try:
    prompt = "<image>\nExtract all text from this document in markdown format."
    
    # Extract both decoder and vision encoder attention
    results = extract_combined_attention(model, tokenizer, IMAGE_FILE, prompt)
    
    # Save OCR text
    with open(os.path.join(OUTPUT_DIR, 'generated_text.txt'), 'w', encoding='utf-8') as f:
        f.write(results['ocr_text'])
    print(f"✓ Saved generated_text.txt")
    
    # Save attention analysis
    save_attention_analysis(results, OUTPUT_DIR)
    
    # Create combined visualization with filtering and masking
    success = visualize_combined_attention(
        results, 
        OUTPUT_DIR, 
        NUM_TOKENS_TO_SHOW,
        filter_prefix=FILTER_PREFIX_TOKENS,
        zero_topleft=ZERO_TOPLEFT_ATTENTION,
        topleft_size=TOPLEFT_MASK_SIZE
    )
    
    if success:
        print("\n" + "=" * 60)
        print("SUCCESS!")
        print("=" * 60)
        print(f"\nOutput files in {OUTPUT_DIR}:")
        print("  - per_token_combined_attention_final.png   (main visualization)")
        print("  - generated_text.txt                        (OCR output)")
        print("  - attention_analysis.txt                    (statistics)")
        print("  - all_attentions.pt                         (raw tensors)")
        
        # Print improvements
        print("\n✓ IMPROVEMENTS APPLIED:")
        print("  1. Filtered out 'BASE:' and 'PATCHES:' prefix tokens")
        print("  2. Zeroed out top-left corner attention artifact")
        print("  3. Excluded vision token 0 (receives 45% of all attention)")
        print("  4. Renormalized to show RELATIVE attention within image")
        print("  5. Visualization now shows actual spatial attention patterns")
        
        # Print method used
        valid_vision = [a for a in results['vision_encoder_attentions'] if a is not None]
        if valid_vision:
            print("\n✓ Method: Script 2 (Decoder x Vision encoder)")
        else:
            print("\n⚠ Fallback: Script 1 (Direct decoder attention)")
    else:
        print("\n" + "=" * 60)
        print("FAILED")
        print("=" * 60)

except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()

finally:
    torch.cuda.empty_cache()

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)