"""
Run: python src/attention_all_layers.py
Output: outputs/deepseek-ocr/attention_visualizations_all_layers/
Description: Extract attention from ALL transformer layers by monkey-patching
"""

import torch
from transformers import AutoModel, AutoTokenizer
from PIL import Image
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2

# CONFIG
MODEL = "deepseek-ai/DeepSeek-OCR"
IMAGE_FILE = "../OmniDocBench/images/PPT_ch7_page_057.png"
OUTPUT_DIR = "../outputs/deepseek-ocr/attention_visualizations_all_layers"

os.environ["CUDA_VISIBLE_DEVICES"] = '0'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# LOAD MODEL WITHOUT FLASH ATTENTION
print("=" * 60)
print(f"Loading {MODEL}...")
print("=" * 60)
print("Loading WITHOUT Flash Attention to capture attention weights...")

tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

# Load model with eager attention (not flash attention)
model = AutoModel.from_pretrained(
    MODEL, 
    trust_remote_code=True, 
    torch_dtype=torch.bfloat16,
    attn_implementation="eager"  # Force eager attention instead of flash_attention_2
)
model = model.eval().cuda()
print("✓ Model loaded with eager attention\n")


def extract_all_layer_attention(model, image_path):
    """
    Extract attention from ALL transformer layers by monkey-patching.
    """
    image = Image.open(image_path).convert('RGB')
    all_layer_attentions = []
    
    # Get all CLIP transformer layers
    clip_layers = model.model.vision_model.transformer.layers
    num_layers = len(clip_layers)
    
    print(f"✓ Found {num_layers} transformer layers")
    print("✓ Monkey-patching ALL layers to capture attention\n")
    
    # Store original forwards for all layers
    original_forwards = []
    
    # Monkey-patch each layer
    for layer_idx, layer in enumerate(clip_layers):
        self_attn = layer.self_attn
        original_forward = self_attn.forward
        original_forwards.append(original_forward)
        
        # Create a closure to capture layer_idx
        def make_forward_with_capture(layer_num, orig_forward, attn_module):
            def forward_with_capture(hidden_states, attention_mask=None, **kwargs):
                """
                Custom forward that manually computes and captures attention weights.
                """
                # Get Q, K, V projections
                batch_size, seq_len, embed_dim = hidden_states.shape
                
                # Compute QKV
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
                
                # Compute attention weights
                scale = q.size(-1) ** -0.5
                attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
                
                if attention_mask is not None:
                    attn_weights = attn_weights + attention_mask
                
                # Softmax
                attn_probs = torch.nn.functional.softmax(attn_weights, dim=-1)
                
                # Save attention weights with layer index
                all_layer_attentions.append({
                    'layer': layer_num,
                    'attention': attn_probs.detach()
                })
                
                # Apply attention to values
                attn_output = torch.matmul(attn_probs, v)
                attn_output = attn_output.transpose(1, 2).contiguous()
                attn_output = attn_output.reshape(batch_size, seq_len, embed_dim)
                
                if hasattr(attn_module, 'out_proj'):
                    attn_output = attn_module.out_proj(attn_output)
                
                return attn_output
            
            return forward_with_capture
        
        # Replace forward method
        self_attn.forward = make_forward_with_capture(layer_idx, original_forward, self_attn)
    
    try:
        with torch.no_grad():
            print("✓ Running model.infer()...")
            
            prompt = "<image>\nExtract text."
            
            _ = model.infer(
                tokenizer,
                prompt=prompt,
                image_file=image_path,
                output_path=OUTPUT_DIR,
                base_size=1024,
                image_size=640,
                crop_mode=False,
                save_results=False,
                test_compress=False
            )
            
            print(f"✓ Model.infer() completed")
            print(f"✓ Captured attention from {len(all_layer_attentions)} layers\n")
    
    except Exception as e:
        print(f"✗ Error during inference: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Restore original forwards
        for layer_idx, layer in enumerate(clip_layers):
            layer.self_attn.forward = original_forwards[layer_idx]
    
    if not all_layer_attentions:
        print("\n✗ No attention captured!")
        return None, image
    
    # Sort by layer index to ensure correct order
    all_layer_attentions.sort(key=lambda x: x['layer'])
    
    return all_layer_attentions, image


def visualize_layer_attention(attention, image, layer_idx, output_base_path):
    """Visualize attention for a single layer"""
    if attention is None:
        return
    
    # Convert to numpy
    if isinstance(attention, torch.Tensor):
        attention = attention.cpu().float().numpy()
    
    # Handle batch dimension
    if attention.ndim == 4:
        attention = attention[0]
    
    num_heads, seq_len, _ = attention.shape
    img_array = np.array(image)
    
    # Average across heads
    avg_attention = attention.mean(axis=0)
    cls_to_patches = avg_attention[0, 1:]
    
    # Reshape to 2D grid
    grid_size = int(np.sqrt(len(cls_to_patches)))
    
    if grid_size ** 2 != len(cls_to_patches):
        cls_to_patches = cls_to_patches[:grid_size**2]
    
    attention_2d = cls_to_patches.reshape(grid_size, grid_size)
    
    # Resize to image dimensions
    attention_resized = cv2.resize(
        attention_2d,
        (img_array.shape[1], img_array.shape[0]),
        interpolation=cv2.INTER_CUBIC
    )
    
    # Normalize
    attention_resized = (attention_resized - attention_resized.min()) / \
                       (attention_resized.max() - attention_resized.min() + 1e-8)
    
    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    axes[0].imshow(image)
    axes[0].set_title('Original Document', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    im = axes[1].imshow(attention_resized, cmap='jet', interpolation='bilinear')
    axes[1].set_title(f'Layer {layer_idx} Attention\n(Averaged across heads)', 
                     fontsize=14, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    
    axes[2].imshow(image)
    axes[2].imshow(attention_resized, cmap='jet', alpha=0.5, interpolation='bilinear')
    axes[2].set_title('Attention Overlay', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    output_path = f"{output_base_path}_layer{layer_idx:02d}_avg.png"
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    
    # Individual heads for this layer
    heads_to_show = [0, 4, 8, 12] if num_heads >= 13 else list(range(min(4, num_heads)))
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.flatten()
    
    for idx, head_idx in enumerate(heads_to_show):
        if head_idx >= num_heads:
            axes[idx].axis('off')
            continue
            
        head_attention = attention[head_idx, 0, 1:]
        head_attention = head_attention[:grid_size**2]
        head_2d = head_attention.reshape(grid_size, grid_size)
        
        head_resized = cv2.resize(
            head_2d,
            (img_array.shape[1], img_array.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )
        
        head_resized = (head_resized - head_resized.min()) / \
                       (head_resized.max() - head_resized.min() + 1e-8)
        
        axes[idx].imshow(image)
        axes[idx].imshow(head_resized, cmap='jet', alpha=0.5, interpolation='bilinear')
        axes[idx].set_title(f'Head {head_idx}', fontsize=12, fontweight='bold')
        axes[idx].axis('off')
    
    plt.suptitle(f'Layer {layer_idx} - Individual Attention Heads', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    heads_path = f"{output_base_path}_layer{layer_idx:02d}_heads.png"
    plt.savefig(heads_path, dpi=200, bbox_inches='tight')
    plt.close()


def create_layer_comparison(all_attentions, image, output_path):
    """Create a grid showing attention from all layers"""
    num_layers = len(all_attentions)
    
    # Create grid (e.g., 4x6 for 24 layers)
    cols = 6
    rows = (num_layers + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
    axes = axes.flatten() if num_layers > 1 else [axes]
    
    img_array = np.array(image)
    
    for idx, attn_dict in enumerate(all_attentions):
        attention = attn_dict['attention']
        layer_idx = attn_dict['layer']
        
        # Convert to numpy
        if isinstance(attention, torch.Tensor):
            attention = attention.cpu().float().numpy()
        
        if attention.ndim == 4:
            attention = attention[0]
        
        # Average across heads
        avg_attention = attention.mean(axis=0)
        cls_to_patches = avg_attention[0, 1:]
        
        grid_size = int(np.sqrt(len(cls_to_patches)))
        if grid_size ** 2 != len(cls_to_patches):
            cls_to_patches = cls_to_patches[:grid_size**2]
        
        attention_2d = cls_to_patches.reshape(grid_size, grid_size)
        attention_resized = cv2.resize(
            attention_2d,
            (img_array.shape[1], img_array.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )
        
        attention_resized = (attention_resized - attention_resized.min()) / \
                           (attention_resized.max() - attention_resized.min() + 1e-8)
        
        axes[idx].imshow(image)
        axes[idx].imshow(attention_resized, cmap='jet', alpha=0.5, interpolation='bilinear')
        axes[idx].set_title(f'Layer {layer_idx}', fontsize=10, fontweight='bold')
        axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(num_layers, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Attention Across All Layers', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved layer comparison: {output_path}")


# MAIN
print("=" * 60)
print("EXTRACTING ATTENTION FROM ALL LAYERS")
print("=" * 60)
print(f"Image: {IMAGE_FILE}\n")

if not os.path.exists(IMAGE_FILE):
    print(f"✗ Image not found: {IMAGE_FILE}")
else:
    try:
        all_attentions, image = extract_all_layer_attention(model, IMAGE_FILE)
        
        if all_attentions is not None:
            image_basename = os.path.splitext(os.path.basename(IMAGE_FILE))[0]
            output_base = os.path.join(OUTPUT_DIR, image_basename)
            
            print("=" * 60)
            print("CREATING VISUALIZATIONS")
            print("=" * 60)
            
            # Visualize each layer individually
            for attn_dict in all_attentions:
                layer_idx = attn_dict['layer']
                attention = attn_dict['attention']
                visualize_layer_attention(attention, image, layer_idx, output_base)
                print(f"✓ Saved layer {layer_idx} visualizations")
            
            # Create comparison grid
            comparison_path = os.path.join(OUTPUT_DIR, f"{image_basename}_all_layers_comparison.png")
            create_layer_comparison(all_attentions, image, comparison_path)
            
            print("\n" + "=" * 60)
            print("SUCCESS!")
            print("=" * 60)
            print(f"Total layers processed: {len(all_attentions)}")
            print(f"Output directory: {OUTPUT_DIR}")
            print(f"\nFiles created:")
            print(f"  - {image_basename}_layer00_avg.png through layer{len(all_attentions)-1:02d}_avg.png")
            print(f"  - {image_basename}_layer00_heads.png through layer{len(all_attentions)-1:02d}_heads.png")
            print(f"  - {image_basename}_all_layers_comparison.png")
        else:
            print("\n" + "=" * 60)
            print("FAILED")
            print("=" * 60)
    
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        torch.cuda.empty_cache()

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)