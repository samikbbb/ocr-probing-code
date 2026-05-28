"""
Run: python src/deepseek_raw_attention.py
Output: outputs/deepseek-ocr/deepseek_ocr_results_for_attention/ + outputs/deepseek-ocr/deepseek_ocr_attention/
Description: Batch process ALL OmniDocBench images with raw attention capture (resume support)
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import os
import sys
from io import StringIO
from transformers import AutoModel, AutoTokenizer
from typing import List, Tuple
from tqdm import tqdm


# ============================================================================
# CONFIG
# ============================================================================

MODEL = "deepseek-ai/DeepSeek-OCR"
IMAGES_DIR = "../OmniDocBench/images"
OUTPUT_DIR = "../outputs/deepseek-ocr/deepseek_ocr_results_for_attention"  # For .md files
ATTENTION_DIR = "../outputs/deepseek-ocr/deepseek_ocr_attention"            # For attention data

# Model parameters
BASE_SIZE = 1024
IMAGE_SIZE = 640
CROP_MODE = True
PATCH_SIZE = 16
DOWNSAMPLE_RATIO = 4

os.environ["CUDA_VISIBLE_DEVICES"] = '0'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(ATTENTION_DIR, exist_ok=True)


# ============================================================================
# VISION TOKEN LAYOUT
# ============================================================================

def get_vision_token_info():
    """
    Grid: 16x16 patches
    Layout: 16 rows × (16 patches + 1 newline) + 1 separator = 273 tokens
    """
    grid_h = grid_w = (BASE_SIZE // PATCH_SIZE) // DOWNSAMPLE_RATIO  # 16
    tokens_per_row = grid_w + 1  # 17
    total_tokens = grid_h * tokens_per_row + 1  # 273
    return grid_h, grid_w, total_tokens


def build_attention_map(vision_attention, image_height, image_width):
    """Convert vision token attention to spatial map, skipping newlines."""
    grid_h, grid_w, _ = get_vision_token_info()
    tokens_per_row = grid_w + 1

    attn_grid = np.zeros((grid_h, grid_w))

    for row in range(grid_h):
        for col in range(grid_w):
            token_idx = row * tokens_per_row + col
            if token_idx < len(vision_attention):
                attn_grid[row, col] = vision_attention[token_idx]

    attn_grid = torch.from_numpy(attn_grid).float()
    attn_resized = F.interpolate(
        attn_grid.unsqueeze(0).unsqueeze(0),
        size=(image_height, image_width),
        mode='bicubic',
        align_corners=False
    ).squeeze().numpy()

    return attn_resized


# ============================================================================
# ATTENTION CAPTURE
# ============================================================================

class AttentionCapture:
    """Capture raw attention weights during forward pass."""

    def __init__(self):
        self.step_attentions = []
        self.all_steps = []

    def clear_step(self):
        self.step_attentions = []

    def add_layer_attention(self, attn: torch.Tensor):
        self.step_attentions.append(attn.float().detach().cpu())

    def save_step(self):
        if self.step_attentions:
            self.all_steps.append(self.step_attentions.copy())
            self.step_attentions = []

    def reset(self):
        """Reset for new sample."""
        self.step_attentions = []
        self.all_steps = []


def create_hook(capture: AttentionCapture, layer_idx: int, num_layers: int, original_forward):
    """Create a hook that captures attention from LlamaAttention."""

    def hooked_forward(
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position=None,
        position_embeddings=None,
        **kwargs
    ):
        if layer_idx == 0:
            capture.clear_step()

        output = original_forward(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=True,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs
        )

        if isinstance(output, tuple) and len(output) >= 2:
            attn_weights = output[1]
            if attn_weights is not None and isinstance(attn_weights, torch.Tensor):
                capture.add_layer_attention(attn_weights)

        if layer_idx == num_layers - 1:
            capture.save_step()

        return output

    return hooked_forward


# ============================================================================
# OUTPUT PARSING
# ============================================================================

def detect_repetition(text: str, window_size: int = 100, threshold: float = 0.7) -> int:
    """
    Detect where text starts repeating heavily.
    Returns the character position where repetition starts, or -1 if no repetition.
    """
    lines = text.split('\n')
    if len(lines) < 20:
        return -1

    line_counts = {}
    for i, line in enumerate(lines):
        line_stripped = line.strip()
        if not line_stripped or len(line_stripped) < 5:
            continue
        if line_stripped not in line_counts:
            line_counts[line_stripped] = []
        line_counts[line_stripped].append(i)

    for line, positions in line_counts.items():
        if len(positions) > 10:
            positions.sort()
            if len(positions) > 15:
                cutoff_line = positions[5]
                char_pos = len('\n'.join(lines[:cutoff_line]))
                return char_pos

    return -1


def truncate_repetitive_text(text: str, max_lines: int = 1000) -> Tuple[str, bool]:
    """
    Truncate text if it's repetitive or too long.
    Returns (truncated_text, was_truncated)
    """
    cutoff_pos = detect_repetition(text)
    if cutoff_pos > 0:
        return text[:cutoff_pos], True

    lines = text.split('\n')
    if len(lines) > max_lines:
        return '\n'.join(lines[:max_lines]), True

    return text, False


def parse_model_output(raw_output: str) -> Tuple[str, List[str], bool]:
    """
    Parse model output to separate debug info from actual OCR text.

    Returns:
        ocr_text: The actual OCR output text
        debug_lines: List of debug lines
        was_truncated: Whether output was truncated due to repetition
    """
    lines = raw_output.split('\n')

    ocr_lines = []
    debug_lines = []
    in_ocr = False

    for line in lines:
        stripped = line.strip()

        if not stripped and not in_ocr:
            continue

        is_debug = (
            stripped.startswith('BASE:') or
            stripped.startswith('PATCHES:') or
            stripped == 'NO PATCHES' or
            stripped.startswith('=====') or
            'torch.Size' in stripped or
            'save results' in stripped.lower()
        )

        if is_debug:
            if stripped and stripped != '=====' and 'save' not in stripped.lower():
                debug_lines.append(stripped)
            continue

        if stripped:
            in_ocr = True

        if in_ocr:
            ocr_lines.append(line.rstrip())

    while ocr_lines and not ocr_lines[-1].strip():
        ocr_lines.pop()

    ocr_text = '\n'.join(ocr_lines)
    ocr_text, was_truncated = truncate_repetitive_text(ocr_text)

    return ocr_text, debug_lines, was_truncated


def filter_newline_tokens(token_ids: List[int], tokenizer) -> Tuple[List[int], List[int]]:
    """
    Filter out \\n\\n tokens from the token list.

    Returns:
        filtered_token_ids: Token IDs without \\n\\n tokens
        kept_indices: Original indices of kept tokens
    """
    double_newline_token = tokenizer.encode('\n\n', add_special_tokens=False)

    filtered_ids = []
    kept_indices = []

    for i, token_id in enumerate(token_ids):
        token_text = tokenizer.decode([token_id])
        if token_text == '\n\n' or token_id in double_newline_token:
            continue
        filtered_ids.append(token_id)
        kept_indices.append(i)

    return filtered_ids, kept_indices


# ============================================================================
# ATTENTION ANALYSIS
# ============================================================================

def analyze_token_alignment(capture: AttentionCapture, prompt_token_ids: List[int],
                             debug_token_count: int, num_vision_tokens: int):
    """Analyze and determine correct token alignment."""

    if not capture.all_steps:
        return None

    step0 = capture.all_steps[0]
    if not step0:
        return None

    first_attn = step0[0]
    if first_attn.ndim != 4:
        return None

    prompt_token_count = len(prompt_token_ids)

    bos_count = 1
    prompt_start = bos_count
    prompt_end = prompt_start + prompt_token_count
    vision_start = prompt_end
    vision_end = vision_start + num_vision_tokens
    debug_start = vision_end
    debug_end = debug_start + debug_token_count
    ocr_start = debug_end
    steps_to_skip = debug_token_count

    return {
        'bos_count': bos_count,
        'prompt_start': prompt_start,
        'prompt_end': prompt_end,
        'vision_start': vision_start,
        'vision_end': vision_end,
        'debug_start': debug_start,
        'debug_end': debug_end,
        'ocr_start': ocr_start,
        'steps_to_skip': steps_to_skip,
        'seq_len': first_attn.shape[-1],
    }


def aggregate_vision_attention(capture: AttentionCapture, alignment_info: dict) -> List[np.ndarray]:
    """Extract vision attention for each OCR token generation step."""

    vision_start = alignment_info['vision_start']
    vision_end = alignment_info['vision_end']
    steps_to_skip = alignment_info['steps_to_skip']

    vision_attns = []
    grid_h, grid_w, total_vision_tokens = get_vision_token_info()
    tokens_per_row = grid_w + 1

    for step_idx, step in enumerate(capture.all_steps):
        if step_idx < steps_to_skip:
            continue

        if not step:
            continue

        # Average across layers and heads
        stacked = torch.stack(step)
        averaged = stacked.mean(dim=(0, 1, 2))

        # Last query token's attention
        last_token_attn = averaged[-1].clone()

        # Zero out non-vision positions
        last_token_attn[:vision_start] = 0
        last_token_attn[vision_end:] = 0

        vision_attn = last_token_attn[vision_start:vision_end].numpy()

        # Zero out newline and separator tokens
        for row in range(grid_h):
            newline_idx = (row + 1) * tokens_per_row - 1
            if newline_idx < len(vision_attn):
                vision_attn[newline_idx] = 0
        if len(vision_attn) > 0:
            vision_attn[-1] = 0

        # Renormalize
        vision_sum = vision_attn.sum()
        if vision_sum > 1e-8:
            vision_attn = vision_attn / vision_sum

        vision_attns.append(vision_attn)

    return vision_attns


def compute_aggregated_attention(vision_attns: List[np.ndarray],
                                  image_height: int, image_width: int) -> np.ndarray:
    """Compute aggregated attention map across all tokens."""

    if not vision_attns:
        return None

    all_attns = np.stack(vision_attns)
    aggregated = all_attns.sum(axis=0)
    spatial_map = build_attention_map(aggregated, image_height, image_width)

    return spatial_map


# ============================================================================
# SAVE DATA
# ============================================================================

def save_attention_data(img_filename: str, ocr_text: str, ocr_token_ids: List[int],
                        filtered_token_ids: List[int], kept_indices: List[int],
                        prompt_token_ids: List[int], debug_token_count: int,
                        alignment_info: dict, vision_attns: List[np.ndarray],
                        aggregated_map: np.ndarray, was_truncated: bool):
    """Save raw attention data to npz file."""

    base_name = os.path.splitext(img_filename)[0]
    npz_path = os.path.join(ATTENTION_DIR, base_name + '_attention.npz')
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)

    save_dict = {
        'image_filename': img_filename,
        'ocr_text': ocr_text,
        'original_token_ids': np.array(ocr_token_ids),
        'filtered_token_ids': np.array(filtered_token_ids),
        'kept_indices': np.array(kept_indices),
        'prompt_token_ids': np.array(prompt_token_ids),
        'debug_token_count': debug_token_count,
        'was_truncated': was_truncated,
    }

    if alignment_info:
        for key, value in alignment_info.items():
            save_dict[key] = value

    save_dict['num_vision_attns'] = len(vision_attns)
    for i, va in enumerate(vision_attns):
        save_dict[f'vision_attn_{i}'] = va

    if aggregated_map is not None:
        save_dict['aggregated_attention_map'] = aggregated_map

    np.savez_compressed(npz_path, **save_dict)


# ============================================================================
# MAIN PROCESSING
# ============================================================================

def process_image(model, tokenizer, capture, img_filename, img_path, prompt):
    """
    Process a single image with attention capture.
    Returns (ocr_text, success, was_truncated)
    """

    capture.reset()

    image = Image.open(img_path).convert('RGB')
    prompt_token_ids = tokenizer.encode(prompt, add_special_tokens=False)

    old_stdout = sys.stdout
    sys.stdout = captured_output = StringIO()

    try:
        model.infer(
            tokenizer,
            prompt=prompt,
            image_file=img_path,
            output_path=OUTPUT_DIR,
            base_size=BASE_SIZE,
            image_size=IMAGE_SIZE,
            crop_mode=CROP_MODE,
            save_results=False,
            test_compress=False
        )
    finally:
        sys.stdout = old_stdout

    full_output = captured_output.getvalue()
    ocr_text, debug_lines, was_truncated = parse_model_output(full_output)

    if not ocr_text:
        return None, False, False

    ocr_token_ids = tokenizer.encode(ocr_text, add_special_tokens=False)
    debug_text = '\n'.join(debug_lines)
    debug_token_ids = tokenizer.encode(debug_text, add_special_tokens=False) if debug_text else []
    debug_token_count = len(debug_token_ids)

    filtered_token_ids, kept_indices = filter_newline_tokens(ocr_token_ids, tokenizer)

    grid_h, grid_w, num_vision_tokens = get_vision_token_info()

    alignment_info = analyze_token_alignment(capture, prompt_token_ids, debug_token_count, num_vision_tokens)

    if alignment_info:
        vision_attns = aggregate_vision_attention(capture, alignment_info)

        if len(vision_attns) != len(filtered_token_ids):
            filtered_vision_attns = [vision_attns[i] for i in kept_indices if i < len(vision_attns)]
        else:
            filtered_vision_attns = vision_attns

        aggregated_map = compute_aggregated_attention(
            filtered_vision_attns, image.height, image.width
        )

        save_attention_data(
            img_filename, ocr_text, ocr_token_ids, filtered_token_ids, kept_indices,
            prompt_token_ids, debug_token_count, alignment_info, filtered_vision_attns,
            aggregated_map, was_truncated
        )

    return ocr_text, True, was_truncated


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("SYSTEM CHECK")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # LOAD MODEL
    print("\n" + "=" * 60)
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
    print("✓ Model loaded on GPU")

    # SETUP ATTENTION CAPTURE
    print("\nSetting up attention capture hooks...")
    capture = AttentionCapture()
    decoder_layers = model.model.layers
    num_layers = len(decoder_layers)
    original_forwards = []

    for layer_idx, layer in enumerate(decoder_layers):
        orig_fn = layer.self_attn.forward
        original_forwards.append(orig_fn)
        layer.self_attn.forward = create_hook(capture, layer_idx, num_layers, orig_fn)
    print(f"✓ Patched {num_layers} decoder layers")

    # DISCOVER ALL IMAGES
    print("\n" + "=" * 60)
    print("Discovering all images in dataset...")
    print("=" * 60)

    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
    image_paths = sorted([
        f for f in os.listdir(IMAGES_DIR)
        if os.path.splitext(f)[1].lower() in valid_exts
    ])
    print(f"Found {len(image_paths)} images to process")

    # INFERENCE ON ALL IMAGES
    print("\n" + "=" * 60)
    print("Starting inference on full dataset...")
    print("=" * 60)

    successful = 0
    failed = 0
    skipped = 0
    truncated = 0

    prompt = "<image>\nExtract all text from this document in markdown format."

    for img_filename in tqdm(image_paths, desc="Processing images"):
        base_name = os.path.splitext(img_filename)[0]
        output_path = os.path.join(OUTPUT_DIR, base_name + '.md')
        attention_path = os.path.join(ATTENTION_DIR, base_name + '_attention.npz')

        # Resume: skip if both outputs already exist
        if os.path.exists(output_path) and os.path.exists(attention_path):
            skipped += 1
            continue

        img_path = os.path.join(IMAGES_DIR, img_filename)

        if not os.path.exists(img_path):
            tqdm.write(f"\n⚠ Warning: Image not found: {img_path}")
            failed += 1
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write("[ERROR: Image file not found]")
            continue

        try:
            ocr_text, success, was_truncated = process_image(
                model, tokenizer, capture, img_filename, img_path, prompt
            )

            if not success or not ocr_text:
                ocr_text = "[ERROR: Could not extract OCR text from model output]"
                failed += 1
            else:
                successful += 1
                if was_truncated:
                    truncated += 1

            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(ocr_text)

            torch.cuda.empty_cache()

        except Exception as e:
            tqdm.write(f"\n✗ Error processing {img_filename}: {e}")
            failed += 1
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(f"[ERROR: {str(e)}]")
            continue

    # RESTORE ORIGINAL FORWARDS
    print("\nRestoring original model forwards...")
    for i, layer in enumerate(decoder_layers):
        layer.self_attn.forward = original_forwards[i]

    # SUMMARY
    print("\n" + "=" * 60)
    print("INFERENCE COMPLETE")
    print("=" * 60)
    print(f"Successfully processed: {successful}")
    print(f"Failed:                 {failed}")
    print(f"Skipped (exists):       {skipped}")
    print(f"Truncated (repetition): {truncated}")
    print(f"Total images:           {len(image_paths)}")
    print(f"\nOCR results saved to:   {OUTPUT_DIR}")
    print(f"Attention data saved to: {ATTENTION_DIR}")

    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()