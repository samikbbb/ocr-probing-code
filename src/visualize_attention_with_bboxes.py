#!/usr/bin/env python3
"""
Attention Visualization with Bounding Boxes and Component Analysis

Target outputs:
1. Per-layer attention heatmaps (no bounding boxes)
2. Aggregated attention heatmap with bounding boxes
3. Table with average % of attention spent per document component (and wasted attention)

Usage:
    python visualize_attention_with_bboxes.py
"""

import subprocess
import sys


def check_and_install_dependencies():
    """Check for required packages and install missing ones with correct versions."""

    # ------------------------------------------------------------------
    # FIX NUMPY FIRST — system torch/matplotlib/pandas are compiled
    # against NumPy 1.x and crash on import if NumPy 2.x is present.
    # We must downgrade before importing anything else.
    # ------------------------------------------------------------------
    try:
        import numpy as _np
        _major = int(_np.__version__.split('.')[0])
        if _major >= 2:
            print(f"  numpy {_np.__version__} found — downgrading to numpy<2 "
                  f"(required by system torch/matplotlib)…")
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install', 'numpy<2'],
                stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
            )
            print("  numpy downgraded — please re-run the script.")
            sys.exit(0)
    except ImportError:
        subprocess.check_call(
            [sys.executable, '-m', 'pip', 'install', 'numpy<2'],
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        print("  numpy installed — please re-run the script.")
        sys.exit(0)

    # Packages that need specific versions for compatibility
    versioned_packages = [
        ('transformers', 'transformers==4.45.0'),
        ('tokenizers', 'tokenizers==0.20.0'),
    ]

    # Packages that can use any recent version
    required_packages = {
        'torch': 'torch',
        'matplotlib': 'matplotlib',
        'cv2': 'opencv-python',
        'PIL': 'Pillow',
        'pandas': 'pandas',
        'einops': 'einops',
        'easydict': 'easydict',
        'addict': 'addict',
        'requests': 'requests',
    }

    missing_packages = []

    # Check non-versioned packages
    for import_name, pip_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing_packages.append(pip_name)

    # Check versioned packages
    for import_name, pip_spec in versioned_packages:
        try:
            mod = __import__(import_name)
            if not hasattr(mod, '__version__'):
                continue
            ver = mod.__version__
            required = pip_spec.split('==')[1] if '==' in pip_spec else None
            if required and ver != required:
                print(f"  {import_name} {ver} found, need {required}")
                missing_packages.append(pip_spec)
        except ImportError:
            missing_packages.append(pip_spec)

    if missing_packages:
        print(f"Installing dependencies: {', '.join(missing_packages)}")
        for package in missing_packages:
            try:
                subprocess.check_call(
                    [sys.executable, '-m', 'pip', 'install', package],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.STDOUT
                )
                print(f"  Installed {package}")
            except subprocess.CalledProcessError as e:
                print(f"  Failed to install {package}: {e}")
                sys.exit(1)
        print("All dependencies installed successfully.\n")
    else:
        print("All dependencies are already installed.\n")


# Check and install dependencies before importing
check_and_install_dependencies()

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cv2
import json
import os
from PIL import Image, ImageOps
from collections import defaultdict
from transformers import AutoModel, AutoTokenizer
import pandas as pd

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    "model_name": "deepseek-ai/DeepSeek-OCR",
    "ground_truth_json": "../OmniDocBench/OmniDocBench.json",
    "images_dir": "../OmniDocBench/images",
    "output_dir": "./attention_bbox_results",
    "num_samples": 0,  # 0 = process ALL images in OmniDocBench
    "full_viz_limit": 10,  # Save full visualization PNGs for first N images only
    "device": "cuda",
    "aggregation_method": "mean",  # "mean", "max", or "sum" for combining layers
    "blur_sigma": 0,  # Gaussian blur sigma for attention heatmap (0 = no blur)
    "cell_subdivision": 16,  # High subdivision → subcells ≈ few px, threshold barely matters
    "n_sink_tokens": 2,  # Number of initial patch tokens to zero out as attention sinks
}

os.makedirs(CONFIG["output_dir"], exist_ok=True)

# Category colors for visualization
CATEGORY_COLORS = {
    'text_block': '#2ECC71',       # Green
    'title': '#E74C3C',            # Red
    'table': '#3498DB',            # Blue
    'figure': '#F1C40F',           # Yellow
    'equation_isolated': '#9B59B6', # Purple
    'equation_inline': '#1ABC9C',   # Teal
    'code_txt': '#E67E22',         # Orange
    'list': '#8E44AD',             # Dark Purple
    'footnote': '#16A085',         # Dark Teal
    'header': '#F39C12',           # Gold
    'footer': '#95A5A6',           # Gray
    'abandon': '#7F8C8D',          # Dark Gray
    'unknown': '#BDC3C7',          # Light Gray
}


# =============================================================================
# GROUND TRUTH LOADER
# =============================================================================
class GroundTruthLoader:
    """Loads and indexes OmniDocBench ground truth annotations."""

    def __init__(self, json_path):
        if not os.path.exists(json_path):
            raise FileNotFoundError(
                f"Ground truth file not found: {json_path}\n"
                f"Please ensure OmniDocBench.json is available at the specified path.\n"
                f"You can download OmniDocBench from: https://github.com/opendatalab/OmniDocBench"
            )
        self.data = self._load_json(json_path)
        self.index = self._build_index()
        print(f"Loaded ground truth for {len(self.index)} images")

    def _load_json(self, path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in ground truth file: {e}")

    def _build_index(self):
        """Index by image filename for fast lookup."""
        index = {}
        for sample in self.data:
            image_path = sample['page_info']['image_path']
            filename = os.path.basename(image_path)
            index[filename] = {
                'page_info': sample['page_info'],
                'layout_dets': sample.get('layout_dets', [])
            }
        return index

    def get_regions(self, image_filename):
        """Get all labeled regions for an image."""
        filename = os.path.basename(image_filename)
        if filename not in self.index:
            return []

        regions = []
        for det in self.index[filename]['layout_dets']:
            if 'poly' not in det:
                continue

            # Convert polygon to bounding box
            poly = det['poly']
            xs = [poly[i] for i in range(0, 8, 2)]
            ys = [poly[i] for i in range(1, 8, 2)]
            bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))

            regions.append({
                'category': det.get('category_type', 'unknown'),
                'bbox': bbox,
                'poly': poly,
            })

        return regions

    def get_sample_images(self, n_samples, images_dir):
        """Get a list of sample image paths that have ground truth.

        Args:
            n_samples: Max images to return.  0 means return ALL.
            images_dir: Directory containing the image files.
        """
        samples = []
        for filename in self.index.keys():
            image_path = os.path.join(images_dir, filename)
            if os.path.exists(image_path):
                samples.append(image_path)
                if n_samples > 0 and len(samples) >= n_samples:
                    break
        return samples


# =============================================================================
# ATTENTION EXTRACTOR (ALL LAYERS)
# =============================================================================
class AttentionExtractor:
    """Extracts attention from ALL layers of the vision encoder."""

    def __init__(self, model_name, device="cuda"):
        print(f"Loading model: {model_name}")
        print("  (This may take a while on first run as the model is downloaded...)")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load tokenizer for {model_name}.\n"
                f"Error: {e}\n"
                f"Make sure you have internet access and the model name is correct."
            )

        try:
            self.model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager"  # Required to capture attention weights
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model {model_name}.\n"
                f"Error: {e}\n"
                f"Make sure you have sufficient disk space and memory.\n"
                f"For GPU support, ensure CUDA is properly installed."
            )

        self.model = self.model.eval().to(device)

        self.device = device
        self.num_layers = len(self.model.model.vision_model.transformer.layers)
        print(f"Model loaded successfully ({self.num_layers} vision transformer layers)")

    def extract_all_layers_attention(self, image_path):
        """
        Extract attention weights from ALL layers of the vision encoder.

        Calls the deepencoder (SAM → CLIP vision model) directly rather than
        going through model.infer() → model.generate(), which would drag in
        the full text-generation pipeline.  Image preprocessing mirrors
        infer(crop_mode=False, image_size=640).

        Returns:
            layer_attentions: dict mapping layer_idx -> numpy array [num_heads, seq_len, seq_len]
            image: PIL Image
        """
        image = Image.open(image_path).convert('RGB')

        # Storage for attention from each layer
        layer_attentions = {}
        original_forwards = {}

        vision_layers = self.model.model.vision_model.transformer.layers

        def make_capture_forward(layer_idx, attn_module, orig_forward):
            """Create a capture forward function for a specific layer."""
            def capture_forward(hidden_states, attention_mask=None, **kwargs):
                batch_size, seq_len, embed_dim = hidden_states.shape

                # Handle different QKV projection formats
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

                # Compute attention: softmax(Q @ K^T / sqrt(d_k))
                scale = q.size(-1) ** -0.5
                attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
                if attention_mask is not None:
                    attn_weights = attn_weights + attention_mask
                attn_probs = torch.nn.functional.softmax(attn_weights, dim=-1)

                # Capture attention for this layer
                layer_attentions[layer_idx] = attn_probs.detach().cpu()

                # Continue with normal forward
                attn_output = torch.matmul(attn_probs, v)
                attn_output = attn_output.transpose(1, 2).contiguous()
                attn_output = attn_output.reshape(batch_size, seq_len, embed_dim)
                if hasattr(attn_module, 'out_proj'):
                    attn_output = attn_module.out_proj(attn_output)
                return attn_output

            return capture_forward

        # Monkey-patch ALL layers
        for layer_idx, layer in enumerate(vision_layers):
            attn_module = layer.self_attn
            original_forwards[layer_idx] = attn_module.forward
            attn_module.forward = make_capture_forward(layer_idx, attn_module, original_forwards[layer_idx])

        # Drive the deepencoder (SAM → CLIP vision model) directly instead
        # of going through model.infer() → model.generate(), which drags in
        # the full text-generation pipeline and its dependencies.
        #
        # Preprocessing mirrors infer(crop_mode=False, image_size=640):
        #   1. Resize to 640×640
        #   2. Pad to square (no-op after resize)
        #   3. ToTensor → Normalize(mean=0.5, std=0.5) → bfloat16
        image_size = 640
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
            .to(self.device)
        )

        try:
            with torch.no_grad():
                sam_features = self.model.model.sam_model(pixel_values)
                _ = self.model.model.vision_model(pixel_values, sam_features)
        finally:
            # Restore ALL original forwards
            for layer_idx, layer in enumerate(vision_layers):
                layer.self_attn.forward = original_forwards[layer_idx]

        if not layer_attentions:
            return None, image

        # Convert to numpy and remove batch dimension
        for layer_idx in layer_attentions:
            attn = layer_attentions[layer_idx].float().numpy()
            if attn.ndim == 4:
                attn = attn[0]  # Remove batch dimension
            layer_attentions[layer_idx] = attn

        return layer_attentions, image

    def aggregate_attention(self, layer_attentions, method="mean"):
        """
        Aggregate attention from all layers into a single attention map.

        Args:
            layer_attentions: dict mapping layer_idx -> attention array
            method: "mean", "max", or "sum"

        Returns:
            aggregated attention array [num_heads, seq_len, seq_len]
        """
        if not layer_attentions:
            return None

        # Stack all layer attentions: [num_layers, num_heads, seq_len, seq_len]
        stacked = np.stack([layer_attentions[i] for i in sorted(layer_attentions.keys())], axis=0)

        if method == "mean":
            return stacked.mean(axis=0)
        elif method == "max":
            return stacked.max(axis=0)
        elif method == "sum":
            return stacked.sum(axis=0)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

    def zero_sink_token_attention(self, attention, n_sink_tokens=None,
                                   regions=None, image_size=None):
        """
        Zero out attention to sink tokens and renormalize.

        Attention sinks (Xiao et al., ICLR 2024) cause initial tokens to
        receive disproportionate attention regardless of semantic content.
        We always zero these tokens and renormalize the remaining attention
        so each row recovers its original sum, undoing the softmax
        compression caused by sink competition (VAR, Kang et al., ICLR 2025).

        Args:
            attention: numpy array [num_heads, seq_len, seq_len]
            n_sink_tokens: number of initial patch tokens to consider as
                           sinks. Uses CONFIG["n_sink_tokens"] if None.
            regions: unused, kept for call-site compatibility.
            image_size: unused, kept for call-site compatibility.

        Returns:
            attention with sink token columns zeroed and rows renormalized
            to their original sums
        """
        if n_sink_tokens is None:
            n_sink_tokens = CONFIG.get("n_sink_tokens", 2)

        zeroed = attention.copy()
        seq_len = zeroed.shape[-1]
        num_patches = seq_len - 1  # exclude CLS token at index 0
        grid_size = int(np.sqrt(num_patches))

        # Candidate sink indices (1-based; index 0 is CLS)
        # Always zero sink tokens — they receive inflated attention regardless
        # of spatial content (Xiao et al., ICLR 2024).
        sink_indices = list(range(1, min(1 + n_sink_tokens, seq_len)))

        if not sink_indices:
            return zeroed

        # Preserve original row sums for renormalization
        orig_row_sums = zeroed.sum(axis=-1, keepdims=True)

        # Zero the sink columns
        for idx in sink_indices:
            zeroed[:, :, idx] = 0.0

        # Renormalize each row to its original sum.  This redistributes
        # the attention mass that was on the sinks proportionally across
        # the remaining tokens, correcting for softmax compression.
        new_row_sums = zeroed.sum(axis=-1, keepdims=True)
        scale = np.where(new_row_sums > 0, orig_row_sums / new_row_sums, 1.0)
        zeroed *= scale

        return zeroed


# =============================================================================
# ATTENTION ANALYZER
# =============================================================================
class AttentionAnalyzer:
    """Analyzes attention distribution across semantic regions."""

    def __init__(self, ground_truth_loader):
        self.gt_loader = ground_truth_loader

    def analyze(self, attention, image_path, image_size, blur_sigma=15,
                coverage_threshold=0.5, cell_subdivision=4):
        """
        Analyze attention distribution across document components.

        Uses subdivided grid-cell analysis: each native attention cell is split
        into cell_subdivision x cell_subdivision subcells via bilinear
        interpolation, then coverage thresholding is applied per subcell. This
        gives finer spatial granularity for the labeled/wasted decision without
        the false precision of full pixel-level upsampling.

        For example, a 24x24 native grid with subdivision=4 becomes a 96x96
        analysis grid. Each subcell covers ~11x8 px on a 1024x768 image
        instead of ~43x32 px, so bboxes need to cover a majority of a much
        smaller area before that attention counts as "labeled".

        Args:
            attention: numpy array [num_heads, seq_len, seq_len] or [seq_len, seq_len]
            image_path: Path to the image
            image_size: (width, height) of the image
            blur_sigma: Sigma for gaussian blur smoothing (visualization only)
            coverage_threshold: Fraction of a subcell that must be covered by
                bounding boxes before its attention counts as "labeled". Default
                0.5 (majority rule).
            cell_subdivision: Each native attention cell is split into NxN
                subcells for finer coverage analysis. Higher = tighter fit to
                bounding boxes = less overcounting. Default 4.

        Returns:
            dict with attention analysis results
        """
        # Average across heads if needed
        if attention.ndim == 3:
            attention = attention.mean(axis=0)

        # Extract CLS token attention to patches (skip CLS-to-CLS)
        cls_attention = attention[0, 1:]

        # Determine grid size
        num_patches = len(cls_attention)
        grid_size = int(np.sqrt(num_patches))
        if grid_size ** 2 != num_patches:
            cls_attention = cls_attention[:grid_size ** 2]

        # Reshape to 2D grid
        attention_grid = cls_attention.reshape(grid_size, grid_size)

        # Get ground truth regions
        regions = self.gt_loader.get_regions(image_path)
        img_w, img_h = image_size

        if not regions:
            return {
                'attention_grid': attention_grid,
                'attention_highres': None,
                'grid_size': grid_size,
                'total_attention': float(attention_grid.sum()),
                'regions': [],
                'by_category': {},
                'labeled_pct': 0.0,
                'wasted_pct': 100.0,
                'error': 'No ground truth regions found',
                'coverage_stats': {
                    'labeled_pixels': 0,
                    'total_pixels': img_w * img_h,
                    'coverage_pct': 0.0,
                },
            }

        # =================================================================
        # CLIP BOUNDING BOXES (with fix for negative-coord NumPy bug)
        # =================================================================
        # Clamp BOTH min and max to [0, img_dim] so that a bbox entirely
        # outside the image cannot produce a negative index (which NumPy
        # would interpret as "from the end", silently marking huge regions
        # as labeled).
        clipped_regions = []
        for region in regions:
            x_min, y_min, x_max, y_max = region['bbox']
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = max(0, min(img_w, x_max))
            y_max = max(0, min(img_h, y_max))

            # Skip degenerate boxes (entirely outside image bounds)
            if x_min >= x_max or y_min >= y_max:
                continue

            clipped_regions.append({
                'category': region['category'],
                'bbox': (x_min, y_min, x_max, y_max),
                'poly': region.get('poly'),
            })

        # =================================================================
        # SUBDIVIDED GRID-CELL ANALYSIS
        # =================================================================
        # Subdivide each native attention cell into smaller subcells via
        # bilinear interpolation. This gives finer spatial resolution for
        # the coverage threshold without full pixel-level false precision.
        #
        # Example: 24x24 native grid, subdivision=4 -> 96x96 analysis grid
        #   Native cell:  ~43x32 px  (a small bbox corner triggers "labeled")
        #   Subdivided:   ~11x8 px   (bbox must actually cover the subcell)

        sub = max(1, int(cell_subdivision))
        fine_size = grid_size * sub

        # Nearest-neighbor upsample attention to the subdivided resolution
        attention_fine = cv2.resize(
            attention_grid.astype(np.float32),
            (fine_size, fine_size),
            interpolation=cv2.INTER_NEAREST
        )
        attention_fine = np.clip(attention_fine, 0, None)
        # Rescale so total attention is preserved
        orig_sum = attention_grid.sum()
        if orig_sum > 0 and attention_fine.sum() > 0:
            attention_fine *= orig_sum / attention_fine.sum()

        cell_w = img_w / fine_size
        cell_h = img_h / fine_size

        # Per-subcell total bbox coverage fraction
        cell_coverage = np.zeros((fine_size, fine_size), dtype=np.float32)
        # Per-subcell per-category coverage fraction
        all_categories = sorted(set(r['category'] for r in clipped_regions))
        cell_cat_coverage = {cat: np.zeros((fine_size, fine_size), dtype=np.float32)
                            for cat in all_categories}

        for gi in range(fine_size):
            for gj in range(fine_size):
                cx_min = gj * cell_w
                cy_min = gi * cell_h
                cx_max = (gj + 1) * cell_w
                cy_max = (gi + 1) * cell_h
                cell_area = cell_w * cell_h

                for region in clipped_regions:
                    rx_min, ry_min, rx_max, ry_max = region['bbox']
                    cat = region['category']

                    # Intersection of subcell and bbox
                    ix_min = max(cx_min, rx_min)
                    iy_min = max(cy_min, ry_min)
                    ix_max = min(cx_max, rx_max)
                    iy_max = min(cy_max, ry_max)

                    if ix_min < ix_max and iy_min < iy_max:
                        overlap = (ix_max - ix_min) * (iy_max - iy_min)
                        frac = overlap / cell_area
                        cell_coverage[gi, gj] += frac
                        cell_cat_coverage[cat][gi, gj] += frac

                # Cap at 1.0 (overlapping bboxes can push above 1)
                cell_coverage[gi, gj] = min(cell_coverage[gi, gj], 1.0)

        # --- Threshold-based metrics (primary) ---
        # A subcell counts as "labeled" only if a majority of its area is
        # covered by bounding boxes.
        cell_is_labeled = cell_coverage >= coverage_threshold

        total_attention = float(attention_fine.sum())
        labeled_attention = float(attention_fine[cell_is_labeled].sum())
        wasted_attention = total_attention - labeled_attention

        labeled_pct = (labeled_attention / total_attention * 100) if total_attention > 0 else 0
        wasted_pct = (wasted_attention / total_attention * 100) if total_attention > 0 else 0

        # --- Per-category attention (within labeled subcells) ---
        by_category = {}
        for cat in all_categories:
            cat_cov = np.minimum(cell_cat_coverage[cat], 1.0)
            # Only count attention in subcells that pass the coverage threshold
            cat_mask = (cat_cov >= coverage_threshold)
            cat_attention = float(attention_fine[cat_mask].sum()) if cat_mask.any() else 0.0
            cat_num_cells = int(cat_mask.sum())
            cat_mean = float(attention_fine[cat_mask].mean()) if cat_mask.any() else 0.0
            attn_pct = (cat_attention / total_attention * 100) if total_attention > 0 else 0
            area_pct = (float(cat_num_cells) / (fine_size * fine_size) * 100)
            # Density = attention share / area share (per-image, averaged later)
            # >1 means more attention than expected for its area, <1 means less
            density = (attn_pct / area_pct) if area_pct > 0 else 0
            by_category[cat] = {
                'attention_sum': cat_attention,
                'attention_pct': attn_pct,
                'attention_density': cat_mean,
                'density': density,
                'num_cells': cat_num_cells,
                'area_pct': area_pct,
            }

        # --- Coverage stats at subcell level ---
        labeled_cells = int(cell_is_labeled.sum())
        total_cells = fine_size * fine_size
        coverage_pct = (labeled_cells / total_cells * 100) if total_cells > 0 else 0

        # =================================================================
        # PIXEL-LEVEL UPSAMPLING (for visualization heatmaps ONLY)
        # =================================================================
        attention_highres = cv2.resize(
            attention_grid.astype(np.float32),
            (img_w, img_h),
            interpolation=cv2.INTER_NEAREST
        )
        attention_highres = np.clip(attention_highres, 0, None)

        if blur_sigma > 0:
            ksize = int(6 * blur_sigma + 1)
            if ksize % 2 == 0:
                ksize += 1
            attention_highres = cv2.GaussianBlur(
                attention_highres, (ksize, ksize), sigmaX=blur_sigma
            )
            attention_highres = np.clip(attention_highres, 0, None)

        attention_highres = attention_highres / (attention_highres.sum() + 1e-8)

        # Pixel-level combined mask (for visualization overlays)
        combined_mask = np.zeros((img_h, img_w), dtype=np.float32)
        for region in clipped_regions:
            x_min, y_min, x_max, y_max = region['bbox']
            combined_mask[y_min:y_max, x_min:x_max] = 1.0

        return {
            'attention_grid': attention_grid,
            'attention_highres': attention_highres,  # For heatmap visualization only
            'grid_size': grid_size,
            'total_attention': total_attention,
            'regions': clipped_regions,
            'by_category': by_category,
            'labeled_pct': labeled_pct,
            'wasted_pct': wasted_pct,
            'combined_mask': combined_mask,
            'coverage_stats': {
                'labeled_cells': labeled_cells,
                'total_cells': total_cells,
                'coverage_pct': coverage_pct,
            },
            'blur_sigma': blur_sigma,
            'grid_cell_analysis': {
                'cell_coverage': cell_coverage,
                'coverage_threshold': coverage_threshold,
                'cell_subdivision': sub,
                'native_grid_size': grid_size,
                'fine_grid_size': fine_size,
                'cell_w_px': cell_w,
                'cell_h_px': cell_h,
            },
        }


# =============================================================================
# VISUALIZER
# =============================================================================
class AttentionVisualizer:
    """Creates attention visualizations."""

    @staticmethod
    def _attention_to_grid(attention):
        """Convert attention array to 2D grid (CLS token attention to patches)."""
        # Average across heads if needed
        if attention.ndim == 3:
            attention = attention.mean(axis=0)

        # Extract CLS token attention to patches (skip CLS-to-CLS)
        cls_attention = attention[0, 1:]

        # Determine grid size
        num_patches = len(cls_attention)
        grid_size = int(np.sqrt(num_patches))
        if grid_size ** 2 != num_patches:
            cls_attention = cls_attention[:grid_size ** 2]

        return cls_attention.reshape(grid_size, grid_size), grid_size

    @staticmethod
    def visualize_layer_attention(image, attention, layer_idx, output_base_path):
        """
        Visualize attention for a single layer (NO bounding boxes).
        Matches main branch format: creates _avg.png and _heads.png files.
        """
        img_array = np.array(image)
        img_h, img_w = img_array.shape[:2]

        # Convert attention to numpy if needed
        if isinstance(attention, torch.Tensor):
            attention = attention.cpu().float().numpy()
        if attention.ndim == 4:
            attention = attention[0]

        num_heads = attention.shape[0]

        # Get average attention across heads
        avg_attention = attention.mean(axis=0)
        cls_to_patches = avg_attention[0, 1:]

        # Reshape to 2D grid
        grid_size = int(np.sqrt(len(cls_to_patches)))
        if grid_size ** 2 != len(cls_to_patches):
            cls_to_patches = cls_to_patches[:grid_size ** 2]

        attention_2d = cls_to_patches.reshape(grid_size, grid_size)

        # Resize to image dimensions
        attention_resized = cv2.resize(
            attention_2d,
            (img_w, img_h),
            interpolation=cv2.INTER_NEAREST
        )

        # Normalize
        attention_resized = (attention_resized - attention_resized.min()) / \
                           (attention_resized.max() - attention_resized.min() + 1e-8)

        # 1. Average attention visualization (_avg.png)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        axes[0].imshow(img_array)
        axes[0].set_title('Original Document', fontsize=14, fontweight='bold')
        axes[0].axis('off')

        im = axes[1].imshow(attention_resized, cmap='jet', interpolation='nearest')
        axes[1].set_title(f'Layer {layer_idx} Attention\n(Averaged across heads)',
                         fontsize=14, fontweight='bold')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(img_array)
        axes[2].imshow(attention_resized, cmap='jet', alpha=0.5, interpolation='nearest')
        axes[2].set_title('Attention Overlay', fontsize=14, fontweight='bold')
        axes[2].axis('off')

        plt.tight_layout()
        avg_path = f"{output_base_path}_layer{layer_idx:02d}_avg.png"
        plt.savefig(avg_path, dpi=200, bbox_inches='tight')
        plt.close()

        # 2. Individual heads visualization (_heads.png)
        heads_to_show = [0, 4, 8, 12] if num_heads >= 13 else list(range(min(4, num_heads)))
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        axes = axes.flatten()

        for idx, head_idx in enumerate(heads_to_show):
            if head_idx >= num_heads:
                axes[idx].axis('off')
                continue

            head_attention = attention[head_idx, 0, 1:]
            head_attention = head_attention[:grid_size ** 2]
            head_2d = head_attention.reshape(grid_size, grid_size)

            head_resized = cv2.resize(
                head_2d,
                (img_w, img_h),
                interpolation=cv2.INTER_NEAREST
            )

            head_resized = (head_resized - head_resized.min()) / \
                          (head_resized.max() - head_resized.min() + 1e-8)

            axes[idx].imshow(img_array)
            axes[idx].imshow(head_resized, cmap='jet', alpha=0.5, interpolation='nearest')
            axes[idx].set_title(f'Head {head_idx}', fontsize=12, fontweight='bold')
            axes[idx].axis('off')

        plt.suptitle(f'Layer {layer_idx} - Individual Attention Heads', fontsize=16, fontweight='bold')
        plt.tight_layout()

        heads_path = f"{output_base_path}_layer{layer_idx:02d}_heads.png"
        plt.savefig(heads_path, dpi=200, bbox_inches='tight')
        plt.close()

        return avg_path, heads_path

    @staticmethod
    def create_all_layers_comparison(image, layer_attentions, output_path):
        """
        Create a grid visualization showing attention from all layers.
        Matches main branch format.
        """
        img_array = np.array(image)
        img_h, img_w = img_array.shape[:2]

        num_layers = len(layer_attentions)

        # Create grid (e.g., 4x6 for 24 layers)
        cols = 6
        rows = (num_layers + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = axes.flatten() if num_layers > 1 else [axes]

        for idx, layer_idx in enumerate(sorted(layer_attentions.keys())):
            attention = layer_attentions[layer_idx]

            # Convert to numpy if needed
            if isinstance(attention, torch.Tensor):
                attention = attention.cpu().float().numpy()
            if attention.ndim == 4:
                attention = attention[0]

            # Average across heads
            avg_attention = attention.mean(axis=0)
            cls_to_patches = avg_attention[0, 1:]

            grid_size = int(np.sqrt(len(cls_to_patches)))
            if grid_size ** 2 != len(cls_to_patches):
                cls_to_patches = cls_to_patches[:grid_size ** 2]

            attention_2d = cls_to_patches.reshape(grid_size, grid_size)
            attention_resized = cv2.resize(
                attention_2d,
                (img_w, img_h),
                interpolation=cv2.INTER_NEAREST
            )

            attention_resized = (attention_resized - attention_resized.min()) / \
                               (attention_resized.max() - attention_resized.min() + 1e-8)

            axes[idx].imshow(img_array)
            axes[idx].imshow(attention_resized, cmap='jet', alpha=0.5, interpolation='nearest')
            axes[idx].set_title(f'Layer {layer_idx}', fontsize=10, fontweight='bold')
            axes[idx].axis('off')

        # Hide unused subplots
        for idx in range(num_layers, len(axes)):
            axes[idx].axis('off')

        plt.suptitle('Attention Across All Layers', fontsize=18, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    @staticmethod
    def visualize_aggregated_with_bboxes(image, attention_grid, regions, results, output_path):
        """
        Create the FINAL aggregated visualization WITH bounding boxes.

        4-panel figure:
        - Original image with bounding boxes
        - Aggregated attention heatmap (with gaussian blur)
        - Attention overlay with bounding boxes
        - Summary statistics
        """
        img_array = np.array(image)
        img_h, img_w = img_array.shape[:2]

        # Use high-res attention if available (from pixel-level analysis)
        if results.get('attention_highres') is not None:
            attention_resized = results['attention_highres'].copy()
        else:
            # Fallback to resizing grid
            attention_resized = cv2.resize(
                attention_grid.astype(np.float32),
                (img_w, img_h),
                interpolation=cv2.INTER_NEAREST
            )

        # Normalize for visualization (0-1 range)
        att_min, att_max = attention_resized.min(), attention_resized.max()
        attention_resized = (attention_resized - att_min) / (att_max - att_min + 1e-8)

        # Create figure
        fig = plt.figure(figsize=(20, 16))

        # 1. Original image with bounding boxes (top-left)
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.imshow(img_array)
        for region in regions:
            x_min, y_min, x_max, y_max = region['bbox']
            category = region['category']
            color = CATEGORY_COLORS.get(category, CATEGORY_COLORS['unknown'])
            rect = mpatches.Rectangle(
                (x_min, y_min), x_max - x_min, y_max - y_min,
                linewidth=2, edgecolor=color, facecolor='none'
            )
            ax1.add_patch(rect)
            ax1.text(x_min, y_min - 3, category, fontsize=7, color='white',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.8))
        ax1.set_title('Document with Ground Truth Bounding Boxes', fontsize=14, fontweight='bold')
        ax1.axis('off')

        # 2. Aggregated attention heatmap (top-right)
        ax2 = fig.add_subplot(2, 2, 2)
        im = ax2.imshow(attention_resized, cmap='jet', interpolation='nearest')
        ax2.set_title('Aggregated Attention Heatmap (All Layers)', fontsize=14, fontweight='bold')
        ax2.axis('off')
        plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

        # 3. Attention overlay with bounding boxes (bottom-left)
        ax3 = fig.add_subplot(2, 2, 3)
        ax3.imshow(img_array)
        ax3.imshow(attention_resized, cmap='jet', alpha=0.5, interpolation='nearest')
        for region in regions:
            x_min, y_min, x_max, y_max = region['bbox']
            category = region['category']
            color = CATEGORY_COLORS.get(category, CATEGORY_COLORS['unknown'])
            rect = mpatches.Rectangle(
                (x_min, y_min), x_max - x_min, y_max - y_min,
                linewidth=2, edgecolor=color, facecolor='none', linestyle='--'
            )
            ax3.add_patch(rect)
        ax3.set_title('Aggregated Attention with Bounding Boxes', fontsize=14, fontweight='bold')
        ax3.axis('off')

        # 4. Summary statistics (bottom-right)
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.axis('off')

        num_layers = results.get('num_layers', 'N/A')
        blur_sigma = results.get('blur_sigma', 'N/A')
        coverage_stats = results.get('coverage_stats', {})
        grid_analysis = results.get('grid_cell_analysis', {})
        threshold = grid_analysis.get('coverage_threshold', 0.5)
        sub = grid_analysis.get('cell_subdivision', 1)
        native_gs = grid_analysis.get('native_grid_size', results['grid_size'])
        fine_gs = grid_analysis.get('fine_grid_size', results['grid_size'])
        cell_w = grid_analysis.get('cell_w_px', 0)
        cell_h = grid_analysis.get('cell_h_px', 0)
        summary_lines = [
            "ATTENTION DISTRIBUTION SUMMARY",
            "=" * 40,
            "",
            f"Layers Aggregated: {num_layers}",
            f"Native Grid: {native_gs}x{native_gs}",
            f"Analysis Grid: {fine_gs}x{fine_gs} ({sub}x{sub} subdivision)",
            f"Subcell Size: {cell_w:.0f}x{cell_h:.0f} px",
            f"Coverage Threshold: {threshold:.0%}",
            f"Total Regions: {len(regions)}",
            f"Grid Coverage: {coverage_stats.get('coverage_pct', 0):.1f}%",
            "",
            "ATTENTION ALLOCATION (subcell level):",
            f"  On labeled cells: {results['labeled_pct']:.1f}%",
            f"  WASTED (unlabeled): {results['wasted_pct']:.1f}%",
            "",
            "BY COMPONENT TYPE:",
        ]

        # Sort by attention percentage
        sorted_cats = sorted(
            results['by_category'].items(),
            key=lambda x: x[1]['attention_pct'],
            reverse=True
        )
        for category, data in sorted_cats:
            d = data['density']
            summary_lines.append(
                f"  {category}: {data['attention_pct']:.1f}%  ({d:.2f}x density)"
            )

        ax4.text(0.05, 0.95, '\n'.join(summary_lines), transform=ax4.transAxes,
                fontsize=12, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

        # Add legend for categories
        legend_patches = []
        for category in sorted(set(r['category'] for r in regions)):
            color = CATEGORY_COLORS.get(category, CATEGORY_COLORS['unknown'])
            legend_patches.append(mpatches.Patch(color=color, label=category))
        if legend_patches:
            ax4.legend(handles=legend_patches, loc='lower right', fontsize=10)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path


# =============================================================================
# SUMMARY TABLE GENERATOR
# =============================================================================
class SummaryTableGenerator:
    """Generates summary tables of attention distribution across multiple documents."""

    def __init__(self):
        self.all_results = []

    def add_result(self, image_name, results):
        """Add analysis results for one image."""
        row = {
            'image': image_name,
            'ocr_accuracy': results.get('ocr_accuracy'),
            'coverage_pct': results['coverage_stats']['coverage_pct'],
            'labeled_pct': results['labeled_pct'],
            'wasted_pct': results['wasted_pct'],
        }

        # Add per-category percentages (total mass and density)
        for category, data in results['by_category'].items():
            row[f'{category}_pct'] = data['attention_pct']
            row[f'{category}_density'] = data['density']

        self.all_results.append(row)

    def generate_table(self):
        """Generate summary DataFrame with averages."""
        if not self.all_results:
            return None

        df = pd.DataFrame(self.all_results)

        # Calculate averages:
        # - density columns: average only over images where category exists (skip NaN)
        # - all other columns: treat missing categories as 0 (no attention mass)
        density_cols = [c for c in df.columns if c.endswith('_density')]
        avg_row = {'image': 'AVERAGE'}
        for col in df.columns:
            if col == 'image':
                continue
            if col in density_cols:
                avg_row[col] = df[col].mean(skipna=True)  # only images with this category
            else:
                avg_row[col] = df[col].fillna(0).mean()

        # Fill NaN with 0 for the per-image rows (display purposes)
        df = df.fillna(0)

        # Add average row
        df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

        return df

    def save_table(self, output_path):
        """Save the summary table to CSV."""
        df = self.generate_table()
        if df is not None:
            df.to_csv(output_path, index=False, float_format='%.2f')
            return df
        return None

    def print_summary(self):
        """Print a formatted summary table."""
        df = self.generate_table()
        if df is None:
            print("No results to summarize")
            return

        print("\n" + "=" * 80)
        print("ATTENTION DISTRIBUTION SUMMARY TABLE")
        print("=" * 80)

        # Get all category columns (total mass and density)
        cat_cols = [c for c in df.columns if c.endswith('_pct') and c not in ['labeled_pct', 'wasted_pct', 'coverage_pct']]
        density_cols = [c for c in df.columns if c.endswith('_density')]

        # Print header
        has_ocr = 'ocr_accuracy' in df.columns and df['ocr_accuracy'].notna().any()
        if has_ocr:
            print(f"\n{'Image':<30} {'OCR Acc':>10} {'Coverage%':>10} {'Labeled%':>10} {'Wasted%':>10}")
            print("-" * 74)
            for _, row in df.iterrows():
                ocr_val = f"{row['ocr_accuracy']:.3f}" if pd.notna(row.get('ocr_accuracy')) else "N/A"
                print(f"{row['image']:<30} {ocr_val:>10} {row['coverage_pct']:>10.1f} {row['labeled_pct']:>10.1f} {row['wasted_pct']:>10.1f}")
        else:
            print(f"\n{'Image':<30} {'Coverage%':>10} {'Labeled%':>10} {'Wasted%':>10}")
            print("-" * 64)
            for _, row in df.iterrows():
                print(f"{row['image']:<30} {row['coverage_pct']:>10.1f} {row['labeled_pct']:>10.1f} {row['wasted_pct']:>10.1f}")

        # Print detailed breakdown by category
        print("\n" + "-" * 80)
        print("ATTENTION BY COMPONENT TYPE (Average across all documents)")
        print("-" * 80)

        avg_row = df[df['image'] == 'AVERAGE'].iloc[0]

        # Sort categories by total mass
        cat_names = set(c.replace('_pct', '') for c in cat_cols)
        cat_data = []
        for name in cat_names:
            mass = avg_row.get(f'{name}_pct', 0)
            density = avg_row.get(f'{name}_density', 0)
            if mass > 0 or density > 0:
                cat_data.append((name, mass, density))
        cat_data.sort(key=lambda x: x[1], reverse=True)

        print(f"\n{'Component Type':<25} {'Total Mass %':>15} {'Density':>15}")
        print("-" * 57)
        for category, mass, density in cat_data:
            print(f"{category:<25} {mass:>15.2f}% {density:>15.2f}x")

        print("-" * 42)
        print(f"{'LABELED (useful)':<25} {avg_row['labeled_pct']:>15.2f}%")
        print(f"{'WASTED (unlabeled)':<25} {avg_row['wasted_pct']:>15.2f}%")
        print(f"\n{'AVG GROUND TRUTH COVERAGE':<25} {avg_row['coverage_pct']:>15.2f}%")
        print("\nNOTE: Metrics use subdivided grid-cell analysis (native grid split into finer subcells).")
        print("      A subcell counts as 'labeled' only if >50% of its area overlaps bounding boxes.")
        print("      Smaller subcells = tighter fit to bounding boxes = less overcounting.")
        print("=" * 80)


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def validate_config():
    """Validate configuration before running the pipeline."""
    errors = []

    # Check ground truth file
    if not os.path.exists(CONFIG["ground_truth_json"]):
        errors.append(
            f"Ground truth file not found: {CONFIG['ground_truth_json']}\n"
            f"  Please download OmniDocBench from: https://github.com/opendatalab/OmniDocBench"
        )

    # Check images directory
    if not os.path.exists(CONFIG["images_dir"]):
        errors.append(
            f"Images directory not found: {CONFIG['images_dir']}\n"
            f"  Please ensure the OmniDocBench images are available."
        )

    # Verify CUDA is available
    if not torch.cuda.is_available():
        errors.append("CUDA is required but not available.")

    if errors:
        print("\n" + "=" * 80)
        print("CONFIGURATION ERRORS")
        print("=" * 80)
        for i, error in enumerate(errors, 1):
            print(f"\n{i}. {error}")
        print("\n" + "=" * 80)
        return False

    return True


def main():
    print("=" * 80)
    print("DeepSeek-OCR  –  Attention Sink Analysis on OmniDocBench")
    print("=" * 80)

    # Timestamped subdirectory so runs never overwrite each other
    from datetime import datetime
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    CONFIG["output_dir"] = os.path.join(CONFIG["output_dir"], run_id)
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    print(f"Output: {CONFIG['output_dir']}")

    # Validate configuration
    print("\n[0/4] Validating configuration...")
    if not validate_config():
        print("\nExiting due to configuration errors.")
        return

    # Initialize components
    print("\n[1/4] Loading ground truth...")
    gt_loader = GroundTruthLoader(CONFIG["ground_truth_json"])

    print("\n[2/4] Loading model...")
    extractor = AttentionExtractor(CONFIG["model_name"], CONFIG["device"])

    analyzer = AttentionAnalyzer(gt_loader)
    summary_gen = SummaryTableGenerator()

    # Get images (0 = all)
    sample_images = gt_loader.get_sample_images(
        CONFIG["num_samples"], CONFIG["images_dir"],
    )
    if not sample_images:
        print("ERROR: No images found with ground truth!")
        return

    total = len(sample_images)
    viz_limit = CONFIG["full_viz_limit"]
    print(f"\n[3/4] Processing {total} images "
          f"(full visualizations for first {viz_limit})...")
    print(f"Aggregation: {CONFIG['aggregation_method']}  |  "
          f"Sink tokens zeroed: {CONFIG['n_sink_tokens']}\n")

    import time

    # Process each image
    for idx, image_path in enumerate(sample_images):
        image_name = os.path.basename(image_path)
        image_base = os.path.splitext(image_name)[0]
        print(f"[{idx+1}/{total}] {image_name}")
        t0 = time.time()

        try:
            # 1. Extract attention from all deepencoder layers
            layer_attentions, image = extractor.extract_all_layers_attention(
                image_path,
            )
            if layer_attentions is None:
                print("  SKIP – no attention captured")
                continue

            num_layers = len(layer_attentions)

            # 2. Aggregate across layers (mean)
            aggregated_attention = extractor.aggregate_attention(
                layer_attentions, method=CONFIG["aggregation_method"],
            )

            # 3. Zero sink tokens (GT-aware + renormalized)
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

            if 'error' in results:
                print(f"  WARN: {results['error']}")
                continue

            # 5. Save aggregate visualization (first N images only)
            if idx < viz_limit:
                out_path = os.path.join(
                    CONFIG["output_dir"],
                    f"{idx+1:03d}_{image_base}_aggregate.png",
                )
                AttentionVisualizer.visualize_aggregated_with_bboxes(
                    image, results['attention_grid'],
                    results['regions'], results, out_path,
                )

            # 6. Always accumulate stats
            summary_gen.add_result(image_name, results)

            elapsed = time.time() - t0
            cov = results['coverage_stats']['coverage_pct']
            lab = results['labeled_pct']
            wst = results['wasted_pct']
            viz_tag = " [viz saved]" if idx < viz_limit else ""
            print(f"  layers={num_layers}  coverage={cov:.1f}%  "
                  f"labeled={lab:.1f}%  wasted={wst:.1f}%  "
                  f"[{elapsed:.1f}s]{viz_tag}")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue

        finally:
            torch.cuda.empty_cache()

    # Generate and save summary table
    print("\n" + "=" * 80)
    print("[4/4] Generating summary table...")

    summary_csv_path = os.path.join(
        CONFIG["output_dir"], "attention_summary_table.csv",
    )
    summary_gen.save_table(summary_csv_path)
    print(f"Summary table saved to: {summary_csv_path}")

    summary_gen.print_summary()

    print("\n" + "=" * 80)
    print("COMPLETE!")
    print("=" * 80)
    print(f"\nOutput directory: {CONFIG['output_dir']}")
    print(f"\nVisualization PNGs: first {viz_limit} images")
    print(f"Summary CSV:        all {total} images")
    print("  - Mean wasted attention across dataset")
    print("  - Attention % per semantic type (text_block, title, table, …)")
    print("=" * 80)


if __name__ == "__main__":
    main()
