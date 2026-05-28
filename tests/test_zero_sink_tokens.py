#!/usr/bin/env python3
"""
Unit tests for attention sink removal and renormalization.

Attention sinks (Xiao et al., ICLR 2024) are a softmax normalization
artifact: because softmax outputs must sum to 1, the model dumps surplus
probability mass onto a few early tokens when no query-key pair is a
strong match.  High sink attention does NOT mean "this tile is empty" —
it means "the model had nothing better to attend to here."

We remove sink columns and renormalize so that the remaining attention
reflects actual query-key affinity, undoing the distributional distortion
that softmax normalization introduces.

Validates that:
1. Sink token columns are zeroed and rows renormalized to original sums.
2. Wasted-attention calculation works on the cleaned attention.
3. The AttentionAnalyzer produces valid results after sink removal.
4. (Optional) Full pipeline runs on unit_test.png if available.

Usage:
    python -m pytest tests/test_zero_sink_tokens.py -v
    # or
    python tests/test_zero_sink_tokens.py
"""

import sys
import os
import unittest
import numpy as np

# Allow imports from src/
_src_dir = os.path.join(os.path.dirname(__file__), '..', 'src')
sys.path.insert(0, _src_dir)


# ---------------------------------------------------------------------------
# Import AttentionAnalyzer from the main module.
#
# The module runs check_and_install_dependencies() at import time, which may
# try to pip-install heavy packages (torch, transformers, …).  We only need
# the numpy-level classes (AttentionAnalyzer, CONFIG), so we:
#   1. Pre-load the source and strip the auto-install call, OR
#   2. Catch any import error and fall back gracefully.
#
# Strategy: import the module but monkey-patch subprocess so the installer
# is a no-op, then let import-time torch/transformers come from whatever is
# already installed.
# ---------------------------------------------------------------------------
import types as _types

def _ensure_torch_stub():
    """Insert a minimal torch stub into sys.modules if torch isn't installed."""
    try:
        import torch
        return  # real torch available — nothing to do
    except (ImportError, OSError):
        pass

    # Minimal stub that satisfies the module's top-level imports
    torch = _types.ModuleType('torch')
    torch.cuda = type('cuda', (), {'is_available': staticmethod(lambda: False),
                                    'empty_cache': staticmethod(lambda: None)})()
    torch.Tensor = type('Tensor', (), {})
    torch.bfloat16 = None
    torch.no_grad = lambda: __import__('contextlib').nullcontext()
    torch.matmul = None

    nn = _types.ModuleType('torch.nn')
    nn.functional = _types.ModuleType('torch.nn.functional')
    nn.functional.softmax = lambda x, dim=-1: x
    torch.nn = nn

    sys.modules['torch'] = torch
    sys.modules['torch.nn'] = nn
    sys.modules['torch.nn.functional'] = nn.functional


def _ensure_transformers_stub():
    """Insert a minimal transformers stub if not installed."""
    try:
        import transformers
        return
    except ImportError:
        pass

    transformers = _types.ModuleType('transformers')
    transformers.AutoModel = type('AutoModel', (), {
        'from_pretrained': classmethod(lambda cls, *a, **kw: None),
    })
    transformers.AutoTokenizer = type('AutoTokenizer', (), {
        'from_pretrained': classmethod(lambda cls, *a, **kw: None),
    })
    sys.modules['transformers'] = transformers


def _import_main_module():
    """Import visualize_attention_with_bboxes with heavy deps stubbed out."""
    _ensure_torch_stub()
    _ensure_transformers_stub()

    src_file = os.path.join(_src_dir, 'visualize_attention_with_bboxes.py')
    if not os.path.exists(src_file):
        return None, None

    with open(src_file) as f:
        source = f.read()

    # Disable the auto-install call (target the standalone call, not the def)
    lines = source.split('\n')
    for i, line in enumerate(lines):
        if line.strip() == 'check_and_install_dependencies()':
            lines[i] = line.replace(line.strip(), 'pass  # auto-install disabled for testing')
            break
    source = '\n'.join(lines)

    mod = _types.ModuleType('visualize_attention_with_bboxes')
    mod.__file__ = src_file
    sys.modules['visualize_attention_with_bboxes'] = mod
    try:
        exec(compile(source, src_file, 'exec'), mod.__dict__)
        return mod.__dict__.get('CONFIG'), mod.__dict__.get('AttentionAnalyzer')
    except Exception as e:
        return None, None


CONFIG, AttentionAnalyzer = _import_main_module()

# Also try to import AttentionVisualizer and AttentionExtractor
AttentionVisualizer = None
AttentionExtractor = None
if CONFIG is not None:
    try:
        mod = sys.modules.get('visualize_attention_with_bboxes')
        if mod:
            AttentionVisualizer = mod.__dict__.get('AttentionVisualizer')
            AttentionExtractor = mod.__dict__.get('AttentionExtractor')
    except Exception:
        pass


def _has_real_torch():
    """Return True if a real (non-stub) PyTorch is available."""
    try:
        import torch
        torch.zeros(1)  # stub doesn't implement this
        return True
    except Exception:
        return False


# ===================================================================
# Helper: standalone zero_sink_token_attention (mirrors production)
# ===================================================================
def zero_sink_token_attention(attention, n_sink_tokens=4):
    """Standalone version of AttentionExtractor.zero_sink_token_attention.

    Zeros sink columns and renormalizes each row to its original sum,
    so total attention mass is preserved — only the distribution changes.
    """
    zeroed = attention.copy()
    end = 1 + n_sink_tokens
    if end <= zeroed.shape[-1]:
        orig_row_sums = zeroed.sum(axis=-1, keepdims=True)
        zeroed[:, :, 1:end] = 0.0
        new_row_sums = zeroed.sum(axis=-1, keepdims=True)
        scale = np.where(new_row_sums > 0, orig_row_sums / new_row_sums, 1.0)
        zeroed *= scale
    return zeroed


# ===================================================================
# Minimal GroundTruthLoader stub for analyzer tests
# ===================================================================
class _StubGTLoader:
    """Returns synthetic regions for a fake image."""

    def __init__(self, regions, img_w, img_h):
        self._regions = regions
        self._img_w = img_w
        self._img_h = img_h

    def get_regions(self, image_path):
        return self._regions


# ===================================================================
# Tests
# ===================================================================
class TestZeroSinkTokens(unittest.TestCase):
    """Core tests for zeroing out sink tokens."""

    def _make_attention(self, num_heads=4, seq_len=25):
        """Create a synthetic attention matrix [num_heads, seq_len, seq_len]."""
        rng = np.random.RandomState(42)
        raw = rng.rand(num_heads, seq_len, seq_len).astype(np.float32)
        # Normalise rows so they sum to 1 (like real softmax output)
        raw /= raw.sum(axis=-1, keepdims=True)
        return raw

    # ---- basic shape / value tests ----

    def test_sink_columns_are_zeroed(self):
        """Columns 1..n_sink should be exactly zero after zeroing."""
        attn = self._make_attention(num_heads=4, seq_len=25)
        n_sink = 4
        zeroed = zero_sink_token_attention(attn, n_sink_tokens=n_sink)

        # Columns 1 through 4 should be zero everywhere
        np.testing.assert_array_equal(
            zeroed[:, :, 1:1 + n_sink],
            np.zeros_like(zeroed[:, :, 1:1 + n_sink]),
        )

    def test_non_sink_columns_scaled_up(self):
        """Non-sink columns should be scaled up to compensate for zeroed sinks."""
        attn = self._make_attention(num_heads=4, seq_len=25)
        n_sink = 4
        zeroed = zero_sink_token_attention(attn, n_sink_tokens=n_sink)

        # Non-sink columns should be >= original (scaled up by renormalization)
        # CLS column (0) should increase
        self.assertGreaterEqual(zeroed[:, :, 0].sum(), attn[:, :, 0].sum())
        # Patch columns 5+ should increase
        self.assertGreater(zeroed[:, :, 5:].sum(), attn[:, :, 5:].sum())

    def test_output_shape_matches_input(self):
        """Output shape must equal input shape."""
        attn = self._make_attention(num_heads=8, seq_len=50)
        zeroed = zero_sink_token_attention(attn, n_sink_tokens=4)
        self.assertEqual(zeroed.shape, attn.shape)

    def test_does_not_mutate_input(self):
        """Original array must not be modified."""
        attn = self._make_attention()
        original = attn.copy()
        _ = zero_sink_token_attention(attn, n_sink_tokens=4)
        np.testing.assert_array_equal(attn, original)

    def test_renormalization_preserves_row_sums(self):
        """Row sums must be preserved — only the distribution changes."""
        attn = self._make_attention()
        zeroed = zero_sink_token_attention(attn, n_sink_tokens=4)
        # Each row's total attention should match the original
        np.testing.assert_allclose(
            zeroed.sum(axis=-1), attn.sum(axis=-1), rtol=1e-5,
            err_msg="Renormalization should preserve per-row attention sums",
        )

    def test_sink_mass_redistributed_to_content(self):
        """Attention mass from sinks should be redistributed to remaining tokens."""
        attn = self._make_attention(num_heads=4, seq_len=25)
        n_sink = 4
        # Content tokens are indices 5+ (after CLS=0 and sinks=1..4)
        content_before = attn[:, :, 5:].sum()
        zeroed = zero_sink_token_attention(attn, n_sink_tokens=n_sink)
        content_after = zeroed[:, :, 5:].sum()
        # Content tokens must receive MORE attention after sink removal
        self.assertGreater(content_after, content_before)

    def test_n_sink_zero_is_noop(self):
        """n_sink_tokens=0 should return an identical copy."""
        attn = self._make_attention()
        zeroed = zero_sink_token_attention(attn, n_sink_tokens=0)
        np.testing.assert_array_equal(zeroed, attn)

    def test_n_sink_exceeding_seq_len_handled(self):
        """If n_sink_tokens >= seq_len-1, should not crash."""
        attn = self._make_attention(num_heads=2, seq_len=5)
        zeroed = zero_sink_token_attention(attn, n_sink_tokens=10)
        # When end > seq_len the guard skips the zeroing — original returned
        self.assertEqual(zeroed.shape, attn.shape)


class TestWastedAttentionCalculation(unittest.TestCase):
    """Verify wasted-attention math with zeroed sinks."""

    def test_wasted_plus_labeled_equals_total(self):
        """labeled + wasted should equal total attention (accounting for sink zeros)."""
        # 5x5 attention grid (simulating CLS attention to 25 patches)
        rng = np.random.RandomState(99)
        grid = rng.rand(5, 5).astype(np.float32)
        grid /= grid.sum()  # normalise

        # Suppose top-left 3x3 is "labeled"
        labeled_mask = np.zeros((5, 5), dtype=bool)
        labeled_mask[:3, :3] = True

        total = float(grid.sum())
        labeled = float(grid[labeled_mask].sum())
        wasted = total - labeled

        self.assertAlmostEqual(labeled + wasted, total, places=6)
        self.assertGreater(wasted, 0)
        self.assertGreater(labeled, 0)

    def test_all_labeled_means_zero_wasted(self):
        """If every cell is labeled, wasted should be 0."""
        grid = np.ones((4, 4), dtype=np.float32)
        labeled_mask = np.ones((4, 4), dtype=bool)

        total = float(grid.sum())
        labeled = float(grid[labeled_mask].sum())
        wasted = total - labeled
        self.assertAlmostEqual(wasted, 0.0, places=6)


class TestAnalyzerWithZeroedSinks(unittest.TestCase):
    """Integration test: AttentionAnalyzer receives zeroed-sink attention."""

    def setUp(self):
        if AttentionAnalyzer is None:
            self.skipTest("Could not import AttentionAnalyzer (missing deps)")

    def test_analyze_with_zeroed_sinks(self):
        """Analyzer should produce valid labeled/wasted percentages."""
        num_heads = 4
        # grid_size=4 → 16 patches → seq_len=17 (CLS + 16)
        seq_len = 17
        grid_size = 4

        rng = np.random.RandomState(123)
        attn = rng.rand(num_heads, seq_len, seq_len).astype(np.float32)
        attn /= attn.sum(axis=-1, keepdims=True)

        # Zero out sink tokens
        zeroed = zero_sink_token_attention(attn, n_sink_tokens=4)

        # Fake image dimensions (64x64)
        img_w, img_h = 64, 64

        # One region covering the top-left quadrant
        regions = [{
            'category': 'text_block',
            'bbox': (0, 0, 32, 32),
        }]
        gt_loader = _StubGTLoader(regions, img_w, img_h)

        analyzer = AttentionAnalyzer(gt_loader)
        results = analyzer.analyze(
            zeroed, "fake_image.png", (img_w, img_h),
            blur_sigma=0, cell_subdivision=1,
        )

        self.assertIn('labeled_pct', results)
        self.assertIn('wasted_pct', results)
        self.assertGreaterEqual(results['labeled_pct'], 0)
        self.assertGreaterEqual(results['wasted_pct'], 0)
        self.assertAlmostEqual(
            results['labeled_pct'] + results['wasted_pct'], 100.0, places=1,
        )

    def test_sink_zeroing_changes_wasted_pct(self):
        """Zeroed sinks should produce different wasted% than raw attention."""
        num_heads = 4
        seq_len = 17
        rng = np.random.RandomState(7)
        attn = rng.rand(num_heads, seq_len, seq_len).astype(np.float32)
        attn /= attn.sum(axis=-1, keepdims=True)

        # Put extra weight on sink columns so zeroing has visible effect
        attn[:, :, 1:5] *= 3.0
        attn /= attn.sum(axis=-1, keepdims=True)

        zeroed = zero_sink_token_attention(attn, n_sink_tokens=4)

        img_w, img_h = 64, 64
        regions = [{'category': 'text_block', 'bbox': (0, 0, 32, 32)}]
        gt_loader = _StubGTLoader(regions, img_w, img_h)
        analyzer = AttentionAnalyzer(gt_loader)

        results_raw = analyzer.analyze(
            attn, "img.png", (img_w, img_h), blur_sigma=0, cell_subdivision=1,
        )
        results_zeroed = analyzer.analyze(
            zeroed, "img.png", (img_w, img_h), blur_sigma=0, cell_subdivision=1,
        )

        # The two should differ because sink tokens carried real weight
        self.assertNotAlmostEqual(
            results_raw['wasted_pct'], results_zeroed['wasted_pct'], places=1,
        )


class TestWithUnitTestImage(unittest.TestCase):
    """Integration test using unit_test.png with the real DeepSeek encoder.

    Runs the full pipeline: extract real attention from all vision-encoder
    layers, aggregate, zero sink tokens, analyze wasted attention, and
    save per-layer + aggregated visualizations.

    Skips gracefully when any dependency is missing (torch, model weights,
    unit_test.png).
    """

    UNIT_TEST_IMG = os.path.join(
        os.path.dirname(__file__), '..', 'unit_test.png',
    )
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'test_output')
    _extractor = None
    _skip_reason = None

    @classmethod
    def setUpClass(cls):
        """Load the real encoder model once for all tests in this class."""
        if not os.path.exists(cls.UNIT_TEST_IMG):
            cls._skip_reason = (
                f"unit_test.png not found at {cls.UNIT_TEST_IMG}"
            )
            return

        if not _has_real_torch():
            cls._skip_reason = "Real PyTorch not available (stub only)"
            return

        if AttentionExtractor is None:
            cls._skip_reason = "AttentionExtractor could not be imported"
            return

        try:
            import torch
            device = "cuda"
            cls._extractor = AttentionExtractor(
                CONFIG["model_name"], device=device,
            )
        except Exception as e:
            cls._skip_reason = f"Could not load model: {e}"

    def setUp(self):
        if self._skip_reason:
            self.skipTest(self._skip_reason)

    def test_real_attention_extraction_and_analysis(self):
        """Full pipeline: extract real attention, zero sinks, analyze, visualize."""
        extractor = self._extractor

        # 1. Extract attention from all vision encoder layers
        layer_attentions, image = extractor.extract_all_layers_attention(
            self.UNIT_TEST_IMG,
        )
        img_w, img_h = image.size
        num_layers = len(layer_attentions)

        self.assertIsNotNone(layer_attentions, "No attention captured")
        self.assertGreater(num_layers, 0, "Zero layers captured")

        # Verify per-layer shapes: [num_heads, seq_len, seq_len]
        for layer_idx, attn in layer_attentions.items():
            self.assertEqual(
                attn.ndim, 3,
                f"Layer {layer_idx} attention has wrong ndim: {attn.ndim}",
            )
            self.assertEqual(
                attn.shape[1], attn.shape[2],
                f"Layer {layer_idx} attention not square: {attn.shape}",
            )

        first_shape = list(layer_attentions.values())[0].shape
        print(f"\n[unit_test.png] Captured {num_layers} layers, "
              f"shape per layer: {first_shape}")

        # 2. Aggregate across layers
        aggregated = extractor.aggregate_attention(
            layer_attentions, method=CONFIG["aggregation_method"],
        )
        self.assertEqual(aggregated.ndim, 3)  # [heads, seq, seq]

        # 3. Zero sink tokens
        n_sink = CONFIG["n_sink_tokens"]
        zeroed = extractor.zero_sink_token_attention(
            aggregated, n_sink_tokens=n_sink,
        )

        # Sink columns must be exactly zero
        np.testing.assert_array_equal(
            zeroed[:, :, 1:1 + n_sink],
            np.zeros_like(zeroed[:, :, 1:1 + n_sink]),
        )
        # CLS column (0) must NOT be zeroed
        self.assertGreater(
            zeroed[:, :, 0].sum(), 0,
            "CLS column was unexpectedly zeroed",
        )
        # Non-sink patch columns must retain attention
        self.assertGreater(
            zeroed[:, :, 1 + n_sink:].sum(), 0,
            "All non-sink attention is zero — model may not have processed the image",
        )

        print(f"  Sink columns 1..{n_sink} zeroed, "
              f"CLS and patch columns retained")

        # 4. Analyze with ground truth regions
        if AttentionAnalyzer is not None:
            # Ground truth regions matching unit_test.png (1292x767)
            regions = [
                {'category': 'equation_isolated', 'bbox': (640, 100, 1000, 220)},
                {'category': 'title', 'bbox': (700, 275, 1110, 305)},
                {'category': 'table', 'bbox': (700, 320, 1115, 615)},
                {'category': 'text_block', 'bbox': (100, 470, 310, 510)},
            ]
            gt_loader = _StubGTLoader(regions, img_w, img_h)
            analyzer = AttentionAnalyzer(gt_loader)
            results = analyzer.analyze(
                zeroed, self.UNIT_TEST_IMG, (img_w, img_h),
                blur_sigma=CONFIG["blur_sigma"],
                cell_subdivision=CONFIG["cell_subdivision"],
            )
            results['num_layers'] = num_layers

            self.assertIn('labeled_pct', results)
            self.assertIn('wasted_pct', results)
            self.assertGreaterEqual(results['labeled_pct'], 0)
            self.assertGreaterEqual(results['wasted_pct'], 0)
            self.assertAlmostEqual(
                results['labeled_pct'] + results['wasted_pct'], 100.0, places=1,
            )

            print(f"  labeled={results['labeled_pct']:.1f}%  "
                  f"wasted={results['wasted_pct']:.1f}%")

            # 5. Save visualizations
            if AttentionVisualizer is not None:
                os.makedirs(self.OUTPUT_DIR, exist_ok=True)

                # Aggregated heatmap with bounding boxes
                final_path = os.path.join(
                    self.OUTPUT_DIR, 'unit_test_attention_with_bboxes.png',
                )
                AttentionVisualizer.visualize_aggregated_with_bboxes(
                    image, results['attention_grid'], results['regions'],
                    results, final_path,
                )
                self.assertTrue(os.path.exists(final_path))
                print(f"  Saved: {final_path}")

                # Per-layer heatmaps (all real layers)
                layer_base = os.path.join(self.OUTPUT_DIR, 'unit_test')
                for layer_idx in sorted(layer_attentions.keys()):
                    avg_path, heads_path = AttentionVisualizer.visualize_layer_attention(
                        image, layer_attentions[layer_idx],
                        layer_idx=layer_idx,
                        output_base_path=layer_base,
                    )
                    self.assertTrue(os.path.exists(avg_path))
                    self.assertTrue(os.path.exists(heads_path))
                print(f"  Saved {num_layers} layer visualizations")
            else:
                print("  (AttentionVisualizer not available — skipping visual output)")


# ===================================================================
# Runner
# ===================================================================
if __name__ == '__main__':
    unittest.main(verbosity=2)
