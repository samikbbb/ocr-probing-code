# DeepSeek-OCR Attention Analysis

Extracting and analyzing attention patterns from DeepSeek-OCR's vision transformer on OmniDocBench documents.

## Structure

```
src/                    # Core logic: attention extraction, benchmarking, analysis
scripts/                # Entry-point wrappers for running experiments
tests/                  # Unit tests
outputs/
  deepseek-ocr/        # Attention layer data + OCR results
  paddleocr/           # PaddleOCR comparison results
rerun_gundam/           # Token-proportional blending pipeline (saves raw grids)
```

## Quick Start

```bash
pip install -r requirements.txt
bash scripts/run_full_pipeline.sh
```

See `commands.txt` for the full SSH workflow reference.
