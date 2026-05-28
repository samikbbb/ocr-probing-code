#!/bin/bash
set -e

echo "=== Waiting for OCR baseline to complete ==="
# OCR is already running in background. This script runs the post-processing.

echo "=== [1/3] Running significance tests ==="
python src/run_significance_tests.py \
    attention_bbox_results/20260320_114309_gundam_1024+640/attention_summary_table_raw.csv \
    --ocr-csv ocr_accuracy_gundam/ocr_accuracy.csv

echo "=== [2/3] Re-executing analysis notebook ==="
jupyter nbconvert --execute --to notebook --inplace src/analysis_output.ipynb

echo "=== [3/3] Done ==="
echo "Results:"
echo "  Attention: attention_bbox_results/20260320_114309_gundam_1024+640/"
echo "  OCR:       ocr_accuracy_gundam/ocr_accuracy.csv"
wc -l ocr_accuracy_gundam/ocr_accuracy.csv
echo "Ready to commit and push."
