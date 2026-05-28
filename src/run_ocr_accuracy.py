#!/usr/bin/env python3
"""
Run DeepSeek-OCR inference on OmniDocBench and score against ground-truth text.

Produces a per-image CSV with columns:
    image, ocr_accuracy, n_regions, gt_char_count

Usage:
    python src/run_ocr_accuracy.py                           # 10 samples
    python src/run_ocr_accuracy.py --num-samples 0           # ALL samples
    python src/run_ocr_accuracy.py --num-samples 50 \
        --model-path /tmp/DeepSeek-OCR \
        --output-dir ./ocr_accuracy_results
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import Levenshtein
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoModel, AutoTokenizer


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------
def load_ground_truth():
    """Download OmniDocBench.json and index by image filename."""
    json_path = hf_hub_download(
        "opendatalab/OmniDocBench", "OmniDocBench.json", repo_type="dataset"
    )
    with open(json_path) as f:
        data = json.load(f)

    gt = {}
    for entry in data:
        img_name = entry["page_info"]["image_path"]
        texts = []
        for det in entry["layout_dets"]:
            if det.get("text") and det["category_type"] in (
                "text_block", "title", "header", "footer",
                "figure_caption", "table_caption",
                "page_number", "reference", "code_txt",
            ):
                texts.append(det["text"])
        if texts:
            gt[img_name] = "\n".join(texts)
    return gt, data


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def get_image_paths(gt_data, images_dir):
    """Return list of (image_path, image_name) for images that exist on disk."""
    pairs = []
    for entry in gt_data:
        name = entry["page_info"]["image_path"]
        path = os.path.join(images_dir, name)
        if os.path.isfile(path):
            pairs.append((path, name))
    return pairs


def download_images_dir():
    """Locate or download OmniDocBench images. Returns directory path."""
    from huggingface_hub import snapshot_download

    # Check if images are already cached
    cache_dir = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--opendatalab--OmniDocBench"
    )
    for root, dirs, files in os.walk(cache_dir):
        if "images" in dirs:
            candidate = os.path.join(root, "images")
            if any(f.endswith((".png", ".jpg")) for f in os.listdir(candidate)[:5]):
                return candidate

    # Download just the images
    path = snapshot_download(
        "opendatalab/OmniDocBench",
        repo_type="dataset",
        allow_patterns="images/*",
    )
    return os.path.join(path, "images")


# ---------------------------------------------------------------------------
# OCR accuracy
# ---------------------------------------------------------------------------
def normalized_edit_similarity(pred: str, gt: str) -> float:
    """Character accuracy: 1 - CER where CER = Levenshtein(pred, gt) / max(len(pred), len(gt)).

    Matches OCRMetrics.character_accuracy from prototype-v2/adaptive_deepseek_pipeline.py.
    """
    if not gt:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0
    edit_dist = Levenshtein.distance(pred, gt)
    return 1.0 - (edit_dist / max(len(pred), len(gt)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(num_samples: int, model_path: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Ground truth
    print("[1/4] Loading ground truth …")
    gt_text, gt_data = load_ground_truth()
    print(f"  {len(gt_text)} images with text annotations")

    # 2. Images
    print("[2/4] Locating images …")
    images_dir = download_images_dir()
    all_pairs = get_image_paths(gt_data, images_dir)
    print(f"  {len(all_pairs)} images found on disk")

    if num_samples > 0:
        all_pairs = all_pairs[:num_samples]
    total = len(all_pairs)
    print(f"  Processing {total} images")

    # 3. Model
    print("[3/4] Loading DeepSeek-OCR …")
    device = "cuda"
    local_only = model_path.startswith("/") or model_path.startswith(".")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, local_files_only=local_only
    )
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        local_files_only=local_only,
    )
    model = model.eval().to(device)
    print(f"  Model on {device}")

    # 4. Inference loop
    print(f"[4/4] Running inference on {total} images …\n")
    rows = []
    t_start = time.time()

    for idx, (img_path, img_name) in enumerate(all_pairs):
        t0 = time.time()
        gt = gt_text.get(img_name, "")
        if not gt:
            print(f"  [{idx+1}/{total}] {img_name} — no GT text, skip")
            continue

        try:
            result = model.infer(
                tokenizer,
                prompt="<image>\nExtract all text from this document.",
                image_file=img_path,
                output_path=output_dir,
                base_size=1024,
                image_size=640,
                crop_mode=False,
                save_results=False,
                test_compress=False,
            )
            pred_text = str(result) if result else ""
        except Exception as e:
            print(f"  [{idx+1}/{total}] {img_name} — infer error: {e}")
            pred_text = ""

        acc = normalized_edit_similarity(pred_text, gt)
        elapsed = time.time() - t0
        rows.append({
            "image": img_name,
            "ocr_accuracy": round(acc, 4),
            "n_regions": gt.count("\n") + 1,
            "gt_char_count": len(gt),
            "pred_char_count": len(pred_text),
        })
        print(f"  [{idx+1}/{total}] {img_name}  acc={acc:.3f}  [{elapsed:.1f}s]")

        torch.cuda.empty_cache()

    wall = time.time() - t_start
    print(f"\nDone — {len(rows)} images in {wall:.0f}s ({wall/max(len(rows),1):.1f}s/img)")

    # Save CSV
    import csv
    csv_path = os.path.join(output_dir, "ocr_accuracy.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {csv_path}")

    # Print summary
    accs = [r["ocr_accuracy"] for r in rows]
    print(f"\nMean accuracy: {np.mean(accs):.3f}")
    print(f"Std:           {np.std(accs):.3f}")
    print(f"Min:           {np.min(accs):.3f}")
    print(f"Max:           {np.max(accs):.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Score DeepSeek-OCR against OmniDocBench ground-truth text"
    )
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--model-path", type=str, default="/tmp/DeepSeek-OCR")
    parser.add_argument("--output-dir", type=str, default="./ocr_accuracy_results")
    args = parser.parse_args()
    run(args.num_samples, args.model_path, args.output_dir)
