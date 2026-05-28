#!/usr/bin/env python3
"""
Time DeepSeek-OCR inference on OmniDocBench documents.

Runs 10 documents (by default) and reports per-image and aggregate timing
statistics: mean, median, std, min, max, and throughput.

Includes a warm-up pass so the first timed inference isn't penalised by
CUDA kernel compilation or lazy module initialisation.

Usage:
    python src/run_inference_timing.py                        # 10 documents
    python src/run_inference_timing.py --num-samples 20       # 20 documents
    python src/run_inference_timing.py --output-dir ./timings # custom output
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoModel, AutoTokenizer


# ---------------------------------------------------------------------------
# Ground truth (reuse the same loader as run_ocr_accuracy)
# ---------------------------------------------------------------------------
def load_ground_truth():
    """Download OmniDocBench.json and return raw entries."""
    json_path = hf_hub_download(
        "opendatalab/OmniDocBench", "OmniDocBench.json", repo_type="dataset"
    )
    with open(json_path) as f:
        data = json.load(f)
    return data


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

    cache_dir = os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--opendatalab--OmniDocBench"
    )
    for root, dirs, files in os.walk(cache_dir):
        if "images" in dirs:
            candidate = os.path.join(root, "images")
            if any(f.endswith((".png", ".jpg")) for f in os.listdir(candidate)[:5]):
                return candidate

    path = snapshot_download(
        "opendatalab/OmniDocBench",
        repo_type="dataset",
        allow_patterns="images/*",
    )
    return os.path.join(path, "images")


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------
def time_inference(model, tokenizer, img_path, output_dir, device):
    """Run a single inference and return (elapsed_seconds, pred_text)."""
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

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

    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    pred_text = str(result) if result else ""
    return elapsed, pred_text


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(num_samples: int, model_path: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    # 1. Images
    print("[1/3] Loading dataset ...")
    gt_data = load_ground_truth()
    images_dir = download_images_dir()
    all_pairs = get_image_paths(gt_data, images_dir)
    print(f"  {len(all_pairs)} images available")

    if num_samples > 0:
        all_pairs = all_pairs[:num_samples]
    total = len(all_pairs)
    print(f"  Will time {total} images")

    # 2. Model
    print("[2/3] Loading DeepSeek-OCR ...")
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

    # 3. Warm-up (not counted in timing stats)
    print("[3/3] Warm-up pass ...")
    warmup_path, _ = all_pairs[0]
    time_inference(model, tokenizer, warmup_path, output_dir, device)
    torch.cuda.empty_cache()
    print("  Warm-up done\n")

    # 4. Timed inference
    print(f"{'Img':>4}  {'Image':40s}  {'Time (s)':>9}  {'Chars':>6}")
    print("-" * 68)

    rows = []
    wall_start = time.perf_counter()

    for idx, (img_path, img_name) in enumerate(all_pairs):
        try:
            elapsed, pred_text = time_inference(
                model, tokenizer, img_path, output_dir, device
            )
        except Exception as e:
            print(f"  [{idx+1}/{total}] {img_name} -- error: {e}")
            continue

        rows.append({
            "image": img_name,
            "time_s": round(elapsed, 4),
            "pred_chars": len(pred_text),
        })
        print(f"{idx+1:4d}  {img_name:40s}  {elapsed:9.3f}  {len(pred_text):6d}")

        torch.cuda.empty_cache()

    wall_total = time.perf_counter() - wall_start

    # 5. Save CSV
    csv_path = os.path.join(output_dir, "inference_timing.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "time_s", "pred_chars"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {csv_path}")

    # 6. Summary
    times = np.array([r["time_s"] for r in rows])
    n = len(times)
    print(f"\n{'='*40}")
    print(f"  Inference Timing  ({n} documents)")
    print(f"{'='*40}")
    print(f"  Mean:       {times.mean():.3f} s")
    print(f"  Median:     {np.median(times):.3f} s")
    print(f"  Std:        {times.std():.3f} s")
    print(f"  Min:        {times.min():.3f} s")
    print(f"  Max:        {times.max():.3f} s")
    print(f"  Total wall: {wall_total:.1f} s")
    print(f"  Throughput: {n / wall_total:.2f} img/s")
    print(f"{'='*40}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Time DeepSeek-OCR inference on OmniDocBench documents"
    )
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--model-path", type=str, default="/tmp/DeepSeek-OCR")
    parser.add_argument("--output-dir", type=str, default="./inference_timing_results")
    args = parser.parse_args()
    run(args.num_samples, args.model_path, args.output_dir)
