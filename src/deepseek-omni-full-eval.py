"""
Run: python src/deepseek-omni-full-eval.py
Output: outputs/deepseek-ocr/deepseek_ocr_results/
Description: Batch inference on OmniDocBench images (no attention extraction)
"""

import torch
from transformers import AutoModel, AutoTokenizer
from PIL import Image
import os
import json
from tqdm import tqdm
from pathlib import Path

# CONFIG
MODEL = "deepseek-ai/DeepSeek-OCR"
IMAGES_DIR = "../OmniDocBench/images"  # Directory containing OmniDocBench images
OUTPUT_DIR = "../outputs/deepseek-ocr/deepseek_ocr_results"  # Output directory for markdown files (used in evaluation)
GROUND_TRUTH_JSON = "../OmniDocBench/OmniDocBench.json"  # Ground truth file

os.environ["CUDA_VISIBLE_DEVICES"] = '0'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# SYSTEM CHECK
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
model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16)
model = model.eval().cuda()
print("✓ Model loaded on GPU")


# LOAD GROUND TRUTH TO GET IMAGE LIST
print("\n" + "=" * 60)
print("Loading ground truth JSON to get image list...")
print("=" * 60)

with open(GROUND_TRUTH_JSON, 'r', encoding='utf-8') as f:
    gt_data = json.load(f)

image_paths = [sample['page_info']['image_path'] for sample in gt_data]
print(f"Found {len(image_paths)} images to process")


# INFERENCE ON ALL IMAGES
print("\n" + "=" * 60)
print(f"Starting inference on all {len(image_paths)} images...")
print("=" * 60)

successful = 0
failed = 0
skipped = 0

for img_filename in tqdm(image_paths, desc="Processing images"):
    # Create output filename: replace .jpg/.png with .md
    base_name = os.path.splitext(img_filename)[0]
    output_filename = base_name + '.md'
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    
    # Skip if already processed
    if os.path.exists(output_path):
        skipped += 1
        continue
    
    # Full path to input image
    img_path = os.path.join(IMAGES_DIR, img_filename)
    
    if not os.path.exists(img_path):
        print(f"\n⚠ Warning: Image not found: {img_path}")
        failed += 1
        # Save error marker
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("[ERROR: Image file not found]")
        continue
    
    try:
        # Prompt for full document OCR in markdown format
        prompt = "<image>\nExtract all text from this document in markdown format."
        
        # Capture model output
        import sys
        from io import StringIO
        old_stdout = sys.stdout
        sys.stdout = captured_output = StringIO()
        
        try:
            # Run model inference
            model.infer(
                tokenizer,
                prompt=prompt,
                image_file=img_path,
                output_path=OUTPUT_DIR,
                base_size=1024,
                image_size=640,
                crop_mode=True,
                save_results=False,
                test_compress=False
            )
        finally:
            sys.stdout = old_stdout
        
        # Extract OCR text from captured output
        full_output = captured_output.getvalue()
        lines = full_output.split('\n')
        ocr_lines = []
        capture = False
        
        for line in lines:
            # Start capturing after the separator line (after BASE/PATCHES info)
            if '=====' in line and 'PATCHES' not in line and 'save results' not in line:
                capture = True
                continue
            # Stop capturing when we hit the save results line
            if '====save results:====' in line:
                break
            # Capture OCR text lines
            if capture:
                # Skip lines that only contain 'aws' patterns (seems to be debug output)
                if line.strip() and not all(c in 'aws \n' for c in line):
                    ocr_lines.append(line.rstrip())
        
        markdown_text = '\n'.join(ocr_lines).strip()
        
        if not markdown_text:
            markdown_text = "[ERROR: Could not extract OCR text from model output]"
            failed += 1
        else:
            successful += 1
        
        # Save to markdown file (this is the format OmniDocBench evaluation expects)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(markdown_text)
        
        # Clear GPU memory
        torch.cuda.empty_cache()
        
    except Exception as e:
        print(f"\n✗ Error processing {img_filename}: {e}")
        failed += 1
        # Save error marker
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(f"[ERROR: {str(e)}]")
        continue


print("\n" + "=" * 60)
print("INFERENCE COMPLETE")
print("=" * 60)
print(f"Successfully processed: {successful}")
print(f"Failed: {failed}")
print(f"Skipped (already exists): {skipped}")
print(f"Total: {len(image_paths)}")
print(f"\nResults saved to: {OUTPUT_DIR}")

print("\n" + "=" * 60)
print("NEXT STEPS FOR EVALUATION:")
print("=" * 60)
print("1. Create/update configs/end2end.yaml with:")
print("   end2end_eval:")
print("     metrics:")
print("       text_block:")
print("         metric:")
print("           - Edit_dist")
print("           - BLEU")
print("           - METEOR")
print("       display_formula:")
print("         metric:")
print("           - Edit_dist")
print("           - CDM")
print("       table:")
print("         metric:")
print("           - TEDS")
print("           - Edit_dist")
print("       reading_order:")
print("         metric:")
print("           - Edit_dist")
print("     dataset:")
print("       dataset_name: end2end_dataset")
print("       ground_truth:")
print(f"         data_path: {GROUND_TRUTH_JSON}")
print("       prediction:")
print(f"         data_path: {OUTPUT_DIR}")
print("       match_method: quick_match")
print("")
print("2. Run evaluation:")
print("   python pdf_validation.py --config configs/end2end.yaml")
print("")
print("3. Check results in result/ directory")