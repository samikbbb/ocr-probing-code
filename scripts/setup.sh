#!/bin/bash
# setup.sh: Installs dependencies and downloads model on Lambda Cloud (Ubuntu + CUDA)
# Fixed version - handles all dependency conflicts

set -e  # Exit on error

echo ">>> Updating system..."
sudo apt-get update && sudo apt-get install -y git ninja-build libgl1-mesa-glx git-lfs

echo ">>> Installing Python dependencies..."

# Install PyTorch with specific compatible versions FIRST
echo ">>> Installing PyTorch 2.5.1 + torchvision 0.20.1..."
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# Install Detectron2 (needs torch first)
echo ">>> Installing Detectron2..."
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git'

# Install LayoutParser
echo ">>> Installing LayoutParser..."
pip install layoutparser[ocr]
pip install "layoutparser[detectron2]" --no-deps

# Install ML dependencies with version constraints
echo ">>> Installing ML dependencies..."
pip install "huggingface-hub>=0.34.0,<1.0"
pip install "fsspec>=2023.1.0,<=2025.10.0"
pip install transformers accelerate datasets pandas timm pillow

# Install DeepSeek-OCR specific dependencies
echo ">>> Installing DeepSeek-OCR dependencies..."
pip install addict einops easydict

# CRITICAL: Pin numpy and opencv LAST to avoid being overwritten
# numpy 1.24.4 is compatible with system scipy (requires <1.25.0)
echo ">>> Pinning numpy and opencv versions (MUST BE LAST)..."
pip install 'numpy==1.24.4' 'opencv-python==4.8.1.78' --force-reinstall

echo ">>> Verifying installations..."
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torchvision; print(f'torchvision: {torchvision.__version__}')"
python -c "import cv2; print(f'OpenCV: {cv2.__version__}')"
python -c "import numpy; print(f'NumPy: {numpy.__version__}')"
python -c "import scipy; print(f'SciPy: {scipy.__version__}')"
python -c "import matplotlib; print(f'Matplotlib: {matplotlib.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"

# Test critical imports
echo ">>> Testing critical imports..."
python -c "import matplotlib.pyplot as plt; print('matplotlib.pyplot OK')"
python -c "from datasets import load_dataset; print('datasets OK')"
python -c "import layoutparser as lp; print('layoutparser OK')"

# Download DeepSeek-OCR model (~6GB)
echo ">>> Downloading DeepSeek-OCR model (this may take a few minutes)..."
cd /tmp
if [ ! -d "DeepSeek-OCR" ]; then
    git lfs install
    git clone https://huggingface.co/deepseek-ai/DeepSeek-OCR
    cd DeepSeek-OCR && git lfs pull
else
    echo "DeepSeek-OCR already exists, skipping download"
fi

echo ""
echo "=========================================="
echo ">>> Setup Complete!"
echo "=========================================="
echo "Run your experiment with:"
echo "  cd ~/ML/src && python3 run_deepseek_experiment.py"
echo ""
echo "Or run 10 experiments:"
echo "  cd ~/ML/src && python3 run_10_experiments.py"
echo ""
