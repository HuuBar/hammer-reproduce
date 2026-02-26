#!/bin/bash
# HAMMER 复现 - AutoDL 环境准备脚本

set -e

echo "=========================================="
echo "HAMMER Reproduction - Environment Setup"
echo "=========================================="

# 1. 检查 CUDA
echo "Checking CUDA..."
nvidia-smi
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"

# 2. 创建虚拟环境（可选）
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

source venv/bin/activate

# 3. 安装依赖
echo "Installing dependencies..."
pip install --upgrade pip

# 基础依赖
pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.46.0
pip install datasets==3.0.0
pip install accelerate==1.0.0
pip install peft==0.13.0
pip install sentence-transformers==3.2.0
pip install scikit-learn==1.5.0
pip install networkx==3.3
pip install scipy==1.14.0
pip install pyyaml==6.0.2
pip install wandb==0.18.0
pip install tqdm==4.66.0

# 4. 创建目录结构
echo "Creating directory structure..."
mkdir -p outputs
mkdir -p logs
mkdir -p data

# 5. 下载模型（可选，也可以运行时自动下载）
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Activate environment: source venv/bin/activate"
echo "2. Run training: python train_hammer.py --config config/default.yaml"
echo ""
echo "To run with 3B model:"
echo "  python train_hammer.py --config config/default.yaml"
echo ""
echo "To run with 7B model:"
echo "  python train_hammer.py --config config/default_7b.yaml"
echo ""
