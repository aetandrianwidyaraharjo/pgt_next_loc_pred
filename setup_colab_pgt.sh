#!/bin/bash
set -e

unset PYTHONPATH
unset PYTHONHOME

sudo apt-get update -y

sudo apt-get install -y wget curl bzip2 ca-certificates tmux

MINIFORGE_DIR="/content/miniforge"

if [ ! -d "$MINIFORGE_DIR" ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O /content/miniforge.sh
  bash /content/miniforge.sh -b -p "$MINIFORGE_DIR"
else
  echo "Miniforge already installed."
fi

source "$MINIFORGE_DIR/etc/profile.d/conda.sh"

ENV_NAME="py39"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" python=3.9 pip -c conda-forge --override-channels
else
  echo "Conda environment '$ENV_NAME' already exists."
fi

conda activate "$ENV_NAME"

python --version
which python

python -m pip install --upgrade pip setuptools wheel


python -m pip install --no-cache-dir \
  torch==1.12.0+cu113 \
  torchvision==0.13.0+cu113 \
  torchaudio==0.12.0 \
  trackintel==1.2.4 \
  gensim \
  easydict \
  PyYAML \
  transformers==4.16.2 \
  "numpy<2" \
  --extra-index-url https://download.pytorch.org/whl/cu113


python -c "import sys, torch; print('Python:', sys.version); print('Torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"


sed -i '/# Auto activate Python 3.9 environment/,+4d' ~/.bashrc || true

cat << 'EOF' >> ~/.bashrc


unset PYTHONPATH
unset PYTHONHOME
source /content/miniforge/etc/profile.d/conda.sh
conda activate py39
EOF

echo "Done"

sudo apt install -y tmux


