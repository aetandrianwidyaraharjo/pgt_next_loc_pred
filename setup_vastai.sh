#!/bin/bash
set -e

ENV_NAME=py39
PYTHON_VERSION=3.9

mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh

source ~/miniconda3/bin/activate

conda init --all

apt-get update -y
apt-get install -y tmux git

conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

conda install -n base -y -c conda-forge conda-libmamba-solver
conda config --set solver libmamba
conda config --set channel_priority strict

conda create -y -n $ENV_NAME python=$PYTHON_VERSION pip

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $ENV_NAME

python --version

conda install -y -c pytorch \
  pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3


conda install -y "mkl=2021.4.0" --override-channels -c defaults --no-update-deps

python -c "import torch; print('torch', torch.__version__, '— CUDA:', torch.cuda.is_available())"

pip install --no-cache-dir \
  trackintel==1.2.4 \
  gensim \
  easydict \
  PyYAML \
  transformers==4.16.2 \
  "numpy<2"

git config --global user.email "etd@etd.com"
git config --global user.name "etd"

echo "Activate with:"
echo "  conda activate $ENV_NAME"
