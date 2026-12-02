#!/bin/bash
# Create the project env on project storage (home is at its inode quota).
set -euo pipefail
ROOT=/orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
export CONDA_PKGS_DIRS=$ROOT/.cache/conda_pkgs PIP_CACHE_DIR=$ROOT/.cache/pip
source /home/jholz/miniconda3/etc/profile.d/conda.sh
conda create -y -p $ROOT/.env python=3.11
$ROOT/.env/bin/pip install torch torchvision timm h5py scanpy anndata pyarrow pandas "zarr<3" tifffile imagecodecs \
  scikit-image scikit-learn shapely pyyaml leidenalg igraph matplotlib openpyxl
$ROOT/.env/bin/pip freeze > $ROOT/requirements.lock.txt
