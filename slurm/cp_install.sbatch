#!/bin/bash
#SBATCH --job-name=cp_install
#SBATCH --partition=mit_preemptable
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/cp_install_%j.out
# Trial install of headless CellProfiler into envs/cellprofiler (project storage; caches under scratch/, not home).
set -uo pipefail
cd /orcd/data/edsun/001/jholz/claude_allowed/genai_project/nuclear_foundation_model
MF=/orcd/software/core/001/pkg/miniforge/25.11.0-0/bin
export CONDA_PKGS_DIRS=$PWD/scratch/conda_pkgs MAMBA_ROOT_PREFIX=$PWD/scratch/mamba_root PIP_CACHE_DIR=$PWD/scratch/pip_cache
[ -d envs/cellprofiler ] || timeout 2700 $MF/mamba create -y -p $PWD/envs/cellprofiler -c conda-forge -c bioconda python=3.9 cellprofiler
envs/cellprofiler/bin/python -c "import cellprofiler_core, cellprofiler; print('cellprofiler', cellprofiler.__version__)"
