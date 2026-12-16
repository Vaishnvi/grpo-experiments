#!/bin/bash
set -x
source /usr/local/anaconda3/etc/profile.d/conda.sh
conda create -p $SCRATCH/envs/grpo -y python=3.11
conda activate $SCRATCH/envs/grpo
python -V
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128 || pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
pip install --no-cache-dir transformers trl peft datasets accelerate matplotlib
python -c "import torch, trl, transformers, peft, datasets; print('torch', torch.__version__, 'cuda_build', torch.version.cuda, 'trl', trl.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'datasets', datasets.__version__)"
echo ENV_SETUP_DONE
