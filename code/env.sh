source /usr/local/anaconda3/etc/profile.d/conda.sh
conda activate $SCRATCH/envs/grpo
export HF_HOME=$SCRATCH/hf_cache
export TOKENIZERS_PARALLELISM=false
cd ~/grpo_efficiency
