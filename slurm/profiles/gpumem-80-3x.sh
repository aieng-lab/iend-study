# Three 80 GiB GPUs: backbone sharded over GPUs 1-2 (~150 GiB).
# >=80 GiB NVIDIA GPUs (A100 SXM 80G; H200 also matches, so this only widens eligibility).
# With 3 GPUs visible and no explicit training.base_model_device_map, the study shards the
# backbone automatically (study.config.effective_base_model_device_map; GPU 0 keeps the head).
SBATCH_PARTITION=gpu
SBATCH_GRES=gpu:3
SBATCH_CONSTRAINT='gpumem.80gib&nvidiagpu'
SBATCH_CPUS=12
SBATCH_MEM=192G
SBATCH_TIME=48:00:00
