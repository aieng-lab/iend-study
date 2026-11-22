# Four 80 GiB GPUs: 27-35B weight-gradient methods, backbone over GPUs 1-3 (~220 GiB).
# >=80 GiB NVIDIA GPUs (A100 SXM 80G; H200 also matches, so this only widens eligibility).
# With 4 GPUs visible and no explicit training.base_model_device_map, the study shards the
# backbone automatically (study.config.effective_base_model_device_map; GPU 0 keeps the head).
SBATCH_PARTITION=gpu
SBATCH_GRES=gpu:4
SBATCH_CONSTRAINT='gpumem.80gib&nvidiagpu'
SBATCH_CPUS=16
SBATCH_MEM=256G
SBATCH_TIME=48:00:00
