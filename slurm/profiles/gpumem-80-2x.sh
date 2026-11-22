# Two 80 GiB GPUs: 8-9B weight-gradient methods (head on GPU 0, backbone+grads on GPU 1).
# >=80 GiB NVIDIA GPUs (A100 SXM 80G; H200 also matches, so this only widens eligibility).
# With 2 GPUs visible and no explicit training.base_model_device_map, the study shards the
# backbone automatically (study.config.effective_base_model_device_map; GPU 0 keeps the head).
SBATCH_PARTITION=gpu
SBATCH_GRES=gpu:2
SBATCH_CONSTRAINT='gpumem.80gib&nvidiagpu'
SBATCH_CPUS=8
SBATCH_MEM=128G
SBATCH_TIME=48:00:00
