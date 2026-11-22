# One 80 GiB GPU plus 128G host RAM (CGA keeps its inert model-width encoder on the host).
# >=80 GiB NVIDIA GPUs (A100 SXM 80G; H200 also matches, so this only widens eligibility).
SBATCH_PARTITION=gpu
SBATCH_GRES=gpu:1
SBATCH_CONSTRAINT='gpumem.80gib&nvidiagpu'
SBATCH_CPUS=4
SBATCH_MEM=128G
SBATCH_TIME=48:00:00
