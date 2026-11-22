# Two 80 GiB GPUs plus 128G host RAM: 27B activation-space methods (ACTIEND/CAGA/SAE/CAA).
# >=80 GiB NVIDIA GPUs (A100 SXM 80G; H200 also matches, so this only widens eligibility).
# The backbone is device-mapped across the GPUs (trainer path: GPU 0 keeps the head, backbone on
# GPU 1; SAE/CAA path: weights balanced over both). Never offloaded: assert_no_cpu_offload raises.
SBATCH_PARTITION=gpu
SBATCH_GRES=gpu:2
SBATCH_CONSTRAINT='gpumem.80gib&nvidiagpu'
SBATCH_CPUS=8
SBATCH_MEM=128G
SBATCH_TIME=48:00:00
