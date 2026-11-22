# Small models (<= ~2B parameters, peak <= ~18 GiB measured): L40 (skadi) and L40S (corellia); the RTX 3090 node
# viserion is OUT while its GPUs are lost (2026-10-21; add it back as 'viserion|skadi|corellia' and drop it from
# SLURM_EXCLUDE_NODES in gradiend_sae.env.sh when it is fixed). Deliberately NOT A100 / H200 -- those stay free
# for the 8B+ models.
# Node names are Slurm features, so the constraint needs no admin setup. Drop corellia (L40S) from the
# expression if the L40S node should be kept for other jobs.
SBATCH_PARTITION=gpu
SBATCH_GRES=gpu:1
SBATCH_CONSTRAINT='skadi|corellia'
SBATCH_CPUS=4
SBATCH_MEM=64G
SBATCH_TIME=48:00:00
