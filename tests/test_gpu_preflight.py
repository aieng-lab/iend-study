import pytest

from study.gpu_preflight import assert_cuda_if_gpu_allocated, gpu_allocated


def test_gpu_allocated_detects_slurm_gres_variables():
    assert gpu_allocated({"SLURM_JOB_GPUS": "3"})
    assert gpu_allocated({"SLURM_GPUS_ON_NODE": "1"})
    assert not gpu_allocated({"SLURM_GPUS_ON_NODE": "0"})
    assert not gpu_allocated({})


def test_broken_cuda_on_a_gpu_node_fails_fast():
    with pytest.raises(RuntimeError, match="SBATCH_EXCLUDE=viserion"):
        assert_cuda_if_gpu_allocated(
            {"SLURM_JOB_GPUS": "3", "SLURMD_NODENAME": "viserion"}, cuda_available=lambda: False)


def test_working_cuda_and_cpu_only_jobs_pass():
    assert_cuda_if_gpu_allocated({"SLURM_JOB_GPUS": "0"}, cuda_available=lambda: True)
    assert_cuda_if_gpu_allocated({}, cuda_available=lambda: False)  # CPU profile / workstation: no allocation


def test_explicit_opt_out():
    assert_cuda_if_gpu_allocated(
        {"SLURM_JOB_GPUS": "0", "ALLOW_CPU_FALLBACK": "1"}, cuda_available=lambda: False)


def test_cuda_visible_devices_alone_counts_as_an_allocation():
    assert gpu_allocated({"CUDA_VISIBLE_DEVICES": "3"})
    assert not gpu_allocated({"CUDA_VISIBLE_DEVICES": ""})  # deliberate CPU run
    assert not gpu_allocated({"CUDA_VISIBLE_DEVICES": "NoDevFiles"})
    with pytest.raises(RuntimeError):
        assert_cuda_if_gpu_allocated({"CUDA_VISIBLE_DEVICES": "0"}, cuda_available=lambda: False)
