"""Multi-GPU (A100) jobs shard the backbone automatically; nothing else changes."""

from study.config import effective_base_model_device_map, visible_gpu_count


def test_no_scheduled_gpus_means_no_device_map(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert visible_gpu_count() == 0
    assert effective_base_model_device_map({}) is None


def test_single_gpu_job_keeps_single_device_loading(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert effective_base_model_device_map({"torch_dtype": "bfloat16"}) is None


def test_multi_gpu_job_shards_automatically(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert visible_gpu_count() == 2
    assert effective_base_model_device_map({}) == "auto"
    assert effective_base_model_device_map(None) == "auto"


def test_explicit_config_always_wins(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    assert effective_base_model_device_map({"base_model_device_map": False}) is False
    assert effective_base_model_device_map({"base_model_device_map": "balanced"}) == "balanced"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert effective_base_model_device_map({"base_model_device_map": "auto"}) == "auto"


def test_runtime_device_map_does_not_move_the_config_hash(monkeypatch):
    from study.config import load_study_config

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    h1 = load_study_config(model="llama-3.1-8b", task="gender_en").config_hash()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    h2 = load_study_config(model="llama-3.1-8b", task="gender_en").config_hash()
    assert h1 == h2


def test_study_refuses_cpu_offload_for_every_backend(monkeypatch):
    from study.config import load_study_config, training_kwargs_from_config

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    cfg = load_study_config(model="gemma-3-27b-pt", task="gender_en")
    for backend in ("gradiend", "actiend", "agiend", "cga", "caga"):
        assert training_kwargs_from_config(cfg, backend=backend)["base_model_offload"] == "error"
