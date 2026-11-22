"""CUDA health check, run at the start of every GPU job by slurm/study_run.sh (and by hand for a node).

    TRAIN_CMD='python slurm/cuda_check.py' srun -p gpu --gres=gpu:1 -w <node> \
        --time=00:05:00 --mem=8G bash slurm/study_run.sh

Checks every visible GPU with a float32 and a bfloat16 matmul. Exits non-zero on any CUDA failure, so a
broken node fails the job in seconds instead of silently running on the CPU.
"""

import socket
import sys

import torch


def main() -> int:
    print(f"host={socket.gethostname()} torch={torch.__version__} cuda_build={torch.version.cuda}")
    try:
        available = torch.cuda.is_available()
        n = torch.cuda.device_count() if available else 0
    except Exception as exc:  # noqa: BLE001 - a lost GPU can raise here
        print(f"FAIL: CUDA init raised {type(exc).__name__}: {exc}")
        return 2
    if not available or n == 0:
        print("FAIL: no usable CUDA device (torch.cuda.is_available() is False)")
        return 2
    for i in range(n):
        try:
            props = torch.cuda.get_device_properties(i)
            print(f"gpu{i}={props.name} memory_gib={props.total_memory / 2**30:.1f} capability={props.major}.{props.minor}")
            for dtype in (torch.float32, torch.bfloat16):
                x = torch.randn(2048, 2048, device=f"cuda:{i}", dtype=dtype)
                y = (x @ x).float().sum().item()
                torch.cuda.synchronize(i)
            print(f"gpu{i}: matmul ok")
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL: gpu{i} {type(exc).__name__}: {exc}")
            return 3
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
