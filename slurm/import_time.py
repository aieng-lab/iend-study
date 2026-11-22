"""Where do the seconds of `import sae_lens` go?  Run through slurm/study_run.sh on a compute node:

    TRAIN_CMD='python slurm/import_time.py' srun -p gpu --gres=gpu:1 -C "viserion|corellia" \
        --time=00:15:00 --mem=8G bash slurm/study_run.sh

Prints the wall time of a few heavy imports in this order, then the slowest imports from
`python -X importtime -c "import sae_lens"` (cumulative microseconds), so a network wait or a slow
dependency stands out.
"""

import subprocess
import sys
import time


def timed(module: str) -> None:
    t0 = time.perf_counter()
    try:
        __import__(module)
        status = "ok"
    except Exception as exc:  # noqa: BLE001
        status = f"FAILED {type(exc).__name__}: {exc}"
    print(f"import {module:<16s} {time.perf_counter() - t0:7.1f} s  {status}", flush=True)


def main() -> int:
    for module in ("torch", "transformers", "datasets", "wandb", "plotly", "transformer_lens", "sae_lens"):
        timed(module)

    # Second pass in a fresh process: which sub-imports dominate?
    proc = subprocess.run(
        [sys.executable, "-X", "importtime", "-c", "import sae_lens"],
        capture_output=True,
        text=True,
    )
    rows = []
    for line in proc.stderr.splitlines():
        if line.startswith("import time:") and "|" in line:
            parts = [p.strip() for p in line[len("import time:"):].split("|")]
            if len(parts) == 3 and parts[1].isdigit():
                rows.append((int(parts[1]), parts[2]))
    rows.sort(reverse=True)
    print("\nslowest cumulative imports in a fresh `import sae_lens` (seconds):")
    for cumulative_us, name in rows[:15]:
        print(f"  {cumulative_us / 1e6:7.1f}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
