"""Record whether this machine can see a CUDA GPU.

QLoRA training, 4-bit eval, and vLLM are not started when this file says no
GPU. The file is the record of that check, not a model score.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from text2sql.hardware import describe_hardware, utc_now


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Record whether a CUDA GPU is visible.")
    parser.add_argument("--output", type=Path, default=Path("results/gpu_check.json"))
    args = parser.parse_args(argv)
    hardware = describe_hardware()
    gpu = hardware.get("gpu")
    payload = {
        "measured": True,
        "what": "CUDA GPU check",
        "gpu_visible": gpu is not None,
        "reason": None
        if gpu is not None
        else "No NVIDIA GPU is visible (nvidia-smi is missing or returned nothing). Training, model eval, and vLLM were not started.",
        "date_utc": utc_now(),
        "command": " ".join(shlex.quote(part) for part in sys.argv),
        "hardware": hardware,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"gpu_visible": payload["gpu_visible"], "gpu": gpu}, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main(sys.argv[1:])
