"""Console entrypoint `baffle-modal` installed via `pip install -e .`."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent / "ephemeral_vllm.py"


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="baffle-modal",
        description="Launch ephemeral E2EE Modal Multi-GPU worker (4xh100 | 4xb200) for baffle.",
    )
    parser.add_argument("--model", default="deepseek-v4.1-flash-1017", help="HF repo or alias")
    parser.add_argument("--gpu", default="4xh100", help="GPU preset (4xh100, 4xb200, 2xh100, 2xb200, 1xh100, 1xb200)")
    parser.add_argument("--max-model-len", type=int, default=65536, help="Max context window")
    parser.add_argument("--idle-kill-sec", type=int, default=300, help="Dead-man idle self-destruct seconds")
    args = parser.parse_args()

    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    cmd = [
        sys.executable,
        "-m",
        "modal",
        "run",
        str(SCRIPT_PATH),
        "--model",
        args.model,
        "--gpu",
        args.gpu,
        "--max-model-len",
        str(args.max_model_len),
        "--idle-kill-sec",
        str(args.idle_kill_sec),
    ]
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())