"""Console entrypoint `baffle-modal` installed via `pip install -e .`."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parent / "ephemeral_vllm.py"


BAFFLE_PREFIXES = ("baffle-", "fedbot-", "modal_worker.py", "ephemeral_vllm.py", "forge_trainer.py", "forge_distill.py", "inkling_quant.py")


def _is_baffle_app(row: dict) -> bool:
    desc = str(row.get("description") or "").strip()
    if not desc:
        return False
    low = desc.lower()
    return desc.startswith("baffle-") or any(tok in low for tok in BAFFLE_PREFIXES)


def _teardown(argv: list[str], env: dict[str, str]) -> int:
    import json

    p = argparse.ArgumentParser(prog="baffle-modal teardown", description="Destroy active Modal app instances.")
    p.add_argument("app_ids", nargs="*", help="Explicit ap-... IDs to stop")
    p.add_argument("-a", "--all", action="store_true", help="Destroy all non-stopped workspace Modal apps")
    p.add_argument("-n", "--dry-run", action="store_true", help="List matching apps without stopping")
    args = p.parse_args(argv)

    if args.app_ids:
        targets = [{"app_id": aid, "description": "", "state": ""} for aid in args.app_ids]
    else:
        proc = subprocess.run(
            [sys.executable, "-W", "ignore", "-m", "modal", "app", "list", "--json"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            sys.stderr.write(f"Failed to list Modal apps: {(proc.stderr or proc.stdout).strip()}\n")
            return 1
        rows = json.loads(proc.stdout or "[]")
        active = [r for r in rows if isinstance(r, dict) and r.get("app_id") and r.get("state") != "stopped"]
        targets = active if args.all else [r for r in active if _is_baffle_app(r)]

    if args.dry_run:
        for t in targets:
            print(f"{t['app_id']}  [{t.get('state') or 'active'}]  {t.get('description') or '-'}")
        return 0

    if not targets:
        print("No active Modal app instances to tear down.")
        return 0

    rc = 0
    for t in targets:
        aid = t["app_id"]
        stop = subprocess.run(
            [sys.executable, "-W", "ignore", "-m", "modal", "app", "stop", aid],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if stop.returncode == 0:
            desc = f" ({t['description']})" if t.get("description") else ""
            print(f"Destroyed Modal app {aid}{desc}")
        else:
            sys.stderr.write(f"Failed to stop {aid}: {(stop.stderr or stop.stdout).strip()}\n")
            rc = 1
    return rc


def main() -> int:
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    if len(sys.argv) > 1 and sys.argv[1].lower() in ("teardown", "kill", "down", "stop"):
        return _teardown(sys.argv[2:], env)

    parser = argparse.ArgumentParser(
        prog="baffle-modal",
        description="Launch or tear down ephemeral E2EE Modal Multi-GPU workers (4xh100 | 4xb200) for baffle.",
    )
    parser.add_argument("--model", default="deepseek-v4.1-flash-1017", help="HF repo or alias")
    parser.add_argument("--gpu", default="4xh100", help="GPU preset (4xh100, 4xb200, 2xh100, 2xb200, 1xh100, 1xb200)")
    parser.add_argument("--max-model-len", type=int, default=65536, help="Max context window")
    parser.add_argument("--idle-kill-sec", type=int, default=300, help="Dead-man idle self-destruct seconds")
    args = parser.parse_args()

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