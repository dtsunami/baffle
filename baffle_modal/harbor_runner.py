"""Disaggregated Air-Gapped Modal Harbor Sandbox & Verifier Runner (`baffle_modal/harbor_runner.py`).

Implements `nemochonk.md` §4 and `ultraterminal.md` §4 (`UT-PC-3` & `UT-PC-4`):
  - Zero local Docker on the operator's machine.
  - Strictly ZERO network access for the LLM during Phase-1 execution (`block_network=True`).
  - Streams live structured `BAFFLE_UT_EVENT {...}` telemetry on every stage (`staging`, `task_start`,
    `task_step`, `task_done`, `app_ready`) so `ModalFlowPane` renders real-time progress in the Ink TUI!
  - Exact Harbor Dockerfile & `task.toml` fidelity:
      * Parses `WORKDIR`, `ENV`, and `COPY <src> <dst>` from `environment/Dockerfile` (e.g. `COPY sysctl.conf /etc/sysctl.conf`,
        `COPY input/ /home/user/input/`, `COPY workspace/ /workspace/`) plus `[environment] workdir` and
        `[verifier] artifact_paths` from `task.toml`.
      * Executes `environment/setup/setup.sh` (e.g. `arvo` anti-leak `/root/fix_binary` scrub + `/logs/artifacts` init)
        inside Phase 1 before Turn 1 begins.
      * Snapshots all mutated target paths (`workdir`, `/app`, `/workdir`, `/workspace`, `/logs/artifacts`,
        `/usr/local/bin`, `/usr/bin/bcache`, `artifact_paths`, and `COPY` destinations like `/etc/sysctl.conf`)
        from Phase 1 into the clean Phase-2 verifier container.
"""

from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import threading
import os
import posixpath
import re
import shutil
import sys
import tarfile
import tempfile
import time
import tomllib
from pathlib import Path
from typing import Any

import modal

APP_NAME = "baffle-ut-harbor"
UT_CACHE_VOL_NAME = "baffle-ut-cache"
DATASET_REPO = "harness-hub/UltraTerminal"

ut_vol = modal.Volume.from_name(UT_CACHE_VOL_NAME, create_if_missing=True)

# CRITICAL: Keep `HF_HOME` and `HF_XET_CACHE` on container-local `/tmp` — NEVER inside `/ut_cache`!
# `hf_xet`'s background Rust runtime holds `xet/logs/xet_*.log` open for the lifetime of the Python
# worker process; placing `HF_HOME` on the mounted Modal Volume causes `ut_vol.reload()` on reused
# `.starmap()` containers to crash with `there are open files preventing the operation: path hf/xet/logs/... is open`.
stager_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub[hf_transfer]>=0.34.0")
    .env(
        {
            "DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/tmp/hf_cache",
            "HF_XET_CACHE": "/tmp/hf_xet_cache",
        }
    )
    .add_local_python_source("baffle_modal")
)


def _configure_ephemeral_hf_env() -> None:
    """Pin `HF_HOME` and `HF_XET_CACHE` onto container-local `/tmp` before importing `huggingface_hub`."""
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.environ["HF_XET_CACHE"] = "/tmp/hf_xet_cache"


def _reload_ut_vol_safe() -> None:
    """Reload `baffle-ut-cache` without crashing if a reused container holds an open file descriptor."""
    try:
        ut_vol.reload()
    except Exception as exc:
        if "open files preventing the operation" in str(exc):
            sys.stderr.write(f"[harbor] Note: skipped ut_vol.reload() due to open handle ({exc})\n")
            sys.stderr.flush()
        else:
            raise

app = modal.App(APP_NAME)

_ENVIRONMENT_META_FILENAMES = frozenset(
    {
        "Dockerfile",
        "docker-compose.yaml",
        "docker-compose.yml",
        "pull_bucket.py",
        "fetch_data.py",
        "data_manifest.json",
    }
)


def emit_ut_event(event_type: str, **fields: Any) -> None:
    """Emit an unbuffered NDJSON telemetry line consumed by `ModalFlowPane` in `UtBenchController`."""
    payload = {"event": event_type, "ts": round(time.time(), 3), **fields}
    sys.stderr.write("BAFFLE_UT_EVENT " + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stderr.flush()


def parse_task_toml(toml_text: str) -> dict[str, Any]:
    """Parse Harbor `task.toml` and extract canonical timeouts, workdir, artifact_paths, network policy, and verifier env."""
    raw = tomllib.loads(toml_text) if toml_text.strip() else {}
    env_sec = raw.get("environment") if isinstance(raw.get("environment"), dict) else {}
    ver_sec = raw.get("verifier") if isinstance(raw.get("verifier"), dict) else {}
    ag_sec = raw.get("agent") if isinstance(raw.get("agent"), dict) else {}
    meta_sec = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}

    net_mode = str(env_sec.get("network_mode") or "no-network").strip().lower()
    allow_net = bool(env_sec.get("allow_internet", False)) and net_mode not in ("no-network", "none", "offline")

    raw_mem = env_sec.get("memory_mb") or env_sec.get("memory") or 2048
    if isinstance(raw_mem, str):
        m_num = re.match(r"^(\d+(?:\.\d+)?)\s*([gGmM])?", raw_mem.strip())
        if m_num:
            val = float(m_num.group(1))
            unit = (m_num.group(2) or "m").lower()
            mem_mb = int(val * 1024) if unit == "g" else int(val)
        else:
            mem_mb = 2048
    else:
        mem_mb = int(raw_mem)

    top_artifacts = raw.get("artifacts") if isinstance(raw.get("artifacts"), list) else []
    ver_artifacts = ver_sec.get("artifact_paths") if isinstance(ver_sec.get("artifact_paths"), list) else []
    artifact_paths = [
        str(p).strip()
        for p in [*top_artifacts, *ver_artifacts]
        if isinstance(p, str) and str(p).strip().startswith("/") and not str(p).strip().startswith("/logs/verifier")
    ]

    strict_offline = meta_sec.get("strict_offline_ready")
    needs_online_pkg = bool(
        meta_sec.get("setup_requires_apt_packages")
        or meta_sec.get("setup_requires_online_packages")
        or (strict_offline is False)
    )

    return {
        "raw": raw,
        "docker_image": str(env_sec.get("docker_image") or ""),
        "workdir": str(env_sec.get("workdir") or "").strip(),
        "cli_entrypoint": str(env_sec.get("cli_entrypoint") or "").strip(),
        "cpus": max(1.0, float(env_sec.get("cpus") or 2.0)),
        "memory_mb": max(1024, min(16384, mem_mb)),
        "block_network": not allow_net,
        "network_mode": net_mode,
        "env_vars": {str(k): str(v) for k, v in (env_sec.get("env") or {}).items()} if isinstance(env_sec.get("env"), dict) else {},
        "verifier_env": {str(k): str(v) for k, v in (ver_sec.get("env") or {}).items()} if isinstance(ver_sec.get("env"), dict) else {},
        "verifier_timeout_sec": max(30, min(900, int(float(ver_sec.get("timeout_sec") or 180.0)))),
        "verifier_environment_mode": str(ver_sec.get("environment_mode") or "").strip().lower(),
        "agent_timeout_sec": max(60, min(1800, int(float(ag_sec.get("timeout_sec") or 600.0)))),
        "data_staging_mode": str(meta_sec.get("data_staging_mode") or ""),
        "artifact_paths": list(dict.fromkeys(artifact_paths)),
        "strict_offline_ready": strict_offline is not False,
        "setup_requires_online_packages": needs_online_pkg,
    }


def parse_dockerfile_directives(dockerfile_text: str) -> dict[str, Any]:
    """Extract `FROM`, `WORKDIR`, `ENV` pairs, `ENTRYPOINT`, `COPY <src> <dst>` mappings, and
    `RUN` setup lines from `environment/Dockerfile`.
    """
    joined_lines: list[str] = []
    buf = ""
    for raw_ln in (dockerfile_text or "").splitlines():
        stripped = raw_ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            joined_lines.append((buf + stripped).strip())
            buf = ""
    if buf.strip():
        joined_lines.append(buf.strip())

    from_image = ""
    cur_workdir = ""
    env_map: dict[str, str] = {}
    copies: list[tuple[str, str]] = []
    safe_runs: list[str] = []
    network_runs: list[str] = []
    entrypoint: list[str] = []

    for ln in joined_lines:
        m_from = re.match(r"^FROM\s+(?:--platform=\S+\s+)?([^\s#]+)", ln, re.IGNORECASE)
        if m_from:
            from_image = m_from.group(1).strip()
            continue

        m_wd = re.match(r"^WORKDIR\s+([^\s#]+)", ln, re.IGNORECASE)
        if m_wd:
            cur_workdir = m_wd.group(1).strip().strip('"').strip("'")
            continue

        m_env = re.match(r"^ENV\s+(.+)$", ln, re.IGNORECASE)
        if m_env:
            rest = m_env.group(1).strip()
            default_sys_env = {
                "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "HOME": "/root",
            }

            def _expand_df_env(raw_val: str) -> str:
                # Expand `$PATH` / `${PATH}` in Dockerfile `ENV` directives so passing `env=...` to
                # `modal.Sandbox.create("sleep", "infinity")` never overwrites `PATH` with literal `"$PATH"`!
                lookup = {**default_sys_env, **env_map}
                return re.sub(
                    r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)",
                    lambda m: lookup.get(m.group(1) or m.group(2) or "", ""),
                    raw_val,
                )

            for kv in re.findall(r'([A-Za-z_][A-Za-z0-9_]*)=("[^"]*"|\'[^\']*\'|\S+)', rest):
                env_map[kv[0]] = _expand_df_env(kv[1].strip('"').strip("'"))
            if "=" not in rest:
                parts = rest.split(None, 1)
                if len(parts) == 2:
                    env_map[parts[0]] = _expand_df_env(parts[1].strip('"').strip("'"))
            continue

        m_ep = re.match(r"^ENTRYPOINT\s+(.+)$", ln, re.IGNORECASE)
        if m_ep:
            ep_raw = m_ep.group(1).strip()
            if ep_raw.startswith("["):
                try:
                    parsed_ep = json.loads(ep_raw)
                    if isinstance(parsed_ep, list):
                        entrypoint = [str(x) for x in parsed_ep]
                except ValueError:
                    pass
            elif ep_raw:
                entrypoint = ["/bin/sh", "-c", ep_raw]
            continue

        m_cp = re.match(r"^COPY\s+(.*)$", ln, re.IGNORECASE)
        if m_cp:
            cp_rest = m_cp.group(1).strip()
            if cp_rest.startswith("--from="):
                continue
            tokens = [t.strip('"').strip("'") for t in cp_rest.split() if not t.startswith("--")]
            if len(tokens) >= 2:
                src, dst = tokens[0], tokens[-1]
                if not dst.startswith("/"):
                    base_wd = cur_workdir or "/app"
                    dst = posixpath.normpath(posixpath.join(base_wd, dst))
                copies.append((src, dst))
            continue

        m_run = re.match(r"^RUN\s+(.+)$", ln, re.IGNORECASE)
        if m_run:
            cmd = m_run.group(1).strip()
            # Separate network package-install `RUN` lines (`apt-get`, `pip install`, `R install.packages`, `install2.r`, `curl`)
            # from offline filesystem setup commands (`printf ... > /usr/local/bin/bcache`, `useradd`, `ln -sf`).
            if re.search(r"\b(?:apt-get|apt|apk|yum|pip3?\s+install|install\.packages|install2\.r|curl|wget)\b", cmd):
                network_runs.append(cmd)
            else:
                safe_runs.append(cmd)

    # Ignore generic passthrough entrypoints like `["/bin/sh", "-c", "exec \"$@\"", "-"]`
    has_custom_entrypoint = bool(
        entrypoint
        and entrypoint[0] not in ("/bin/sh", "sh", "/bin/bash", "bash")
    )

    return {
        "from_image": from_image,
        "workdir": cur_workdir,
        "env": env_map,
        "copies": copies,
        "safe_runs": safe_runs,
        "network_runs": network_runs,
        "entrypoint": entrypoint if has_custom_entrypoint else [],
    }


def detect_dockerfile_workdir(dockerfile_text: str, task_toml: dict[str, Any] | None = None) -> str:
    """Resolve effective `WORKDIR`: `Dockerfile WORKDIR` -> `task.toml [environment].workdir` -> bucket heuristic -> `/app`."""
    df_info = parse_dockerfile_directives(dockerfile_text)
    if df_info["workdir"]:
        return df_info["workdir"]
    if task_toml:
        if task_toml.get("workdir"):
            return str(task_toml["workdir"])
        env_v = task_toml.get("env_vars") or {}
        if "BUCKET_PREFIX" in env_v or task_toml.get("data_staging_mode") == "hf_bucket_host_stage":
            return "/workdir"
    return "/app"


def parse_verifier_reward(reward_txt: str, *, stratum: str = "", details_json: str = "") -> tuple[float | None, str]:
    """Parse `/logs/verifier/reward.txt` into normalized `[0.0, 1.0]` reward (or `(None, 'void_...')` on judge/infra error)."""
    if details_json.strip():
        try:
            d_obj = json.loads(details_json)
            if isinstance(d_obj, dict) and d_obj.get("judge_error"):
                return None, f"void_judge_error:{str(d_obj['judge_error'])[:120]}"
        except ValueError:
            pass

    s = (reward_txt or "").strip()
    if not s:
        return None, "void_missing_reward_txt"
    first_token = s.splitlines()[-1].strip()
    try:
        val = float(first_token)
    except ValueError:
        m = re.search(r"(-?\d+(?:\.\d+)?)", first_token)
        if not m:
            return None, f"void_unparseable_reward:{first_token[:60]}"
        val = float(m.group(1))

    if val > 1.0001 or stratum == "dataworld_bench":
        if val > 1.0:
            val = val / 100.0
    return max(0.0, min(1.0, round(val, 4))), "ok"


def build_tar_bytes_from_files(files_map: dict[str, bytes]) -> bytes:
    """Pack `{rel_posix_path: raw_bytes}` into an in-memory gzipped tar archive."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_p, data in sorted(files_map.items()):
            clean = rel_p.lstrip("/").replace("\\", "/")
            if not clean or ".." in clean.split("/"):
                continue
            ti = tarfile.TarInfo(name=clean)
            ti.size = len(data)
            ti.mode = 0o755 if clean.endswith((".sh", ".py")) else 0o644
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def map_environment_files_to_container_root(
    env_dir: Path,
    workdir: str,
    dockerfile_copies: list[tuple[str, str]],
) -> tuple[dict[str, bytes], list[str]]:
    """Map `bundle/environment/*` files to their exact container paths honoring `Dockerfile` `COPY` rules."""
    out_files: dict[str, bytes] = {}
    tracked_targets: list[str] = []
    if not env_dir.is_dir():
        return out_files, tracked_targets

    handled_env_rels: set[str] = set()
    for src_raw, dst_abs in dockerfile_copies:
        src_clean = src_raw.strip("/").replace("\\", "/")
        if not src_clean:
            continue
        src_path = env_dir / src_clean
        dst_clean = dst_abs.lstrip("/")
        if src_path.is_file():
            rel_key = src_path.relative_to(env_dir).as_posix()
            if rel_key in _ENVIRONMENT_META_FILENAMES:
                continue
            # If dst ended with `/`, place filename inside dst directory
            target_rel = f"{dst_clean.rstrip('/')}/{src_path.name}" if dst_abs.endswith("/") else dst_clean
            out_files[target_rel] = src_path.read_bytes()
            handled_env_rels.add(rel_key)
            tracked_targets.append("/" + target_rel)
        elif src_path.is_dir():
            for p in sorted(src_path.rglob("*")):
                if not p.is_file():
                    continue
                rel_key = p.relative_to(env_dir).as_posix()
                sub_rel = p.relative_to(src_path).as_posix()
                target_rel = f"{dst_clean.rstrip('/')}/{sub_rel}"
                out_files[target_rel] = p.read_bytes()
                handled_env_rels.add(rel_key)
            tracked_targets.append("/" + dst_clean.rstrip("/"))

    wd_clean = workdir.lstrip("/")
    for p in sorted(env_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(env_dir).as_posix()
        if rel in handled_env_rels or rel in _ENVIRONMENT_META_FILENAMES or rel.startswith("setup/"):
            continue
        out_files[f"{wd_clean}/{rel}"] = p.read_bytes()

    return out_files, list(dict.fromkeys(tracked_targets))


@app.function(
    image=stager_image,
    cpu=4.0,
    memory=8192,
    volumes={"/ut_cache": ut_vol},
    timeout=1800,
)
def stage_ultraterminal_task_bundle(row: dict[str, Any], hf_token: str = "") -> dict[str, Any]:
    """Download & cache one UltraTerminal task bundle + any external input data onto `baffle-ut-cache` ($0 GPU)."""
    _configure_ephemeral_hf_env()
    from huggingface_hub import HfApi, hf_hub_download

    tid = str(row["task_id"]).strip()
    safe_tid = re.sub(r"[^A-Za-z0-9_.-]+", "_", tid)
    stage_root = Path(f"/ut_cache/tasks/{safe_tid}")
    ready_file = stage_root / ".baffle_staged_v5.json"
    if ready_file.is_file():
        try:
            return json.loads(ready_file.read_text(encoding="utf-8"))
        except ValueError:
            pass

    _reload_ut_vol_safe()
    if ready_file.is_file():
        try:
            return json.loads(ready_file.read_text(encoding="utf-8"))
        except ValueError:
            pass

    bundle_dir = stage_root / "bundle"
    if not (bundle_dir / "task.toml").is_file():
        if stage_root.exists():
            shutil.rmtree(stage_root, ignore_errors=True)
        bundle_dir.mkdir(parents=True, exist_ok=True)

        api = HfApi(token=hf_token or None)
        src_repo = str(row.get("task_repo") or DATASET_REPO)
        src_rev = str(row.get("task_revision") or "main")
        task_path = str(row["task_path"]).strip("/")

        if row.get("bundle_archive"):
            arch_p = Path(
                hf_hub_download(
                    repo_id=DATASET_REPO,
                    filename=str(row["bundle_archive"]),
                    repo_type="dataset",
                    token=hf_token or None,
                )
            )
            with tempfile.TemporaryDirectory() as tmp_ex:
                with tarfile.open(arch_p) as tf:
                    tf.extractall(tmp_ex, filter="data")
                extracted_task = Path(tmp_ex) / task_path
                if not extracted_task.is_dir():
                    candidates = list(Path(tmp_ex).rglob("task.toml"))
                    if not candidates:
                        raise RuntimeError(f"task.toml missing from archive for {tid}")
                    extracted_task = candidates[0].parent
                shutil.copytree(extracted_task, bundle_dir, dirs_exist_ok=True)
        else:
            tree = list(
                api.list_repo_tree(
                    src_repo,
                    path_in_repo=task_path,
                    recursive=True,
                    repo_type="dataset",
                    revision=src_rev,
                )
            )
            file_entries = [f.path for f in tree if hasattr(f, "size")]
            if not file_entries:
                raise RuntimeError(f"No files found in {src_repo}@{src_rev}:{task_path}")
            with tempfile.TemporaryDirectory() as tmp_dl:
                for fpath in file_entries:
                    dl_p = Path(
                        hf_hub_download(
                            repo_id=src_repo,
                            filename=fpath,
                            repo_type="dataset",
                            revision=src_rev,
                            local_dir=tmp_dl,
                            token=hf_token or None,
                        )
                    )
                    rel = os.path.relpath(dl_p, Path(tmp_dl) / task_path)
                    dst = bundle_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dl_p, dst)

    toml_txt = (bundle_dir / "task.toml").read_text(encoding="utf-8") if (bundle_dir / "task.toml").is_file() else ""
    parsed_toml = parse_task_toml(toml_txt)
    df_txt = (
        (bundle_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
        if (bundle_dir / "environment" / "Dockerfile").is_file()
        else ""
    )
    df_info = parse_dockerfile_directives(df_txt)
    workdir = detect_dockerfile_workdir(df_txt, parsed_toml)

    extra_mounts_dir = stage_root / "extra_root"
    extra_mounts_dir.mkdir(parents=True, exist_ok=True)

    env_vars = {**df_info["env"], **parsed_toml["env_vars"]}
    # Only hit remote HF Bucket if `environment/input/` was NOT already bundled in the task folder!
    bundled_input = bundle_dir / "environment" / "input"
    has_bundled_input = bundled_input.is_dir() and any(p.is_file() for p in bundled_input.rglob("*"))
    if "BUCKET_PREFIX" in env_vars and not has_bundled_input:
        from huggingface_hub import download_bucket_files, list_bucket_tree

        bucket_id = env_vars.get("HF_BUCKET") or "AdithyaSK/jupyter-agent-kaggle-all"
        b_prefix = env_vars["BUCKET_PREFIX"].rstrip("/") + "/"
        input_dest = extra_mounts_dir / "home" / "user" / "input"
        input_dest.mkdir(parents=True, exist_ok=True)
        if not any(input_dest.iterdir()):
            targets = [
                (it.path, str(input_dest / Path(it.path).name))
                for it in list_bucket_tree(bucket_id, prefix=b_prefix, recursive=True, token=hf_token or None)
                if getattr(it, "type", None) == "file"
            ]
            if targets:
                download_bucket_files(bucket_id, files=targets, token=hf_token or None)

    manifest_p = bundle_dir / "environment" / "data_manifest.json"
    if manifest_p.is_file():
        m_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
        m_repo = str(m_obj["dataset_repo"])
        m_rev = str(m_obj["pinned_revision"])
        data_dest = extra_mounts_dir / "app" / "data"
        data_dest.mkdir(parents=True, exist_ok=True)
        for ent in m_obj.get("files") or []:
            out_f = data_dest / str(ent["rel_path"])
            if out_f.is_file():
                continue
            dl_f = Path(
                hf_hub_download(
                    repo_id=m_repo,
                    filename=str(ent["repo_path"]),
                    repo_type="dataset",
                    revision=m_rev,
                    token=hf_token or None,
                )
            )
            out_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dl_f, out_f)

    env_dir = bundle_dir / "environment"
    _, copy_targets = map_environment_files_to_container_root(env_dir, workdir, df_info["copies"])
    setup_sh_txt = (
        (env_dir / "setup" / "setup.sh").read_text(encoding="utf-8")
        if (env_dir / "setup" / "setup.sh").is_file()
        else ""
    )
    export_diff_sh_txt = (
        (env_dir / "setup" / "export_agent_diff.sh").read_text(encoding="utf-8")
        if (env_dir / "setup" / "export_agent_diff.sh").is_file()
        else ""
    )
    test_sh_txt = (
        (bundle_dir / "tests" / "test.sh").read_text(encoding="utf-8")
        if (bundle_dir / "tests" / "test.sh").is_file()
        else ""
    )
    row_meta = row.get("_meta") if isinstance(row.get("_meta"), dict) else {}
    stratum = str(row.get("_stratum") or row.get("pool") or "")
    from_img = df_info.get("from_image") or ""
    non_uth_base = bool(from_img and "uth-base" not in from_img)
    needs_dockerfile_build = bool(
        df_txt.strip()
        and stratum != "dataworld_bench"
        and (
            parsed_toml["setup_requires_online_packages"]
            or not parsed_toml["strict_offline_ready"]
            or row_meta.get("setup_requires_apt_packages") is True
            or row_meta.get("strict_offline_ready") is False
            or (non_uth_base and stratum in ("seta_evolve_heldout", "termgrade_heldout"))
        )
    )
    # When a task's `Dockerfile` uses a non-`uth-base` base image (e.g. `python:3.11-slim`, `rocker/tidyverse:4.4.0`),
    # `/opt/verifier_venv/bin/pytest` is not pre-baked, so ensure `pytest` is installed at image-build time!
    needs_pytest = (
        (("pytest" in test_sh_txt or "pytest" in df_txt) and "/opt/verifier_venv" not in test_sh_txt)
        or (needs_dockerfile_build and non_uth_base and "pytest" in test_sh_txt)
    )
    needs_pytest_timeout = "--timeout" in test_sh_txt or "pytest-timeout" in df_txt

    cached_img_file = stage_root / ".baffle_built_image_v1.txt"
    built_image_id = cached_img_file.read_text(encoding="utf-8").strip() if cached_img_file.is_file() else ""

    meta_out = {
        "task_id": tid,
        "safe_tid": safe_tid,
        "docker_image": str(row.get("docker_image") or parsed_toml["docker_image"]),
        "workdir": workdir,
        "instruction": (bundle_dir / "instruction.md").read_text(encoding="utf-8")
        if (bundle_dir / "instruction.md").is_file()
        else str(row.get("instruction") or ""),
        "cpus": parsed_toml["cpus"],
        "memory_mb": parsed_toml["memory_mb"],
        "block_network": True,
        "env_vars": env_vars,
        "verifier_env": parsed_toml["verifier_env"],
        "verifier_timeout_sec": parsed_toml["verifier_timeout_sec"],
        "agent_timeout_sec": parsed_toml["agent_timeout_sec"],
        "has_solution": (bundle_dir / "solution").is_dir() and any((bundle_dir / "solution").rglob("*")),
        "dockerfile_copies": df_info["copies"],
        "dockerfile_safe_runs": df_info["safe_runs"],
        "dockerfile_entrypoint": df_info["entrypoint"],
        "needs_dockerfile_build": needs_dockerfile_build,
        "built_image_id": built_image_id,
        "setup_sh": setup_sh_txt,
        "export_diff_sh": export_diff_sh_txt,
        "copy_targets": copy_targets,
        "artifact_paths": parsed_toml["artifact_paths"],
        "verifier_environment_mode": parsed_toml["verifier_environment_mode"],
        "cli_entrypoint": parsed_toml["cli_entrypoint"],
        "needs_pytest": needs_pytest,
        "needs_pytest_timeout": needs_pytest_timeout,
        "stratum": stratum,
    }
    ready_file.write_text(json.dumps(meta_out, ensure_ascii=False) + "\n", encoding="utf-8")
    ut_vol.commit()
    return meta_out


@app.function(
    image=stager_image,
    cpu=1.0,
    memory=2048,
    volumes={"/ut_cache": ut_vol},
    timeout=300,
)
def save_task_built_image_id(safe_tid: str, image_id: str) -> None:
    """Persist a built Modal `im-...` ID onto `baffle-ut-cache` so future runs skip Dockerfile rebuilds."""
    _configure_ephemeral_hf_env()
    _reload_ut_vol_safe()
    stage_root = Path(f"/ut_cache/tasks/{safe_tid}")
    if stage_root.is_dir() and image_id:
        (stage_root / ".baffle_built_image_v1.txt").write_text(image_id.strip() + "\n", encoding="utf-8")
        ready_p = stage_root / ".baffle_staged_v5.json"
        if ready_p.is_file():
            try:
                m = json.loads(ready_p.read_text(encoding="utf-8"))
                m["built_image_id"] = image_id.strip()
                ready_p.write_text(json.dumps(m, ensure_ascii=False) + "\n", encoding="utf-8")
            except ValueError:
                pass
        ut_vol.commit()


def prepare_airgapped_dockerfile_text(dockerfile_text: str, *, fallback_base_image: str = "") -> str:
    """Normalize `environment/Dockerfile` for `modal.Image.from_dockerfile` build-time baking:
    preserves task `apt-get` / `pip` / `R` / `COPY` layers while appending a mandatory build-time
    anti-leak scrub so `/tests/*.py`, `/solution/*`, and `/tmp/ds_setup.sh` never survive into Phase 1!
    """
    lines = (dockerfile_text or "").splitlines()
    if fallback_base_image and not any(re.match(r"^\s*FROM\s+", ln, re.IGNORECASE) for ln in lines):
        lines.insert(0, f"FROM {fallback_base_image}")
    lines.append(
        "RUN rm -rf /solution /tests/test.sh /tests/grade.py /tests/grader.py /tests/judge.py "
        "/tests/rubric.json /tests/*.py /tmp/ds_setup.sh /tmp/setup.sh /setup.sh 2>/dev/null || true"
    )
    return "\n".join(lines) + "\n"


_IMAGE_BUILD_LOCK_MAP: dict[str, threading.Lock] = {}
_IMAGE_BUILD_MAP_GUARD = threading.Lock()
_BUILT_IMAGE_ID_CACHE: dict[str, str] = {}


def _resolve_or_build_task_modal_image(
    modal_app: Any,
    meta: dict[str, Any],
    *,
    env_build_context_tar_gz: bytes = b"",
) -> tuple[Any, bool]:
    """Return `(modal.Image, used_full_dockerfile_build)` for a task.

    For `strict_offline_ready=False` tasks (`setup_requires_apt_packages=True`, e.g. the 35 SETA + TermGrade
    held-out tasks), builds `environment/Dockerfile` via `modal.Image.from_dockerfile` ONCE at image-build
    time (persisting `im-...` onto `baffle-ut-cache`) so Phase-1 agent execution runs 100% air-gapped
    (`block_network=True`) with every `apt`/`pip`/`R` dependency and fixture pre-baked!
    """
    safe_tid = meta["safe_tid"]
    ensure_pytest = bool(meta.get("needs_pytest"))
    ensure_pytest_timeout = bool(meta.get("needs_pytest_timeout"))

    def _append_pytest_layer(base_img: Any) -> Any:
        if not (ensure_pytest or ensure_pytest_timeout):
            return base_img
        pkgs = "pytest pytest-timeout" if ensure_pytest_timeout else "pytest"
        chk_mod = "import pytest, pytest_timeout" if ensure_pytest_timeout else "import pytest"
        return base_img.run_commands(
            "set -e; export PIP_USER=0; "
            "PYBIN=$(command -v python3 || command -v python || true); "
            "if [ -z \"$PYBIN\" ]; then "
            "  if command -v apk >/dev/null 2>&1; then apk add --no-cache python3 py3-pip py3-pytest >/dev/null; "
            "  elif command -v apt-get >/dev/null 2>&1; then apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 python3-pip python3-pytest >/dev/null; fi; "
            "  PYBIN=$(command -v python3 || command -v python); "
            "fi; "
            f"if ! \"$PYBIN\" -I -c '{chk_mod}' >/dev/null 2>&1; then "
            f"  \"$PYBIN\" -m pip install --no-cache-dir --quiet {pkgs} 2>/dev/null || "
            f"  \"$PYBIN\" -m pip install --no-cache-dir --break-system-packages --quiet {pkgs} 2>/dev/null || "
            "  (if command -v apk >/dev/null 2>&1; then apk add --no-cache py3-pytest py3-pip >/dev/null 2>&1 || true; "
            "   elif command -v apt-get >/dev/null 2>&1; then apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-pytest python3-pip >/dev/null 2>&1 || true; fi; "
            f"   \"$PYBIN\" -I -c '{chk_mod}' >/dev/null 2>&1 || "
            "   (\"$PYBIN\" -m ensurepip --upgrade >/dev/null 2>&1 || true; "
            f"    \"$PYBIN\" -m pip install --no-cache-dir --quiet {pkgs} 2>/dev/null || "
            f"    \"$PYBIN\" -m pip install --no-cache-dir --break-system-packages --quiet {pkgs})); "
            "fi; "
            f"\"$PYBIN\" -I -c '{chk_mod}'"
        )

    if meta.get("needs_dockerfile_build"):
        cached_id = _BUILT_IMAGE_ID_CACHE.get(safe_tid) or str(meta.get("built_image_id") or "").strip()
        if cached_id:
            _BUILT_IMAGE_ID_CACHE[safe_tid] = cached_id
            return modal.Image.from_id(cached_id), True

        if env_build_context_tar_gz:
            with _IMAGE_BUILD_MAP_GUARD:
                t_lock = _IMAGE_BUILD_LOCK_MAP.setdefault(safe_tid, threading.Lock())
            with t_lock:
                cached_id = _BUILT_IMAGE_ID_CACHE.get(safe_tid)
                if cached_id:
                    return modal.Image.from_id(cached_id), True
                with tempfile.TemporaryDirectory(prefix=f"baffle-ut-df-{safe_tid[:24]}-") as tmp_ctx:
                    ctx_p = Path(tmp_ctx)
                    with tarfile.open(fileobj=io.BytesIO(env_build_context_tar_gz), mode="r:gz") as tf:
                        tf.extractall(ctx_p, filter="data")
                    df_path = ctx_p / "Dockerfile"
                    if df_path.is_file():
                        patched_df = prepare_airgapped_dockerfile_text(
                            df_path.read_text(encoding="utf-8"),
                            fallback_base_image=meta["docker_image"],
                        )
                        df_path.write_text(patched_df, encoding="utf-8", newline="\n")
                        img = modal.Image.from_dockerfile(df_path, context_dir=ctx_p, ignore=[])
                        img = _append_pytest_layer(img)
                        img.build(modal_app)
                        built_id = str(getattr(img, "object_id", "") or "").strip()
                        if built_id:
                            _BUILT_IMAGE_ID_CACHE[safe_tid] = built_id
                            meta["built_image_id"] = built_id
                            try:
                                save_task_built_image_id.spawn(safe_tid, built_id)
                            except Exception:
                                pass
                            return modal.Image.from_id(built_id), True
                        return img, True

    img = _append_pytest_layer(modal.Image.from_registry(meta["docker_image"]))
    return img, False


def _exec_sb(sb: Any, cmd: str, *, workdir: str | None = None, timeout: int = 180, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    kwargs: dict[str, Any] = {"timeout": timeout}
    if workdir:
        kwargs["workdir"] = workdir
    if env:
        kwargs["env"] = env
    p = sb.exec("bash", "-lc", cmd, **kwargs)
    stdout = p.stdout.read()
    stderr = p.stderr.read()
    p.wait()
    return int(p.returncode), stdout, stderr


def _upload_bytes_to_sb(sb: Any, dest_path: str, data: bytes) -> None:
    b64 = base64.b64encode(data).decode("ascii")
    p = sb.exec("bash", "-lc", f"mkdir -p \"$(dirname '{dest_path}')\" && base64 -d > '{dest_path}'", timeout=180)
    # Drain Modal's StreamWriter after every 256 KiB chunk so large archives never hit Modal's internal write buffer cap!
    chunk_sz = 262144
    for i in range(0, len(b64), chunk_sz):
        p.stdin.write(b64[i : i + chunk_sz].encode("ascii"))
        p.stdin.drain()
    p.stdin.write_eof()
    p.stdin.drain()
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"Failed uploading {dest_path} into sandbox: {p.stderr.read()[:300]}")


_EXTRA_CONTAINER_MIRROR_DIRS: tuple[str, ...] = (
    "/home/user/input",
    "/home/user/dataset",
    "/home/user/results",
    "/home/user/solution/results",
    "/home/user/workspace",
    "/data",
    "/output",
    "/opt/scripts",
    "/opt/certmonitor",
)


def _snapshot_sandbox_trees(sb: Any, workdir: str, *, include_extra_roots: bool = True) -> dict[str, Any]:
    """Snapshot text/small files (<= 512 KiB) + directory skeletons in `workdir` and standard data roots so
    Baffle's host-side `read`/`write`/`replace`/`list`/`glob`/`grep`/`tx` Sandbox stays 100% synchronized
    with `shell` mutations (even on 1,500-file SWE repositories and >512 KiB dataset subdirectories)!
    """
    extra_list = list(_EXTRA_CONTAINER_MIRROR_DIRS) if include_extra_roots else []
    snap_script = (
        "python3 -c '"
        "import base64, json, os, pathlib; "
        f"wd = pathlib.Path({workdir!r}); "
        f"extras = {extra_list!r}; "
        "skip = {\".git\", \"node_modules\", \".venv\", \"venv\", \"__pycache__\", \".mypy_cache\", \".pytest_cache\", \".tox\", \".gradle\", \".cache\"}; "
        "wd_out = {}; wd_dirs = []; cands = []; "
        "if wd.is_dir():\n"
        "  for root, dirs, fnames in os.walk(wd):\n"
        "    dirs[:] = [d for d in dirs if d not in skip]\n"
        "    rp = pathlib.Path(root)\n"
        "    if rp != wd and len(wd_dirs) < 600:\n"
        "      wd_dirs.append(rp.relative_to(wd).as_posix())\n"
        "    for fn in fnames:\n"
        "      if fn.endswith((\".pyc\", \".pyo\", \".o\", \".a\", \".so\")): continue\n"
        "      fp = rp / fn\n"
        "      try:\n"
        "        st = fp.stat()\n"
        "        if st.st_size <= 524288:\n"
        "          rel = fp.relative_to(wd).as_posix()\n"
        "          cands.append((0 if st.st_mtime > 1740000000 else 1, rel.count(\"/\"), rel, st.st_size, fp))\n"
        "      except OSError:\n"
        "        pass\n"
        "cands.sort(key=lambda x: (x[0], x[1], x[2]))\n"
        "budget = 16777216\n"
        "for _, _, rel, sz, fp in cands[:1500]:\n"
        "  if budget - sz < 0: continue\n"
        "  try:\n"
        "    wd_out[rel] = base64.b64encode(fp.read_bytes()).decode(\"ascii\")\n"
        "    budget -= sz\n"
        "  except OSError:\n"
        "    pass\n"
        "ex_out = {}; ex_dirs = []; "
        "for d in extras:\n"
        "  dp = pathlib.Path(d)\n"
        "  if dp.is_dir() and dp != wd and not str(dp).startswith(str(wd).rstrip(\"/\") + \"/\"):\n"
        "    ex_dirs.append(d)\n"
        "    ef = [p for p in dp.rglob(\"*\") if p.is_file() and \".git\" not in p.parts][:160]\n"
        "    for p in ef:\n"
        "      try:\n"
        "        if p.stat().st_size <= 524288:\n"
        "          ex_out[p.as_posix().lstrip(\"/\")] = base64.b64encode(p.read_bytes()).decode(\"ascii\")\n"
        "      except OSError:\n"
        "        pass\n"
        "print(json.dumps({\"workdir_b64\": wd_out, \"workdir_dirs\": wd_dirs, \"extra_b64\": ex_out, \"extra_dirs\": ex_dirs}))"
        "'"
    )
    rc_s, out_s, _ = _exec_sb(sb, snap_script, timeout=30)
    if rc_s == 0 and out_s.strip():
        try:
            return json.loads(out_s.strip().splitlines()[-1])
        except ValueError:
            pass
    return {"workdir_b64": {}, "workdir_dirs": [], "extra_b64": {}, "extra_dirs": []}


class LiveHarborTaskSession:
    """Manages one Phase-1 air-gapped `modal.Sandbox` + Harbor `in_container` / `separate` Phase-2 verifier."""

    def __init__(self, modal_app: Any, meta: dict[str, Any]) -> None:
        self.modal_app = modal_app
        self.meta = meta
        self.sb: Any = None
        self.workdir: str = meta["workdir"]
        self.safe_tid: str = meta["safe_tid"]

    def start_phase1_isolated(
        self,
        phase1_tar_gz: bytes,
        *,
        extra_only_tar_gz: bytes = b"",
        env_build_context_tar_gz: bytes = b"",
    ) -> dict[str, Any]:
        """Boot Phase-1 `modal.Sandbox` with `block_network=True` and ZERO Volume mounts."""
        img, used_full_df = _resolve_or_build_task_modal_image(
            self.modal_app,
            self.meta,
            env_build_context_tar_gz=env_build_context_tar_gz,
        )
        ep_list = list(self.meta.get("dockerfile_entrypoint") or [])
        # When a Dockerfile baked an `ENTRYPOINT` (e.g. `ENTRYPOINT ["/app/entrypoint.sh"]` + `CMD ["sleep", "infinity"]`),
        # omitting positional args lets Modal invoke the image's native `ENTRYPOINT + CMD` so background daemons start cleanly!
        cmd_args: tuple[str, ...] = () if (used_full_df and ep_list) else ("sleep", "infinity")
        # Give Phase-1 sandboxes generous wall-clock headroom (`>= 45 min`) when `c=16..24` multi-turn or
        # KV-Forest Boost tasks share a single GPU wave queue; `grade_and_close` / `close_task` terminates
        # the container immediately upon task completion so normal tasks pay zero extra idle seconds.
        self.sb = modal.Sandbox.create(
            *cmd_args,
            app=self.modal_app,
            image=img,
            cpu=self.meta["cpus"],
            memory=self.meta["memory_mb"],
            timeout=max(2700, int(self.meta["agent_timeout_sec"]) * 2 + 900),
            block_network=True,
            env=self.meta.get("env_vars") or {},
        )
        _exec_sb(self.sb, f"mkdir -p '{self.workdir}' /logs/artifacts")

        init_tar = extra_only_tar_gz if used_full_df else phase1_tar_gz
        if init_tar:
            _upload_bytes_to_sb(self.sb, "/tmp/_baffle_p1_init.tar.gz", init_tar)
            rc, _, err = _exec_sb(
                self.sb,
                "tar -xzf /tmp/_baffle_p1_init.tar.gz -C / && rm -f /tmp/_baffle_p1_init.tar.gz",
            )
            if rc != 0:
                raise RuntimeError(f"Phase-1 init unpack failed: {err[:300]}")

        if not used_full_df:
            for safe_run in self.meta.get("dockerfile_safe_runs") or []:
                _exec_sb(self.sb, safe_run, workdir=self.workdir)

        if self.meta.get("setup_sh"):
            _upload_bytes_to_sb(self.sb, "/tmp/_baffle_env_setup.sh", self.meta["setup_sh"].encode("utf-8"))
            _exec_sb(self.sb, "bash /tmp/_baffle_env_setup.sh && rm -f /tmp/_baffle_env_setup.sh", workdir=self.workdir)

        # If `from_registry` was used (not `from_dockerfile`) and `Dockerfile` declared a custom `ENTRYPOINT`
        # script (e.g. `/app/entrypoint.sh`), run it once in background/init so expected daemons/PIDs exist!
        if not used_full_df and ep_list:
            ep_bin = ep_list[0]
            _exec_sb(self.sb, f"if [ -x '{ep_bin}' ]; then '{ep_bin}' true >/dev/null 2>&1 || true; fi", workdir=self.workdir)
        elif used_full_df and ep_list:
            # Give `entrypoint.sh` a brief moment to finish synchronous process spawning before Turn 1
            time.sleep(1.0)

        scrub_cmd = (
            "rm -rf /solution /tests/test.sh /tests/grade.py /tests/grader.py /tests/judge.py /tests/rubric.json /tests/*.py /tmp/ds_setup.sh 2>/dev/null || true; "
            "if [ -e /tests/test.sh ] || [ -e /solution/solve.sh ]; then echo LEAK_DETECTED; exit 91; fi"
        )
        rc, out, err = _exec_sb(self.sb, scrub_cmd)
        if rc != 0 or "LEAK_DETECTED" in out:
            raise RuntimeError(f"FATAL grading leak in Phase-1 sandbox: rc={rc} {out} {err}")

        snap = _snapshot_sandbox_trees(self.sb, self.workdir, include_extra_roots=True)
        return {
            "ok": True,
            "workdir": self.workdir,
            "workspace_files_b64": snap["workdir_b64"],
            "workspace_dirs": snap.get("workdir_dirs") or [],
            "extra_root_files_b64": snap["extra_b64"],
            "extra_dirs": snap["extra_dirs"],
        }

    def sync_files(
        self,
        writes_b64: dict[str, str],
        deletes: list[str] | None = None,
        root_writes_b64: dict[str, str] | None = None,
        root_deletes: list[str] | None = None,
    ) -> dict[str, Any]:
        if deletes:
            rm_paths = " ".join(
                f"'{posixpath.normpath(posixpath.join(self.workdir, d.lstrip('/')))}'"
                for d in deletes
                if d and ".." not in d.split("/")
            )
            if rm_paths:
                _exec_sb(self.sb, f"rm -rf -- {rm_paths}")

        if root_deletes:
            rm_abs = " ".join(
                f"'/{d.lstrip('/')}'"
                for d in root_deletes
                if d and ".." not in d.split("/") and not d.lstrip("/").startswith(("tests/", "solution/"))
            )
            if rm_abs:
                _exec_sb(self.sb, f"rm -rf -- {rm_abs}")

        if writes_b64:
            raw_map = {rel: base64.b64decode(b64) for rel, b64 in writes_b64.items()}
            tar_gz = build_tar_bytes_from_files(raw_map)
            _upload_bytes_to_sb(self.sb, "/tmp/_baffle_sync.tar.gz", tar_gz)
            rc, _, err = _exec_sb(
                self.sb,
                f"mkdir -p '{self.workdir}' && tar -xzf /tmp/_baffle_sync.tar.gz -C '{self.workdir}' && rm -f /tmp/_baffle_sync.tar.gz",
            )
            if rc != 0:
                return {"ok": False, "error": err[:400]}

        if root_writes_b64:
            raw_root_map = {
                rel.lstrip("/"): base64.b64decode(b64)
                for rel, b64 in root_writes_b64.items()
                if rel and ".." not in rel.split("/") and not rel.lstrip("/").startswith(("tests/", "solution/"))
            }
            if raw_root_map:
                tar_root = build_tar_bytes_from_files(raw_root_map)
                _upload_bytes_to_sb(self.sb, "/tmp/_baffle_root_sync.tar.gz", tar_root)
                rc_r, _, err_r = _exec_sb(
                    self.sb,
                    "tar -xzf /tmp/_baffle_root_sync.tar.gz -C / && rm -f /tmp/_baffle_root_sync.tar.gz",
                )
                if rc_r != 0:
                    return {"ok": False, "error": err_r[:400]}
        return {"ok": True}

    def exec_shell(self, cmd: str, *, cwd: str = "", timeout_sec: int = 120, refresh_mirror: bool = True) -> dict[str, Any]:
        eff_wd = self.workdir
        if cwd:
            eff_wd = cwd if cwd.startswith("/") else posixpath.normpath(posixpath.join(self.workdir, cwd))
        t0 = time.monotonic()
        try:
            rc, out, err = _exec_sb(self.sb, cmd, workdir=eff_wd, timeout=max(5, min(600, int(timeout_sec))))
            snap = (
                _snapshot_sandbox_trees(self.sb, self.workdir, include_extra_roots=True)
                if refresh_mirror
                else None
            )
            return {
                "ok": True,
                "exitCode": rc,
                "stdout": out[-32768:],
                "stderr": err[-16384:],
                "durationMs": round((time.monotonic() - t0) * 1000),
                **(
                    {
                        "workspace_files_b64": snap["workdir_b64"],
                        "workspace_dirs": snap.get("workdir_dirs") or [],
                        "extra_root_files_b64": snap["extra_b64"],
                    }
                    if snap is not None
                    else {}
                ),
            }
        except Exception as exc:
            return {
                "ok": False,
                "exitCode": 124,
                "stdout": "",
                "stderr": f"Sandbox command error/timeout: {exc}",
                "durationMs": round((time.monotonic() - t0) * 1000),
            }

    def grade_in_container_post_agent(
        self,
        tests_tar_gz: bytes,
        *,
        judge_env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Execute Harbor `verifier_mode = "in_container"` post-run verification inside the finished
        Phase-1 container (preserving live services like `apache2`/`supervisor_daemon`, `dpkg`, `locales`,
        `/etc`, and `/proc`), AFTER the agent loop has ended and immediately BEFORE container termination!
        """
        t0 = time.monotonic()
        ver_env = {**(self.meta.get("env_vars") or {}), **(self.meta.get("verifier_env") or {}), **(judge_env or {})}
        try:
            _exec_sb(self.sb, "mkdir -p /tests /logs/verifier /logs/artifacts")
            if tests_tar_gz:
                _upload_bytes_to_sb(self.sb, "/tmp/_baffle_tests.tar.gz", tests_tar_gz)
                _exec_sb(
                    self.sb,
                    "tar -xzf /tmp/_baffle_tests.tar.gz -C / && chmod +x /tests/*.sh 2>/dev/null || true && rm -f /tmp/_baffle_tests.tar.gz",
                )
            rc, out, err = _exec_sb(
                self.sb,
                "mkdir -p /logs/verifier && bash /tests/test.sh",
                workdir=self.workdir,
                timeout=int(self.meta["verifier_timeout_sec"]),
                env=ver_env,
            )
            _, rew_txt, _ = _exec_sb(self.sb, "cat /logs/verifier/reward.txt 2>/dev/null || true", timeout=15)
            _, det_txt, _ = _exec_sb(self.sb, "cat /logs/verifier/details.json /logs/verifier/reward.json 2>/dev/null || true", timeout=15)
            _, log_txt, _ = _exec_sb(self.sb, "cat /logs/verifier/pytest.log /logs/verifier/pytest.out 2>/dev/null || true", timeout=15)
            combined_err = (err + "\n" + out + "\n" + log_txt).strip()

            reward, status = parse_verifier_reward(
                rew_txt,
                stratum=str(self.meta.get("stratum") or ""),
                details_json=det_txt,
            )
            if reward is None:
                return {
                    "status": "void",
                    "voidReason": status,
                    "reward": 0.0,
                    "verifierExitCode": rc,
                    "verifierStdout": out[-4000:],
                    "verifierStderr": combined_err[-4000:],
                    "verifyMs": round((time.monotonic() - t0) * 1000),
                }
            return {
                "status": "ok",
                "reward": reward,
                "passed": reward >= 0.999,
                "verifierExitCode": rc,
                "verifierStdout": out[-4000:],
                "verifierStderr": combined_err[-4000:],
                "verifyMs": round((time.monotonic() - t0) * 1000),
            }
        except Exception as exc:
            return {
                "status": "void",
                "voidReason": f"verifier_exception:{exc}",
                "reward": 0.0,
                "verifyMs": round((time.monotonic() - t0) * 1000),
            }

    def export_mutated_state_tar_gz(self) -> bytes:
        """Snapshot all mutated directories, artifacts, CLI entrypoints, and Dockerfile `COPY` targets for Phase-2 grading."""
        export_diff_sh = str(self.meta.get("export_diff_sh") or "").strip()
        if export_diff_sh:
            _upload_bytes_to_sb(self.sb, "/tmp/_baffle_export_diff.sh", export_diff_sh.encode("utf-8"))
            _exec_sb(
                self.sb,
                "bash /tmp/_baffle_export_diff.sh && rm -f /tmp/_baffle_export_diff.sh",
                workdir=self.workdir,
                timeout=120,
            )
        art_paths = list(self.meta.get("artifact_paths") or [])
        # Separate-verifier tasks (e.g. ARVO C++ fuzzers with 150 MB `/home/agent/src` trees) declare
        # `environment_mode = "separate"` and transfer strictly `artifact_paths` (`/logs/artifacts/poc`)!
        if self.meta.get("verifier_environment_mode") == "separate" and art_paths:
            candidates = ["/logs/artifacts", *art_paths]
        else:
            # Never tar all of `/usr/local/bin` (some base images ship 90 MB binaries like `opencode` there);
            # transfer only the explicit `cli_entrypoint` binary wrapper when declared in `task.toml`!
            candidates = [
                self.workdir,
                "/app",
                "/workdir",
                "/workspace",
                "/logs/artifacts",
                *art_paths,
                *(self.meta.get("copy_targets") or []),
            ]
            cli_ep = self.meta.get("cli_entrypoint")
            if cli_ep:
                candidates.append(f"/usr/local/bin/{cli_ep}")
                candidates.append(f"/usr/bin/{cli_ep}")

        # Deduplicate while dropping parent/child overlaps (`/workspace` already covers `/workspace/bcache`)
        normed: list[str] = []
        for raw_p in candidates:
            if not raw_p or not str(raw_p).startswith("/"):
                continue
            cp = posixpath.normpath(str(raw_p))
            if cp in ("/", "/root", "/tests", "/solution"):
                continue
            if any(cp == prev or cp.startswith(prev.rstrip("/") + "/") for prev in normed):
                continue
            normed = [prev for prev in normed if not prev.startswith(cp.rstrip("/") + "/")]
            normed.append(cp)

        checks = " ".join(f"[ -e '{p}' ] && existing+=('{p.lstrip('/')}');" for p in normed)
        tar_cmd = (
            f"existing=(); {checks} "
            "if [ ${#existing[@]} -eq 0 ]; then tar -czf /tmp/_baffle_mutated.tar.gz --files-from /dev/null; "
            "else tar -czf /tmp/_baffle_mutated.tar.gz -C / \"${existing[@]}\"; fi && "
            "base64 -w0 /tmp/_baffle_mutated.tar.gz"
        )
        rc, out_b64, err = _exec_sb(self.sb, tar_cmd, timeout=180)
        if rc != 0:
            raise RuntimeError(f"Failed exporting mutated Phase-1 state: {err[:300]}")
        return base64.b64decode(out_b64.strip())

    def close_phase1(self) -> None:
        if self.sb is not None:
            try:
                self.sb.terminate()
            except Exception:
                pass
            self.sb = None


@app.function(
    image=stager_image,
    cpu=2.0,
    memory=4096,
    volumes={"/ut_cache": ut_vol},
    timeout=600,
)
def load_clean_phase1_and_verifier_archives(safe_tid: str, include_oracle_solution: bool = False) -> dict[str, Any]:
    _configure_ephemeral_hf_env()
    stage_root = Path(f"/ut_cache/tasks/{safe_tid}")
    ready_file = stage_root / ".baffle_staged_v5.json"
    if not ready_file.is_file():
        _reload_ut_vol_safe()
    for fallback_name in (".baffle_staged_v4.json", ".baffle_staged_v3.json"):
        if not ready_file.is_file() and (stage_root / fallback_name).is_file():
            ready_file = stage_root / fallback_name
    meta = json.loads(ready_file.read_text(encoding="utf-8"))
    cached_img_file = stage_root / ".baffle_built_image_v1.txt"
    if cached_img_file.is_file() and not meta.get("built_image_id"):
        meta["built_image_id"] = cached_img_file.read_text(encoding="utf-8").strip()

    bundle_dir = stage_root / "bundle"
    workdir = meta["workdir"]

    env_dir = bundle_dir / "environment"
    if not meta.get("export_diff_sh") and (env_dir / "setup" / "export_agent_diff.sh").is_file():
        meta["export_diff_sh"] = (env_dir / "setup" / "export_agent_diff.sh").read_text(encoding="utf-8")
    if not meta.get("setup_sh") and (env_dir / "setup" / "setup.sh").is_file():
        meta["setup_sh"] = (env_dir / "setup" / "setup.sh").read_text(encoding="utf-8")
    p1_files, _ = map_environment_files_to_container_root(
        env_dir,
        workdir,
        [tuple(x) for x in (meta.get("dockerfile_copies") or [])],
    )

    extra_files: dict[str, bytes] = {}
    extra_root = stage_root / "extra_root"
    if extra_root.is_dir():
        for p in extra_root.rglob("*"):
            if p.is_file():
                rel = p.relative_to(extra_root).as_posix()
                data = p.read_bytes()
                p1_files[rel] = data
                extra_files[rel] = data

    env_ctx_files: dict[str, bytes] = {}
    if meta.get("needs_dockerfile_build") and not meta.get("built_image_id") and env_dir.is_dir():
        for p in env_dir.rglob("*"):
            if p.is_file():
                env_ctx_files[p.relative_to(env_dir).as_posix()] = p.read_bytes()

    tests_files: dict[str, bytes] = {}
    tests_dir = bundle_dir / "tests"
    if tests_dir.is_dir():
        for p in tests_dir.rglob("*"):
            if p.is_file():
                tests_files[f"tests/{p.relative_to(tests_dir).as_posix()}"] = p.read_bytes()

    sol_files: dict[str, bytes] = {}
    if include_oracle_solution:
        sol_dir = bundle_dir / "solution"
        if sol_dir.is_dir():
            for p in sol_dir.rglob("*"):
                if p.is_file():
                    sol_files[f"solution/{p.relative_to(sol_dir).as_posix()}"] = p.read_bytes()

    return {
        "meta": meta,
        "phase1_tar_b64": base64.b64encode(build_tar_bytes_from_files(p1_files)).decode("ascii") if p1_files else "",
        "extra_only_tar_b64": base64.b64encode(build_tar_bytes_from_files(extra_files)).decode("ascii") if extra_files else "",
        "env_build_context_tar_b64": base64.b64encode(build_tar_bytes_from_files(env_ctx_files)).decode("ascii") if env_ctx_files else "",
        "tests_tar_b64": base64.b64encode(build_tar_bytes_from_files(tests_files)).decode("ascii") if tests_files else "",
        "solution_tar_b64": base64.b64encode(build_tar_bytes_from_files(sol_files)).decode("ascii") if sol_files else "",
    }


def run_phase2_clean_verifier(
    modal_app: Any,
    meta: dict[str, Any],
    mutated_tar_gz: bytes,
    tests_tar_gz: bytes,
    *,
    judge_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    is_dataworld = meta.get("stratum") == "dataworld_bench"
    needs_judge_net = bool(
        is_dataworld
        and judge_env
        and (judge_env.get("OPENAI_API_KEY") or judge_env.get("ANTHROPIC_API_KEY") or judge_env.get("JUDGE_BASE_URL"))
    )

    ver_env = {**(meta.get("env_vars") or {}), **(meta.get("verifier_env") or {}), **(judge_env or {})}
    img, _ = _resolve_or_build_task_modal_image(modal_app, meta)
    sb = modal.Sandbox.create(
        "sleep",
        "infinity",
        app=modal_app,
        image=img,
        cpu=meta["cpus"],
        memory=meta["memory_mb"],
        timeout=max(300, int(meta["verifier_timeout_sec"]) + 180),
        block_network=not needs_judge_net,
        env=ver_env,
    )
    try:
        _exec_sb(sb, f"mkdir -p '{meta['workdir']}' /logs/verifier /logs/artifacts")
        if mutated_tar_gz:
            _upload_bytes_to_sb(sb, "/tmp/_baffle_mut.tar.gz", mutated_tar_gz)
            _exec_sb(sb, "tar -xzf /tmp/_baffle_mut.tar.gz -C / && rm -f /tmp/_baffle_mut.tar.gz")
        if tests_tar_gz:
            _upload_bytes_to_sb(sb, "/tmp/_baffle_tests.tar.gz", tests_tar_gz)
            _exec_sb(
                sb,
                "mkdir -p /tests /logs/verifier && tar -xzf /tmp/_baffle_tests.tar.gz -C / && chmod +x /tests/*.sh 2>/dev/null || true && rm -f /tmp/_baffle_tests.tar.gz",
            )

        rc, out, err = _exec_sb(
            sb,
            "mkdir -p /logs/verifier && bash /tests/test.sh",
            workdir=meta["workdir"],
            timeout=int(meta["verifier_timeout_sec"]),
            env=ver_env,
        )
        _, rew_txt, _ = _exec_sb(sb, "cat /logs/verifier/reward.txt 2>/dev/null || true", timeout=15)
        _, det_txt, _ = _exec_sb(sb, "cat /logs/verifier/details.json /logs/verifier/reward.json 2>/dev/null || true", timeout=15)
        _, log_txt, _ = _exec_sb(sb, "cat /logs/verifier/pytest.log /logs/verifier/pytest.out 2>/dev/null || true", timeout=15)
        combined_err = (err + "\n" + out + "\n" + log_txt).strip()

        reward, status = parse_verifier_reward(rew_txt, stratum=str(meta.get("stratum") or ""), details_json=det_txt)
        if reward is None:
            return {
                "status": "void",
                "voidReason": status,
                "reward": 0.0,
                "verifierExitCode": rc,
                "verifierStdout": out[-4000:],
                "verifierStderr": combined_err[-4000:],
                "verifyMs": round((time.monotonic() - t0) * 1000),
            }
        return {
            "status": "ok",
            "reward": reward,
            "passed": reward >= 0.999,
            "verifierExitCode": rc,
            "verifierStdout": out[-4000:],
            "verifierStderr": combined_err[-4000:],
            "verifyMs": round((time.monotonic() - t0) * 1000),
        }
    except Exception as exc:
        return {
            "status": "void",
            "voidReason": f"verifier_exception:{exc}",
            "reward": 0.0,
            "verifyMs": round((time.monotonic() - t0) * 1000),
        }
    finally:
        try:
            sb.terminate()
        except Exception:
            pass


def run_harbor_self_test(rows: list[dict[str, Any]], hf_token: str = "") -> dict[str, Any]:
    total = len(rows)
    ev_lock = threading.Lock()
    done_counter = [0]

    def _safe_emit(ev_type: str, **kw: Any) -> None:
        with ev_lock:
            emit_ut_event(ev_type, **kw)

    _safe_emit("phase", phase=f"booting Modal Harbor app & staging {total} task bundle(s) on Volume ($0 GPU)…")
    with app.run():
        if getattr(app, "app_id", None):
            _safe_emit("app_ready", appId=app.app_id)
        _safe_emit("phase", phase=f"staging {total} task bundle(s) into baffle-ut-cache…")
        staged_metas = list(stage_ultraterminal_task_bundle.starmap([(r, hf_token) for r in rows]))
        _safe_emit("phase", phase=f"calibrating {total} stratified Harbor sandboxes in parallel (No-Op=0.0 · Oracle=1.0)…")

        def _calibrate_one(idx: int, row: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
            tid = meta["task_id"]
            stratum = str(meta.get("stratum") or row.get("pool") or "hard")
            t_task0 = time.monotonic()
            _safe_emit(
                "task_start",
                index=idx,
                total=total,
                taskId=tid,
                stratum=stratum,
                dockerImage=meta["docker_image"],
                step="loading clean Phase-1 archive",
            )
            archives = load_clean_phase1_and_verifier_archives.remote(meta["safe_tid"], include_oracle_solution=True)
            eff_meta = archives.get("meta") or meta
            p1_bytes = base64.b64decode(archives["phase1_tar_b64"]) if archives.get("phase1_tar_b64") else b""
            extra_bytes = base64.b64decode(archives["extra_only_tar_b64"]) if archives.get("extra_only_tar_b64") else b""
            env_ctx_bytes = base64.b64decode(archives["env_build_context_tar_b64"]) if archives.get("env_build_context_tar_b64") else b""
            tests_bytes = base64.b64decode(archives["tests_tar_b64"]) if archives.get("tests_tar_b64") else b""
            sol_bytes = base64.b64decode(archives["solution_tar_b64"]) if archives.get("solution_tar_b64") else b""

            sess = LiveHarborTaskSession(app, eff_meta)
            try:
                _safe_emit("task_step", index=idx, total=total, taskId=tid, step="spawning air-gapped Phase-1 sandbox (block_network=True)")
                sess.start_phase1_isolated(
                    p1_bytes,
                    extra_only_tar_gz=extra_bytes,
                    env_build_context_tar_gz=env_ctx_bytes,
                )

                _safe_emit("task_step", index=idx, total=total, taskId=tid, step="probing network air-gap & zero-/tests leak")
                net_probe = sess.exec_shell(
                    "python3 -c 'import socket; s=socket.create_connection((\"1.1.1.1\", 53), 2)' 2>/dev/null || "
                    "bash -lc 'exec 3<>/dev/tcp/1.1.1.1/53' 2>/dev/null",
                    timeout_sec=10,
                    refresh_mirror=False,
                )
                airgap_ok = net_probe["exitCode"] != 0
                leak_probe = sess.exec_shell(
                    "test ! -e /tests/test.sh && test ! -e /solution/solve.sh",
                    timeout_sec=10,
                    refresh_mirror=False,
                )
                zero_leak_ok = leak_probe["exitCode"] == 0

                _safe_emit("task_step", index=idx, total=total, taskId=tid, step="grading Phase-2 No-Op control (expect 0.0)")
                noop_mut = sess.export_mutated_state_tar_gz()
                noop_grade = run_phase2_clean_verifier(app, eff_meta, noop_mut, tests_bytes)

                oracle_grade = None
                if sol_bytes:
                    _safe_emit("task_step", index=idx, total=total, taskId=tid, step="applying reference solution/ & grading Phase-2 Oracle (expect 1.0)")
                    _upload_bytes_to_sb(sess.sb, "/tmp/_oracle_sol.tar.gz", sol_bytes)
                    sess.exec_shell(
                        "tar -xzf /tmp/_oracle_sol.tar.gz -C / && rm -f /tmp/_oracle_sol.tar.gz && "
                        "if [ -f /solution/solve.sh ]; then bash /solution/solve.sh; "
                        "elif [ -f /solution/patch.diff ]; then git apply /solution/patch.diff || patch -p1 < /solution/patch.diff; fi",
                        timeout_sec=300,
                        refresh_mirror=False,
                    )
                    if eff_meta.get("verifier_environment_mode") == "separate":
                        # Verify `export_agent_diff.sh` regenerates `/logs/artifacts/agent.diff` purely from
                        # working-tree edits (matching real agent runs where `solve.sh`'s `cp` never runs)!
                        if eff_meta.get("export_diff_sh"):
                            sess.exec_shell("rm -f /logs/artifacts/agent.diff", timeout_sec=10, refresh_mirror=False)
                        oracle_mut = sess.export_mutated_state_tar_gz()
                        oracle_grade = run_phase2_clean_verifier(app, eff_meta, oracle_mut, tests_bytes)
                    else:
                        oracle_grade = sess.grade_in_container_post_agent(tests_bytes)

                row_res = {
                    "task_id": tid,
                    "stratum": stratum,
                    "airgap_ok": airgap_ok,
                    "zero_leak_ok": zero_leak_ok,
                    "noop_status": noop_grade["status"],
                    "noop_void_reason": noop_grade.get("voidReason"),
                    "noop_reward": noop_grade["reward"],
                    "oracle_tested": bool(sol_bytes),
                    "oracle_status": oracle_grade["status"] if oracle_grade else None,
                    "oracle_void_reason": oracle_grade.get("voidReason") if oracle_grade else None,
                    "oracle_reward": oracle_grade["reward"] if oracle_grade else None,
                    "elapsedSec": round(time.monotonic() - t_task0, 1),
                    **(
                        {
                            "oracle_stderr": (
                                oracle_grade.get("voidReason")
                                or oracle_grade.get("verifierStderr")
                                or oracle_grade.get("verifierStdout")
                                or ""
                            )[-600:]
                        }
                        if (oracle_grade and (oracle_grade["status"] != "ok" or oracle_grade["reward"] < 0.999))
                        else {}
                    ),
                }
                row_res["ok"] = bool(
                    airgap_ok
                    and zero_leak_ok
                    and noop_grade["status"] == "ok"
                    and noop_grade["reward"] == 0.0
                    and (not sol_bytes or (oracle_grade and oracle_grade["status"] == "ok" and oracle_grade["reward"] >= 0.999))
                )
                with ev_lock:
                    done_counter[0] += 1
                    cur_done = done_counter[0]
                    emit_ut_event("task_done", index=cur_done, total=total, row=row_res)
                return row_res
            finally:
                sess.close_phase1()

        ordered_results: list[dict[str, Any] | None] = [None] * total
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(8, total))) as pool:
            fut_map = {
                pool.submit(_calibrate_one, idx, row, meta): idx - 1
                for idx, (row, meta) in enumerate(zip(rows, staged_metas), start=1)
            }
            for fut in concurrent.futures.as_completed(fut_map):
                slot = fut_map[fut]
                ordered_results[slot] = fut.result()

        results = [r for r in ordered_results if r is not None]

    all_ok = all(r["ok"] for r in results)
    return {"ok": all_ok, "tasks": results}


def run_rpc_daemon() -> int:
    hf_token = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
    sessions: dict[str, tuple[LiveHarborTaskSession, bytes]] = {}
    staged_metas_by_tid: dict[str, dict[str, Any]] = {}
    state_lock = threading.Lock()
    reply_lock = threading.Lock()

    def _reply(req_id: Any, payload: dict[str, Any]) -> None:
        line = json.dumps({"id": req_id, **payload}, ensure_ascii=False) + "\n"
        with reply_lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    def _handle_req(req: dict[str, Any]) -> None:
        rid = req.get("id")
        op = req.get("op")
        try:
            if op == "stage_batch":
                rows = req.get("rows") or []
                total_rows = len(rows)
                metas: list[dict[str, Any]] = []
                for idx, m in enumerate(
                    stage_ultraterminal_task_bundle.starmap([(r, hf_token) for r in rows]),
                    start=1,
                ):
                    metas.append(m)
                    if isinstance(m, dict) and m.get("task_id"):
                        with state_lock:
                            staged_metas_by_tid[str(m["task_id"]).strip()] = m
                    if idx == 1 or idx == total_rows or idx % 10 == 0:
                        sys.stderr.write(f"Pre-staged {idx}/{total_rows} UltraTerminal task bundles on baffle-ut-cache\n")
                        sys.stderr.flush()
                _reply(rid, {"ok": True, "metas": metas})
            elif op == "start_task":
                row = req["row"]
                sid = str(req["sessionId"])
                tid = str(row.get("task_id") or "").strip()
                with state_lock:
                    meta = staged_metas_by_tid.get(tid)
                if meta is None:
                    meta = stage_ultraterminal_task_bundle.remote(row, hf_token)
                    if isinstance(meta, dict) and meta.get("task_id"):
                        with state_lock:
                            staged_metas_by_tid[str(meta["task_id"]).strip()] = meta
                archives = load_clean_phase1_and_verifier_archives.remote(meta["safe_tid"], include_oracle_solution=False)
                eff_meta = archives.get("meta") or meta
                with state_lock:
                    staged_metas_by_tid[tid] = eff_meta
                p1_bytes = base64.b64decode(archives["phase1_tar_b64"]) if archives.get("phase1_tar_b64") else b""
                extra_bytes = base64.b64decode(archives["extra_only_tar_b64"]) if archives.get("extra_only_tar_b64") else b""
                env_ctx_bytes = base64.b64decode(archives["env_build_context_tar_b64"]) if archives.get("env_build_context_tar_b64") else b""
                tests_bytes = base64.b64decode(archives["tests_tar_b64"]) if archives.get("tests_tar_b64") else b""
                sess = LiveHarborTaskSession(app, eff_meta)
                init_info = sess.start_phase1_isolated(
                    p1_bytes,
                    extra_only_tar_gz=extra_bytes,
                    env_build_context_tar_gz=env_ctx_bytes,
                )
                with state_lock:
                    sessions[sid] = (sess, tests_bytes)
                _reply(rid, {"ok": True, "meta": eff_meta, **init_info})
            elif op == "sync_files":
                sid = str(req["sessionId"])
                with state_lock:
                    sess, _ = sessions[sid]
                res = sess.sync_files(
                    req.get("writesB64") or {},
                    req.get("deletes") or [],
                    root_writes_b64=req.get("rootWritesB64") or None,
                    root_deletes=req.get("rootDeletes") or None,
                )
                _reply(rid, res)
            elif op == "exec_shell":
                sid = str(req["sessionId"])
                with state_lock:
                    sess, _ = sessions[sid]
                res = sess.exec_shell(
                    str(req.get("cmd") or ""),
                    cwd=str(req.get("cwd") or ""),
                    timeout_sec=int(req.get("timeoutSec") or 120),
                )
                _reply(rid, res)
            elif op == "grade_and_close":
                sid = str(req["sessionId"])
                with state_lock:
                    sess, tests_bytes = sessions.pop(sid)
                judge_env = req.get("judgeEnv") or None
                needs_separate = bool(
                    sess.meta.get("verifier_environment_mode") == "separate"
                    or (
                        sess.meta.get("stratum") == "dataworld_bench"
                        and judge_env
                        and (judge_env.get("OPENAI_API_KEY") or judge_env.get("ANTHROPIC_API_KEY") or judge_env.get("JUDGE_BASE_URL"))
                    )
                )
                if needs_separate:
                    try:
                        mut_bytes = sess.export_mutated_state_tar_gz()
                    finally:
                        sess.close_phase1()
                    grade = run_phase2_clean_verifier(
                        app,
                        sess.meta,
                        mut_bytes,
                        tests_bytes,
                        judge_env=judge_env,
                    )
                else:
                    try:
                        grade = sess.grade_in_container_post_agent(tests_bytes, judge_env=judge_env)
                    finally:
                        sess.close_phase1()
                _reply(rid, {"ok": True, "grade": grade})
            elif op == "close_task":
                sid = str(req["sessionId"])
                with state_lock:
                    pair = sessions.pop(sid, None)
                if pair:
                    pair[0].close_phase1()
                _reply(rid, {"ok": True})
            else:
                _reply(rid, {"ok": False, "error": f"Unknown op: {op}"})
        except Exception as exc:
            _reply(rid, {"ok": False, "error": str(exc)})

    with app.run():
        if getattr(app, "app_id", None):
            _reply("__init__", {"event": "app_ready", "appId": app.app_id})
        # Dispatch `start_task` / `exec_shell` / `grade_and_close` concurrently across up to 32 threads so
        # 16+ concurrent UltraTerminal sandboxes never serialize behind one slow `test.sh` or sandbox boot!
        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as rpc_pool:
            in_flight: set[concurrent.futures.Future[None]] = set()
            for raw_ln in sys.stdin:
                ln = raw_ln.strip()
                if not ln:
                    continue
                req = json.loads(ln)
                if req.get("op") == "shutdown":
                    if in_flight:
                        concurrent.futures.wait(in_flight, timeout=5.0)
                    with state_lock:
                        active_pairs = list(sessions.values())
                        sessions.clear()
                    for sess, _ in active_pairs:
                        sess.close_phase1()
                    _reply(req.get("id"), {"ok": True})
                    break
                in_flight = {f for f in in_flight if not f.done()}
                in_flight.add(rpc_pool.submit(_handle_req, req))
    return 0


def main() -> int:
    if "--rpc" in sys.argv:
        return run_rpc_daemon()
    if "--self-test" in sys.argv:
        idx = sys.argv.index("--self-test")
        manifest_path = (
            Path(sys.argv[idx + 1])
            if idx + 1 < len(sys.argv) and not sys.argv[idx + 1].startswith("-")
            else Path("eval_sweep/ultraterminal/ut_smoke_5.jsonl")
        )
        limit = 5
        if "--limit" in sys.argv:
            limit = int(sys.argv[sys.argv.index("--limit") + 1])
        rows = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").split("\n") if l.strip()][:limit]
        hf_tok = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")
        rep = run_harbor_self_test(rows, hf_token=hf_tok)
        print("BAFFLE_UT_SELFTEST_RESULT " + json.dumps(rep), flush=True)
        return 0 if rep["ok"] else 1
    print("Usage: python -m baffle_modal.harbor_runner <--rpc | --self-test [manifest.jsonl] [--limit 5]>")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())