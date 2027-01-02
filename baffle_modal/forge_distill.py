"""Sovereign Ephemeral Modal Batch Distiller & HF Seed Streamer (`baffle_modal/forge_distill.py`).

Runs 100% inside ephemeral self-terminating Modal containers (`baffle-forge-distill`) using the
already-warmed `baffle-hf-cache` Volume and pre-built `ephemeral_vllm` Docker images (0 image rebuild!).

Two stages:
  1. `fetch_hf_seed_prompts` (CPU-only, $0 GPU):
     Streams public instruction/agentic/tool-calling datasets from HuggingFace (`datasets` streaming=True
     so multi-million-row corpora like `Nemotron-SFT-Agentic-v2` or `Toucan-1.5M` start in 2 seconds
     without downloading 50 GB!), normalizes ShareGPT / OpenAI / xLAM schemas into clean `{id, kind, messages}`,
     and strips any vendor `<tool_call>` syntax from user/system prompts!
  2. `run_vllm_batch_teacher` / `run_vllm_batch_teacher_nightly` (GPU continuous-batching sweep):
     Boots `vllm serve` locally inside the GPU container (`127.0.0.1:8001`, `--max-num-seqs 64`) and
     drives `N` async concurrent `/v1/chat/completions` requests over loopback (`0` network egress,
     `0` tunnel overhead, maximum prefill+decode tok/s), then tears down immediately on completion!
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

from baffle_modal.ephemeral_vllm import (
    CACHE_VOL_NAME,
    _setup_cuda13_toolkit,
    cache_image,
    ergo_image,
    hf_vol,
    image as vllm_stable_image,
    nemochonk_image,
    qwen4_image,
    resolve_gpu_preset,
    vllm_nightly_image,
)
from baffle_modal.logprobs_sidecar import (
    LogprobsUnavailable,
    check_vllm_http_error_for_logprobs,
    extract_vllm_choice_logprobs,
    materialize_candidate_logprob_sidecars,
    serialize_tokens_compact,
)
from baffle_modal.model_specs import get_model_family_spec, resolve_model_repo
from baffle_modal.vllm_runtime import (
    align_draft_config_max_position_embeddings,
    boot_vllm_and_wait_healthy,
    build_vllm_chat_payload,
    build_vllm_serve_cmd,
    clamp_max_tokens_from_400,
    compute_effective_ctx_and_offload,
    compute_host_memory_mib,
    muse_prompt_preopens_user_channel,
    prepare_vllm_env,
    probe_gpu_cluster,
    resolve_cached_draft_model_dir,
    resolve_cached_model_dir,
    resolve_chatml_stop_token_ids,
    resolve_reasoning_parser,
    select_worker_variant,
    should_enable_speculative_drafter,
    split_muse_channel_completion,
    summarize_vllm_fatal_tail,
)

APP_NAME = "baffle-forge-distill"

seed_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets>=3.2.0,<5.0.0", "huggingface_hub[hf_transfer]>=0.34.0")
    .env(
        {
            "DO_NOT_TRACK": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
        }
    )
    .add_local_python_source("baffle_modal")
)

app = modal.App(APP_NAME)


@app.function(
    image=cache_image,
    cpu=8.0,
    memory=32768,
    volumes={"/cache": hf_vol},
    timeout=7200,
)
def ensure_teacher_cached(model_repo: str, hf_token: str = "") -> dict:
    """Zero-GPU Xet pre-downloader for teacher weights.

    Mirrors `ephemeral_vllm.ensure_model_cached` (identical `/cache/hf/.baffle_cached_<sha>` marker
    layout, so the two apps share Volume cache hits), but is bound to THIS Modal App — a
    `@app.function` from another `modal.App` is not callable from `baffle-forge-distill`'s
    `local_entrypoint`, which previously raised `ExecutionError: Function has not been hydrated`.
    """
    os.environ.setdefault("HF_XET_CACHE", "/tmp/hf_xet_cache")
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    try:
        hf_vol.reload()
    except Exception as exc:
        if "open files preventing the operation" not in str(exc):
            raise
    slug_hash = hashlib.sha256(model_repo.encode("utf-8")).hexdigest()[:16]
    marker = Path(f"/cache/hf/.baffle_cached_{slug_hash}")

    if marker.exists():
        local_dir = marker.read_text(encoding="utf-8").strip()
        if Path(local_dir).exists():
            ms = round((time.monotonic() - t0) * 1000)
            print(f"[baffle-distill] Volume cache HIT for '{model_repo}' ({ms}ms, 0 download)", flush=True)
            return {"wasCached": True, "localDir": local_dir, "prepMs": ms}

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    auth_mode = "authenticated" if hf_token else "unauthenticated"
    print(
        f"[baffle-distill] Pre-caching teacher '{model_repo}' on 8-core CPU node ({auth_mode}, $0 GPU burn)...",
        flush=True,
    )
    local_dir = snapshot_download(
        repo_id=model_repo,
        token=hf_token or None,
        cache_dir="/cache/hf/hub",
        max_workers=4,
    )
    os.environ.pop("HF_TOKEN", None)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(local_dir, encoding="utf-8")
    hf_vol.commit()
    ms = round((time.monotonic() - t0) * 1000)
    print(f"[baffle-distill] Committed '{model_repo}' to Volume '{CACHE_VOL_NAME}' in {ms / 1000:.1f}s!", flush=True)
    return {"wasCached": False, "localDir": local_dir, "prepMs": ms}


_HARNESS_TAG_RE = re.compile(
    r"<(?:think|search|information|answer|tool_call|tool_response|tools|function_calls)\b",
    re.IGNORECASE,
)

# Trailing foreign function-call boilerplate inside user turns (e.g. Hermes `func_calling_singleturn`
# rows whose `<tools>` system header was stripped, leaving "Based on this, please call the
# `functions.schedule_watering` tool with arguments..." dangling with no schema).
_DANGLING_FUNC_DIRECTIVE_RE = re.compile(
    r"(?:\n\s*\n|^)(?:`?(?:Based on (?:this|the above[^.\n]*),?\s*)?(?:please\s+|could you\s+(?:please\s+)?)?"
    r"(?:call|execute|use|invoke|initiate)\s+the\s+(?:appropriate|relevant|necessary|provided|[a-z0-9_.-]+\s+)?"
    r"functions?\b[\s\S]*$|"
    r"(?:Here are|For these tasks,\s*here are)\s+the\s+(?:specific\s+)?(?:details to use for the\s+)?"
    r"function\s+call\s+arguments[\s\S]*$|"
    r"To summarize,\s*I request the execution of the following functions[\s\S]*$)",
    re.IGNORECASE,
)


def _strip_dangling_func_directives(text: str) -> str:
    cleaned = _DANGLING_FUNC_DIRECTIVE_RE.sub("", text).strip()
    return cleaned if len(cleaned) >= 16 else text.strip()


def _infer_seed_tags(
    row: dict[str, Any],
    repo: str,
    kind: str,
    cleaned: list[dict[str, str]],
    *,
    had_mcp: bool = False,
    had_tool_schema: bool = False,
    had_policy_sys: bool = False,
    truncated_at_tool: bool = False,
) -> list[str]:
    """Attach canonical provenance & modality tags so training runs can include/exclude slices cleanly."""
    tags: list[str] = []

    def _add(t: str) -> None:
        t_norm = re.sub(r"[^a-z0-9_:/.-]+", "-", t.strip().lower()).strip("-")
        if t_norm and t_norm not in tags:
            tags.append(t_norm)

    repo_slug = repo.split("/")[-1].lower()
    _add(f"src:{repo_slug}")
    if kind:
        _add(f"kind:{kind}")

    convo_blob = "\n".join(m["content"] for m in cleaned)
    user_turns = sum(1 for m in cleaned if m["role"] == "user")
    _add("multi-turn" if user_turns > 1 else "single-turn")

    meta_raw = row.get("metadata")
    if had_mcp or "toucan" in repo_slug or (isinstance(meta_raw, str) and "mcp_servers" in meta_raw) or (
        isinstance(meta_raw, dict) and "mcp_servers" in meta_raw
    ):
        _add("mcp")

    if had_tool_schema or row.get("tools") or row.get("available_tools") or row.get("target_tools"):
        _add("tool-schema")
    if truncated_at_tool:
        _add("pre-tool-prefix")
    if had_policy_sys or "nemotron-sft-agentic" in repo_slug:
        _add("policy-roleplay")
    if isinstance(row.get("domain"), str) and row["domain"].strip():
        _add(f"domain:{row['domain'].strip()}")

    if "THOUGHT:" in convo_blob and "ACTION:" in convo_blob:
        _add("alfworld")
        _add("react-textgame")
    if "zerosearch" in repo_slug:
        _add("search-qa")
    if re.search(
        r"\b(?:python|javascript|typescript|rust|golang|c\+\+|c#|java|sql|bash|dockerfile|regex|refactor|compile|function\s+\w+|def\s+\w+|class\s+\w+|\.[jt]sx?\b|\.py\b|\.rs\b|\.go\b|\.cs\b)",
        convo_blob,
        re.IGNORECASE,
    ):
        _add("code")

    return tags


def _normalize_hf_example(
    row: dict[str, Any], repo: str, kind: str, stats: dict[str, int] | None = None
) -> dict[str, Any] | None:
    """Normalize one upstream row into a tagged seed, or return None.

    Converts diverse HF schemas (messages, conversations/ShareGPT, xLAM query+tools,
    prompt/instruction) into a clean `{id, repo, kind, tags, messages: [...]}` seed ending on a `user` turn.

    `stats` optionally accumulates a rejection histogram. Returning a bare None makes a corpus that
    yields 0 seeds indistinguishable from one that was never reached — which is exactly the failure
    that cost us three sources on the 2026-12-02 staging run.
    """

    def _reject(reason: str) -> None:
        if stats is not None:
            stats[reason] = stats.get(reason, 0) + 1
        return None

    msgs: list[dict[str, str]] = []
    had_mcp = False
    had_tool_schema = False
    had_policy_sys = False
    truncated_at_tool = False

    raw_list = row.get("messages") or row.get("conversations") or row.get("conversation")
    # `Agent-Ark/Toucan-1.5M` stores `messages` as a JSON-encoded STRING, not a list. Without this
    # the whole dataset silently yields zero seeds (verified: 0/3 real rows before, 3/3 after).
    if isinstance(raw_list, str):
        stripped = raw_list.strip()
        if stripped.startswith("["):
            try:
                decoded = json.loads(stripped)
                if isinstance(decoded, list):
                    raw_list = decoded
            except (ValueError, TypeError):
                raw_list = None
        else:
            raw_list = None
    if isinstance(raw_list, list) and raw_list:
        role_map = {
            "system": "system",
            "user": "user",
            "human": "user",
            "assistant": "assistant",
            "gpt": "assistant",
            "model": "assistant",
        }
        tool_roles = {"tool", "function", "observation", "ipy", "environment"}
        for turn in raw_list:
            if not isinstance(turn, dict):
                continue
            r_raw = str(turn.get("role") or turn.get("from") or "").lower().strip()
            # Stop BEFORE any structured tool execution/result turn so we never keep subsequent
            # assistant turns that cite tool outputs which were stripped from context!
            if r_raw in tool_roles:
                truncated_at_tool = True
                break
            r = role_map.get(r_raw)
            content = str(turn.get("content") or turn.get("value") or "").strip()
            if r == "assistant":
                has_struct_tc = bool(turn.get("tool_calls") or turn.get("function_call"))
                if has_struct_tc or "<tool_call>" in content or '"tool_calls"' in content or "<function_calls>" in content:
                    truncated_at_tool = True
                    had_tool_schema = True
                    break
            if not r or not content:
                continue
            if r == "system":
                low_c = content.lower()
                if "mcp" in low_c:
                    had_mcp = True
                if "<policy>" in low_c:
                    had_policy_sys = True
                if "<tools>" in content or "tool_call" in low_c or "tool_declare" in low_c:
                    had_tool_schema = True
                    continue
            if r == "user":
                content = _strip_dangling_func_directives(content)
            msgs.append({"role": r, "content": content})
    elif isinstance(row.get("query"), str) and row["query"].strip():
        # Salesforce `xlam-function-calling-60k` style (`query` + `tools`)
        had_tool_schema = bool(row.get("tools"))
        q = _strip_dangling_func_directives(row["query"].strip())
        msgs = [{"role": "user", "content": q}]
    elif isinstance(row.get("instruction"), str) and row["instruction"].strip():
        inst = row["instruction"].strip()
        inp = str(row.get("input") or "").strip()
        msgs = [{"role": "user", "content": f"{inst}\n\n{inp}" if inp else inst}]
    elif isinstance(row.get("prompt"), list) and row["prompt"]:
        # `Alibaba-NLP/ZeroSearch_dataset` ships `prompt` as a chat-style list of
        # `{role, content}` dicts rather than a bare string. Reuse the same role mapping.
        role_map2 = {"system": "system", "user": "user", "human": "user"}
        # `prompt` here is RL-harness scaffolding, not user intent: a ~560-char preamble that
        # mandates a FOREIGN protocol (`<think>`/`<search>`/`<answer>`/`<information>`) with the
        # real question appended at the tail. Keeping it would both teach a competing protocol and
        # make ~86% of the seed identical boilerplate across the whole corpus.
        #
        # `question` carries the intent on its own, so use it directly and discard the scaffolding.
        q = str(row.get("question") or "").strip()
        if q:
            msgs.append({"role": "user", "content": q})
        else:
            # No clean `question` field — fall back to the prompt turns, stripping the known
            # harness preamble up to the `Question:` marker rather than passing tags through.
            for turn in row["prompt"]:
                if not isinstance(turn, dict):
                    continue
                r = role_map2.get(str(turn.get("role") or "").lower().strip())
                content = str(turn.get("content") or "").strip()
                if not (r and content):
                    continue
                marker = content.rfind("Question:")
                if marker != -1:
                    content = content[marker + len("Question:") :].strip()
                if _HARNESS_TAG_RE.search(content):
                    continue
                msgs.append({"role": r, "content": content})
    elif isinstance(row.get("prompt"), str) and row["prompt"].strip():
        p_txt = row["prompt"].strip()
        if _HARNESS_TAG_RE.search(p_txt):
            marker = p_txt.rfind("Question:")
            if marker != -1:
                p_txt = p_txt[marker + len("Question:") :].strip()
        if not _HARNESS_TAG_RE.search(p_txt):
            msgs = [{"role": "user", "content": p_txt}]

    # Trim trailing assistant turns so we always end on a `user` prompt
    non_sys = [m for m in msgs if m["role"] != "system"]
    while non_sys and non_sys[-1]["role"] != "user":
        non_sys.pop()
    if not non_sys:
        # Either no recognised turns at all, or nothing survived the trim-to-user rule.
        return _reject("no_turns_parsed" if not msgs else "no_user_turn_after_trim")

    # Enforce strict user/assistant alternation & reasonable prompt length (16..16000 chars)
    cleaned: list[dict[str, str]] = []
    for m in non_sys:
        if _HARNESS_TAG_RE.search(m["content"]):
            return _reject("foreign_harness_tag_in_turn")
        if len(m["content"]) > 16000:
            return _reject("turn_over_16000_chars")
        if cleaned and cleaned[-1]["role"] == m["role"]:
            cleaned[-1]["content"] += "\n\n" + m["content"]
        else:
            cleaned.append(m)
    if len(cleaned[-1]["content"]) < 16:
        return _reject("final_user_turn_under_16_chars")

    tags = _infer_seed_tags(
        row,
        repo,
        kind,
        cleaned,
        had_mcp=had_mcp,
        had_tool_schema=had_tool_schema,
        had_policy_sys=had_policy_sys,
        truncated_at_tool=truncated_at_tool,
    )

    sig = hashlib.sha256(
        "\0".join(f"{m['role']}:{m['content']}" for m in cleaned).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "id": f"{repo.split('/')[-1].lower()[:14]}_{sig}",
        "repo": repo,
        "kind": kind,
        "tags": tags,
        "messages": cleaned,
    }


@app.function(
    image=seed_image,
    cpu=4.0,
    memory=16384,
    volumes={"/cache": hf_vol},
    timeout=1800,
)
def fetch_hf_seed_prompts(
    sources: list[dict[str, Any]],
    total_count: int,
    hf_token: str = "",
    per_source_timeout_s: float = 900.0,
) -> bytes:
    """Stream & reservoir-sample normalized prompt seeds across public HF datasets at $0 GPU cost!

    `per_source_timeout_s` bounds the time spent on any ONE repo. Without it a single corpus that
    streams slowly, or whose rows are nearly all rejected by the normalizer, can consume the whole
    container timeout and starve every source after it in the list.
    """
    from datasets import load_dataset

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for src in sources:
        repo = src["repo"]
        cfg = src.get("config") or None
        split = src.get("split") or "train"
        kind = src.get("kind") or "general"
        quota = max(1, round(total_count * float(src.get("weight") or (1.0 / max(1, len(sources))))))
        added = 0
        scanned = 0
        src_stats: dict[str, int] = {}
        sample_keys: list[str] = []
        t_src = time.monotonic()
        print(f"[baffle-distill] Streaming up to {quota} seeds from '{repo}' ({split})...", flush=True)
        try:
            # Shard-list resolution happens HERE, before the first row. On a multi-config,
            # million-row repo this alone can take minutes with no output, which is
            # indistinguishable from a hang unless we mark the boundary.
            ds = (
                load_dataset(repo, cfg, split=split, streaming=True, token=hf_token or None)
                if cfg
                else load_dataset(repo, split=split, streaming=True, token=hf_token or None)
            )
            print(
                f"[baffle-distill]   stream open for '{repo}' after {time.monotonic() - t_src:.1f}s, scanning rows...",
                flush=True,
            )
            for raw_row in ds:
                scanned += 1
                # Heartbeat. `scanned` climbing while `added` stalls means the normalizer is
                # rejecting this corpus, which is a very different problem from a slow network.
                if scanned % 250 == 0:
                    print(
                        f"[baffle-distill]   '{repo}': scanned={scanned} accepted={added}/{quota} "
                        f"({time.monotonic() - t_src:.0f}s)",
                        flush=True,
                    )
                if time.monotonic() - t_src > per_source_timeout_s:
                    print(
                        f"[baffle-distill] Warning: '{repo}' hit the {per_source_timeout_s:.0f}s budget "
                        f"after scanning {scanned} rows for {added} seeds — moving on.",
                        flush=True,
                    )
                    break
                if not sample_keys and isinstance(raw_row, dict):
                    sample_keys = sorted(raw_row.keys())
                norm = _normalize_hf_example(raw_row, repo=repo, kind=kind, stats=src_stats)
                if not norm:
                    continue
                if norm["id"] in seen_ids:
                    src_stats["duplicate_id"] = src_stats.get("duplicate_id", 0) + 1
                    continue
                seen_ids.add(norm["id"])
                collected.append(norm)
                added += 1
                if added >= quota:
                    break
            rejected = scanned - added
            print(
                f"[baffle-distill] ✓ Pulled {added} clean seeds from '{repo}' "
                f"(scanned {scanned}, rejected {rejected}, {time.monotonic() - t_src:.0f}s)",
                flush=True,
            )
            if rejected:
                hist = ", ".join(f"{k}={v}" for k, v in sorted(src_stats.items(), key=lambda kv: -kv[1]))
                print(f"[baffle-distill]   '{repo}' rejections: {hist or 'none recorded'}", flush=True)
            if added == 0:
                # Zero yield with no exception means the repo WAS reachable and we read rows from
                # it. Print the real column names so the schema mismatch is visible immediately.
                print(
                    f"[baffle-distill]   '{repo}' produced NOTHING. Row keys seen: "
                    f"{sample_keys or '(no rows at all — empty split?)'}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[baffle-distill] Warning: skipped '{repo}' ({exc})", flush=True)

    os.environ.pop("HF_TOKEN", None)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in collected) + ("\n" if collected else "")
    return gzip.compress(payload.encode("utf-8"), compresslevel=6)


def _prompt_cache_key(
    model_repo: str,
    samples_per_teacher: int,
    messages: list[dict[str, Any]],
    *,
    lora_name: str = "",
    chat_template_kwargs: dict[str, Any] | None = None,
    reasoning_effort: Any = None,
    temperature: Any = None,
    allow_dsml: bool = False,
    logprobs_top_k: int = 0,
) -> str:
    h = hashlib.sha256()
    kw_tag = json.dumps(chat_template_kwargs or {}, sort_keys=True, separators=(",", ":"))
    extra = ""
    if reasoning_effort not in (None, "", "low"):
        extra += f"|re={reasoning_effort}"
    if temperature is not None:
        extra += f"|temp={temperature}"
    if allow_dsml:
        extra += "|dsml=1"
    if logprobs_top_k and int(logprobs_top_k) > 0:
        extra += f"|lp={int(logprobs_top_k)}"
    h.update(f"{model_repo}|lora={lora_name}|k={samples_per_teacher}|kw={kw_tag}{extra}\0".encode("utf-8"))
    for m in messages or []:
        role = str(m.get("role") or "")
        content = str(m.get("content") or "").strip()
        rc = str(m.get("reasoning_content") or "").strip()
        rc_tag = f"|rc={rc}" if rc else ""
        h.update(f"{role}:{content}{rc_tag}\0".encode("utf-8"))
    return h.hexdigest()[:24]


def _is_cacheable_candidates(
    cands: list[dict[str, Any]],
    expected_k: int,
    *,
    require_logprobs: bool = False,
) -> bool:
    if len(cands) < max(1, expected_k):
        return False
    for c in cands:
        fin = str(c.get("finishReason") or "")
        if fin != "stop":
            return False
        if require_logprobs and not c.get("logprobsBlob"):
            return False
    return True


def _resolve_reply_ckpt_path(model_repo: str, lora_name: str, samples_per_teacher: int) -> Path:
    ckpt_dir = Path("/cache/forge_distill_ckpt")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eff_slug_src = f"{model_repo}_{lora_name}" if lora_name else model_repo
    model_slug = re.sub(r"[^a-z0-9._-]+", "_", eff_slug_src.lower()).strip("_")
    return ckpt_dir / f"{model_slug}_k{samples_per_teacher}.jsonl"


@app.function(
    image=cache_image,
    cpu=4.0,
    memory=16384,
    volumes={"/cache": hf_vol},
    timeout=600,
)
def try_rehydrate_cached_batch_cpu(
    model_repo: str,
    prompts_gz: bytes,
    samples_per_teacher: int = 1,
    lora_name: str = "",
    logprobs_top_k: int = 0,
) -> dict[str, Any]:
    """Zero-GPU pre-check against `/cache/forge_distill_ckpt/...` on `baffle-hf-cache`.

    If 100% of requested prompts already completed in an earlier sweep (e.g. before a host-side Ctrl+C
    or reconnect), returns the full compressed JSONL immediately from CPU with $0 GPU allocation!
    """
    hf_vol.reload()
    prompts = [
        json.loads(ln)
        for ln in gzip.decompress(prompts_gz).decode("utf-8").split("\n")
        if ln.strip()
    ]
    ckpt_file = _resolve_reply_ckpt_path(model_repo, lora_name, samples_per_teacher)
    if not prompts or not ckpt_file.is_file():
        return {"complete": False, "rehydrated": 0, "total": len(prompts), "gz": b""}

    want_lp = bool(logprobs_top_k and int(logprobs_top_k) > 0)
    cached_by_hash: dict[str, list[dict[str, Any]]] = {}
    try:
        with open(ckpt_file, "r", encoding="utf-8", newline="\n") as cf:
            for raw_ln in cf:
                if not raw_ln.strip():
                    continue
                try:
                    rec = json.loads(raw_ln)
                    ph = rec.get("promptHash")
                    cands = rec.get("candidates") or []
                    if ph and _is_cacheable_candidates(cands, samples_per_teacher, require_logprobs=want_lp):
                        cached_by_hash[ph] = cands
                except ValueError:
                    continue
    except OSError:
        return {"complete": False, "rehydrated": 0, "total": len(prompts), "gz": b""}

    out_rows: list[dict[str, Any]] = []
    for item in prompts:
        ph = _prompt_cache_key(
            model_repo,
            samples_per_teacher,
            item.get("messages") or [],
            lora_name=lora_name,
            chat_template_kwargs=item.get("chat_template_kwargs"),
            reasoning_effort=item.get("reasoning_effort"),
            temperature=item.get("temperature"),
            allow_dsml=bool(item.get("allow_dsml")),
            logprobs_top_k=logprobs_top_k,
        )
        if ph in cached_by_hash:
            out_rows.append({"seedId": item["seedId"], "candidates": cached_by_hash[ph]})

    if len(out_rows) == len(prompts):
        out_str = "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n"
        return {
            "complete": True,
            "rehydrated": len(out_rows),
            "total": len(prompts),
            "gz": gzip.compress(out_str.encode("utf-8"), compresslevel=6),
        }
    return {"complete": False, "rehydrated": len(out_rows), "total": len(prompts), "gz": b""}


def compute_batch_request_timeout_s(
    max_tokens: int,
    concurrency: int,
    *,
    explicit_timeout_s: float = 0.0,
) -> float:
    """Size per-request httpx read timeout so high-concurrency long-CoT sweeps never self-abort mid-think.

    At `concurrency=64` on `4xB200` (~1,230 aggregate decode tok/s = ~19.2 tok/s/slot), a single
    `12,288`-token reasoning trace takes `12288 / 19.2 = 640s` (> 600s!), causing httpx to drop the
    loopback socket and `vllm-rs` to log `auto-aborting request due to dropped stream` right before
    completion. Scale timeout conservatively assuming >=10 tok/s/slot at concurrency=64 (with a 1800s floor).
    """
    if explicit_timeout_s and explicit_timeout_s > 0:
        return max(60.0, float(explicit_timeout_s))
    est_slot_tps = max(4.0, 640.0 / max(8, int(concurrency or 32)))
    estimated_s = (max(1024, int(max_tokens or 4096)) / est_slot_tps) * 1.5 + 180.0
    return float(min(7200.0, max(1800.0, round(estimated_s))))


def _run_batch_vllm_impl(
    model_repo: str,
    tp_size: int,
    prompts_gz: bytes,
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 4096,
    explicit_max_tokens: bool = False,
    use_reply_cache: bool = True,
    request_timeout_s: float = 0.0,
    lora_name: str = "",
    logprobs_top_k: int = 0,
) -> bytes:
    import httpx

    t0 = time.monotonic()
    family_spec = get_model_family_spec(model_repo)
    variant = select_worker_variant(family_spec)
    eff_lp_topk = max(0, int(logprobs_top_k or 0))
    want_lp = eff_lp_topk > 0

    # CRITICAL: split strictly on `\n` (NEVER `.splitlines()`!), because JS `JSON.stringify` emits literal
    # Unicode U+2028 / U+2029 / U+0085 / U+000B / U+000C inside string literals, and Python's `.splitlines()`
    # splits on ALL Unicode line-break codepoints, tearing valid JSONL rows in half (`Unterminated string`)!
    prompts = [
        json.loads(ln)
        for ln in gzip.decompress(prompts_gz).decode("utf-8").split("\n")
        if ln.strip()
    ]

    # 0. Durable Modal Volume reply checkpointing (`/cache/forge_distill_ckpt/<slug>_k<K>.jsonl`):
    #    Streams completed teacher replies to `baffle-hf-cache` every 20 prompts so interrupted $25/hr
    #    sweeps (Ctrl+C, Wi-Fi drop, container preemption) NEVER lose already-generated completions!
    hf_vol.reload()
    ckpt_dir = Path("/cache/forge_distill_ckpt")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    eff_slug_src = f"{model_repo}_{lora_name}" if lora_name else model_repo
    model_slug = re.sub(r"[^a-z0-9._-]+", "_", eff_slug_src.lower()).strip("_")
    ckpt_file = ckpt_dir / f"{model_slug}_k{samples_per_teacher}.jsonl"

    results: list[dict[str, Any] | None] = [None] * len(prompts)
    prompt_hashes = [
        _prompt_cache_key(
            model_repo,
            samples_per_teacher,
            p.get("messages") or [],
            lora_name=lora_name,
            chat_template_kwargs=p.get("chat_template_kwargs"),
            reasoning_effort=p.get("reasoning_effort"),
            temperature=p.get("temperature"),
            allow_dsml=bool(p.get("allow_dsml")),
            logprobs_top_k=eff_lp_topk,
        )
        for p in prompts
    ]

    cached_by_hash: dict[str, list[dict[str, Any]]] = {}
    if use_reply_cache and ckpt_file.is_file():
        try:
            with open(ckpt_file, "r", encoding="utf-8", newline="\n") as cf:
                for raw_ln in cf:
                    if not raw_ln.strip():
                        continue
                    try:
                        rec = json.loads(raw_ln)
                        ph = rec.get("promptHash")
                        cands = rec.get("candidates") or []
                        if ph and _is_cacheable_candidates(cands, samples_per_teacher, require_logprobs=want_lp):
                            cached_by_hash[ph] = cands
                    except ValueError:
                        continue
        except OSError:
            pass

    pending_indices: list[int] = []
    rehydrated = 0
    for idx, item in enumerate(prompts):
        ph = prompt_hashes[idx]
        if ph in cached_by_hash:
            results[idx] = {"seedId": item["seedId"], "candidates": cached_by_hash[ph]}
            rehydrated += 1
        else:
            pending_indices.append(idx)

    if rehydrated > 0:
        print(
            f"[baffle-distill] Volume reply-ckpt HIT: recovered {rehydrated}/{len(prompts)} completed prompt(s) "
            f"for '{model_repo}' ($0 GPU re-generation; {len(pending_indices)} remaining)!",
            flush=True,
        )

    if not pending_indices:
        out_rows = [r for r in results if r is not None]
        out_str = "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + ("\n" if out_rows else "")
        return gzip.compress(out_str.encode("utf-8"), compresslevel=6)

    # 1. Resolve cached weights (or merged `/cache/merged/<lora_name>`) on `baffle-hf-cache` & lock offline env vars
    cache_res = resolve_cached_model_dir(
        model_repo,
        hf_vol=None,  # already reloaded above
        download_if_missing=False,
        stage_nvme_single_gpu=True,
        tp_size=tp_size,
        lora_name=lora_name,
        log_prefix="[baffle-distill]",
    )
    local_model_dir = cache_res["local_model_dir"]
    serving_merged = bool(cache_res.get("serving_merged"))
    serving_lora = bool(cache_res.get("serving_lora"))
    eff_served_model = lora_name if serving_lora and lora_name else model_repo

    # 2. Probe cluster VRAM + SM arch, restore warm JIT kernel bundle, & prepare CUDA/vLLM environment!
    _, sm_tag, total_vram = probe_gpu_cluster(tp_size)
    vllm_env = prepare_vllm_env(family_spec, _setup_cuda13_toolkit, sm_tag=sm_tag)

    cuda_tag = "cu132" if family_spec.use_nightly_vllm else "cu130"
    jit_tar = Path(f"/cache/jit_{cuda_tag}_{sm_tag}.tar")
    legacy_jit_tar = Path("/cache/jit_caches_cu132.tar" if family_spec.use_nightly_vllm else "/cache/jit_caches.tar")
    jit_dirs = ["/root/.humming", "/root/.cache/vllm", "/root/.cache/flashinfer", "/root/.tilelang", "/root/.triton"]
    had_warm_jit = jit_tar.is_file()
    src_jit_tar = (
        None
        if variant in ("ergo", "nemochonk", "qwen4")
        else (jit_tar if had_warm_jit else (legacy_jit_tar if legacy_jit_tar.is_file() else None))
    )
    if src_jit_tar:
        print(f"[baffle-distill] Extracting warm JIT kernel bundle ({src_jit_tar}) -> local NVMe...", flush=True)
        subprocess.run(["tar", "-xf", str(src_jit_tar), "-C", "/"], stderr=subprocess.DEVNULL, check=False)

    ctx_len, cpu_offload_gb = compute_effective_ctx_and_offload(
        model_repo,
        family_spec,
        total_vram,
        requested_ctx=0,
    )
    # Cap batch teacher/rollout context at 131072 on >=140 GiB GPUs (B200/H200/B300, where SWA/DeltaNet
    # models like Muse-Glimmer-1.5, Inkling-2, and Qwen4 have >100 GiB KV headroom for multi-turn `--from-sessions`
    # fast-forward prompts, while Ergo/DeepSeek stay at their 65536 `default_ctx_140g`) and 65536 on smaller GPUs!
    ctx_len = min(ctx_len, 131072 if int(total_vram or 0) >= 140 else 65536)
    chosen_reasoning_parser = resolve_reasoning_parser(family_spec)
    stop_token_ids = resolve_chatml_stop_token_ids(local_model_dir, family_spec)

    # Co-load `DFlash2` (`k=15` on Muse-Glimmer-1.5-30B / aligned `/cache/dflash/<lora_name>`) or built-in `MTP`
    # in batch mode when `active_slots <= 64` and logprob sidecars are off! On `1xB200` (2,250 TFLOPS BF16 vs
    # 7.5 TB/s HBM3e -> ~300-tok ridge point), `B=10..64` at 1 tok/step is memory-bandwidth bound (~920 tok/s @ B=10),
    # whereas `DFlash2 (k=15)` verifies `16` tokens per weight read -> `~2x-2.5x` aggregate decode `tok/s`!
    active_slots = min(max(1, concurrency), len(pending_indices) * max(1, samples_per_teacher))
    spec_env_off = os.environ.get("BAFFLE_DISABLE_SPECULATIVE", "").strip().lower() in ("1", "true", "yes")
    use_batch_spec = bool(not want_lp and not serving_lora and not spec_env_off and active_slots <= 64)
    local_draft_dir: str | None = None
    if use_batch_spec and should_enable_speculative_drafter(
        family_spec,
        total_cluster_vram_gib=int(total_vram or 0),
        serving_lora=serving_lora,
        disable_speculative=False,
    ):
        local_draft_dir = resolve_cached_draft_model_dir(
            family_spec.speculative_draft_repo,
            lora_name=lora_name,
            stage_nvme=True,
            log_prefix="[baffle-distill]",
        )
        if local_draft_dir and ctx_len > 131072:
            align_draft_config_max_position_embeddings(local_draft_dir, ctx_len, log_prefix="[baffle-distill]")

    eff_batched_tokens = 32768 if (int(total_vram or 0) >= 140 and cpu_offload_gb == 0) else 16384

    cmd = build_vllm_serve_cmd(
        local_model_dir=local_model_dir,
        model_repo=model_repo,
        family_spec=family_spec,
        tp_size=tp_size,
        ctx_len=ctx_len,
        mode="batch",
        cpu_offload_gb=cpu_offload_gb,
        chosen_reasoning_parser=chosen_reasoning_parser,
        serving_merged=serving_merged,
        lora_name=lora_name if serving_lora else "",
        draft_model_dir=local_draft_dir,
        enable_batch_speculative=use_batch_spec,
        concurrency=concurrency,
        total_cluster_vram_gib=int(total_vram or 0),
        max_num_batched_tokens=eff_batched_tokens,
        max_logprobs=eff_lp_topk,
    )

    spec_tag = (
        f", spec={family_spec.speculative_method}(k={family_spec.speculative_num_tokens})"
        if (use_batch_spec and "--speculative-config" in cmd)
        else ""
    )
    print(
        f"[baffle-distill] Booting batch teacher '{model_repo}' "
        f"(variant={variant}, tp={tp_size}, sm={sm_tag}, vram={total_vram}GiB, ctx={ctx_len}, "
        f"max_seqs={concurrency}, batched_toks={eff_batched_tokens}, "
        f"reasoning={chosen_reasoning_parser or 'think-tag'}{spec_tag}"
        f"{f', logprobs_top_k={eff_lp_topk}' if want_lp else ''})...",
        flush=True,
    )
    proc, err_tail = boot_vllm_and_wait_healthy(cmd, vllm_env, port=8001, timeout_s=1800.0)
    if proc is None:
        fatal = summarize_vllm_fatal_tail(err_tail)
        print(f"BAFFLE_VLLM_FATAL {fatal}", flush=True)
        raise RuntimeError(f"vLLM batch teacher '{model_repo}' exited early: {fatal}")

    ckpt_fp = open(ckpt_file, "a", encoding="utf-8", newline="\n")
    dirty_ckpt_rows = 0
    try:
        boot_s = round(time.monotonic() - t0, 1)

        # 1-token preflight probe when `--logprobs-topk` is active: fail closed immediately if vLLM
        # ignores `return_tokens_as_token_ids=True` or caps `top_logprobs < eff_lp_topk`.
        if want_lp:
            probe_body = {
                "model": eff_served_model,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": True,
                "top_logprobs": eff_lp_topk,
                "return_tokens_as_token_ids": True,
            }
            probe_r = httpx.post("http://127.0.0.1:8001/v1/chat/completions", json=probe_body, timeout=120.0)
            check_vllm_http_error_for_logprobs(probe_r.status_code, probe_r.text, eff_lp_topk)
            if probe_r.status_code != 200:
                raise LogprobsUnavailable(
                    f"vLLM logprobs preflight probe failed (HTTP {probe_r.status_code}): {probe_r.text[:240]}"
                )
            probe_json = probe_r.json()
            probe_ch = (probe_json.get("choices") or [{}])[0]
            extract_vllm_choice_logprobs(probe_ch, top_k=eff_lp_topk, usage=probe_json.get("usage"))

        sample_payload = build_vllm_chat_payload(
            model=model_repo,
            messages=[],
            family_spec=family_spec,
            max_tokens=max_tokens,
            mode="batch",
            explicit_max_tokens=explicit_max_tokens,
            ctx_len=ctx_len,
            logprobs_top_k=eff_lp_topk,
        )
        eff_max_tok = sample_payload["max_tokens"]
        eff_req_timeout_s = compute_batch_request_timeout_s(
            eff_max_tok,
            concurrency,
            explicit_timeout_s=request_timeout_s,
        )
        print(
            f"[baffle-distill] ✓ '{model_repo}' ready in {boot_s}s — running {len(pending_indices)} prompts × "
            f"{samples_per_teacher} sample(s) @ concurrency={concurrency}, max_tokens={eff_max_tok}, "
            f"req_timeout={int(eff_req_timeout_s)}s (ctx={ctx_len})...",
            flush=True,
        )

        async def _drive_all() -> list[dict[str, Any]]:
            nonlocal dirty_ckpt_rows
            sem = asyncio.Semaphore(concurrency)
            ckpt_lock = asyncio.Lock()
            done_n = 0
            t_gen0 = time.monotonic()
            last_commit_t = t_gen0
            total_out_toks = 0
            logged_http_errs = 0

            # Disable stale keep-alive socket reuse (`max_keepalive_connections=0` / `keepalive_expiry=0.0`):
            # vLLM's uvicorn frontend defaults to `--timeout-keep-alive 5`s, so reusing an idle pooled TCP socket
            # across `s_i` samples races server-side EOF (`httpx.RemoteProtocolError` / `ReadError` with empty `str(e)`)!
            limits = httpx.Limits(
                max_connections=concurrency + 16,
                max_keepalive_connections=0,
                keepalive_expiry=0.0,
            )
            http_timeout = httpx.Timeout(eff_req_timeout_s, connect=60.0, pool=120.0)
            async with httpx.AsyncClient(timeout=http_timeout, limits=limits) as client:

                async def _one_prompt(idx: int) -> None:
                    nonlocal done_n, total_out_toks, logged_http_errs, dirty_ckpt_rows, last_commit_t
                    item = prompts[idx]
                    cands: list[dict[str, Any]] = []
                    for s_i in range(samples_per_teacher):
                        base_temp = item.get("temperature")
                        if not isinstance(base_temp, (int, float)):
                            base_temp = family_spec.default_temperature or 0.3
                        temp = (
                            float(base_temp)
                            if (s_i == 0 or samples_per_teacher == 1)
                            else min(max(0.85, float(base_temp)), float(base_temp) + 0.15 * s_i)
                        )
                        item_bad_words = None
                        if item.get("allow_dsml"):
                            item_bad_words = [
                                w
                                for w in [*DEFAULT_BAD_WORDS, *family_spec.extra_bad_words]
                                if w != "<｜DSML｜"
                            ]
                        eff_item_re = (
                            str(item["reasoning_effort"])
                            if item.get("reasoning_effort") not in (None, "")
                            else str(getattr(family_spec, "default_reasoning_effort", None) or "low")
                        )
                        payload = build_vllm_chat_payload(
                            model=eff_served_model,
                            messages=item["messages"],
                            family_spec=family_spec,
                            max_tokens=max_tokens,
                            temperature=temp,
                            bad_words=item_bad_words,
                            stop_token_ids=stop_token_ids,
                            reasoning_effort=eff_item_re,
                            chat_template_kwargs=item.get("chat_template_kwargs"),
                            mode="batch",
                            explicit_max_tokens=explicit_max_tokens,
                            ctx_len=ctx_len,
                            logprobs_top_k=eff_lp_topk,
                        )
                        model_label = f"{model_repo}{f'#s{s_i + 1}' if samples_per_teacher > 1 else ''}"
                        async with sem:
                            try:
                                active_payload = dict(payload)
                                r = None
                                for _post_try in range(3):
                                    try:
                                        r = await client.post(
                                            "http://127.0.0.1:8001/v1/chat/completions",
                                            json=active_payload,
                                            headers={"connection": "close"},
                                        )
                                        break
                                    except (
                                        httpx.RemoteProtocolError,
                                        httpx.ReadError,
                                        httpx.WriteError,
                                        httpx.ConnectError,
                                        httpx.PoolTimeout,
                                    ):
                                        if _post_try >= 2:
                                            raise
                                        await asyncio.sleep(0.25 * (_post_try + 1))
                                assert r is not None
                                if r.status_code == 400:
                                    if want_lp:
                                        check_vllm_http_error_for_logprobs(r.status_code, r.text, eff_lp_topk)
                                    clamped = clamp_max_tokens_from_400(r.text)
                                    if clamped is not None and clamped < int(active_payload.get("max_tokens", 8192)):
                                        active_payload["max_tokens"] = clamped
                                        r = await client.post(
                                            "http://127.0.0.1:8001/v1/chat/completions",
                                            json=active_payload,
                                            headers={"connection": "close"},
                                        )
                                if r.status_code == 200:
                                    data = r.json()
                                    ch = (data.get("choices") or [{}])[0]
                                    msg = ch.get("message") or {}
                                    usage = data.get("usage") or {}
                                    total_out_toks += int(usage.get("completion_tokens") or 0)
                                    text_out = msg.get("content") or ""
                                    think_out = msg.get("reasoning_content") or msg.get("reasoning") or ""
                                    fin_reason = ch.get("finish_reason") or "stop"
                                    if family_spec.family == "muse_glimmer" and not think_out and text_out:
                                        think_out, text_out = split_muse_channel_completion(
                                            text_out,
                                            initial_recipient="user"
                                            if muse_prompt_preopens_user_channel(
                                                active_payload.get("chat_template_kwargs"),
                                                active_payload.get("reasoning_effort"),
                                            )
                                            else None,
                                        )
                                    # If a unified parser intercepted an unrequested vendor tool call (`<ctrl3>`),
                                    # surface it explicitly so `scoreDistillCandidate` flags `native-tool-bleed`!
                                    if not text_out.strip() and msg.get("tool_calls"):
                                        text_out = f"<tool_call>{json.dumps(msg['tool_calls'])}</tool_call>"
                                    cand_obj: dict[str, Any] = {
                                        "model": model_label,
                                        "text": text_out,
                                        "thinking": think_out,
                                        "finishReason": fin_reason,
                                    }
                                    if want_lp:
                                        lp_tokens = extract_vllm_choice_logprobs(
                                            ch,
                                            top_k=eff_lp_topk,
                                            usage=usage,
                                        )
                                        cand_obj["logprobsBlob"] = serialize_tokens_compact(lp_tokens)
                                        if isinstance(usage.get("prompt_tokens"), int):
                                            cand_obj["promptTokens"] = int(usage["prompt_tokens"])
                                    cands.append(cand_obj)
                                else:
                                    err_snip = re.sub(r"\s+", " ", (r.text or "").strip())[:220]
                                    if logged_http_errs < 5:
                                        logged_http_errs += 1
                                        print(
                                            f"[baffle-distill] ! HTTP {r.status_code} on seed '{item.get('seedId')}' "
                                            f"from '{model_repo}': {err_snip}",
                                            flush=True,
                                        )
                                    cands.append(
                                        {
                                            "model": model_label,
                                            "text": "",
                                            "thinking": "",
                                            "finishReason": f"http_{r.status_code}:{err_snip}",
                                        }
                                    )
                            except LogprobsUnavailable:
                                # Fail closed: degraded/missing token-ID logprob capture is never softened!
                                raise
                            except Exception as req_err:
                                raw_err_msg = str(req_err).strip()
                                err_label = (
                                    f"{type(req_err).__name__}: {raw_err_msg}"
                                    if raw_err_msg
                                    else f"{type(req_err).__name__}({req_err!r})"
                                )
                                err_snip = re.sub(r"\s+", " ", err_label)[:160]
                                if logged_http_errs < 5:
                                    logged_http_errs += 1
                                    print(
                                        f"[baffle-distill] ! Request error on seed '{item.get('seedId')}' "
                                        f"from '{model_repo}': {err_snip}",
                                        flush=True,
                                    )
                                cands.append(
                                    {
                                        "model": model_label,
                                        "text": "",
                                        "thinking": "",
                                        "finishReason": f"err:{err_snip}",
                                    }
                                )
                    results[idx] = {"seedId": item["seedId"], "candidates": cands}

                    # Stream completed HTTP-200 replies to Modal Volume every 20 prompts (or >= 45s)
                    if _is_cacheable_candidates(cands, samples_per_teacher, require_logprobs=want_lp):
                        async with ckpt_lock:
                            ckpt_fp.write(
                                json.dumps(
                                    {
                                        "promptHash": prompt_hashes[idx],
                                        "seedId": item["seedId"],
                                        "candidates": cands,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                            ckpt_fp.flush()
                            dirty_ckpt_rows += 1
                            now_m = time.monotonic()
                            if dirty_ckpt_rows >= 20 or (now_m - last_commit_t) >= 45.0:
                                dirty_ckpt_rows = 0
                                last_commit_t = now_m
                                await asyncio.to_thread(hf_vol.commit)

                    done_n += 1
                    report_every = max(1, min(5, len(pending_indices) // 20 or 1))
                    if done_n == 1 or done_n % report_every == 0 or done_n == len(pending_indices):
                        el = max(0.1, time.monotonic() - t_gen0)
                        tps = round(total_out_toks / el, 1)
                        print(
                            f"[baffle-distill] [{model_repo}] {done_n}/{len(pending_indices)} prompts complete "
                            f"({rehydrated + done_n}/{len(prompts)} total, {tps} out tok/s)",
                            flush=True,
                        )

                await asyncio.gather(*[_one_prompt(i) for i in pending_indices])
            return [r for r in results if r is not None]

        rows = asyncio.run(_drive_all())
        if variant not in ("ergo", "nemochonk", "qwen4") and (not had_warm_jit or local_draft_dir):
            try:
                existing_jit = [d for d in jit_dirs if Path(d).is_dir()]
                if existing_jit:
                    tmp_tar = Path("/tmp/jit_caches.tar")
                    rc = subprocess.run(
                        ["tar", "--warning=no-file-changed", "--ignore-failed-read", "-cf", str(tmp_tar), *existing_jit],
                        stderr=subprocess.DEVNULL,
                        check=False,
                    ).returncode
                    if rc in (0, 1) and tmp_tar.is_file():
                        subprocess.run(["cp", "-f", str(tmp_tar), str(jit_tar)], check=False)
                        dirty_ckpt_rows += 1
            except Exception:
                pass
        out_str = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        return gzip.compress(out_str.encode("utf-8"), compresslevel=6)
    finally:
        try:
            ckpt_fp.flush()
            ckpt_fp.close()
            if dirty_ckpt_rows > 0:
                hf_vol.commit()
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


@app.function(
    image=vllm_stable_image,
    gpu="H100:4",
    memory=98304,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=43200,
)
def run_vllm_batch_teacher(
    model_repo: str,
    tp_size: int,
    prompts_gz: bytes,
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 4096,
    explicit_max_tokens: bool = False,
    use_reply_cache: bool = True,
    request_timeout_s: float = 0.0,
    lora_name: str = "",
    logprobs_top_k: int = 0,
) -> bytes:
    return _run_batch_vllm_impl(
        model_repo,
        tp_size,
        prompts_gz,
        samples_per_teacher,
        concurrency,
        max_tokens,
        explicit_max_tokens,
        use_reply_cache,
        request_timeout_s,
        lora_name=lora_name,
        logprobs_top_k=logprobs_top_k,
    )


@app.function(
    image=vllm_nightly_image,
    gpu="B200",
    memory=98304,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=43200,
)
def run_vllm_batch_teacher_nightly(
    model_repo: str,
    tp_size: int,
    prompts_gz: bytes,
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 4096,
    explicit_max_tokens: bool = False,
    use_reply_cache: bool = True,
    request_timeout_s: float = 0.0,
    lora_name: str = "",
    logprobs_top_k: int = 0,
) -> bytes:
    return _run_batch_vllm_impl(
        model_repo,
        tp_size,
        prompts_gz,
        samples_per_teacher,
        concurrency,
        max_tokens,
        explicit_max_tokens,
        use_reply_cache,
        request_timeout_s,
        lora_name=lora_name,
        logprobs_top_k=logprobs_top_k,
    )


@app.function(
    image=ergo_image,
    gpu="B200:4",
    memory=393216,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=43200,
)
def run_vllm_batch_teacher_ergo(
    model_repo: str,
    tp_size: int,
    prompts_gz: bytes,
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 24576,
    explicit_max_tokens: bool = False,
    use_reply_cache: bool = True,
    request_timeout_s: float = 0.0,
    lora_name: str = "",
    logprobs_top_k: int = 0,
) -> bytes:
    return _run_batch_vllm_impl(
        model_repo,
        tp_size,
        prompts_gz,
        samples_per_teacher,
        concurrency,
        max_tokens,
        explicit_max_tokens,
        use_reply_cache,
        request_timeout_s,
        lora_name=lora_name,
        logprobs_top_k=logprobs_top_k,
    )


@app.function(
    image=nemochonk_image,
    gpu="B200:4",
    memory=393216,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=43200,
)
def run_vllm_batch_teacher_nemochonk(
    model_repo: str,
    tp_size: int,
    prompts_gz: bytes,
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 24576,
    explicit_max_tokens: bool = False,
    use_reply_cache: bool = True,
    request_timeout_s: float = 0.0,
    lora_name: str = "",
    logprobs_top_k: int = 0,
) -> bytes:
    return _run_batch_vllm_impl(
        model_repo,
        tp_size,
        prompts_gz,
        samples_per_teacher,
        concurrency,
        max_tokens,
        explicit_max_tokens,
        use_reply_cache,
        request_timeout_s,
        lora_name=lora_name,
        logprobs_top_k=logprobs_top_k,
    )


@app.function(
    image=qwen4_image,
    gpu="B200",
    memory=196608,
    ephemeral_disk=524288,
    volumes={"/cache": hf_vol},
    timeout=43200,
)
def run_vllm_batch_teacher_qwen4(
    model_repo: str,
    tp_size: int,
    prompts_gz: bytes,
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 24576,
    explicit_max_tokens: bool = False,
    use_reply_cache: bool = True,
    request_timeout_s: float = 0.0,
    lora_name: str = "",
    logprobs_top_k: int = 0,
) -> bytes:
    return _run_batch_vllm_impl(
        model_repo,
        tp_size,
        prompts_gz,
        samples_per_teacher,
        concurrency,
        max_tokens,
        explicit_max_tokens,
        use_reply_cache,
        request_timeout_s,
        lora_name=lora_name,
        logprobs_top_k=logprobs_top_k,
    )


@app.local_entrypoint()
def main(
    fetch_seeds_only: bool = False,
    sources_json: str = "[]",
    count: int = 500,
    prompts_file: str = "",
    out_file: str = "",
    teachers_json: str = "[]",
    samples_per_teacher: int = 1,
    concurrency: int = 32,
    max_tokens: int = 4096,
    explicit_max_tokens: bool = False,
    no_reply_cache: bool = False,
    request_timeout_s: float = 0.0,
    per_source_timeout_s: float = 900.0,
    logprobs_top_k: int = 0,
    logprobs_dir: str = "",
) -> None:
    if getattr(app, "app_id", None):
        print(f"BAFFLE_MODAL_APP_ID {app.app_id}", flush=True)

    hf_token = os.environ.get("BAFFLE_HF_TOKEN", "") or os.environ.get("HF_TOKEN", "")

    if fetch_seeds_only:
        sources = json.loads(sources_json)
        gz = fetch_hf_seed_prompts.remote(
            sources=sources,
            total_count=count,
            hf_token=hf_token,
            per_source_timeout_s=per_source_timeout_s,
        )
        Path(out_file).write_bytes(gzip.decompress(gz))
        return

    prompts_bytes = Path(prompts_file).read_bytes()
    prompts_gz = gzip.compress(prompts_bytes, compresslevel=6)
    teachers = json.loads(teachers_json)
    eff_lp_topk = max(0, int(logprobs_top_k or 0))
    assistant_turn_idx_by_seed: dict[str, int] = {}
    if eff_lp_topk > 0:
        for raw_ln in prompts_bytes.decode("utf-8").split("\n"):
            if not raw_ln.strip():
                continue
            try:
                p_obj = json.loads(raw_ln)
                prior_asst = sum(
                    1 for m in (p_obj.get("messages") or []) if isinstance(m, dict) and m.get("role") == "assistant"
                )
                assistant_turn_idx_by_seed[str(p_obj.get("seedId") or "")] = prior_asst + 1
            except ValueError:
                continue

    # Pre-warm all teacher + auxiliary DFlash2 drafter weights on $0-GPU CPU containers first!
    raw_repos: list[str] = []
    for t in teachers:
        m_r = resolve_model_repo(t["model"])
        raw_repos.append(m_r)
        f_sp = get_model_family_spec(m_r)
        if getattr(f_sp, "speculative_draft_repo", None):
            raw_repos.append(str(f_sp.speculative_draft_repo))
    unique_repos = list(dict.fromkeys(raw_repos))
    list(
        ensure_teacher_cached.starmap(
            [(r, hf_token) for r in unique_repos],
            return_exceptions=True,
        )
    )

    merged_by_seed: dict[str, list[dict[str, Any]]] = {}
    for t in teachers:
        m_repo = resolve_model_repo(t["model"])
        lora_slug = str(t.get("lora") or "").strip()
        res_gz: bytes | None = None
        if not no_reply_cache:
            cpu_hit = try_rehydrate_cached_batch_cpu.remote(
                model_repo=m_repo,
                prompts_gz=prompts_gz,
                samples_per_teacher=samples_per_teacher,
                lora_name=lora_slug,
                logprobs_top_k=eff_lp_topk,
            )
            if cpu_hit.get("complete") and cpu_hit.get("gz"):
                print(
                    f"[baffle-distill] ✓ 100% Volume reply-ckpt HIT ({cpu_hit['rehydrated']}/{cpu_hit['total']} prompts) "
                    f"on CPU for '{m_repo}' — skipped GPU allocation ($0 GPU)!",
                    flush=True,
                )
                res_gz = cpu_hit["gz"]
            elif int(cpu_hit.get("rehydrated") or 0) > 0:
                print(
                    f"[baffle-distill] Partial Volume reply-ckpt HIT ({cpu_hit['rehydrated']}/{cpu_hit['total']} prompts cached); "
                    f"allocating GPU only for {cpu_hit['total'] - cpu_hit['rehydrated']} remaining prompt(s)...",
                    flush=True,
                )

        if res_gz is None:
            modal_gpu, tp_size = resolve_gpu_preset(t.get("gpu") or "1xb200")
            f_spec = get_model_family_spec(m_repo)
            variant = select_worker_variant(f_spec)
            if variant == "qwen4":
                base_fn = run_vllm_batch_teacher_qwen4
            elif variant == "nemochonk":
                base_fn = run_vllm_batch_teacher_nemochonk
            elif variant == "ergo":
                base_fn = run_vllm_batch_teacher_ergo
            elif variant == "nightly":
                base_fn = run_vllm_batch_teacher_nightly
            else:
                base_fn = run_vllm_batch_teacher
            host_mem = compute_host_memory_mib(m_repo, tp_size)
            fn = base_fn.with_options(gpu=modal_gpu, memory=host_mem)
            res_gz = fn.remote(
                model_repo=m_repo,
                tp_size=tp_size,
                prompts_gz=prompts_gz,
                samples_per_teacher=samples_per_teacher,
                concurrency=concurrency,
                max_tokens=max_tokens,
                explicit_max_tokens=explicit_max_tokens,
                use_reply_cache=not no_reply_cache,
                request_timeout_s=request_timeout_s,
                lora_name=lora_slug,
                logprobs_top_k=eff_lp_topk,
            )
        for ln in gzip.decompress(res_gz).decode("utf-8").split("\n"):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            sid = obj["seedId"]
            merged_by_seed.setdefault(sid, []).extend(obj.get("candidates") or [])

    if eff_lp_topk > 0:
        eff_lp_dir = Path(logprobs_dir) if logprobs_dir else (Path(out_file).resolve().parent / "logprobs")
        manifest = materialize_candidate_logprob_sidecars(
            merged_by_seed,
            eff_lp_dir,
            eff_lp_topk,
            assistant_turn_index_by_seed=assistant_turn_idx_by_seed,
        )
        print(
            f"[baffle-distill] ✓ Wrote {manifest['total_trajectories']} token-ID logprob sidecar(s) "
            f"({manifest['total_tokens']} tokens, top_k={eff_lp_topk}) -> {eff_lp_dir}",
            flush=True,
        )

    out_lines = [
        json.dumps({"seedId": sid, "candidates": cands}, ensure_ascii=False)
        for sid, cands in merged_by_seed.items()
    ]
    Path(out_file).write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    print(f"BAFFLE_DISTILL_OUTPUT_WRITTEN {len(out_lines)}", flush=True)