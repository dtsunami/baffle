"""Columnar Per-Trajectory Token-ID Logprob Sidecars for Offline Top-K GKD / OPD (`baffle_modal/logprobs_sidecar.py`).

Harvests Moonshiner's `src/logprobs_sidecar.py` + `src/runtimes/vllm.py` distillation invariants
for `baffle_modal/forge_distill.py` and `baffle_modal/forge_trainer.py` (`OPD_DESIGN.md` §3):

  1. **Token IDs, NEVER strings (`tokenizer_free = true`):**
     Requests `return_tokens_as_token_ids=True` from `vllm serve` (`"token_id:<int>"`) and stores
     `int32` vocabulary IDs. Re-tokenizing decoded strings at train time risks a 1-token BPE
     boundary mismatch that silently shifts every downstream KL target without raising an error.
  2. **No renormalization on write (`renormalized = false`):**
     Stores raw `float32` `logprob` and `top_logprobs` exactly as reported by vLLM. Because Top-K
     is a truncated head, `1 - sum(exp(top_logprobs))` measures how much probability mass lies in
     the tail outside Top-K; `compute_unrenormalized_sidecar_kl_loss()` accounts for that `(K+1)`-th
     tail bucket directly instead of discarding it.
  3. **Fail-closed capture (`LogprobsUnavailable`):**
     Never degrades silently if `--max-logprobs` on the vLLM server is lower than `top_k`, if
     `return_tokens_as_token_ids` was ignored, or if `completion_tokens != len(logprobs.content)`.
  4. **Out-of-band columnar storage:**
     Keyed by `(trajectory_id, assistant_turn_index, token_index)` (`1`-based `assistant_turn_index`
     over assistant messages) in Zstd-compressed Apache Parquet (`.parquet` via `pyarrow`, with a
     zero-dependency binary columnar `.bflp.gz` fallback when `pyarrow` is absent on bare hosts),
     keeping `sft_distilled.jsonl` / `sft_onpolicy_rft.jsonl` compact and human-readable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

SCHEMA_VERSION = "1"
ASSISTANT_SEGMENT = "assistant_generated"
METADATA_PREFIX = "baffle.logprobs."
TOKEN_ID_PREFIX = "token_id:"
BFLP_MAGIC = b"BFLP0001"

LOGPROB_LIMIT_PHRASES: tuple[str, ...] = (
    "top_logprobs",
    "max_logprobs",
    "max-logprobs",
    "logprobs must be",
    "greater than max_logprobs",
)


class LogprobsUnavailable(RuntimeError):
    """Raised fail-closed when vLLM cannot deliver exact, token-ID-keyed Top-K distributions."""


@dataclass
class GeneratedToken:
    """One sampled assistant token and its raw un-renormalized Top-K distribution."""

    token_id: int
    logprob: float
    top_token_ids: list[int]
    top_logprobs: list[float]


@dataclass
class TurnLogprobs:
    """All generated tokens of a single 1-based assistant turn, in exact generation order."""

    assistant_turn_index: int
    tokens: list[GeneratedToken] = field(default_factory=list)
    model: str | None = None
    finish_reason: str | None = None
    prompt_token_count: int | None = None


def parse_vllm_token_id(token: object, where: str = "token") -> int:
    """Parse an integer vocabulary ID from vLLM `return_tokens_as_token_ids=True` output, or fail closed."""
    if isinstance(token, int) and not isinstance(token, bool):
        if token < 0:
            raise LogprobsUnavailable(f"negative token id {token} at {where}")
        return token
    text = str(token if token is not None else "")
    if not text.startswith(TOKEN_ID_PREFIX):
        raise LogprobsUnavailable(
            f"vLLM server ignored return_tokens_as_token_ids and returned decoded string {text!r} at {where}. "
            "Baffle refuses to re-tokenize decoded logprob strings because a single BPE boundary mismatch "
            "silently misaligns every subsequent token target."
        )
    raw_num = text[len(TOKEN_ID_PREFIX) :]
    try:
        tid = int(raw_num)
    except ValueError as exc:
        raise LogprobsUnavailable(f"malformed token_id {text!r} at {where}") from exc
    if tid < 0:
        raise LogprobsUnavailable(f"negative token_id {text!r} at {where}")
    return tid


def check_vllm_http_error_for_logprobs(status_code: int, detail: str, top_k: int) -> None:
    """Raise `LogprobsUnavailable` with actionable `--max-logprobs` guidance if vLLM rejected `top_logprobs`."""
    if status_code == 400 and top_k > 0:
        low = (detail or "").lower()
        if any(p in low for p in LOGPROB_LIMIT_PHRASES):
            raise LogprobsUnavailable(
                f"vLLM rejected top_logprobs={top_k} (HTTP 400: {(detail or '').strip()[:240]}). "
                f"Pass --max-logprobs {top_k} to vllm serve (default is 20) or lower --logprobs-topk. "
                "Capture never degrades automatically to fewer alternatives."
            )


def extract_vllm_choice_logprobs(
    choice: dict[str, Any],
    *,
    top_k: int,
    usage: dict[str, Any] | None = None,
    require_exact_top_k: bool = True,
) -> list[GeneratedToken]:
    """Extract & validate per-token `(token_id, logprob, top_token_ids, top_logprobs)` from one vLLM choice."""
    if top_k < 1:
        raise LogprobsUnavailable(f"top_k must be >= 1 when logprob capture is enabled (got {top_k})")

    lp_obj = choice.get("logprobs") if isinstance(choice, dict) else None
    entries = lp_obj.get("content") if isinstance(lp_obj, dict) else None
    if not isinstance(entries, list) or len(entries) == 0:
        raise LogprobsUnavailable(
            "logprobs capture is enabled, but vLLM response choice contained no `logprobs.content` entries."
        )

    tokens: list[GeneratedToken] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise LogprobsUnavailable(f"token {idx}: logprob entry is not an object")
        where = f"token {idx}"
        sampled_id = parse_vllm_token_id(entry.get("token"), where)
        if entry.get("logprob") is None:
            raise LogprobsUnavailable(f"{where}: missing sampled token logprob")
        sampled_lp = float(entry["logprob"])

        alts = entry.get("top_logprobs")
        if not isinstance(alts, list):
            raise LogprobsUnavailable(f"{where}: missing top_logprobs list")
        if require_exact_top_k and len(alts) < top_k:
            raise LogprobsUnavailable(
                f"{where}: server returned only {len(alts)} alternatives for requested top_logprobs={top_k}; "
                "degraded capture is refused."
            )
        if len(alts) > top_k:
            # vLLM occasionally appends the sampled token if it fell outside top-K (`top_k + 1` entries);
            # keep at most `top_k` highest-logprob entries while guaranteeing sampled token presence if desired,
            # or fail closed if wildly larger.
            if len(alts) == top_k + 1:
                alts = sorted(alts, key=lambda x: float(x.get("logprob", -1e9)), reverse=True)[:top_k]
            else:
                raise LogprobsUnavailable(
                    f"{where}: server returned {len(alts)} alternatives for requested top_logprobs={top_k}"
                )

        alt_ids: list[int] = []
        alt_lps: list[float] = []
        for a_idx, item in enumerate(alts):
            if not isinstance(item, dict) or item.get("logprob") is None:
                raise LogprobsUnavailable(f"{where} alternative {a_idx}: malformed top_logprob item")
            alt_ids.append(parse_vllm_token_id(item.get("token"), f"{where} alternative {a_idx}"))
            # Keep raw un-renormalized float logprobs so missing tail mass `1 - sum(exp(lp))` is preserved!
            alt_lps.append(float(item["logprob"]))

        tokens.append(
            GeneratedToken(
                token_id=sampled_id,
                logprob=sampled_lp,
                top_token_ids=alt_ids,
                top_logprobs=alt_lps,
            )
        )

    comp_toks = (usage or {}).get("completion_tokens") if isinstance(usage, dict) else None
    if isinstance(comp_toks, int) and comp_toks > 0 and comp_toks != len(tokens):
        raise LogprobsUnavailable(
            f"vLLM usage reported completion_tokens={comp_toks} but returned logprobs for {len(tokens)} tokens; "
            "refusing misaligned sidecar."
        )
    return tokens


def serialize_tokens_compact(tokens: list[GeneratedToken]) -> str:
    """Pack a turn's `GeneratedToken` list into a base64+gzip binary blob for RPC transport."""
    import base64

    buf = bytearray()
    buf.extend(struct.pack("<I", len(tokens)))
    for tok in tokens:
        k = len(tok.top_token_ids)
        buf.extend(struct.pack("<ifH", int(tok.token_id), float(tok.logprob), k))
        if k:
            buf.extend(struct.pack(f"<{k}i", *(int(x) for x in tok.top_token_ids)))
            buf.extend(struct.pack(f"<{k}f", *(float(x) for x in tok.top_logprobs)))
    return base64.b64encode(gzip.compress(bytes(buf), compresslevel=6)).decode("ascii")


def deserialize_tokens_compact(blob_b64: str) -> list[GeneratedToken]:
    """Unpack a base64+gzip binary token-distribution blob back into `GeneratedToken` items."""
    import base64

    raw = gzip.decompress(base64.b64decode(blob_b64.encode("ascii")))
    off = 0
    (n_tok,) = struct.unpack_from("<I", raw, off)
    off += 4
    out: list[GeneratedToken] = []
    for _ in range(n_tok):
        tid, lp, k = struct.unpack_from("<ifH", raw, off)
        off += 10
        top_ids = list(struct.unpack_from(f"<{k}i", raw, off)) if k else []
        off += 4 * k
        top_lps = [round(float(v), 7) for v in struct.unpack_from(f"<{k}f", raw, off)] if k else []
        off += 4 * k
        out.append(
            GeneratedToken(
                token_id=int(tid),
                logprob=float(lp),
                top_token_ids=top_ids,
                top_logprobs=top_lps,
            )
        )
    return out


def validate_turn_logprobs(turns: list[TurnLogprobs], top_k: int) -> None:
    """Validate 1-based unique turn numbering and contiguous per-token Top-K arrays."""
    if top_k < 1:
        raise LogprobsUnavailable(f"top_k must be >= 1; got {top_k}")
    seen: set[int] = set()
    for turn in turns:
        if turn.assistant_turn_index < 1:
            raise LogprobsUnavailable(
                f"assistant_turn_index must be 1-based; got {turn.assistant_turn_index}"
            )
        if turn.assistant_turn_index in seen:
            raise LogprobsUnavailable(
                f"duplicate assistant_turn_index={turn.assistant_turn_index} in sidecar"
            )
        seen.add(turn.assistant_turn_index)
        for t_idx, tok in enumerate(turn.tokens):
            if len(tok.top_token_ids) != len(tok.top_logprobs):
                raise LogprobsUnavailable(
                    f"turn {turn.assistant_turn_index} token {t_idx}: "
                    f"{len(tok.top_token_ids)} top_token_ids vs {len(tok.top_logprobs)} top_logprobs"
                )
            if len(tok.top_token_ids) > top_k:
                raise LogprobsUnavailable(
                    f"turn {turn.assistant_turn_index} token {t_idx}: "
                    f"{len(tok.top_token_ids)} alternatives exceed top_k={top_k}"
                )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for blk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        import pyarrow.parquet  # noqa: F401

        return True
    except ImportError:
        return False


def _build_flat_columns(
    trajectory_id: str,
    turns: list[TurnLogprobs],
    top_k: int,
) -> dict[str, list[Any]]:
    cols: dict[str, list[Any]] = {
        "trajectory_id": [],
        "assistant_turn_index": [],
        "token_index": [],
        "token_id": [],
        "logprob": [],
        "top_token_ids": [],
        "top_logprobs": [],
        "segment": [],
        "top_k_requested": [],
        "prompt_token_count": [],
        "finish_reason": [],
        "model": [],
    }
    for turn in sorted(turns, key=lambda t: t.assistant_turn_index):
        for tok_idx, tok in enumerate(turn.tokens):
            cols["trajectory_id"].append(trajectory_id)
            cols["assistant_turn_index"].append(int(turn.assistant_turn_index))
            cols["token_index"].append(int(tok_idx))
            cols["token_id"].append(int(tok.token_id))
            cols["logprob"].append(float(tok.logprob))
            cols["top_token_ids"].append([int(x) for x in tok.top_token_ids])
            cols["top_logprobs"].append([float(x) for x in tok.top_logprobs])
            cols["segment"].append(ASSISTANT_SEGMENT)
            cols["top_k_requested"].append(int(top_k))
            cols["prompt_token_count"].append(
                int(turn.prompt_token_count) if turn.prompt_token_count is not None else None
            )
            cols["finish_reason"].append(turn.finish_reason)
            cols["model"].append(turn.model)
    return cols


def write_logprobs_sidecar(
    path: Path | str,
    *,
    trajectory_id: str,
    turns: list[TurnLogprobs],
    top_k: int,
    system_prompt: str | None = None,
    extra_metadata: dict[str, str] | None = None,
    allow_binary_fallback: bool = True,
) -> dict[str, Any]:
    """Write one trajectory's un-renormalized token-ID distributions to Zstd Parquet (or `.bflp.gz` fallback)."""
    if not trajectory_id:
        raise LogprobsUnavailable("trajectory_id is required to write a logprobs sidecar")
    validate_turn_logprobs(turns, top_k)

    out_path = Path(path)
    cols = _build_flat_columns(trajectory_id, turns, top_k)
    num_rows = len(cols["token_id"])

    metadata: dict[str, str] = {
        "schema_version": SCHEMA_VERSION,
        "trajectory_id": trajectory_id,
        "top_k": str(top_k),
        "renormalized": "false",
        "tokenizer_free": "true",
        "segments": ASSISTANT_SEGMENT,
        "assistant_turns": str(len(turns)),
        "token_rows": str(num_rows),
    }
    if system_prompt is not None:
        metadata["system_prompt"] = system_prompt
    if extra_metadata:
        for k, v in extra_metadata.items():
            metadata[str(k)] = str(v)

    use_parquet = _has_pyarrow() and out_path.suffix.lower() == ".parquet"
    if out_path.suffix.lower() == ".parquet" and not use_parquet:
        if not allow_binary_fallback:
            raise ImportError("pyarrow is required to write .parquet logprob sidecars")
        out_path = out_path.with_suffix(".bflp.gz")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")

    if use_parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pa_schema = pa.schema(
            [
                pa.field("trajectory_id", pa.string(), nullable=False),
                pa.field("assistant_turn_index", pa.int32(), nullable=False),
                pa.field("token_index", pa.int32(), nullable=False),
                pa.field("token_id", pa.int32(), nullable=False),
                pa.field("logprob", pa.float32(), nullable=False),
                pa.field("top_token_ids", pa.list_(pa.int32()), nullable=False),
                pa.field("top_logprobs", pa.list_(pa.float32()), nullable=False),
                pa.field("segment", pa.dictionary(pa.int32(), pa.string()), nullable=False),
                pa.field("top_k_requested", pa.int32(), nullable=False),
                pa.field("prompt_token_count", pa.int32(), nullable=True),
                pa.field("finish_reason", pa.dictionary(pa.int32(), pa.string()), nullable=True),
                pa.field("model", pa.dictionary(pa.int32(), pa.string()), nullable=True),
            ]
        )
        table = pa.table(
            {name: pa.array(cols[name], type=pa_schema.field(name).type) for name in pa_schema.names},
            schema=pa_schema,
        )
        table = table.replace_schema_metadata(
            {(METADATA_PREFIX + k).encode("utf-8"): v.encode("utf-8") for k, v in metadata.items()}
        )
        pq.write_table(table, tmp_path, compression="zstd")
        storage_format = "parquet-zstd"
    else:
        # Pure-Python little-endian int32/float32 columnar container (`.bflp.gz`)
        hdr_bytes = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        payload = bytearray()
        payload.extend(BFLP_MAGIC)
        payload.extend(struct.pack("<II", len(hdr_bytes), num_rows))
        payload.extend(hdr_bytes)
        if num_rows > 0:
            payload.extend(struct.pack(f"<{num_rows}i", *cols["assistant_turn_index"]))
            payload.extend(struct.pack(f"<{num_rows}i", *cols["token_index"]))
            payload.extend(struct.pack(f"<{num_rows}i", *cols["token_id"]))
            payload.extend(struct.pack(f"<{num_rows}f", *cols["logprob"]))
            for ids_row, lps_row in zip(cols["top_token_ids"], cols["top_logprobs"]):
                k = len(ids_row)
                payload.extend(struct.pack("<H", k))
                if k:
                    payload.extend(struct.pack(f"<{k}i", *ids_row))
                    payload.extend(struct.pack(f"<{k}f", *lps_row))
        aux_json = json.dumps(
            {
                "prompt_token_count": cols["prompt_token_count"],
                "finish_reason": cols["finish_reason"],
                "model": cols["model"],
            },
            separators=(",", ":"),
        ).encode("utf-8")
        payload.extend(struct.pack("<I", len(aux_json)))
        payload.extend(aux_json)
        tmp_path.write_bytes(gzip.compress(bytes(payload), compresslevel=6))
        storage_format = "bflp-gzip"

    tmp_path.replace(out_path)
    return {
        "path": str(out_path),
        "format": storage_format,
        "tokens": num_rows,
        "assistant_turns": len(turns),
        "top_k": top_k,
        "renormalized": False,
        "tokenizer_free": True,
        "bytes": out_path.stat().st_size,
        "sha256": file_sha256(out_path),
    }


def read_logprobs_sidecar(path: Path | str) -> tuple[dict[str, list[Any]], dict[str, str]]:
    """Read a `.parquet` or `.bflp.gz` sidecar into `(columns_dict, metadata_dict)`."""
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(p)
        raw_meta = pq.read_schema(p).metadata or {}
        meta: dict[str, str] = {}
        for k_b, v_b in raw_meta.items():
            k_s = k_b.decode("utf-8")
            if k_s.startswith(METADATA_PREFIX):
                meta[k_s[len(METADATA_PREFIX) :]] = v_b.decode("utf-8")
        cols = {name: table.column(name).to_pylist() for name in table.schema.names}
        return cols, meta

    raw = gzip.decompress(p.read_bytes())
    if raw[:8] != BFLP_MAGIC:
        raise ValueError(f"invalid sidecar header in {p}")
    off = 8
    hdr_len, num_rows = struct.unpack_from("<II", raw, off)
    off += 8
    meta = json.loads(raw[off : off + hdr_len].decode("utf-8"))
    off += hdr_len

    traj_id = meta.get("trajectory_id", "")
    top_k_req = int(meta.get("top_k") or 0)
    if num_rows > 0:
        turn_idx = list(struct.unpack_from(f"<{num_rows}i", raw, off))
        off += 4 * num_rows
        tok_idx = list(struct.unpack_from(f"<{num_rows}i", raw, off))
        off += 4 * num_rows
        tok_ids = list(struct.unpack_from(f"<{num_rows}i", raw, off))
        off += 4 * num_rows
        lps = [float(v) for v in struct.unpack_from(f"<{num_rows}f", raw, off)]
        off += 4 * num_rows
    else:
        turn_idx, tok_idx, tok_ids, lps = [], [], [], []

    top_ids_col: list[list[int]] = []
    top_lps_col: list[list[float]] = []
    for _ in range(num_rows):
        (k,) = struct.unpack_from("<H", raw, off)
        off += 2
        ids_row = list(struct.unpack_from(f"<{k}i", raw, off)) if k else []
        off += 4 * k
        lps_row = [float(v) for v in struct.unpack_from(f"<{k}f", raw, off)] if k else []
        off += 4 * k
        top_ids_col.append(ids_row)
        top_lps_col.append(lps_row)

    (aux_len,) = struct.unpack_from("<I", raw, off)
    off += 4
    aux = json.loads(raw[off : off + aux_len].decode("utf-8"))
    cols = {
        "trajectory_id": [traj_id] * num_rows,
        "assistant_turn_index": turn_idx,
        "token_index": tok_idx,
        "token_id": tok_ids,
        "logprob": lps,
        "top_token_ids": top_ids_col,
        "top_logprobs": top_lps_col,
        "segment": [ASSISTANT_SEGMENT] * num_rows,
        "top_k_requested": [top_k_req] * num_rows,
        "prompt_token_count": aux.get("prompt_token_count") or [None] * num_rows,
        "finish_reason": aux.get("finish_reason") or [None] * num_rows,
        "model": aux.get("model") or [None] * num_rows,
    }
    return cols, meta


def verify_sidecar_alignment(messages: list[dict[str, Any]], path: Path | str) -> dict[str, Any]:
    """Verify that a sidecar's assistant turn count and `0..N-1` token indices align with `messages`."""
    cols, meta = read_logprobs_sidecar(path)
    expected_turns = sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "assistant")
    turns = cols["assistant_turn_index"]
    indices = cols["token_index"]
    segments = set(cols["segment"])

    problems: list[str] = []
    if segments - {ASSISTANT_SEGMENT}:
        problems.append(f"unexpected non-assistant segments: {sorted(segments)}")
    covered = sorted(set(turns))
    if covered and (covered[0] < 1 or covered[-1] > expected_turns):
        problems.append(
            f"sidecar covers assistant turns {covered[0]}..{covered[-1]}, but trace has {expected_turns}"
        )
    per_turn: dict[int, list[int]] = {}
    for t_i, k_i in zip(turns, indices):
        per_turn.setdefault(int(t_i), []).append(int(k_i))
    for t_i, pos in sorted(per_turn.items()):
        if pos != list(range(len(pos))):
            problems.append(f"assistant turn {t_i} token_index sequence is not contiguous 0..{len(pos) - 1}")

    return {
        "aligned": len(problems) == 0,
        "problems": problems,
        "assistant_turns_in_trace": expected_turns,
        "assistant_turns_in_sidecar": len(per_turn),
        "tokens": len(cols["token_id"]),
        "top_k": int(meta.get("top_k") or 0),
        "renormalized": meta.get("renormalized") == "true",
        "tokenizer_free": meta.get("tokenizer_free") == "true",
    }


def write_sidecar_manifest(manifest_path: Path | str, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Write `logprobs/MANIFEST.json` beside `sft_distilled.jsonl` / `sft_onpolicy_rft.jsonl`."""
    ordered = sorted(entries, key=lambda e: str(e.get("trajectory_id") or ""))
    doc = {
        "schema_version": SCHEMA_VERSION,
        "renormalized": False,
        "tokenizer_free": True,
        "alignment": {
            "row_key": ["source"],
            "sidecar_key": ["trajectory_id", "assistant_turn_index", "token_index"],
        },
        "total_trajectories": len(ordered),
        "total_tokens": sum(int(e.get("tokens") or 0) for e in ordered),
        "total_bytes": sum(int(e.get("bytes") or 0) for e in ordered),
        "entries": ordered,
    }
    p = Path(manifest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    return doc


def materialize_candidate_logprob_sidecars(
    merged_by_seed: dict[str, list[dict[str, Any]]],
    logprobs_dir: Path | str,
    top_k: int,
    *,
    assistant_turn_index_by_seed: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Unpack compact RPC `logprobsBlob` entries into per-candidate `.parquet` (or `.bflp.gz`) sidecars
    plus `<logprobs_dir>/MANIFEST.json`, replacing `logprobsBlob` in-place with compact `logprobsSidecar`
    provenance so host JSONL files stay lean.
    """
    import re as _re

    out_root = Path(logprobs_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, Any]] = []

    for sid, cands in merged_by_seed.items():
        safe_sid = _re.sub(r"[^A-Za-z0-9._-]+", "_", str(sid)).strip("_") or "seed"
        turn_idx = int((assistant_turn_index_by_seed or {}).get(sid) or 1)
        for c_idx, cand in enumerate(cands):
            blob = cand.pop("logprobsBlob", None)
            if not blob:
                continue
            tokens = deserialize_tokens_compact(blob)
            traj_id = f"{sid}#c{c_idx}"
            target_path = out_root / f"{safe_sid}__c{c_idx}.parquet"
            turn = TurnLogprobs(
                assistant_turn_index=turn_idx,
                tokens=tokens,
                model=str(cand.get("model") or ""),
                finish_reason=str(cand.get("finishReason") or "stop"),
                prompt_token_count=(
                    int(cand["promptTokens"]) if isinstance(cand.get("promptTokens"), int) else None
                ),
            )
            facts = write_logprobs_sidecar(
                target_path,
                trajectory_id=traj_id,
                turns=[turn],
                top_k=top_k,
                extra_metadata={"seed_id": str(sid), "candidate_index": str(c_idx)},
            )
            actual_rel = Path(facts["path"]).name
            cand["logprobsSidecar"] = {
                "trajectory_id": traj_id,
                "path": str(facts["path"]),
                "relative_path": actual_rel,
                "format": facts["format"],
                "sha256": facts["sha256"],
                "bytes": facts["bytes"],
                "tokens": facts["tokens"],
                "assistant_turn_index": turn_idx,
                "top_k": facts["top_k"],
                "renormalized": False,
                "tokenizer_free": True,
            }
            manifest_entries.append(
                {
                    "trajectory_id": traj_id,
                    "seed_id": str(sid),
                    "candidate_index": c_idx,
                    "path": actual_rel,
                    "format": facts["format"],
                    "sha256": facts["sha256"],
                    "bytes": facts["bytes"],
                    "tokens": facts["tokens"],
                    "assistant_turns": 1,
                    "top_k": facts["top_k"],
                }
            )

    manifest = write_sidecar_manifest(out_root / "MANIFEST.json", manifest_entries)
    return manifest


def compute_unrenormalized_sidecar_kl_loss(
    student_logits: Any,
    teacher_top_ids: Any,
    teacher_top_logprobs: Any,
    *,
    valid_mask: Any = None,
    direction: str = "reverse",
    eps: float = 1e-7,
) -> Any:
    """Compute Offline Top-K GKD / OPD KL divergence WITH explicit `(K+1)`-th un-renormalized tail bucket.

    Unlike naive Top-K renormalization (`softmax(top_logprobs)`), which discards how much belief the
    teacher placed outside the K captured tokens, this preserves exact probability conservation across:
      - the `K` captured token IDs (`p_T(k) = exp(l_T(k))`, `p_S(k) = exp(l_S(k))`)
      - the `(K+1)`-th residual tail bucket (`p_T(tail) = clamp(1 - sum_k p_T(k), 0, 1)`,
        `p_S(tail) = clamp(1 - sum_k p_S(k), eps, 1)`).

    Args:
        student_logits: `[B, T, V]` float tensor of student logits.
        teacher_top_ids: `[B, T, K]` int64 tensor of exact integer token IDs from the sidecar.
        teacher_top_logprobs: `[B, T, K]` float32 tensor of raw un-renormalized teacher logprobs.
        valid_mask: optional `[B, T]` mask for variable-length batches.
        direction: `"reverse"` (`KL(pi_S || pi_T)`, mode-seeking OPD) or `"forward"` (`KL(pi_T || pi_S)`, GKD).
    """
    import torch
    import torch.nn.functional as F

    logp_s_full = F.log_softmax(student_logits.float(), dim=-1)
    idx = teacher_top_ids.long()
    t_logp = teacher_top_logprobs.float()

    s_logp = torch.gather(logp_s_full, dim=-1, index=idx)
    t_prob = t_logp.exp()
    s_prob = s_logp.exp()

    # Residual tail mass outside the Top-K head (`[B, T, 1]`)
    t_head_sum = t_prob.sum(dim=-1, keepdim=True)
    s_head_sum = s_prob.sum(dim=-1, keepdim=True)

    # Guard tiny float32 overshoot (`1.000001`) while preserving genuine tail mass (`> 0`)
    t_tail_prob = (1.0 - t_head_sum).clamp(min=0.0, max=1.0)
    s_tail_prob = (1.0 - s_head_sum).clamp(min=eps, max=1.0)

    # If float32 sum slightly exceeded 1.0 (`head_sum > 1.0`), scale head smoothly to <= 1.0
    t_scale = torch.where(t_head_sum > 1.0, 1.0 / t_head_sum.clamp_min(1.0), torch.ones_like(t_head_sum))
    t_prob_safe = (t_prob * t_scale).clamp_min(eps)
    t_logp_safe = t_prob_safe.log()

    s_scale = torch.where(s_head_sum > 1.0, 1.0 / s_head_sum.clamp_min(1.0), torch.ones_like(s_head_sum))
    s_prob_safe = (s_prob * s_scale).clamp_min(eps)
    s_logp_safe = s_prob_safe.log()

    t_tail_safe = t_tail_prob.clamp_min(eps)
    s_tail_safe = s_tail_prob.clamp_min(eps)
    both_full = ((t_tail_prob <= eps) & ((1.0 - s_head_sum) <= eps)).squeeze(-1)

    if direction == "forward":
        # Forward KL: sum_k p_T * (log p_T - log p_S) + p_T_tail * (log p_T_tail - log p_S_tail)
        head_kl = (t_prob_safe * (t_logp_safe - s_logp_safe)).sum(dim=-1)
        raw_tail = (t_tail_prob * (t_tail_safe.log() - s_tail_safe.log())).squeeze(-1)
        tail_kl = torch.where((t_tail_prob.squeeze(-1) > eps) & (~both_full), raw_tail, torch.zeros_like(head_kl))
    else:
        # Reverse KL (OPD): sum_k p_S * (log p_S - log p_T) + p_S_tail * (log p_S_tail - log p_T_tail)
        head_kl = (s_prob_safe * (s_logp_safe - t_logp_safe)).sum(dim=-1)
        raw_tail = ((1.0 - s_head_sum).clamp(min=0.0, max=1.0) * (s_tail_safe.log() - t_tail_safe.log())).squeeze(-1)
        tail_kl = torch.where(~both_full, raw_tail, torch.zeros_like(head_kl))

    per_tok = (head_kl + tail_kl).clamp_min(0.0)
    if valid_mask is not None:
        m = valid_mask.to(device=per_tok.device, dtype=per_tok.dtype)
        return (per_tok * m).sum() / m.sum().clamp_min(1.0)
    return per_tok.mean()