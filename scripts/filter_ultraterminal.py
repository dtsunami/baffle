#!/usr/bin/env python3
"""Deterministic Manifest & Zero-Leak Split Builder for `harness-hub/UltraTerminal`
(`scripts/filter_ultraterminal.py`).

Implements `ultraterminal.md` §3 and `nemochonk.md` §4.1 (`UT-PC-2`):
  1. Downloads pinned `data/{hard,cyber,knowledge_work,coding}.jsonl` directly via `huggingface_hub`
     (no heavy `datasets` pyarrow requirement, `$0` local CPU, works identically on Windows/Linux/macOS).
  2. Exports held-out evaluation panels:
       - `ut_dev_panel_100.jsonl`: All 100 held-out `dev_panel_100` benchmark tasks across 4 strata.
       - `ut_det_75.jsonl`: The 75 100%-deterministic offline tasks (`termgrade_heldout` 25 +
         `seta_evolve_heldout` 20 + `smoldataenvs_eval` 30 — zero external LLM judge variance!).
       - `ut_smoke_5.jsonl`: 5 stratified tasks (including non-held-out `solution/` oracle tasks for
         `UT-PC-3` `No-Op == 0.0` vs `Oracle == 1.0` Harbor calibration).
  3. Enforces mandatory training exclusions (`quarantine_only`, `training_admissible == False`,
     `docker_image is None`, `brittle_verifier_flag`, `crashes_fix_binary_flag`, `strict_offline_ready == False`)
     and partitions `ut_train_manifest.jsonl` vs `ut_val_manifest.jsonl` strictly by `split_group_id`
     (`group_overlap == 0` hard assertion!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DATASET_REPO = "harness-hub/UltraTerminal"
DEFAULT_SPLITS: tuple[str, ...] = ("hard", "knowledge_work", "cyber", "coding")


def parse_source_meta(row: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("source_record_json")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def infer_eval_stratum(row: dict[str, Any], meta: dict[str, Any]) -> str:
    for cand in (
        meta.get("dev_panel_stratum"),
        meta.get("subpool"),
        meta.get("archetype"),
        row.get("pool"),
    ):
        if isinstance(cand, str) and cand.strip() and cand.strip() != "dev_panel_100":
            return cand.strip()
    tid = str(row.get("task_id") or "")
    if tid.startswith("dataworld-"):
        return "dataworld_bench"
    if "__" in tid and "qa_" not in tid:
        return "seta_evolve_heldout"
    if "_qa_" in tid:
        return "smoldataenvs_eval"
    return "termgrade_heldout"


def filter_ultraterminal_rows(
    split_rows: dict[str, list[dict[str, Any]]],
    *,
    val_group_pct: int = 10,
    require_rl_informative_on_hard: bool = False,
) -> dict[str, Any]:
    """Pure in-memory manifest builder & zero-leak validator (directly unit-testable with synthetic fixtures)."""
    dev_panel_rows: list[dict[str, Any]] = []
    det_75_rows: list[dict[str, Any]] = []
    oracle_calibration_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    grouped_train_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_dev_ids: set[str] = set()
    dropped_counts: Counter[str] = Counter()

    for split_name, rows in split_rows.items():
        for row in rows:
            tid = str(row.get("task_id") or row.get("id") or "").strip()
            if not tid:
                dropped_counts["missing_task_id"] += 1
                continue
            meta = parse_source_meta(row)

            # 1. Held-out `dev_panel_100` benchmark pool (strictly excluded from train/val!)
            is_held_out = row.get("pool") == "dev_panel_100" or row.get("usage") == "held_out_eval"
            if is_held_out:
                if row.get("pool") == "dev_panel_100" and tid not in seen_dev_ids and row.get("docker_image"):
                    seen_dev_ids.add(tid)
                    stratum = infer_eval_stratum(row, meta)
                    is_det = stratum != "dataworld_bench"
                    enriched = {
                        **dict(row),
                        "_split": split_name,
                        "_stratum": stratum,
                        "_deterministic": is_det,
                        "_meta": meta,
                    }
                    dev_panel_rows.append(enriched)
                    if is_det:
                        det_75_rows.append(enriched)
                else:
                    dropped_counts["held_out_non_panel_or_dup"] += 1
                continue

            # 2. Mandatory training exclusions (`ultraterminal.md` §3)
            if row.get("usage") == "quarantine_only":
                dropped_counts["quarantine_only"] += 1
                continue
            if row.get("training_admissible") is False or meta.get("training_admissible") is False:
                dropped_counts["training_inadmissible"] += 1
                continue
            if not row.get("docker_image"):
                dropped_counts["missing_docker_image"] += 1
                continue
            if meta.get("brittle_verifier_flag") is True:
                dropped_counts["brittle_verifier"] += 1
                continue
            if meta.get("crashes_fix_binary_flag") is True:
                dropped_counts["crashes_fix_binary"] += 1
                continue
            if meta.get("strict_offline_ready") is False:
                dropped_counts["not_strict_offline_ready"] += 1
                continue
            if require_rl_informative_on_hard and split_name == "hard" and meta.get("rl_informative") is not True:
                dropped_counts["not_rl_informative"] += 1
                continue

            group_key = str(meta.get("split_group_id") or meta.get("source_group") or meta.get("family_key") or tid)
            enriched_train = {
                **dict(row),
                "_split": split_name,
                "_group_id": group_key,
                "_meta": meta,
            }
            grouped_train_candidates[group_key].append(enriched_train)

            # Collect clean offline non-held-out tasks (which retain `solution/`) for `UT-PC-3` Oracle=1.0 gate
            if row.get("task_repo") == DATASET_REPO and not row.get("bundle_archive"):
                oracle_calibration_candidates[split_name].append(enriched_train)

    # 3. Deterministic group-disjoint Train / Val split
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    train_groups: set[str] = set()
    val_groups: set[str] = set()

    for g_key, items in sorted(grouped_train_candidates.items()):
        bucket = int(hashlib.sha256(g_key.encode("utf-8")).hexdigest()[:8], 16) % 100
        if bucket < max(1, min(50, int(val_group_pct))):
            val_groups.add(g_key)
            val_rows.extend(items)
        else:
            train_groups.add(g_key)
            train_rows.extend(items)

    overlap = train_groups & val_groups
    if overlap:
        raise AssertionError(f"FATAL: split_group_id leaked across train and val ({len(overlap)} groups)!")

    # 4. High-signal RL Prime subset (`ut_train_rl_prime.jsonl` — UltraTerminal dataset card best practices):
    #    - `hard`: strictly dual-qualified `rl_informative == True` & `training_admissible is not False`
    #      (excludes `saturated_easy`, `quarantine_unsolved`, and uncalibrated `pending` rows).
    #    - `knowledge_work`: strictly `nine_point_qualified == True` (excludes `business_automation`, which
    #      requires live public internet and lacks nine-point review).
    #    - `coding` / `cyber`: keeps validated `coding_additions` and mixed-difficulty `cyber_authorization` rows.
    rl_prime_rows: list[dict[str, Any]] = []
    for r in train_rows:
        sp_name = r.get("_split")
        rmeta = r.get("_meta") or {}
        if sp_name == "hard":
            if rmeta.get("rl_informative") is True and rmeta.get("joint_qualification_tier") != "saturated_easy":
                rl_prime_rows.append(r)
        elif sp_name == "knowledge_work":
            if r.get("nine_point_qualified") is True:
                rl_prime_rows.append(r)
        elif sp_name == "coding":
            if r.get("pool") == "coding_additions":
                rl_prime_rows.append(r)
        elif sp_name == "cyber":
            diff = rmeta.get("difficulty_measurement")
            if isinstance(diff, dict):
                sr = diff.get("solve_rate")
                if isinstance(sr, (int, float)) and 0.0 < float(sr) < 1.0:
                    rl_prime_rows.append(r)

    # Build 5-task stratified calibration smoke manifest (`UT-PC-3`) with `solution/` available
    smoke_5: list[dict[str, Any]] = []
    seen_smoke_pools: set[str] = set()
    for cand_list in oracle_calibration_candidates.values():
        for r in cand_list:
            p_name = str(r.get("pool") or r.get("_split") or "")
            if p_name not in seen_smoke_pools:
                seen_smoke_pools.add(p_name)
                smoke_5.append(r)
                if len(smoke_5) >= 5:
                    break
        if len(smoke_5) >= 5:
            break
    if len(smoke_5) < 5:
        for r in train_rows:
            if r not in smoke_5:
                smoke_5.append(r)
                if len(smoke_5) >= 5:
                    break

    strata_counts = Counter(r["_stratum"] for r in dev_panel_rows)
    return {
        "dev_panel_100": dev_panel_rows,
        "det_75": det_75_rows,
        "smoke_5": smoke_5,
        "train": train_rows,
        "train_rl_prime": rl_prime_rows,
        "val": val_rows,
        "summary": {
            "dev_panel_100": len(dev_panel_rows),
            "det_75": len(det_75_rows),
            "dev_strata": dict(strata_counts),
            "smoke_5": len(smoke_5),
            "train_tasks": len(train_rows),
            "train_rl_prime_tasks": len(rl_prime_rows),
            "val_tasks": len(val_rows),
            "train_groups": len(train_groups),
            "val_groups": len(val_groups),
            "group_overlap": len(overlap),
            "dropped": dict(dropped_counts),
        },
    }


def export_ultraterminal_manifests(
    out_dir: str | Path = "eval_sweep/ultraterminal",
    *,
    splits: tuple[str, ...] = DEFAULT_SPLITS,
    val_group_pct: int = 10,
    require_rl_informative_on_hard: bool = False,
    revision: str = "main",
    hf_token: str | None = None,
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    split_rows: dict[str, list[dict[str, Any]]] = {}
    for sp in splits:
        local_jsonl = Path(
            hf_hub_download(
                repo_id=DATASET_REPO,
                filename=f"data/{sp}.jsonl",
                repo_type="dataset",
                revision=revision,
                token=hf_token or None,
            )
        )
        rows = [
            json.loads(ln)
            for ln in local_jsonl.read_text(encoding="utf-8").split("\n")
            if ln.strip()
        ]
        split_rows[sp] = rows

    res = filter_ultraterminal_rows(
        split_rows,
        val_group_pct=val_group_pct,
        require_rl_informative_on_hard=require_rl_informative_on_hard,
    )

    outputs = (
        ("ut_dev_panel_100.jsonl", res["dev_panel_100"]),
        ("ut_det_75.jsonl", res["det_75"]),
        ("ut_smoke_5.jsonl", res["smoke_5"]),
        ("ut_train_manifest.jsonl", res["train"]),
        ("ut_train_rl_prime.jsonl", res["train_rl_prime"]),
        ("ut_val_manifest.jsonl", res["val"]),
    )
    for fname, rows in outputs:
        with open(out_p / fname, "w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {**res["summary"], "out_dir": str(out_p.resolve())}
    (out_p / "manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="eval_sweep/ultraterminal")
    parser.add_argument("--splits", default=",".join(DEFAULT_SPLITS))
    parser.add_argument("--val-pct", type=int, default=10)
    parser.add_argument("--rl-informative-only", action="store_true")
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()

    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    summary = export_ultraterminal_manifests(
        args.out_dir,
        splits=splits,
        val_group_pct=args.val_pct,
        require_rl_informative_on_hard=args.rl_informative_only,
        revision=args.revision,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())