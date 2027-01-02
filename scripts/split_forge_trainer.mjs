#!/usr/bin/env node
/**
 * One-off refactor: split helpers out of `baffle_modal/forge_trainer.py`, make SFT masking and weighting
 * fail closed, and preflight real rows. Dry run by default; pass `--apply` to write.
 *
 * Every edit is computed in memory first. Any missing or ambiguous anchor, or any change to a line that
 * holds a vault sentinel, aborts before the first write.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const APPLY = process.argv.includes('--apply');
const T = 'baffle_modal/forge_trainer.py';
const C = 'src/forge/client.js';
const V = 'test/vllm-parity.test.js';
const D = 'test/ds1214-agent-boost.test.js';
const MARK = '@vau' + 'lt:';

const abs = (f) => path.join(ROOT, f);
const original = Object.fromEntries([T, C, V, D].map((f) => [f, fs.readFileSync(abs(f), 'utf8')]));
const edited = { ...original };
const created = {};

function at(s, marker) {
  const i = s.indexOf(marker);
  if (i < 0 || s.indexOf(marker, i + 1) >= 0) throw new Error(`marker missing or not unique: ${marker}`);
  return i;
}
function sub(s, oldS, newS, want = 1) {
  const parts = s.split(oldS);
  if (parts.length - 1 !== want) {
    throw new Error(`expected ${want} match(es), got ${parts.length - 1}: ${oldS.slice(0, 90)}`);
  }
  return parts.join(newS);
}
function span(s, startMarker, endMarker, body) {
  const a = at(s, startMarker);
  const b = at(s, endMarker);
  if (b <= a) throw new Error(`bad span: ${startMarker}`);
  return s.slice(0, a) + body + s.slice(b);
}
const edit = (f, oldS, newS) => {
  edited[f] = sub(edited[f], oldS, newS);
};
const editSpan = (f, a, b, body) => {
  edited[f] = span(edited[f], a, b, body);
};

// 1. Cut the contiguous helper region into modules.
const src = original[T];
const def = (n) => at(src, `\ndef ${n}(`) + 1;
const p = [
  def('_parse_tag_csv'),
  def('_compute_weighted_marginal_sft_loss'),
  def('_apply_cot_mode_to_dpo_row'),
  def('_compute_weighted_marginal_dpo_losses'),
  def('_enable_activation_checkpointing_any_arch'),
  def('_compute_response_only_labels'), // lives in forge_sft_prep.py now
  def('_patch_ricursive_for_fast_training'),
  at(src, '\nTASK_TIMEOUT_SEC = 86400') + 1,
];
for (let i = 1; i < p.length; i++) {
  if (p[i] <= p[i - 1]) throw new Error(`unexpected section order at ${i}`);
}
const seg = (i) => `${src.slice(p[i], p[i + 1]).trimEnd()}\n`;
const head = (doc, imports) => `"""${doc}"""\n\nfrom __future__ import annotations\n\n${imports}\n\n\n`;

created['baffle_modal/forge_sft_data.py'] =
  head(
    'Pure SFT row helpers: tag filters, CoT projection, turn selection, compaction, and row weights.',
    'import re\nfrom typing import Any',
  ) + seg(0);

created['baffle_modal/forge_dpo_data.py'] =
  head(
    'Pure DPO row helpers: CoT projection, pair weights, and stratified ordering.',
    'from typing import Any\n\nfrom baffle_modal.forge_sft_data import (\n    _apply_cot_mode_to_messages,\n    _sanitize_cot_text,\n    _split_inline_cot,\n)',
  ) + seg(2);

let sftLoss = seg(1);
sftLoss = span(
  sftLoss,
  '    ds = getattr(sft_trainer, "train_dataset", None)\n',
  '    tr_args = getattr(sft_trainer, "args", None)\n',
  String.raw`    ds = getattr(sft_trainer, "train_dataset", None)
    if ds is None or not hasattr(ds, "add_column"):
        raise ValueError("Cannot attach row weights: trainer has no map-style train_dataset")
    if len(row_weights) != len(ds):
        raise ValueError(f"Got {len(row_weights)} row weights for {len(ds)} dataset rows")
    # Prune raw text/metadata columns before disabling "remove_unused_columns" so "sft_weight"
    # survives "get_train_dataloader()" without leaking string columns into the collator.
    stale_cols = [c for c in ds.column_names if c not in _SFT_COLLATOR_TENSOR_KEYS]
    if stale_cols:
        ds = ds.remove_columns(stale_cols)
    sft_trainer.train_dataset = ds.add_column("sft_weight", [float(w) for w in row_weights])

`,
);
sftLoss = sub(
  sftLoss,
  '            if isinstance(batch, dict):\n                batch["_baffle_sft_weight"] = torch.tensor(ws, dtype=torch.float32)\n',
  String.raw`            # HF collators return "BatchEncoding" (a "UserDict"), which is a mapping but not a "dict".
            if not isinstance(batch, MutableMapping):
                raise TypeError(f"Cannot attach row weights to a {type(batch).__name__} batch")
            batch["_baffle_sft_weight"] = torch.tensor(ws, dtype=torch.float32)
`,
);
sftLoss = span(
  sftLoss,
  '        w_t = inputs.pop("_baffle_sft_weight", None)',
  '        num_items = kwargs.get("num_items_in_batch")\n',
  String.raw`        w_t = inputs.pop("_baffle_sft_weight", None) if isinstance(inputs, MutableMapping) else None
        if w_t is None:
            raise RuntimeError("SFT batch is missing row weights")
        n_micro = _count_valid_shifted_labels(inputs.get("labels"))
`,
);
const dpoLoss = sub(seg(3), 'isinstance(batch, dict)', 'isinstance(batch, MutableMapping)', 2);
created['baffle_modal/forge_losses.py'] =
  head(
    'Weighted SFT and DPO losses and the hooks that attach them to TRL trainers.',
    'from collections.abc import MutableMapping\nfrom typing import Any',
  ) + `${sftLoss}\n\n${dpoLoss}`;

created['baffle_modal/forge_model_patches.py'] =
  head(
    'Activation checkpointing and Ricursive (Ripple-65B) training patches.',
    'import os\nfrom pathlib import Path\nfrom typing import Any',
  ) + `${seg(4)}\n\n${seg(6)}`;

edited[T] = src.slice(0, p[0]) + src.slice(p[7]);

// 2. Imports. Some names are re-exported for existing callers and tests.
edit(
  T,
  'from baffle_modal.forge_probe import run_probe, score_protocol_structural\n',
  String.raw`from baffle_modal.forge_dpo_data import (  # noqa: F401 (re-exports)
    DPO_FAILURE_MODE_WEIGHTS,
    _apply_cot_mode_to_dpo_row,
    _compute_dpo_pair_weight,
    _order_and_weight_dpo_rows,
)
from baffle_modal.forge_losses import (  # noqa: F401 (re-exports)
    _compute_weighted_marginal_dpo_losses,
    _compute_weighted_marginal_sft_loss,
    _install_weighted_marginal_dpo_loss,
    _install_weighted_marginal_sft_loss,
)
from baffle_modal.forge_model_patches import (
    _enable_activation_checkpointing_any_arch,
    _patch_ricursive_for_fast_training,
)
from baffle_modal.forge_probe import run_probe, score_protocol_structural
from baffle_modal.forge_sft_data import (  # noqa: F401 (re-exports)
    _apply_cot_mode_to_messages,
    _compact_sft_messages_to_fit_context,
    _compute_sft_row_marginal_weight,
    _filter_rows_by_tags,
    _find_rejected_assistant_turn_indices,
    _is_tool_observation_user_turn,
    _parse_tag_csv,
    _row_matches_tag_filter,
    _row_requires_final_turn_only_loss_mask,
    _sanitize_cot_text,
    _split_inline_cot,
)
from baffle_modal.forge_sft_prep import (
    PREFLIGHT_MAX_ROWS,
    SftMaskError,
    _apply_native_response_only_loss_mask,
    duplicate_bos_prefix,
    install_sft_masks_and_weights,
    preflight_sft_rows,
    prepare_sft_rows,
    render_training_chat,
)
`,
);
edit(T, '    apply_harness_mode_to_messages,\n', '');
edit(T, '    normalize_harness_template_kwargs,\n', '');

// 3. Row rendering and prep.
editSpan(
  T,
  '    uses_sovereign_jinja = bool(\n',
  '    # Compute target `max_steps` cleanly',
  String.raw`    def _render_chat(
        messages: list[dict],
        add_gen: bool = False,
        extra_tpl_kwargs: dict[str, Any] | None = None,
    ) -> str:
        return render_training_chat(
            tokenizer,
            family_spec,
            messages,
            reasoning_effort=eff_reasoning_effort,
            add_gen=add_gen,
            extra_tpl_kwargs=extra_tpl_kwargs,
        )

    prepared_sft = None
    if sft_rows:
        prepared_sft = prepare_sft_rows(
            sft_rows,
            tokenizer=tokenizer,
            family_spec=family_spec,
            cot_mode=cot_mode,
            max_seq_length=max_seq_length,
            reasoning_effort=eff_reasoning_effort,
            # Unsloth strips a duplicate BOS itself.
            strip_leading_bos=duplicate_bos_prefix(tokenizer) if skip_unsloth else "",
        )
        sft_rows = prepared_sft.rows
        if prepared_sft.compacted > 0 or prepared_sft.dropped_overlong > 0:
            _record_ev(
                {
                    "event": "stage",
                    "stage": "sft_context_tail_guard",
                    "job_id": job_id,
                    "kept": len(sft_rows),
                    "compacted_middle_obs": prepared_sft.compacted,
                    "dropped_overlong": prepared_sft.dropped_overlong,
                    "max_seq_length": max_seq_length,
                }
            )
    sft_ds = Dataset.from_list(prepared_sft.texts) if prepared_sft else None

`,
);

// 4. Masking and weighting: fail closed.
editSpan(
  T,
  '            sample_rendered = formatted_texts[0]["text"]',
  '\n        trainer = _build_sft_trainer(sft_batch_size, sft_grad_accum)\n',
  String.raw`            def _response_masker(tr_obj: Any, *, instruction_part: str, response_part: str) -> Any:
                if skip_unsloth or train_on_responses_only is None:
                    return _apply_native_response_only_loss_mask(
                        tr_obj,
                        tokenizer,
                        instruction_part=instruction_part,
                        response_part=response_part,
                    )
                return train_on_responses_only(
                    tr_obj,
                    instruction_part=instruction_part,
                    response_part=response_part,
                )

            try:
                tr, mask_report = install_sft_masks_and_weights(
                    tr,
                    prepared=prepared_sft,
                    tokenizer=tokenizer,
                    family_spec=family_spec,
                    cot_mode=cot_mode,
                    max_seq_length=max_seq_length,
                    response_masker=_response_masker,
                )
            except Exception as mask_err:
                _record_ev(
                    {
                        "event": "stage",
                        "stage": "response_loss_mask_failed",
                        "job_id": job_id,
                        "reason": str(mask_err)[:400],
                    }
                )
                raise
            _record_ev({"event": "stage", "stage": "response_loss_mask_enabled", "job_id": job_id, **mask_report})
            return tr
`,
);

// 5. Preflight on real rows.
edit(
  T,
  'sft_rows = _unpack_jsonl_arg(sft_jsonl) if not (merge_only or dpo_only or inspect_only) else []',
  'sft_rows = _unpack_jsonl_arg(sft_jsonl) if not (merge_only or dpo_only) else []',
);
edit(
  T,
  '        inspect_meta = {\n            "mode": "inspect_only",\n',
  String.raw`        sft_preflight: dict[str, Any] | None = None
        if sft_rows:
            sft_preflight = preflight_sft_rows(
                prepare_sft_rows(
                    sft_rows,
                    tokenizer=tokenizer,
                    family_spec=family_spec,
                    cot_mode=cot_mode,
                    max_seq_length=max_seq_length,
                    reasoning_effort=eff_reasoning_effort,
                ),
                tokenizer=tokenizer,
                family_spec=family_spec,
                cot_mode=cot_mode,
                max_seq_length=max_seq_length,
            )
            _record_ev({"event": "stage", "stage": "sft_preflight", "job_id": job_id, **sft_preflight})
            if not sft_preflight["ok"]:
                raise SftMaskError(f"SFT preflight failed: {sft_preflight['problem']}")
        else:
            _record_ev({"event": "stage", "stage": "sft_preflight_skipped", "job_id": job_id, "reason": "no SFT rows supplied"})
        inspect_meta = {
            "mode": "inspect_only",
            "sftPreflight": sft_preflight,
`,
);
edit(
  T,
  '    if merge_only or inspect_only:\n        sft_gz = b""\n        dpo_gz = b""\n',
  String.raw`    if merge_only or inspect_only:
        sft_gz = b""
        dpo_gz = b""
        if inspect_only and not dpo_only and sft_file and Path(sft_file).is_file():
            sample = _read_maybe_slice(sft_file, PREFLIGHT_MAX_ROWS, stride_across_file=True)
            sft_gz = gzip.compress(sample, compresslevel=6)
            sft_arg = sft_gz
`,
);

// 6. JS client: send rows to preflight and surface the results.
edit(
  C,
  '...(!skipData && this.sftFile && fs.existsSync(this.sftFile)',
  '...((!skipData || this.inspectOnly) && this.sftFile && fs.existsSync(this.sftFile)',
);
edit(
  C,
  'ctl.mergeOnly || ctl.dpoOnly || ctl.inspectOnly || ctl.cacheOnly || ctl.pushOnly',
  'ctl.mergeOnly || ctl.dpoOnly || ctl.cacheOnly || ctl.pushOnly',
);
edit(
  C,
  "      } else if (ev.stage === 'stopped_early_saving') {\n",
  [
    "      } else if (ev.stage === 'sft_preflight') {",
    '        this.#pushLog(',
    "          (ev.ok ? '✓' : '✗') + ' SFT preflight: ' + ev.rows_checked + ' rows · status=' + JSON.stringify(ev.row_status) +",
    "            ' · supervised=' + ev.supervised_tokens + ' tok · missing stop=' + ev.rows_missing_stop_token +",
    "            (ev.problem ? ' · ' + ev.problem : ''),",
    '        );',
    "      } else if (ev.stage === 'sft_preflight_skipped') {",
    "        this.#pushLog('⚠ SFT preflight skipped: ' + ev.reason);",
    "      } else if (ev.stage === 'response_loss_mask_enabled') {",
    '        this.#pushLog(',
    "          '✓ SFT masks + weights: ' + ev.rows_trained + '/' + ev.rows_in + ' rows · status=' + JSON.stringify(ev.row_status),",
    '        );',
    "      } else if (ev.stage === 'response_loss_mask_failed') {",
    "        this.#pushLog('✗ SFT masking failed, stopping: ' + ev.reason);",
    "      } else if (ev.stage === 'stopped_early_saving') {",
    '',
  ].join('\n'),
);

// 7. Tests that inspect source text follow the moved code.
edit(
  V,
  `'assert "_fast_mlp_rows_inner" in src and "mlpGradSubCkpt" in src',`,
  `'patch_src = pathlib.Path("baffle_modal/forge_model_patches.py").read_text(encoding="utf-8")',\n          'assert "_fast_mlp_rows_inner" in patch_src and "mlpGradSubCkpt" in patch_src',`,
);
edit(V, `'assert "_gated_o_proj_rows" in src',`, `'assert "_gated_o_proj_rows" in patch_src',`);
edit(
  V,
  `'assert "_SDPBackend.EFFICIENT_ATTENTION" in src and "eff_bias_gqa" in src',`,
  `'assert "_SDPBackend.EFFICIENT_ATTENTION" in patch_src and "eff_bias_gqa" in patch_src',`,
);
editSpan(
  D,
  "'fn_ns = {}',",
  "'# Tokens: [BOS=1, sys=10, USER=2,",
  "'from baffle_modal.forge_sft_prep import _compute_response_only_labels as calc_lbls',\n          ",
);

// 8. Safety checks, then write.
const sentinelLines = (s) => s.split('\n').filter((l) => l.includes(MARK)).join('\n');
for (const f of Object.keys(original)) {
  if (sentinelLines(original[f]) !== sentinelLines(edited[f])) throw new Error(`sentinel lines changed in ${f}`);
}
for (const [f, text] of Object.entries(created)) {
  if (text.includes(MARK)) throw new Error(`sentinel moved into ${f}`);
  if (fs.existsSync(abs(f))) throw new Error(`${f} already exists`);
}
if (!fs.existsSync(abs('baffle_modal/forge_sft_prep.py'))) throw new Error('forge_sft_prep.py is missing');

const count = (s) => s.split('\n').length;
for (const [f, text] of Object.entries(created)) console.log(`create ${f} (${count(text)} lines)`);
for (const f of Object.keys(original)) {
  console.log(`edit   ${f} (${count(original[f])} -> ${count(edited[f])} lines)`);
}
if (APPLY) {
  for (const [f, text] of Object.entries({ ...created, ...edited })) fs.writeFileSync(abs(f), text, 'utf8');
  console.log('Applied. Sentinel lines unchanged.');
} else {
  console.log('Dry run: nothing written. Pass --apply to write.');
}