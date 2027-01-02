"""Weighted SFT and DPO losses and the hooks that attach them to TRL trainers."""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any


def _compute_weighted_marginal_sft_loss(
    raw_loss: Any,
    *,
    row_weight: Any = None,
    min_ce_margin: float = 0.18,
    num_items_in_batch: Any = None,
    n_valid_micro_tokens: int | None = None,
) -> Any:
    """Apply smooth marginality saturation + per-row turn-mass weight to SFT cross-entropy loss.

    CRITICAL (`num_items_in_batch` scaling invariance):
      Under `gradient_accumulation_steps > 1`, HF `Trainer` / TRL passes `num_items_in_batch` (total
      supervised tokens across ALL `G` micro-batches, e.g. `~20,000`) into `orig_compute_loss`, so
      `raw_loss` equals `(microbatch_token_nll_sum / num_items_in_batch)` rather than the micro-batch's
      per-token mean NLL. Comparing `raw_loss` directly against `min_ce_margin = 0.18` would attenuate
      concise 1-turn RFT rows (`~350` tokens -> `raw_loss ~= 0.01`) by 7.5x while giving 20-turn rows
      (`~7,000` tokens -> `raw_loss ~= 0.25`) full weight! Reconstructing true per-token mean NLL
      `det_l = raw_loss * (num_items_in_batch / n_valid_micro_tokens)` makes the marginality gate
      strictly length- and `grad_accum`-invariant.
    """
    import torch

    loss = raw_loss
    if row_weight is not None:
        if isinstance(row_weight, torch.Tensor):
            w_val = row_weight.to(device=loss.device, dtype=torch.float32).mean()
        else:
            w_val = torch.tensor(float(row_weight), device=loss.device, dtype=torch.float32)
        loss = loss * w_val.to(dtype=loss.dtype)

    if min_ce_margin and min_ce_margin > 0:
        det_l = raw_loss.detach().float()
        if num_items_in_batch is not None and n_valid_micro_tokens is not None and n_valid_micro_tokens > 0:
            n_tot = float(
                num_items_in_batch.detach().float().item()
                if isinstance(num_items_in_batch, torch.Tensor)
                else num_items_in_batch
            )
            if n_tot > 0:
                det_l = det_l * (n_tot / float(n_valid_micro_tokens))
        tau = max(0.06, float(min_ce_margin) * 0.5)
        gate = torch.sigmoid((det_l - float(min_ce_margin)) / tau).to(device=loss.device, dtype=loss.dtype)
        loss = loss * gate

    return loss


_SFT_COLLATOR_TENSOR_KEYS = frozenset(
    {"input_ids", "attention_mask", "labels", "token_type_ids", "position_ids"}
)


def _count_valid_shifted_labels(labels: Any) -> int | None:
    """Count non-`-100` target tokens in `labels` (using causal shift `labels[..., 1:]` for 2D batches)."""
    import torch

    if not isinstance(labels, torch.Tensor) or labels.numel() == 0:
        return None
    shifted = labels[..., 1:] if labels.ndim >= 2 and labels.shape[-1] > 1 else labels
    cnt = int((shifted != -100).sum().item())
    if cnt <= 0:
        cnt = int((labels != -100).sum().item())
    return cnt if cnt > 0 else None


def _install_weighted_marginal_sft_loss(
    sft_trainer: Any,
    row_weights: list[float],
    *,
    min_ce_margin: float = 0.18,
) -> dict[str, Any]:
    """Attach per-row `sft_weight` routing + smooth SFT marginality gating onto `SFTTrainer` without
    exposing extra keys to `model(**inputs)` or letting `Trainer._remove_unused_columns` strip `sft_weight`.
    """
    import torch

    ds = getattr(sft_trainer, "train_dataset", None)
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

    tr_args = getattr(sft_trainer, "args", None)
    if tr_args is not None and hasattr(tr_args, "remove_unused_columns"):
        tr_args.remove_unused_columns = False

    orig_collator = getattr(sft_trainer, "data_collator", None)
    if callable(orig_collator):
        def _sft_weighted_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
            ws: list[float] = []
            clean_feats: list[dict[str, Any]] = []
            for feat in features:
                if isinstance(feat, dict):
                    ws.append(float(feat.get("sft_weight", 1.0)))
                    clean_feats.append(
                        {
                            k: v
                            for k, v in feat.items()
                            if k != "sft_weight" and not isinstance(v, str)
                        }
                    )
                else:
                    ws.append(1.0)
                    clean_feats.append(feat)
            batch = orig_collator(clean_feats)
            # HF collators return "BatchEncoding" (a "UserDict"), which is a mapping but not a "dict".
            if not isinstance(batch, MutableMapping):
                raise TypeError(f"Cannot attach row weights to a {type(batch).__name__} batch")
            batch["_baffle_sft_weight"] = torch.tensor(ws, dtype=torch.float32)
            return batch

        sft_trainer.data_collator = _sft_weighted_collator

    orig_compute_loss = sft_trainer.compute_loss

    def _wrapped_sft_compute_loss(model_arg: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
        w_t = inputs.pop("_baffle_sft_weight", None) if isinstance(inputs, MutableMapping) else None
        if w_t is None:
            raise RuntimeError("SFT batch is missing row weights")
        n_micro = _count_valid_shifted_labels(inputs.get("labels"))
        num_items = kwargs.get("num_items_in_batch")
        if num_items is None and len(args) >= 2:
            num_items = args[1]
        ret_out = bool(kwargs.get("return_outputs", False))
        res = orig_compute_loss(model_arg, inputs, *args, **kwargs)
        if ret_out and isinstance(res, tuple):
            raw_l, outs = res[0], res[1]
            adj_l = _compute_weighted_marginal_sft_loss(
                raw_l,
                row_weight=w_t,
                min_ce_margin=min_ce_margin,
                num_items_in_batch=num_items,
                n_valid_micro_tokens=n_micro,
            )
            return (adj_l, outs, *res[2:])
        return _compute_weighted_marginal_sft_loss(
            res,
            row_weight=w_t,
            min_ce_margin=min_ce_margin,
            num_items_in_batch=num_items,
            n_valid_micro_tokens=n_micro,
        )

    sft_trainer.compute_loss = _wrapped_sft_compute_loss
    return {"installed": True, "rows": len(row_weights), "minCeMargin": min_ce_margin}


def _compute_weighted_marginal_dpo_losses(
    raw_losses: Any,
    chosen_rewards: Any,
    rejected_rewards: Any,
    *,
    live_chosen_rewards: Any = None,
    pair_weights: Any = None,
    max_margin: float = 1.5,
    chosen_floor_weight: float = 0.25,
) -> Any:
    """Apply 3-way anti-collapse weighting to per-example Robust DPO losses:

    1. `pair_weights` (`w_i`): scales each pair by failure-mode reliability (`1.0` real/bleed vs `0.25` hesitation).
    2. Smooth marginality gate (`sigmoid((max_margin - margin_i) / tau)`): smoothly attenuates gradient push
       on individual pairs whose detached margin `chosen_r - rejected_r` has already cleared `max_margin`,
       preventing easy synthetic pairs from dominating updates and over-rotating LoRA weights.
    3. Live chosen-reward floor (`chosen_floor_weight * relu(-live_chosen_r - 0.05)^2`): penalizes log-prob
       squeezing whenever `pi_theta(chosen)` drops below `pi_ref(chosen)`.
    """
    import torch
    import torch.nn.functional as F

    losses = raw_losses
    if pair_weights is not None:
        w = pair_weights.to(device=losses.device, dtype=losses.dtype).view(-1)
        if w.numel() == losses.numel():
            losses = losses * w

    if max_margin and max_margin > 0:
        margins = (chosen_rewards.detach() - rejected_rewards.detach()).to(device=losses.device, dtype=torch.float32)
        tau = max(0.25, float(max_margin) * 0.25)
        margin_gate = torch.sigmoid((float(max_margin) - margins) / tau).to(dtype=losses.dtype)
        losses = losses * margin_gate

    active_chosen = live_chosen_rewards if live_chosen_rewards is not None else chosen_rewards
    if chosen_floor_weight and chosen_floor_weight > 0 and active_chosen is not None:
        squeeze_pen = float(chosen_floor_weight) * F.relu(-active_chosen - 0.05).pow(2).to(
            device=losses.device, dtype=losses.dtype
        )
        if squeeze_pen.numel() == losses.numel():
            losses = losses + squeeze_pen

    return losses


def _install_weighted_marginal_dpo_loss(
    dpo_trainer: Any,
    *,
    beta: float = 0.35,
    max_margin: float = 1.5,
    chosen_floor_weight: float = 0.25,
) -> dict[str, Any]:
    """Attach per-pair `dpo_weight` routing + smooth marginality saturation onto a `DPOTrainer` instance
    without altering `batch` keys seen by TRL or Unsloth's `PatchDPOTrainer`.
    """
    import torch

    weight_by_fp: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    ds = getattr(dpo_trainer, "train_dataset", None)
    if ds is not None and hasattr(ds, "column_names") and "dpo_weight" in ds.column_names:
        cols = set(ds.column_names)
        c_col = "chosen_input_ids" if "chosen_input_ids" in cols else ("input_ids_chosen" if "input_ids_chosen" in cols else "")
        r_col = "rejected_input_ids" if "rejected_input_ids" in cols else ("input_ids_rejected" if "input_ids_rejected" in cols else "")
        if c_col and r_col:
            for item in ds:
                ck = tuple(int(x) for x in (item.get(c_col) or ())[-20:])
                rk = tuple(int(x) for x in (item.get(r_col) or ())[-20:])
                weight_by_fp[(ck, rk)] = float(item.get("dpo_weight", 1.0))

    orig_collator = getattr(dpo_trainer, "data_collator", None)
    if callable(orig_collator):
        def _weighted_collator(features: list[dict[str, Any]]) -> dict[str, Any]:
            ws: list[float] = []
            clean_features: list[dict[str, Any]] = []
            for feat in features:
                if isinstance(feat, dict):
                    if "dpo_weight" in feat:
                        ws.append(float(feat["dpo_weight"]))
                        clean_features.append({k: v for k, v in feat.items() if k != "dpo_weight"})
                    else:
                        ck_raw = feat.get("chosen_input_ids") or feat.get("input_ids_chosen") or ()
                        rk_raw = feat.get("rejected_input_ids") or feat.get("input_ids_rejected") or ()
                        fp = (tuple(int(x) for x in ck_raw[-20:]), tuple(int(x) for x in rk_raw[-20:]))
                        ws.append(weight_by_fp.get(fp, 1.0))
                        clean_features.append(feat)
                else:
                    ws.append(1.0)
                    clean_features.append(feat)
            batch = orig_collator(clean_features)
            if isinstance(batch, MutableMapping):
                batch["_baffle_dpo_weight"] = torch.tensor(ws, dtype=torch.float32)
            return batch

        dpo_trainer.data_collator = _weighted_collator

    dpo_trainer._baffle_active_weights = None
    dpo_trainer._baffle_dpo_loss_called = False

    if hasattr(dpo_trainer, "dpo_loss") and callable(dpo_trainer.dpo_loss):
        orig_dpo_loss = dpo_trainer.dpo_loss

        def _wrapped_dpo_loss(
            policy_chosen_logps: Any,
            policy_rejected_logps: Any,
            reference_chosen_logps: Any,
            reference_rejected_logps: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            dpo_trainer._baffle_dpo_loss_called = True
            raw_losses, chosen_rewards, rejected_rewards = orig_dpo_loss(
                policy_chosen_logps,
                policy_rejected_logps,
                reference_chosen_logps,
                reference_rejected_logps,
                *args,
                **kwargs,
            )
            live_chosen = float(beta) * (
                policy_chosen_logps - reference_chosen_logps.to(policy_chosen_logps.device).detach()
            )
            adj_losses = _compute_weighted_marginal_dpo_losses(
                raw_losses,
                chosen_rewards,
                rejected_rewards,
                live_chosen_rewards=live_chosen,
                pair_weights=getattr(dpo_trainer, "_baffle_active_weights", None),
                max_margin=max_margin,
                chosen_floor_weight=chosen_floor_weight,
            )
            return adj_losses, chosen_rewards, rejected_rewards

        dpo_trainer.dpo_loss = _wrapped_dpo_loss

    if hasattr(dpo_trainer, "get_batch_loss_metrics") and callable(dpo_trainer.get_batch_loss_metrics):
        orig_gblm = dpo_trainer.get_batch_loss_metrics

        def _wrapped_gblm(model_arg: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
            w_t = batch.pop("_baffle_dpo_weight", None) if isinstance(batch, MutableMapping) else None
            dpo_trainer._baffle_active_weights = w_t
            dpo_trainer._baffle_dpo_loss_called = False
            try:
                loss, metrics = orig_gblm(model_arg, batch, *args, **kwargs)
                # Fallback if a custom/patched trainer (e.g. Unsloth `PatchDPOTrainer`) bypassed `self.dpo_loss`:
                # still enforce BOTH `pair_weights` AND `max_margin` marginality saturation + chosen floor!
                if not dpo_trainer._baffle_dpo_loss_called:
                    m_dict = metrics if isinstance(metrics, dict) else {}
                    c_val = float(m_dict.get("rewards/chosen", 0.0) or 0.0)
                    r_val = float(
                        m_dict.get("rewards/rejected", c_val - float(m_dict.get("rewards/margins", 0.0) or 0.0)) or 0.0
                    )
                    c_t = torch.tensor([c_val], device=loss.device, dtype=torch.float32)
                    r_t = torch.tensor([r_val], device=loss.device, dtype=torch.float32)
                    pw_t = w_t.mean().view(1) if w_t is not None else None
                    loss = _compute_weighted_marginal_dpo_losses(
                        loss.view(1),
                        c_t,
                        r_t,
                        live_chosen_rewards=None,
                        pair_weights=pw_t,
                        max_margin=max_margin,
                        chosen_floor_weight=chosen_floor_weight,
                    ).mean()
                return loss, metrics
            finally:
                dpo_trainer._baffle_active_weights = None

        dpo_trainer.get_batch_loss_metrics = _wrapped_gblm

    return {
        "installed": True,
        "fingerprintedRows": len(weight_by_fp),
        "wrappedDpoLoss": hasattr(dpo_trainer, "dpo_loss"),
        "wrappedBatchMetrics": hasattr(dpo_trainer, "get_batch_loss_metrics"),
    }
