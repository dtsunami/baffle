# On-Policy Distillation (OPD) vs. Filtered DPO for `baffle forge` & `Ripple-65B`

## 1. Executive Summary: Is OPD "Just Filtered DPO"?

**No — though they solve the same root problem (off-policy exposure bias).**

Your intuition hits on half of what makes OPD work: **both Online/Filtered DPO and OPD train on the student's own rollouts** ($y \sim \pi_\theta(\cdot \mid x)$) rather than static teacher transcripts, so both fix the "chess blunder" exposure-bias problem where SFT never sees the student's mistakes.

Where they diverge completely is **how the rollout is graded and how gradients are assigned**:

| Property | Offline `cDPO` *(Current `forge_trainer.py`)* | Online / Filtered DPO *(Rejection-Sampled DPO)* | On-Policy Distillation (`OPD` / `MOPD`) |
|---|---|---|---|
| **Who generates tokens?** | Teacher / synthetic corruptor (off-policy) | Student samples $K$ rollouts $y^{(1..K)} \sim \pi_\theta$ (on-policy) | Student samples **1** rollout $y \sim \pi_\theta$ (on-policy) |
| **Who grades it?** | Offline verifier (`scoreCompletion`) | Verifier / judge splits rollouts into `(chosen, rejected)` pairs | Teacher model runs **1 parallel `no_grad` prefill pass** over $(x, y)$ |
| **Supervision shape** | **1 scalar per turn** (sum of log-ratios over all tokens) | **1 scalar per turn** (sum of log-ratios over all tokens) | **$T$ per-token advantages** (or full top-$K$ next-token distributions at every token $t \in 1..T$) |
| **Needs a passing + failing pair?** | Yes (`chosen` + `rejected`) | **Yes** — if all $K$ pass or all $K$ fail, prompt is **thrown away (`0` gradient)** | **No** — learns from *every* rollout (even partial successes or 100% failures) |
| **Effect on good tokens inside a bad turn** | Penalizes **every** token in `rejected` equally | Penalizes **every** token in `rejected` equally | **Zero penalty** on good tokens ($A_t \approx 0$); surgically penalizes **only the exact token(s)** where the student went wrong |
| **Tokenizer requirement** | Tokenizer-agnostic (text pairs) | Tokenizer-agnostic (text pairs) | **Requires shared vocabulary** (or byte-span mapping / Self-OPD) |

---

## 2. Concrete Worked Example (From Your Live `ripple65b_bf_ops_v1` Step-600 Probe)

At **Step 500 and Step 600** of your active `Ripple-65B` SFT run (`ripple65b_bf_ops_v1_124739_3a5e`), `forge_probe.py` ran 4 held-out prompts. 3 passed (`ok`), and `probe-write-payload` failed with:

```json
{"unresolved_payload_ref:LIMITER_JS": 1, "ok": 3}
```

Suppose Ripple-65B generated this 65-token completion $y$:

```text
Tokens 1..42 (100% CORRECT):
```bf_ops
{"ops": [{"op": "write", "path": "src/limiter.js", "text": "@LIMITER_JS"}]}

Token 43 (THE MISTAKE — closes fence BEFORE emitting `--baffle:LIMITER_JS--`!):
```

Tokens 44..65 (puts payload OUTSIDE fence, violating protocol):
--baffle:LIMITER_JS--
const token = "@vault:svc/token";
export function createLimiter(maxPerSec) { ... }
--baffle:end--<|im_end|>
```

Look at what each algorithm does to the weights on this exact rollout:

### A. What Filtered / Online DPO Does
1. You sample $K=4$ completions from Ripple-65B. Rollout #1 closes the fence early at Token 43 (`score = 0.2` $\to$ `rejected` $y^-$). Rollout #2 keeps the payload inside the fence (`score = 1.0` $\to$ `chosen` $y^+$).
2. DPO computes the **sum** of log-probabilities across the *entire* sequence:
   $$\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left(\beta \sum_{t=1}^{|y^+|} \log \frac{\pi_\theta(y^+_t \mid x, y^+_{<t})}{\pi_{\text{ref}}(y^+_t \mid x, y^+_{<t})} \;-\; \beta \sum_{t=1}^{65} \log \frac{\pi_\theta(y^-_t \mid x, y^-_{<t})}{\pi_{\text{ref}}(y^-_t \mid x, y^-_{<t})}\right)$$
3. **The blunt-instrument problem:** That second sum $\sum_{t=1}^{65}$ pushes down the probability of **Tokens 1..42** (`{"ops": [{"op": "write", ...}]}`) and **Tokens 45..63** (valid JS code + `@vault:svc/token` sentinel preservation) with the exact same scalar weight as **Token 43** (the premature ```` ``` ````)!
4. And if Ripple-65B fails $4/4$ rollouts on a hard 8-file refactor, Filtered DPO **discards the prompt completely** (zero learning signal when all $K$ fail).

### B. What On-Policy Distillation (OPD) Does
1. Ripple-65B (the **Student**, $\pi_\theta$) generates **just that 1 flawed rollout** $y = (y_1, \dots, y_{65})$.
2. We feed the concatenated token IDs $[x, y_1, \dots, y_{65}]$ into the **Teacher** ($\pi_T$) in a **single parallel `torch.no_grad()` forward pass** (no autoregressive generation by the teacher — just a `~30ms` prefill pass!).
3. At every token position $t \in \{1, \dots, 65\}$, the teacher outputs its exact log-probability distribution $\log \pi_T(\cdot \mid x, y_{<t})$ conditioned on *what the student actually wrote so far*:
   - **Tokens `1..42`:** Student wrote `{"ops": [{"op": "write", ... "@LIMITER_JS"}]}`. Teacher agrees ($\log \pi_T(y_t) \approx \log \pi_\theta(y_t)$) $\implies$ **Advantage $A_t \approx 0$** (good JSON is left completely alone!).
   - **Token `43` (premature ```` ``` ````):** Given prefix `... "@LIMITER_JS"}]}\n`, the Teacher assigns $\pi_T(\text{`--baffle:`}) = 0.97$ and $\pi_T(\text{```` ``` ````}) = 0.0002$, while the Student assigned $\pi_\theta(\text{```` ``` ````}) = 0.55$.
     $$A_{43} = \log(0.0002) - \log(0.55) \approx -7.92 \quad \text{(huge surgical penalty right on Token 43!)}$$
   - **Tokens `45..63` (inside the JS body):** Conditioned on the student's prefix, writing `const token = "@vault:svc/token";` is still sensible JS, so $\log \pi_T(y_t) \approx \log \pi_\theta(y_t) \implies$ **$A_t \approx 0$** (neither `@vault:svc/token` nor JS syntax gets collateral damage!).

---

## 3. Exact Mathematical Formulations of OPD

Labs implement OPD in one of two closely related ways (both run on student rollouts $y \sim \pi_\theta(\cdot \mid x)$):

### Formulation 1: Sampled-Token Reverse-KL Policy Gradient *(Thinking Machines, DeepSeek-V4.1, Kimi K3)*
Used when scaling across massive distributed RL/inference fleets because the teacher server only needs to return **one float per token** ($\log \pi_T(y_t \mid x, y_{<t})$) rather than a `100,280`-float logit vector:

1. Sample $y = (y_1, \dots, y_T) \sim \pi_\theta(\cdot \mid x)$.
2. Compute per-token clipped reverse-KL reward (Kimi K3 Eq. 15 / Thinking Machines OPD):
   $$r_t = \text{clip}\!\left(\log \pi_T(y_t \mid x, y_{<t}) - \text{sg}\!\left[\log \pi_\theta(y_t \mid x, y_{<t})\right],\; -R_{\max},\; R_{\max}\right)$$
   *(Notice there is **no value-network critic** needed! Because $r_t$ is an immediate per-token density ratio rather than a delayed end-of-episode win/loss, $r_t$ itself is the exact token-level advantage — zero horizon credit-assignment variance.)*
3. Policy gradient loss over response tokens:
   $$\mathcal{L}_{\text{OPD-PG}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} r_t \cdot \log \pi_\theta(y_t \mid x, y_{<t})$$

### Formulation 2: Top-$K$ Logit Generalized Knowledge Distillation (`GKD`, Agarwal et al. / Qwen3)
Used when Teacher and Student run in the **same GPU memory** (such as LoRA Self-OPD on `1×B200`!), where you have the teacher's full logit vector $z_T(x, y_{<t})$ for free:

$$\mathcal{L}_{\text{OPD-KL}}(\theta) = \frac{1}{T} \sum_{t=1}^{T} D_{\text{KL}}\!\left(\pi_\theta(\cdot \mid x, y_{<t}) \;\|\; \pi_T(\cdot \mid x, y_{<t})\right)$$

**Why Formulation 2 is even sharper on a single `B200`:** At Token 43 above, Formulation 1 pushes down ```` ``` ```` ($r_{43} < 0$). Formulation 2 **simultaneously pushes down ```` ``` ```` AND pulls up `--baffle:`** in the exact same backward pass, without ever needing another rollout to stumble onto `--baffle:` by chance!

---

## 4. The Tokenizer Catch — and How `Ripple-65B` Solves It

### Why `Ergo -> Ripple-65B` Could NOT Use Token-Level OPD Directly
In OPD, the teacher scores the **exact token IDs** $(y_1, \dots, y_T)$ produced by the student.
- `Ripple-65B-Base-Preview` uses the `ricursive` tokenizer (`100,280` vocab; `<|im_start|>=100264`, `<|im_end|>=100265`).
- `Amazon-FMR/Ergo`, `BAAI/AREX-2` (`151,936` Qwen vocab), and `DeepSeek-V4.1` (`129,280` vocab) tokenize strings into **completely different token boundaries and IDs**.
- That is why your Stage 1 pipeline (`Ergo` batch text generation $\to$ ChatML SFT on `Ripple-65B`) **had** to be off-policy SFT!

### How `Ripple-65B` *Can* Run True OPD After Stage 1 SFT (`Self-OPD` on `1×B200`)
Once your active `ripple65b_bf_ops_v1` SFT run finishes (`1,000` steps), **Ripple-65B itself understands ChatML, `<think>`, and `bf_ops`** — unlocking **Thinking Machines' On-Policy Self-Distillation** (`Inkling-2 Small` recipe) with **100% identical `100,280` token IDs** and **zero extra model VRAM**:

#### The Asymmetric Prompt / Rulebook Trick
The **Teacher** and **Student** share the exact same `126.72 GiB` frozen BF16 `Ripple-65B` weights on your `1×B200`, differing only in **what context they are allowed to see**:

| Role | Weights on `1×B200` | Input Context Prefix |
|---|---|---|
| **Student ($\pi_\theta$)** | `126.7 GiB` Base + **Trainable LoRA** (`ripple65b_opd_v2`) | `[Compact runtime system prompt, User task]` $\longrightarrow$ rolls out $y \sim \pi_\theta(\cdot \mid x_{\text{lean}})$ |
| **Teacher ($\pi_T$)** | **Same** `126.7 GiB` Base + **Frozen SFT LoRA** (`ripple65b_bf_ops_v1`, `no_grad`) | `[Full verbose bf_ops rulebook + anti-repetition constitution + payload-inside-fence checklist (+ optional verifier hint), User task]` $\longrightarrow$ scores $y$ under $x_{\text{rich}}$! |

Three concrete skills you can bake into `Ripple-65B` weights this way:
1. **Protocol & Rulebook Internalization (Inkling-2 Small trick):** Give the Teacher a 2,500-token exhaustive `bf_ops` specification (payload fences, batching rules, sentinel invariants, no repeated `read`/`grep` loops). Give the Student a 150-token minimal system prompt. After 200–300 Self-OPD steps, the Student internalizes the 2,500-token rulebook directly into its LoRA weights.
2. **CoT $\to$ Fast Direct Compression (Effort Distillation):** Let the Teacher condition on `<think>\n[banked Ergo reasoning]\n</think>\n` before $y$, while the Student predicts $y$ directly under `enable_thinking=false` (`<think>\n\n</think>\n`).
3. **Hindsight Verifier Self-OPD (Fixing `LIMITER_JS`-style errors):** When `score_protocol_structural(y)` flags `unresolved_payload_ref:LIMITER_JS` on a student rollout, inject `[HINT: Keep --baffle:NAME-- ... --baffle:end-- INSIDE the bf_ops code fence before closing triple-backticks]` into the Teacher's system prompt when grading $y$. Now the Teacher assigns near-zero probability to the premature ```` ``` ```` at Token 43 while agreeing with Tokens `1..42`!

---

## 5. Exact Single-`B200` PyTorch Loop for `baffle_modal/forge_trainer.py`

Because Teacher and Student share the `126.72 GiB` BF16 base model, **memory stays inside your current `~158 GiB / 178.4 GiB` `1×B200` envelope** by caching only top-$K$ (`K=64`) teacher logprobs (`[T, 64]` BF16 + int32 $\approx$ **`3 KB` per sequence**!):

```python
import torch
import torch.nn.functional as F

def opd_step(
    model,                  # PeftModel w/ adapters "sft_teacher" (frozen) and "student" (trainable)
    tokenizer,
    x_student_ids: torch.Tensor,  # [1, L_s] compact runtime prompt
    x_teacher_ids: torch.Tensor,  # [1, L_t] rich rulebook + verifier-hint prompt
    max_new_tokens: int = 512,
    topk: int = 64,
):
    # 1. ON-POLICY ROLLOUT from Student (autoregressive with SWA + Global NoPE KV cache)
    model.set_adapter("student")
    model.eval()
    with torch.no_grad():
        seq_s = model.generate(
            input_ids=x_student_ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            eos_token_id=tokenizer.eos_token_id,
        )
    y_ids = seq_s[:, x_student_ids.shape[1]:]  # [1, T] student's generated tokens
    T = y_ids.shape[1]
    if T == 0:
        return 0.0

    # 2. TEACHER GRADING PASS (1 parallel prefill pass, no_grad, `logits_to_keep=T+1` avoids +25-50 GiB dense prompt logits!)
    model.set_adapter("sft_teacher")
    with torch.no_grad():
        seq_t = torch.cat([x_teacher_ids, y_ids], dim=1)  # [1, L_t + T]
        logits_t = model(input_ids=seq_t, logits_to_keep=T + 1).logits[:, :-1, :]  # [1, T, V]
        logp_t_full = F.log_softmax(logits_t.float(), dim=-1)
        t_topk_logp, t_topk_idx = torch.topk(logp_t_full, k=topk, dim=-1)  # [1, T, 64]
        # Renormalize top-k teacher distribution so KL is exact on the support
        t_probs = F.softmax(t_topk_logp, dim=-1)
        del logits_t, logp_t_full

    # 3. STUDENT BACKWARD PASS (dense per-token Reverse KL on student's own rollout states, `logits_to_keep=T+1`!)
    model.set_adapter("student")
    model.train()
    logits_s = model(input_ids=seq_s, logits_to_keep=T + 1).logits[:, :-1, :]  # [1, T, V]
    logp_s_full = F.log_softmax(logits_s.float(), dim=-1)
    s_topk_logp = torch.gather(logp_s_full, dim=-1, index=t_topk_idx)  # [1, T, 64]
    s_probs = s_topk_logp.exp()

    # Token-level Reverse KL: sum_k pi_s(k) * (log pi_s(k) - log pi_t(k)) averaged over T response tokens
    loss = (s_probs * (s_topk_logp - t_topk_logp)).sum(dim=-1).mean()
    loss.backward()
    return float(loss.detach())
```

---

## 6. Pragmatic Decision Matrix: Which Stage-2 Should We Run After Step 1,000?

Once `ripple65b_bf_ops_v1` finishes its `1,000` SFT steps, you have three clean options in increasing order of engineering effort vs. ceiling:

1. **Option 1 — Offline `cDPO` (`0` code changes, `~15 min` / `$1.50` on `1×B200`):**
   Run your existing `dpo_pairs.jsonl` (`--dpo-only --steps 35`). Great quick baseline to kill `<tool_call>` bleed and `<|im_end|>` run-on, though sequence-level.
2. **Option 2 — Online Filtered `cDPO` ("Your Filtered DPO Idea", `~40 LOC` in JS/Python, `~$4`):**
   Generate $K=4$ rollouts per prompt from `ripple65b_bf_ops_v1` on vLLM, score them with `src/forge/verifier.js` (`scoreCompletion`), keep pairs where Ripple itself produced both a `1.0` winner and a `<1.0` loser (like `unresolved_payload_ref:LIMITER_JS`), and feed those **on-policy** pairs into your existing `DPOTrainer`. Zero trainer loss changes, fixes off-policy mismatch, still sequence-level credit.
3. **Option 3 — Single-`B200` LoRA Self-OPD (`~120 LOC` in `forge_trainer.py`, `~45 min` / `~$5` on `1×B200`):**
   Implement `--opd-self` using the dual-adapter (`sft_teacher` + `student`) top-64 Reverse-KL loop above with hindsight verifier hints. Gives **per-token credit assignment**, wastes zero rollouts when all $K$ fail, and compresses the full `bf_ops` rulebook directly into weights without DPO logprob degradation.