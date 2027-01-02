import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { ForgeTrainController, parseForgeTrainArgs } from '../src/forge/client.js';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

function pythonBin() {
  const venv =
    process.platform === 'win32'
      ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
      : path.join(REPO_ROOT, '.venv', 'bin', 'python');
  return fs.existsSync(venv) ? venv : process.platform === 'win32' ? 'python' : 'python3';
}

function runPy(script) {
  const res = spawnSync(pythonBin(), ['-'], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    input: script,
    windowsHide: true,
    env: { ...process.env, PYTHONUTF8: '1' },
  });
  expect(res.status, res.stderr || res.stdout).toBe(0);
  return res.stdout;
}

// `torch` is stubbed so these run in CI, where it is not installed.
const PRELUDE = String.raw`
import re, sys, types
from collections import UserDict
sys.path.insert(0, ".")
torch = types.ModuleType("torch")
torch.tensor = lambda v, dtype=None: list(v)
torch.float32 = "float32"
torch.Tensor = type("Tensor", (), {})
sys.modules["torch"] = torch

from baffle_modal import forge_losses as L
from baffle_modal import forge_sft_prep as P
from baffle_modal.model_specs import get_model_family_spec

SPEC = get_model_family_spec("meta-models/Muse-Glimmer-1.5-30B")
FENCE = chr(96) * 3

def hand_render(messages, **kw):
    out = "<|begin_of_text|>"
    for m in messages:
        if m["role"] != "assistant":
            out += f"<|start|>{m['role']}<|message|>{m['content']}<|eot|>"
            continue
        out += "<|start|>assistant"
        if "reasoning_content" in m:
            out += f" to=self<|message|>{m['reasoning_content']}<|eom|><|start|>assistant"
        out += f" to=user<|message|>{m['content']}<|eot|>"
    return out

class Tok:
    unk_token_id = None
    render = staticmethod(hand_render)
    def __init__(self):
        self.vocab, self.names = {}, {}
    def _id(self, t):
        i = self.vocab.setdefault(t, len(self.vocab) + 1)
        self.names[i] = t
        return i
    def encode(self, s, add_special_tokens=False):
        return [self._id(t) for t in re.findall(r"<\|[a-z_]+\|>|\w+|\s|[^\w\s]", s)]
    def convert_tokens_to_ids(self, t):
        return self._id(t)
    def supervised(self, labels):
        return "".join(self.names[i] for i in labels if i != -100)
    def apply_chat_template(self, messages, tokenize=False, **kw):
        return self.render(messages=messages, **kw)

class Ds:
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, k):
        return [r[k] for r in self.rows] if isinstance(k, str) else self.rows[k]
    @property
    def column_names(self):
        return list(self.rows[0]) if self.rows else []
    def add_column(self, name, vals):
        return Ds([{**r, name: v} for r, v in zip(self.rows, vals)])
    def remove_columns(self, cols):
        return Ds([{k: v for k, v in r.items() if k not in cols} for r in self.rows])
    def map(self, fn):
        return Ds([fn(dict(r)) for r in self.rows])
    def filter(self, fn):
        return Ds([r for r in self.rows if fn(r)])

def single(name, **extra):
    return {"messages": [
        {"role": "user", "content": f"ask_{name}"},
        {"role": "assistant", "reasoning_content": f"think_{name}", "content": f"answer_{name}"},
    ], **extra}

RECOVERY = {"messages": [
    {"role": "user", "content": "start"},
    {"role": "assistant", "reasoning_content": "bad_think", "content": "bad_op"},
    {"role": "user", "content": "Results of your bf_ops batch:\nBATCH REJECTED"},
    {"role": "assistant", "reasoning_content": "good_think", "content": "good_op"},
    {"role": "user", "content": f"{FENCE}bf_results\n[0] write: ok\n{FENCE}"},
    {"role": "assistant", "reasoning_content": "final_think", "content": "final_answer"},
]}

tok = Tok()

def prepare(rows, max_seq=32768):
    return P.prepare_sft_rows(rows, tokenizer=tok, family_spec=SPEC, cot_mode="keep",
                              max_seq_length=max_seq, reasoning_effort="xhigh")

def trainer(prep):
    return types.SimpleNamespace(
        train_dataset=Ds([{"input_ids": tok.encode(t["text"])} for t in prep.texts]),
        args=types.SimpleNamespace(remove_unused_columns=True),
        data_collator=lambda feats: UserDict(labels="labels"),
        compute_loss=lambda model, inputs, **kw: "raw",
    )

def masker(drop=()):
    def go(tr, *, instruction_part, response_part):
        a, b = tok.encode(instruction_part), tok.encode(response_part)
        ds = tr.train_dataset.map(lambda e: {**e, "labels": P._compute_response_only_labels(e["input_ids"], a, b)})
        tr.train_dataset = ds.filter(lambda e: e[P.ROW_INDEX_COLUMN] not in drop)
        return tr
    return go

def install(prep, mask, tr=None, max_seq=32768):
    return P.install_sft_masks_and_weights(
        tr or trainer(prep), prepared=prep, tokenizer=tok, family_spec=SPEC,
        cot_mode="keep", max_seq_length=max_seq, response_masker=mask)

def preflight(prep, max_seq=32768):
    return P.preflight_sft_rows(prep, tokenizer=tok, family_spec=SPEC, cot_mode="keep", max_seq_length=max_seq)

def must_raise(fn, needle):
    try:
        fn()
    except Exception as e:
        assert needle in str(e), repr(e)
        return
    raise AssertionError(f"expected failure containing {needle!r}")
`;

const hasJinja = spawnSync(pythonBin(), ['-c', 'import jinja2'], { windowsHide: true }).status === 0;

describe('forge SFT masking', () => {
  it('supervises reasoning, channel switch, and stop token while masking rejected turns', () => {
    runPy(`${PRELUDE}
tr, rep = install(prepare([RECOVERY]), masker())
text = tok.supervised(tr.train_dataset[0]["labels"])
for want in ("good_think", "good_op", "final_think", "final_answer", "<|eom|>"):
    assert want in text, (want, text)
for bad in ("bad_think", "bad_op", "BATCH", "start<"):
    assert bad not in text, (bad, text)
assert text.endswith("final_answer<|eot|>"), text
assert rep["rejected_spans_masked"] == 1 and rep["rows_trained"] == 1, rep
`);
  });

  it.skipIf(!hasJinja)('masks correctly through the real Glimmer template', () => {
    runPy(`${PRELUDE}
import jinja2
from baffle_modal.baffle_templates import BAFFLE_MUSE_GLIMMER_TEMPLATE
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
tok.render = env.from_string(BAFFLE_MUSE_GLIMMER_TEMPLATE).render
tr, _ = install(prepare([RECOVERY]), masker())
text = tok.supervised(tr.train_dataset[0]["labels"])
assert "good_think" in text and "bad_op" not in text and "bad_think" not in text, text
assert text.endswith("final_answer<|eot|>"), text
`);
  });

  it('keeps masks and weights aligned when the response masker drops a row', () => {
    runPy(`${PRELUDE}
rows = [single("a"), RECOVERY] + [single(f"r{i}", sft_weight=2.0) for i in range(18)]
tr, rep = install(prepare(rows), masker(drop={0}))
ds = tr.train_dataset
assert len(ds) == 19 and rep["row_status"]["unsupervised"] == 1, rep
assert ds["sft_weight"][:2] == [0.7071, 2.0], ds["sft_weight"][:2]
assert "bad_op" not in tok.supervised(ds[0]["labels"])
assert set(ds.column_names) == {"input_ids", "labels", "sft_weight"}, ds.column_names
`);
  });

  it('stops instead of training on unmasked, misaligned, or truncated data', () => {
    runPy(`${PRELUDE}
prep = prepare([single("a"), single("b")])
def broken(tr, **kw):
    raise ValueError("masker broke")
must_raise(lambda: install(prep, broken), "masker broke")
must_raise(lambda: install(prep, masker(drop={0})), "could not be masked")
short = trainer(prep)
short.train_dataset = Ds(short.train_dataset.rows[:1])
must_raise(lambda: install(prep, masker(), tr=short), "expected 2")
must_raise(lambda: install(prep, masker(), max_seq=5), "No trainable SFT rows")
must_raise(lambda: L._install_weighted_marginal_sft_loss(trainer(prep), [1.0]), "row weights")
tokens = P.resolve_mask_tokens(tok, SPEC, any_padded=False)
plan = P.RowPlan(False, 3, frozenset({0}), False, 1.0)
assert P.mask_sft_labels([-100, 5, 6, -100, 7, 8], plan, tokens)[1] == "span_mismatch"
`);
  });

  it('applies row weights when the collator returns a non-dict mapping like BatchEncoding', () => {
    runPy(`${PRELUDE}
seen = {}
L._count_valid_shifted_labels = lambda labels: 7
L._compute_weighted_marginal_sft_loss = lambda raw, **kw: seen.update(kw) or raw
tr = trainer(prepare([single("a")]))
def base_loss(model, inputs, **kw):
    seen["inputs"] = set(inputs)
    return "raw"
tr.compute_loss = base_loss
L._install_weighted_marginal_sft_loss(tr, [1.25])
batch = tr.data_collator([tr.train_dataset[0]])
assert not isinstance(batch, dict)
tr.compute_loss(None, batch, num_items_in_batch=100)
assert seen["row_weight"] == [1.25] and seen["n_valid_micro_tokens"] == 7, seen
assert seen["inputs"] == {"labels"}, seen
must_raise(lambda: tr.compute_loss(None, UserDict(labels="x")), "missing row weights")
`);
  });

  it('preflights real rows and reports counts without row content', () => {
    runPy(`${PRELUDE}
prep = prepare([single("a"), RECOVERY])
rep = preflight(prep)
assert rep["ok"] and rep["row_status"] == {"ok": 2}, rep
assert rep["rejected_spans_masked"] == 1 and rep["rows_missing_stop_token"] == 0, rep
assert "answer_a" not in repr(rep)
bad = preflight(prep, max_seq=5)
assert not bad["ok"] and bad["row_status"] == {"truncated": 2}, bad
`);
  });
});

describe('forge trainer modules', () => {
  it('resolve every global name they load', () => {
    const out = runPy(String.raw`
import builtins, dis, importlib, pathlib, sys, types
sys.path.insert(0, ".")
missing = []
def walk(code, names, mod):
    for ins in dis.get_instructions(code):
        if ins.opname == "LOAD_GLOBAL" and ins.argval not in names:
            missing.append(f"{mod}:{code.co_name}:{ins.argval}")
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            walk(c, names, mod)
for mod in ("forge_trainer", "forge_sft_data", "forge_dpo_data", "forge_losses", "forge_sft_prep", "forge_model_patches"):
    m = importlib.import_module(f"baffle_modal.{mod}")
    src = pathlib.Path(f"baffle_modal/{mod}.py").read_text(encoding="utf-8")
    walk(compile(src, mod, "exec"), set(vars(m)) | set(dir(builtins)), mod)
assert not missing, sorted(set(missing))
print("GLOBALS_OK")
`);
    expect(out).toContain('GLOBALS_OK');
  });

  it('sends the SFT file, but no DPO file, to --inspect-only', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-preflight-'));
    try {
      const sft = path.join(dir, 'sft.jsonl');
      fs.writeFileSync(sft, '{"messages":[]}\n');
      const cfg = parseForgeTrainArgs(['-m', 'muse-glimmer-1.5-30b', '--sft-file', sft, '--inspect-only']);
      const { args } = new ForgeTrainController(cfg).buildModalSpawnSpec({ includeJobId: false });
      expect(args).toContain('--inspect-only');
      expect(args[args.indexOf('--sft-file') + 1]).toBe(sft);
      expect(args).not.toContain('--dpo-file');
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('explicitly disables Unsloth auto-packing and routes turn-start families to native response masker', () => {
    const trainerSrc = fs.readFileSync(path.join(REPO_ROOT, 'baffle_modal', 'forge_trainer.py'), 'utf8');
    expect(trainerSrc).toContain('os.environ.setdefault("UNSLOTH_DEFAULT_PACKING", "0")');
    expect(trainerSrc).toContain('sft_cfg_kwargs["packing"] = False');
    expect(trainerSrc).toContain('has_turn_start_delim = bool(getattr(family_spec, "sft_turn_start_response_part", None))');
    expect(trainerSrc).toContain('if skip_unsloth or train_on_responses_only is None or has_turn_start_delim:');
  });
});