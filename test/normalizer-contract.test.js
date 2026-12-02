import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..');
const FIX = path.join(REPO_ROOT, 'test', 'fixtures', 'dataset-schemas');

const venvPy =
  process.platform === 'win32'
    ? path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe')
    : path.join(REPO_ROOT, '.venv', 'bin', 'python');
const PY = fs.existsSync(venvPy) ? venvPy : process.platform === 'win32' ? 'python' : 'python3';

/**
 * Run the REAL `_normalize_hf_example` over every committed fixture row.
 *
 * The pre-existing schema-contract test asserted properties of the fixture JSON (e.g. "Toucan
 * ships `messages` as a string") but never called the normalizer, so it stayed green while the
 * normalizer lost the branches that handle those exact shapes. A whole corpus can go to zero
 * yield without a single test failing. This closes that gap.
 */
function runNormalizer() {
  const script = `
import json, pathlib, sys, warnings
warnings.filterwarnings("ignore")
from baffle_modal.forge_distill import _normalize_hf_example

FIX = pathlib.Path(${JSON.stringify(FIX).replace(/\\/g, '/')})
out = {}
for f in sorted(FIX.glob("*.json")):
    if f.name.startswith("_"):
        continue
    blob = json.loads(f.read_text(encoding="utf-8"))
    repo, rows = blob["repo"], blob.get("rows") or []
    stats, seeds = {}, []
    for row in rows:
        n = _normalize_hf_example(row, repo=repo, kind="agentic", stats=stats)
        if n:
            convo = [m for m in n["messages"] if m["role"] != "system"]
            seeds.append({
                "userTurns": sum(1 for m in convo if m["role"] == "user"),
                "turns": len(convo),
                "endsOnUser": bool(convo) and convo[-1]["role"] == "user",
                "tags": n.get("tags") or [],
                "text": "\\n".join(m["content"] for m in convo),
            })
    out[repo] = {"rows": len(rows), "accepted": len(seeds), "seeds": seeds, "rejections": stats}

# Also test edge-case branches (ZeroSearch fallback without question, structured tool_calls truncation, trainer tag filter)
from baffle_modal.forge_trainer import _filter_rows_by_tags
zs_fallback = _normalize_hf_example(
    {"prompt": [{"role": "user", "content": "Answer inside <think></think> and <search></search>. Question: Who invented the transistor at Bell Labs?"}]},
    repo="Alibaba-NLP/ZeroSearch_dataset",
    kind="research",
)
struct_tc = _normalize_hf_example(
    {
        "messages": [
            {"role": "user", "content": "Check my flight booking status for confirmation ABC123."},
            {"role": "assistant", "content": "Checking now.", "tool_calls": [{"name": "lookup", "arguments": "{}"}]},
            {"role": "tool", "content": '{"status":"confirmed"}'},
            {"role": "assistant", "content": "Your flight ABC123 is confirmed."},
            {"role": "user", "content": "Can you change the seat to 12A?"},
        ]
    },
    repo="voxozi/agentforge-multiturn-toolcall",
    kind="agentic",
)
kept_rows, dropped_n = _filter_rows_by_tags(
    [
        {"tags": ["src:toucan-1.5m", "mcp"]},
        {"tags": ["src:nemotron-sft-agentic-v2", "policy-roleplay"]},
        {"tags": ["harness:baffle", "sovereign", "code"]},
    ],
    include_csv="",
    exclude_csv="mcp,policy-roleplay",
)
out["__edge__"] = {
    "zsFallback": zs_fallback,
    "structTcTurns": len(struct_tc["messages"]) if struct_tc else 0,
    "filteredKept": len(kept_rows),
    "filteredDropped": dropped_n,
}
sys.stdout.write(json.dumps(out))
`;
  const res = spawnSync(PY, ['-c', script], { cwd: REPO_ROOT, encoding: 'utf8', timeout: 60000 });
  if (res.status !== 0) throw new Error(`normalizer probe failed: ${res.stderr || res.stdout}`);
  return JSON.parse(res.stdout);
}

const hasPython = spawnSync(PY, ['-c', 'import baffle_modal.forge_distill'], {
  cwd: REPO_ROOT,
  encoding: 'utf8',
}).status === 0;

describe.skipIf(!hasPython)('_normalize_hf_example parses every committed fixture', () => {
  const full = hasPython ? runNormalizer() : {};
  const { __edge__: edge = {}, ...result } = full;

  it('accepts 100% of real upstream rows for every fixture repo', () => {
    const failures = Object.entries(result)
      .filter(([, r]) => r.accepted !== r.rows)
      .map(([repo, r]) => `${repo}: ${r.accepted}/${r.rows} (${JSON.stringify(r.rejections)})`);
    expect(failures, `normalizer dropped rows:\n${failures.join('\n')}`).toEqual([]);
  });

  it('every produced seed ends on a user turn and carries slice tags', () => {
    for (const [repo, r] of Object.entries(result)) {
      for (const s of r.seeds) {
        expect(s.endsOnUser, `${repo} produced a seed not ending on user`).toBe(true);
        expect(s.tags.length, `${repo} produced an untagged seed`).toBeGreaterThan(0);
        expect(s.text).not.toMatch(/<(?:search|information|answer|tool_call|tools)\b/i);
      }
    }
  });

  it('Toucan-1.5M survives its JSON-encoded `messages` string and gets tagged `mcp`', () => {
    const r = result['Agent-Ark/Toucan-1.5M'];
    expect(r, 'Toucan fixture missing').toBeTruthy();
    expect(r.accepted).toBe(r.rows);
    expect(r.seeds.every((s) => s.tags.includes('mcp'))).toBe(true);
  });

  it('ZeroSearch_dataset survives both `question` and no-`question` fallback without NameError', () => {
    const r = result['Alibaba-NLP/ZeroSearch_dataset'];
    expect(r, 'ZeroSearch fixture missing').toBeTruthy();
    expect(r.accepted).toBe(r.rows);
    expect(edge.zsFallback).toBeTruthy();
    expect(edge.zsFallback.messages[0].content).toBe('Who invented the transistor at Bell Labs?');
  });

  it('stops before structured `tool_calls` turns so ungrounded post-tool claims are never kept', () => {
    expect(edge.structTcTurns).toBe(1);
  });

  it('neulab/agent-data-collection yields multi-user-turn seeds tagged `alfworld`', () => {
    const r = result['neulab/agent-data-collection'];
    expect(r.seeds.every((s) => s.userTurns > 1 && s.tags.includes('alfworld'))).toBe(true);
  });

  it('trainer `_filter_rows_by_tags` excludes tagged slices cleanly', () => {
    expect(edge.filteredKept).toBe(1);
    expect(edge.filteredDropped).toBe(2);
  });
});