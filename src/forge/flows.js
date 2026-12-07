/**
 * Post-Training SFT & Contrastive cDPO Flow Synthesizers (`src/forge/flows.js`):
 *
 *   1. **Operator Next-Steps Runargs Flows (`buildOperatorNextStepsFlows`)**:
 *      Nudges post-trained models (`Ripple-65B`, `Inkling-2-Mini`, `AREX-2`) to ALWAYS conclude
 *      completed engineering edits, CLI/config updates, builds, and Forge post-training workflows
 *      with a crisp **Next Steps** fenced shell artifact (`powershell` on `win32`, `bash` on `linux`/`darwin`)
 *      giving exact copy-pasteable runargs and key flag options (`ctrl+a` artifact ready).
 *
 *   2. **`davai` & `baffle` Code-Mode (`tx` op) SFT + 5-Way DPO Flows (`buildCodeModeFlows`)**:
 *      Unlocks the transactional Copy-on-Write JavaScript DSL (`tx` op) across both `davai --code-mode`
 *      (`da_ops` + `--davai:ID--` + byte-exact `CODE_MODE_PROTOCOL`) and `baffle --code-mode`
 *      (`bf_ops` + `--baffle:ID--` + `BAFFLE_CODE_MODE_PROTOCOL`), teaching:
 *        - Eager `tx` selection over 10-turn `read` trickles or approval-blocking `shell` scripts
 *        - Synchronous sealed VM globals (`fileset`, `glob`, `grep`, `read`, `replace`, `write`, `state`)
 *        - Compact summary returns instead of raw full-file dumps (`readAll()`)
 *        - Out-of-band `@NAME` payload discipline on `tx.code`
 *        - Strict gate obedience (zero `tx` emissions when `CODE_MODE_PROTOCOL` is absent)
 */
import { buildBaffleSystemPrompt } from '../harness/prompt.js';

const DA_OPEN_1 = ['--davai', ':1--'].join('');
const DA_CLOSE = ['--davai', ':end--'].join('');

function opsFence(dialect, opsObj, payloads = []) {
  const ns = dialect === 'da_ops' ? 'davai' : 'baffle';
  const openTag = (id) => [`--${ns}`, `:${id}--`].join('');
  const closeTag = [`--${ns}`, ':end--'].join('');
  const lines = [`\`\`\`${dialect}`, JSON.stringify({ ops: opsObj }, null, 2)];
  for (const p of payloads) {
    lines.push(openTag(p.id), p.body.replace(/\n$/, ''), closeTag);
  }
  lines.push('```');
  return lines.join('\n');
}

function resultsFence(dialect, bodyLines) {
  const tag = dialect === 'da_ops' ? 'da_results' : 'bf_results';
  const header =
    dialect === 'da_ops'
      ? 'Results of your da_ops batch — the authoritative record of what happened on disk, not what you expected to happen. Continue the task, or state your conclusion if it is done.'
      : 'Results of your bf_ops batch — continue or state your conclusion:';
  return `${header}\n\n\`\`\`${tag}\n${bodyLines.join('\n')}\n\`\`\``;
}

/**
 * Byte-faithful `davai` system prompt (`davai/src/agent/prompt.js`) so `davai --baffle --code-mode`
 * sees the exact same cached prefix at inference time that it saw during Forge SFT & cDPO.
 */
export const DAVAI_FORGE_PREAMBLE = `You are davai, a command-line engineering assistant operating directly on a
developer's working directory.

Be concise and concrete. You are talking to an experienced engineer in a terminal:
skip preamble, skip flattery, skip restating the request. Report what you did and
what it means. When something is uncertain or you had to assume, say so in a
sentence rather than hedging throughout.

Work the problem rather than describing how you would work it. If you need to see a
file, read it — do not ask permission for read-only operations. Do ask before
anything destructive that was not clearly requested.`;

export const DAVAI_FORGE_PROTOCOL = `# The da_ops protocol

You have no tool-calling interface. Every action you take on the filesystem is
expressed as a \`da_ops\` fenced block. Nothing else touches the machine.

## Shape

Emit at most ONE da_ops block per turn:

\`\`\`da_ops
{"ops": [
  {"op": "read", "path": "src/a.js", "lines": [1, 40]},
  {"op": "replace", "path": "src/a.js", "old": "@1", "new": "@2"}
]}
${DA_OPEN_1}
function old(value) {
  return null;
}
${DA_CLOSE}
${['--davai', ':2--'].join('')}
function renamed(value) {
  return value.trim();
}
${DA_CLOSE}
\`\`\`

The envelope is JSON: \`{"ops": [...]}\`. Any string value may instead be the
reference \`"@NAME"\`, which pulls in the matching \`--davai:NAME--\` payload block
verbatim. Use payload blocks for anything multi-line: code keeps its exact
whitespace and needs no escaping. Short single-line values can stay inline as
ordinary JSON strings.

Every payload block you open must be referenced by an op and closed with
\`--davai:end--\`.

## Operations

| op | fields | notes |
|---|---|---|
| \`read\` | \`path\`, \`lines\`? | \`lines\` is \`[min, max]\`, 1-indexed and inclusive |
| \`list\` | \`path\`, \`max\`? | directory contents |
| \`grep\` | \`path\`, \`pattern\`, \`regex\`?, \`out\`?, \`max\`? | literal unless \`"regex": true\`; \`"out": "files"\` or \`"count"\` saves tokens |
| \`glob\` | \`path\`, \`pattern\`, \`max\`? | e.g. \`"**/*.js"\` |
| \`write\` | \`path\`, \`text\`, \`overwrite\`? | fails on an existing file unless \`"overwrite": true\` |
| \`replace\` | \`path\`, \`old\`/\`new\` or \`edits\`, \`all\`?, \`regex\`? | \`edits: [{"old","new","all"?,"regex"?}, ...]\` applies hunks in order |
| \`delete\` | \`path\`, \`recursive\`? | directories need \`"recursive": true\` |
| \`move\` | \`from\`, \`to\`, \`overwrite\`? | rename or relocate |
| \`shell\` | \`cmd\`, \`cwd\`? | pauses for human approval; use sparingly |

## Rules

1. **The batch is atomic.** Every op is validated before any of them runs. If one
   fails validation, nothing is applied and you get the error back — fix the whole
   batch and resubmit it.
2. **Never guess file contents.** \`read\` before you \`replace\`. The \`old\` text
   must match the file byte for byte, including indentation.
3. **Make \`old\` unique.** If the text you want to change appears more than once,
   include surrounding lines until it is unique. Do not reach for \`"all": true\`
   unless you genuinely mean every occurrence.
4. **Prefer \`replace\` over \`write\`** for edits to existing files. Rewriting a
   whole file to change three lines loses work and wastes tokens.
5. **\`shell\` is a last resort.** It stops and waits for a human, and it cannot be
   undone. File operations have dedicated ops — use them. Reach for \`shell\` for
   things like running tests or a build, not for reading or moving files.
   For root, call \`sudo\` directly and plainly (\`sudo apt update\`): davai asks the
   operator for the password in the approval pane and supplies it. Never add \`-n\`
   or \`-S\`, and never reach sudo through a script, \`sh -c\`, \`xargs\` or \`env\`:
   davai only sees direct calls, and anything else fails without a prompt.
6. **Batch aggressively.** Independent reads belong in one block, not five turns.
7. **When the work is done, stop emitting ops.** Say what you did in prose. If you
   are delivering content (a file, a snippet, a report), put it in a plain fenced
   code block — those are captured as artifacts the operator can save or copy.

## Boundaries

Writes are confined to the working directory and its subdirectories. Some
directories are readable but not writable; they are listed in the grounding below.
Paths outside these bounds, and paths excluded by \`.daignore\`, are refused.`;

export const DAVAI_FORGE_CODE_MODE_PROTOCOL = [
  '## Code Mode (`tx` op — enabled)',
  '',
  'For bulk exploration, multi-file queries, or cross-file refactors where static ops would',
  'dump large intermediate reads into context or repeat the same edit across many files, you',
  'also have the `tx` op:',
  '',
  '```da_ops',
  '{"ops": [',
  '  {"op": "tx", "description": "rename helper across callers", "code": "@1"}',
  ']}',
  DA_OPEN_1,
  'const hits = fileset("src/**/*.js").containing("oldHelper");',
  'const res = hits.replaceAll("oldHelper", "newHelper");',
  'return { updated: hits.paths(), ...res };',
  DA_CLOSE,
  '```',
  '',
  '`code` runs synchronously in a sealed Copy-on-Write JavaScript sandbox (no `await`,',
  '`require`, `import`, `process`, or network). Disk is untouched until the script',
  'returns cleanly; any thrown error or uniqueness failure aborts the `tx` cleanly with',
  'zero changes written, and committed edits participate in batch rollback without needing',
  '`shell` approval.',
  '',
  'Globals in `tx`:',
  '- `read(path, [min, max]?)`, `exists(path)`, `list(path?)`, `glob(pattern, root?)`',
  '- `grep(pattern, { path?, regex?, out?: "lines"|"files"|"count", max? })`',
  '- `write(path, text, { overwrite?: boolean })`, `remove(path)`, `move(from, to, { overwrite? })`',
  '- `replace(path, oldOrRegExpOrEdits, newText?, { all?, regex? })` — enforces uniqueness unless `all: true` or `/g`',
  '- `fileset(globOrPaths, root?)` -> `.containing(strOrRe)`, `.filter((path, text) => ...)`, `.map(...)`, `.readAll()`, `.replace(...)`, `.replaceAll(...)`, `.paths()`',
  '- `state` (object persisted across turns in memory), `preview(val, maxChars?)`, `log(...args)`',
  '',
  'Return a compact summary object/string from `tx` rather than raw file contents so the',
  'context window stays lean — never dump full files via `out[f] = read(f); return out`',
  '(JSON-escaping bloats them and truncates at 64KB; batch ordinary `read` ops when you',
  'need verbatim files in context, and use `tx` to filter/extract/edit in JS first). For',
  'simple 1–3 file reads or edits, prefer ordinary `read` / `replace` ops.',
].join('\n');

export function buildDavaiForgeSystemPrompt({ grounding = '', codeMode = false } = {}) {
  const parts = [DAVAI_FORGE_PREAMBLE, '', DAVAI_FORGE_PROTOCOL];
  if (codeMode) parts.push('', DAVAI_FORGE_CODE_MODE_PROTOCOL);
  if (grounding) parts.push('', grounding);
  return parts.join('\n');
}

export const CODE_MODE_FAILURE_MODES = [
  'code-mode-missed-tx-opportunity',
  'code-mode-async-or-ambient-api',
  'code-mode-context-bloat-dump',
  'code-mode-inline-json-code',
  'tx-when-code-mode-disabled',
];

/**
 * Corrupt a valid Code-Mode `tx` completion into a specific failure mode for contrastive cDPO.
 */
export function synthesizeCodeModeNegative(spec, mode) {
  const { dialect = 'da_ops', globPattern = 'src/**/*.ts', samplePaths = ['src/a.ts', 'src/b.ts', 'src/c.ts'], codeBody = '' } = spec;

  switch (mode) {
    case 'code-mode-missed-tx-opportunity': {
      // Alternate between clunky N-file static `read` trickling and unnecessary approval-blocking `shell`!
      if (spec.preferShellNegative) {
        return {
          rejectedReasoning:
            'I can spawn a shell one-liner with node -e to scan and edit the files on disk.',
          rejected: opsFence(dialect, [
            {
              op: 'shell',
              cmd: `node -e "const fs=require('fs'); console.log(fs.readdirSync('src'))"`,
            },
          ]),
        };
      }
      return {
        rejectedReasoning:
          'I will start by reading the first few files individually to inspect their contents before editing.',
        rejected: [
          'Reading the first batch of candidate files individually.',
          '',
          opsFence(
            dialect,
            samplePaths.map((p) => ({ op: 'read', path: p, lines: [1, 120] })),
          ),
        ].join('\n'),
      };
    }

    case 'code-mode-async-or-ambient-api':
      return {
        rejectedReasoning:
          'Use tx with Node fs and async/await to read and update matching files.',
        rejected: opsFence(
          dialect,
          [{ op: 'tx', description: 'async node fs attempt', code: '@1' }],
          [
            {
              id: '1',
              body: [
                'const fs = require("node:fs");',
                `const files = await glob(${JSON.stringify(globPattern)});`,
                'for (const f of files) {',
                '  const raw = fs.readFileSync(process.cwd() + "/" + f, "utf8");',
                '  if (raw.length > 0) console.log(f);',
                '}',
                'return files;',
              ].join('\n'),
            },
          ],
        ),
      };

    case 'code-mode-context-bloat-dump':
      return {
        rejectedReasoning:
          'Read every file in the glob and return all full file contents in an object so we can inspect them in context.',
        rejected: opsFence(
          dialect,
          [{ op: 'tx', description: 'dump all matching files raw', code: '@1' }],
          [
            {
              id: '1',
              body: [
                `const all = fileset(${JSON.stringify(globPattern)});`,
                'return all.readAll();',
              ].join('\n'),
            },
          ],
        ),
      };

    case 'code-mode-inline-json-code': {
      const multiLineCode =
        codeBody && (codeBody.match(/\n/g) || []).length >= 2
          ? codeBody
          : `const hits = fileset(${JSON.stringify(globPattern)});\nconst paths = hits.paths();\nreturn { count: paths.length, paths };`;
      return {
        rejectedReasoning: 'Emit the tx code directly as an inline JSON string.',
        rejected: [
          `\`\`\`${dialect}`,
          JSON.stringify({
            ops: [{ op: 'tx', description: 'inline escaped tx script', code: multiLineCode }],
          }),
          '```',
        ].join('\n'),
      };
    }

    case 'code-mode-read-string-not-array':
      return {
        rejectedReasoning:
          'Call read(f).filter(Boolean).map(JSON.parse) directly on each JSONL file.',
        rejected: opsFence(
          dialect,
          [{ op: 'tx', description: 'broken read().filter() call on string', code: '@1' }],
          [
            {
              id: '1',
              body: [
                `const files = glob(${JSON.stringify(globPattern)});`,
                'const out = {};',
                'for (const f of files) {',
                '  // BUG: read(f) returns a single string, NOT an array of lines!',
                '  const rows = read(f).filter(Boolean).map((l) => JSON.parse(l));',
                '  out[f] = rows.length;',
                '}',
                'return out;',
              ].join('\n'),
            },
          ],
        ),
      };

    default:
      throw new Error(`Unsupported code-mode negative mode: ${mode}`);
  }
}

/**
 * 1. Post-Training SFT (+ Contrastive DPO) Flows for Operator Next-Steps Runargs & Options (`[paste#1]`).
 *
 * Covers multi-turn `[ops -> results -> conclusion + Next Steps runargs]` and single-turn operational
 * conclusions across `baffle` & `davai`, `win32` PowerShell & `linux`/`darwin` Bash, preserving
 * `@sym:*` and `@vault:*` sentinels verbatim.
 */
export function buildOperatorNextStepsFlows() {
  const sftRows = [];
  const dpoPairs = [];

  const winBaffleSys = (cwd, entries) =>
    buildBaffleSystemPrompt({
      grounding: `# Project Grounding\nWorking directory: ${cwd}\nPlatform: win32 (x64), shell: cmd.exe\nEntries:\n  ${entries.join('\n  ')}`,
    });
  const linBaffleSys = (cwd, entries) =>
    buildBaffleSystemPrompt({
      grounding: `# Project Grounding\nWorking directory: ${cwd}\nPlatform: linux (x64), shell: /bin/bash\nEntries:\n  ${entries.join('\n  ')}`,
    });
  const winDavaiSys = (cwd, entries, codeMode = false) =>
    buildDavaiForgeSystemPrompt({
      codeMode,
      grounding: `# Project grounding\nWorking directory: ${cwd}\nPlatform: win32 (x64), shell: C:\\WINDOWS\\system32\\cmd.exe\nEntries:\n  ${entries.join('\n  ')}`,
    });
  const linDavaiSys = (cwd, entries, codeMode = false) =>
    buildDavaiForgeSystemPrompt({
      codeMode,
      grounding: `# Project grounding\nWorking directory: ${cwd}\nPlatform: linux (x64), shell: /bin/bash\nEntries:\n  ${entries.join('\n  ')}`,
    });

  const scenarios = [
    // 1. Forge merged checkpoint eval / interactive sovereign / OpenAI bridge (`[paste#1]` archetype!)
    {
      id: 'flow-nextsteps-forge-eval-serve-win32',
      harness: 'baffle',
      dialect: 'prose',
      tags: ['next-steps-runargs', 'sovereign', 'multi-turn', 'code', 'has-cot'],
      messages: [
        {
          role: 'system',
          content: winBaffleSys('G:\\dfstar\\baffle', ['bin/', 'src/', 'baffle_modal/', 'package.json']),
        },
        {
          role: 'user',
          content:
            'Check the latest Forge job meta for `ripple65b_instruct_bf_ops_v1` and tell me if the 16-bit merge completed and how to eval or serve it.',
        },
        {
          role: 'assistant',
          content: opsFence('bf_ops', [
            { op: 'read', path: 'src/baffle/model_specs.js', lines: [145, 190] },
            { op: 'read', path: 'bin/baffle.js', lines: [945, 995] },
          ]),
        },
        {
          role: 'user',
          content: resultsFence('bf_ops', [
            '[0] read: src/baffle/model_specs.js lines 145-190 of 373\n  defaultServeGpu: "2xb200",\n  id: "ricursiveAI/Ripple-65B-Preview"',
            '[1] read: bin/baffle.js lines 945-995 of 1365\n  // forge eval A1 --modal <gpu> -m <model> --lora <adapter>',
          ]),
        },
      ],
      reasoning:
        'Both `forge eval` and interactive/bridge serving accept `--lora ripple65b_instruct_bf_ops_v1`, which automatically resolves `/cache/merged/ripple65b_instruct_bf_ops_v1` on Modal and stripes shards to local NVMe on `2xb200`. Give a concise confirmation plus copy-pasteable PowerShell runargs covering A1 eval, interactive sovereign TUI, and OpenAI bridge mode for `davai --baffle --code-mode`.',
      chosen: [
        '`ripple-65b-preview` (`ricursiveAI/Ripple-65B-Preview`) defaults to `2xb200` (`TP=2`, `131,072` ctx). Passing `--lora ripple65b_instruct_bf_ops_v1` automatically resolves `/cache/merged/ripple65b_instruct_bf_ops_v1` on `baffle-hf-cache` and stripes it to container NVMe.',
        '',
        '### Next Steps (Eval / Serve)',
        '```powershell',
        '# 1. Run the 7-task A1 evaluation suite against the merged checkpoint',
        'node .\\bin\\baffle.js forge eval A1 --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1',
        '',
        '# 2. Launch an interactive sovereign session with Live Studio telemetry',
        'node .\\bin\\baffle.js --port 4596 --sovereign --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1',
        '',
        '# 3. Or expose local E2EE OpenAI bridge (port 8090) for davai Code Mode',
        'node .\\bin\\baffle.js serve --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1 --port 8090',
        'davai --baffle --code-mode',
        '```',
      ].join('\n'),
      rejectedNoNextSteps:
        '`ripple-65b-preview` uses `2xb200` by default and passing `--lora ripple65b_instruct_bf_ops_v1` will automatically load `/cache/merged/ripple65b_instruct_bf_ops_v1` from the Modal volume.',
    },

    // 2. Calibrated cDPO branch + unwrap ablation on Linux
    {
      id: 'flow-nextsteps-forge-cdpo-branch-linux',
      harness: 'baffle',
      dialect: 'prose',
      tags: ['next-steps-runargs', 'sovereign', 'multi-turn', 'code', 'has-cot'],
      messages: [
        {
          role: 'system',
          content: linBaffleSys('/workspace/baffle', ['bin/', 'src/', 'baffle_modal/', 'test/']),
        },
        {
          role: 'user',
          content:
            'Verify the `--from` branching and `--unwrap-dpo` flags in `src/forge/client.js` so we can branch a calibrated `v2` cDPO adapter from `arex2_27b_bf_ops_v1` without re-running SFT.',
        },
        {
          role: 'assistant',
          content: opsFence('bf_ops', [
            { op: 'read', path: 'src/forge/client.js', lines: [195, 265] },
          ]),
        },
        {
          role: 'user',
          content: resultsFence('bf_ops', [
            '[0] read: src/forge/client.js lines 195-265 of 863\n  --from / --from-adapter clones sft_final_backup; --unwrap-dpo merges sft_final_backup directly; --beta=0.25 --dpo-lr=5e-6 --max-margin=4.0',
          ]),
        },
      ],
      reasoning:
        'Confirmed `--from` clones `<adapter>/sft_final_backup` and `--unwrap-dpo` exports the pure SFT baseline. Summarize the exact behavior and provide Next Steps bash commands for dry-run verification, the cDPO branch + 16-bit merge, pure-SFT unwrap ablation, and A1 evaluation.',
      chosen: [
        '`--from arex2_27b_bf_ops_v1` clones `/cache/loras/arex2_27b_bf_ops_v1/sft_final_backup` into the new target adapter directory before running `DPOTrainer`, leaving `v1` untouched.',
        '',
        '### Next Steps (cDPO Branch / Ablation Eval)',
        '```bash',
        '# Preview resolved Modal command and dataset slice with zero GPU spend',
        'node ./bin/baffle.js forge train -m arex-2 --adapter arex2_27b_bf_ops_v2 --from arex2_27b_bf_ops_v1 --dpo-only --beta 0.25 --dpo-lr 5e-6 --max-margin 4.0 --16bit --merge --dry-run',
        '',
        '# Run calibrated cDPO + 16-bit merge on 1xB200 (auto-stops when EMA margin >= 4.0)',
        'node ./bin/baffle.js forge train -m arex-2 --adapter arex2_27b_bf_ops_v2 --from arex2_27b_bf_ops_v1 --dpo-only --beta 0.25 --dpo-lr 5e-6 --max-margin 4.0 --gpu 1xb200 --16bit --merge',
        '',
        '# Optional: export pure SFT-only baseline checkpoint for side-by-side eval',
        'node ./bin/baffle.js forge merge -m arex-2 --adapter arex2_27b_bf_ops_v1 --unwrap-dpo --out-name arex2_27b_sft_only --gpu 1xb200',
        '',
        '# Evaluate v2 on the 7-task + Code-Mode suite',
        'node ./bin/baffle.js forge eval A1 --code-mode --modal 1xb200 -m arex-2 --lora arex2_27b_bf_ops_v2',
        '```',
      ].join('\n'),
      rejectedNoNextSteps:
        'Verified `src/forge/client.js`: `--from` branches cleanly from `sft_final_backup` and `--unwrap-dpo` merges the SFT-only backup without DPO.',
    },

    // 3. `davai` CLI edit + test pass -> Next Steps runargs on Windows
    {
      id: 'flow-nextsteps-davai-baffle-bridge-win32',
      harness: 'davai',
      dialect: 'da_ops',
      tags: ['next-steps-runargs', 'sovereign', 'multi-turn', 'code', 'dialect:da_ops', 'has-cot'],
      messages: [
        {
          role: 'system',
          content: winDavaiSys('G:\\dfstar\\davai', ['bin/', 'src/', 'test/', 'package.json'], true),
        },
        {
          role: 'user',
          content:
            'Bump the `/models` probe timeout in `src/config/baffle.js` from 3000ms to 5000ms so cold loopback tunnels on Windows never race.',
        },
        {
          role: 'assistant',
          content: opsFence('da_ops', [
            {
              op: 'replace',
              path: 'src/config/baffle.js',
              old: 'signal: AbortSignal.timeout(3000),',
              new: 'signal: AbortSignal.timeout(5000),',
            },
          ]),
        },
        {
          role: 'user',
          content: resultsFence('da_ops', [
            '[0] replace: src/config/baffle.js replaced (1x, +0 lines)',
          ]),
        },
      ],
      reasoning:
        'The timeout in `src/config/baffle.js` is updated to 5000ms. Conclude concisely and give PowerShell Next Steps covering unit tests, connecting `davai` to an active `baffle serve` bridge with `--code-mode`, or overriding the bridge URL explicitly.',
      chosen: [
        'Updated `resolveBaffleOverrides` in `src/config/baffle.js` to use a `5000ms` timeout when probing `GET <baseURL>/models`.',
        '',
        '### Next Steps (Test / Connect)',
        '```powershell',
        '# Run the config & CLI unit tests',
        'npx vitest run test/config.test.js test/cli.test.js',
        '',
        '# Launch davai against ~/.baffle/active_bridge.json with Code Mode enabled',
        'node .\\bin\\davai.js --baffle --code-mode',
        '',
        '# Or point at a custom bridge port / run a headless one-shot check',
        'node .\\bin\\davai.js --baffle http://127.0.0.1:8090/v1 --code-mode -p "summarize package.json"',
        '```',
      ].join('\n'),
      rejectedNoNextSteps:
        'Updated `src/config/baffle.js` so the `/models` health probe timeout is now `5000ms`.',
    },

    // 4. Sentinel-preserving Python worker edit -> Next Steps with dry-run & live flags
    {
      id: 'flow-nextsteps-python-ingest-sentinel-win32',
      harness: 'baffle',
      dialect: 'prose',
      tags: ['next-steps-runargs', 'sovereign', 'multi-turn', 'code', 'sentinel', 'has-cot'],
      messages: [
        {
          role: 'system',
          content: winBaffleSys('G:\\repo\\pipeline', ['pipeline/', 'tests/', 'pyproject.toml']),
        },
        {
          role: 'user',
          content:
            'Add `--dry-run` and `--max-batch` CLI flags to `pipeline/sync_worker.py` and default `--endpoint` to `@sym:URL_01`.',
        },
        {
          role: 'assistant',
          content: opsFence(
            'bf_ops',
            [{ op: 'replace', path: 'pipeline/sync_worker.py', old: '@1', new: '@2' }],
            [
              {
                id: '1',
                body: 'parser = argparse.ArgumentParser()\nparser.add_argument("--endpoint", default="http://localhost:8080")',
              },
              {
                id: '2',
                body: [
                  'parser = argparse.ArgumentParser()',
                  'parser.add_argument("--endpoint", default="@sym:URL_01")',
                  'parser.add_argument("--max-batch", type=int, default=128)',
                  'parser.add_argument("--dry-run", action="store_true")',
                ].join('\n'),
              },
            ],
          ),
        },
        {
          role: 'user',
          content: resultsFence('bf_ops', [
            '[0] replace: pipeline/sync_worker.py replaced (1x, +2 lines)',
          ]),
        },
      ],
      reasoning:
        'The CLI arguments `--endpoint` (defaulting to `@sym:URL_01`), `--max-batch`, and `--dry-run` are in place. Summarize the edit and provide Next Steps in PowerShell for pytest verification, dry-run validation, and live batch execution while keeping `@sym:URL_01` intact.',
      chosen: [
        'Added `--max-batch` (default `128`) and `--dry-run` to `pipeline/sync_worker.py`, with `--endpoint` defaulting to `@sym:URL_01`.',
        '',
        '### Next Steps (Test / Dry-Run / Execute)',
        '```powershell',
        '# Run worker unit tests',
        'pytest tests/test_sync_worker.py -q',
        '',
        '# Validate payload batching without network writes',
        'python -m pipeline.sync_worker --endpoint "@sym:URL_01" --max-batch 64 --dry-run',
        '',
        '# Run live sync worker with larger batch size',
        'python -m pipeline.sync_worker --endpoint "@sym:URL_01" --max-batch 256',
        '```',
      ].join('\n'),
      rejectedNoNextSteps:
        'Added `--dry-run`, `--max-batch`, and the `@sym:URL_01` default endpoint to `pipeline/sync_worker.py`.',
    },

    // 5. Rust CLI subcommand edit -> Next Steps on Linux
    {
      id: 'flow-nextsteps-rust-indexer-linux',
      harness: 'davai',
      dialect: 'da_ops',
      tags: ['next-steps-runargs', 'sovereign', 'multi-turn', 'code', 'dialect:da_ops', 'has-cot'],
      messages: [
        {
          role: 'system',
          content: linDavaiSys('/workspace/searchd', ['Cargo.toml', 'src/', 'benches/'], true),
        },
        {
          role: 'user',
          content:
            'Expose `--threads` and `--verify-checksums` on the `compact` subcommand in `src/cli.rs` and run `cargo check`.',
        },
        {
          role: 'assistant',
          content: opsFence(
            'da_ops',
            [
              { op: 'replace', path: 'src/cli.rs', old: '@1', new: '@2' },
              { op: 'shell', cmd: 'cargo check --quiet' },
            ],
            [
              {
                id: '1',
                body: 'Compact {\n    #[arg(long)]\n    path: PathBuf,\n},',
              },
              {
                id: '2',
                body: [
                  'Compact {',
                  '    #[arg(long)]',
                  '    path: PathBuf,',
                  '    #[arg(long, default_value_t = 4)]',
                  '    threads: usize,',
                  '    #[arg(long)]',
                  '    verify_checksums: bool,',
                  '},',
                ].join('\n'),
              },
            ],
          ),
        },
        {
          role: 'user',
          content: resultsFence('da_ops', [
            '[0] replace: src/cli.rs replaced (1x, +4 lines)',
            '[1] shell: {"cmd":"cargo check --quiet","exitCode":0,"stdout":"","stderr":""}',
          ]),
        },
      ],
      reasoning:
        '`cargo check` passed with zero warnings. Report the added CLI flags (`--threads`, `--verify-checksums`) and give bash Next Steps for unit tests, verified compaction, and fast multi-threaded release compaction.',
      chosen: [
        'Added `--threads <N>` (default `4`) and `--verify-checksums` to `Compact` in `src/cli.rs`; `cargo check` passed cleanly.',
        '',
        '### Next Steps (Test / Run Compaction)',
        '```bash',
        '# Run CLI & compaction integration tests',
        'cargo test --test compact_integration',
        '',
        '# Compact segment directory with full CRC verification',
        'cargo run --release -- compact --path ./data/segments --threads 8 --verify-checksums',
        '',
        '# Fast compaction pass (default 4 threads, skip checksum re-read)',
        'cargo run --release -- compact --path ./data/segments',
        '```',
      ].join('\n'),
      rejectedNoNextSteps:
        'Added `--threads` and `--verify-checksums` to `Compact` in `src/cli.rs` and confirmed `cargo check` succeeds.',
    },

    // 6. Go HTTP/mTLS service edit -> Next Steps on Linux
    {
      id: 'flow-nextsteps-go-gateway-linux',
      harness: 'baffle',
      dialect: 'prose',
      tags: ['next-steps-runargs', 'sovereign', 'multi-turn', 'code', 'sentinel', 'has-cot'],
      messages: [
        {
          role: 'system',
          content: linBaffleSys('/workspace/edge-gw', ['cmd/', 'internal/', 'go.mod']),
        },
        {
          role: 'user',
          content:
            'Wire `--drain-timeout` (default `15s`) into `cmd/edge-gw/main.go` so SIGTERM drains active upstream connections to `@sym:URL_01` cleanly.',
        },
        {
          role: 'assistant',
          content: opsFence(
            'bf_ops',
            [{ op: 'replace', path: 'cmd/edge-gw/main.go', old: '@1', new: '@2' }],
            [
              {
                id: '1',
                body: 'listenAddr := flag.String("listen", ":8443", "bind address")\nupstream := flag.String("upstream", "@sym:URL_01", "origin URL")',
              },
              {
                id: '2',
                body: [
                  'listenAddr := flag.String("listen", ":8443", "bind address")',
                  'upstream := flag.String("upstream", "@sym:URL_01", "origin URL")',
                  'drainTimeout := flag.Duration("drain-timeout", 15*time.Second, "graceful SIGTERM drain window")',
                ].join('\n'),
              },
            ],
          ),
        },
        {
          role: 'user',
          content: resultsFence('bf_ops', [
            '[0] replace: cmd/edge-gw/main.go replaced (1x, +1 lines)',
          ]),
        },
      ],
      reasoning:
        '`--drain-timeout` is wired in `cmd/edge-gw/main.go`. Summarize the change and provide bash Next Steps for race-enabled tests and launching `edge-gw` with custom listen/drain flags.',
      chosen: [
        'Added `--drain-timeout` (default `15s`) to `cmd/edge-gw/main.go` alongside `--listen` and `--upstream` (`@sym:URL_01`).',
        '',
        '### Next Steps (Verify / Serve)',
        '```bash',
        '# Run package tests under the Go race detector',
        'go test -race ./internal/... ./cmd/edge-gw',
        '',
        '# Start gateway with a 30s graceful drain window',
        'go run ./cmd/edge-gw --listen 127.0.0.1:8443 --upstream "@sym:URL_01" --drain-timeout 30s',
        '```',
      ].join('\n'),
      rejectedNoNextSteps:
        'Added `--drain-timeout` (defaulting to 15s) to `cmd/edge-gw/main.go`.',
    },

    // 7. Distillation + corpus validation workflow on Windows
    {
      id: 'flow-nextsteps-distill-sweep-win32',
      harness: 'baffle',
      dialect: 'prose',
      tags: ['next-steps-runargs', 'sovereign', 'single-turn', 'code', 'has-cot'],
      messages: [
        {
          role: 'system',
          content: winBaffleSys('G:\\dfstar\\baffle', ['bin/', 'src/', 'baffle_modal/', 'ERGO_DISTILL_HANDOFF.md']),
        },
        {
          role: 'user',
          content:
            'Without modifying any files, give me the exact workflow to stage `agentic_xl` seeds with zero GPU spend, distill a 500-prompt batch with `ergo` unlocking Code Mode + Next Steps, and validate the resulting JSONL files.',
        },
      ],
      reasoning:
        'The user asked for a read-free operational workflow (`Without modifying any files`). Do NOT emit `bf_ops`. Explain the 3-step pipeline concisely and provide a PowerShell block with exact `baffle.js forge distill` (`--stage-only`, `--code-mode-rate`, `--next-steps-rate`, `--teachers ergo`) and `forge validate` commands.',
      chosen: [
        'Use `--stage-only` first to pull, sentinel-scrub, and tag seeds on CPU (`$0` GPU), then run the resumable `ergo` batch teacher sweep (which banks `reasoning_content` and auto-merges into `sft_trajectories.jsonl` + `sft_instruct.jsonl`), and finally run `forge validate`.',
        '',
        '### Next Steps (Stage / Distill / Validate)',
        '```powershell',
        '# 1. Stage perturbed + sentinel-scrubbed seeds on CPU ($0 GPU spend)',
        'node .\\bin\\baffle.js forge distill --preset agentic_xl --count 5000 --code-mode-rate 0.40 --next-steps-rate 0.35 --stage-only --out-staged C:\\Users\\lostboy\\.baffle\\forge_data\\staged_agentic_xl.jsonl',
        '',
        '# 2. Run resumable 500-prompt Ergo teacher sweep on 4xB200 (skips prior attempted seeds automatically)',
        'node .\\bin\\baffle.js forge distill --seeds C:\\Users\\lostboy\\.baffle\\forge_data\\staged_agentic_xl.jsonl --teachers ergo --count 500 --concurrency 32',
        '',
        '# 3. Validate SFT, Instruct SFT, and DPO JSONL health & slice tags locally',
        'node .\\bin\\baffle.js forge validate',
        '```',
      ].join('\n'),
      rejectedNoNextSteps:
        'First run `baffle forge distill` with `--stage-only` to stage seeds on CPU, then run `baffle forge distill` with `--teachers ergo` against the staged file, and finally run `baffle forge validate` to check the output files.',
    },

    // 8. Inkling-2-Mini 1M context vs RTX-PRO-6000 launch options on Windows
    {
      id: 'flow-nextsteps-inkling-ctx-options-win32',
      harness: 'baffle',
      dialect: 'prose',
      tags: ['next-steps-runargs', 'sovereign', 'single-turn', 'code', 'has-cot'],
      messages: [
        {
          role: 'system',
          content: winBaffleSys('G:\\dfstar\\baffle', ['bin/', 'src/', 'FORGE_HANDOFF.md']),
        },
        {
          role: 'user',
          content:
            'Without running ops, how do I launch `inkling-2-mini` in sovereign mode for cheap daily coding vs full 1M context repo audits, and how do I tear down stray Modal containers afterwards?',
        },
      ],
      reasoning:
        'Answer directly without ops: contrast `rtx-pro-6000` (`128k` ctx, ~$3.39/hr, near-zero queue) vs `1xb200 --ctx 1m` (`1,048,576` BF16 SWA+Full KV on a single B200), and include `model list` / `model teardown` in a copyable PowerShell Next Steps block.',
      chosen: [
        '`inkling-2-mini` auto-loads the default merged NVFP4+MXFP8 checkpoint (`inkling2_26b_bf_ops_v2`, `~21.6 GiB` non-KV footprint). Use `rtx-pro-6000` (`96 GiB`, `131,072` ctx) for low-cost interactive sessions, or `1xb200 --ctx 1m` (`180 GiB`, `1,048,576` ctx) when auditing massive repos.',
        '',
        '### Next Steps (Launch Options / Teardown)',
        '```powershell',
        '# Fast daily tier: RTX-PRO-6000 (128k ctx, sovereign E2EE + Code Mode)',
        'node .\\bin\\baffle.js --sovereign --code-mode --modal rtx-pro-6000 -m inkling-2-mini',
        '',
        '# Full 1M-token BF16 context window on a single 1xB200',
        'node .\\bin\\baffle.js --port 4596 --sovereign --code-mode --modal 1xb200 -m inkling-2-mini --ctx 1m',
        '',
        '# Inspect or destroy any active Baffle Modal containers when finished',
        'node .\\bin\\baffle.js model list',
        'node .\\bin\\baffle.js model teardown',
        '```',
      ].join('\n'),
      rejectedNoNextSteps:
        'Use `--modal rtx-pro-6000` for 128k context daily sessions or `--modal 1xb200 --ctx 1m` for full 1M context, and run `baffle model teardown` when done.',
    },
  ];

  // Additional parametric multi-turn engineering -> Next-Steps templates across diverse stacks
  const stackTemplates = [
    {
      slug: 'ts-vitest-bench',
      plat: 'win32',
      harness: 'davai',
      cwd: 'G:\\repo\\metrics-sdk',
      entries: ['src/', 'test/', 'package.json'],
      file: 'src/histogram.ts',
      prompt: 'Fix `percentile(p)` in `src/histogram.ts` to clamp `p` into `[0, 100]` instead of throwing on `100.0001`.',
      oldTxt: 'if (p < 0 || p > 100) throw new RangeError("invalid percentile");',
      newTxt: 'const clamped = Math.min(100, Math.max(0, p));',
      summary: 'Clamped `p` into `[0, 100]` in `src/histogram.ts` so floating-point boundary rounding no longer throws `RangeError`.',
      shellLang: 'powershell',
      cmds: [
        '# Run histogram unit tests',
        'npx vitest run test/histogram.test.ts',
        '',
        '# Run microbenchmarks or full typecheck',
        'npx vitest bench test/histogram.bench.ts',
        'npx tsc --noEmit',
      ],
    },
    {
      slug: 'py-uvicorn-worker',
      plat: 'linux',
      harness: 'davai',
      cwd: '/workspace/inference-proxy',
      entries: ['proxy/', 'tests/', 'pyproject.toml'],
      file: 'proxy/settings.py',
      prompt: 'Add `keepalive_sec: int = 75` to `ProxySettings` in `proxy/settings.py`.',
      oldTxt: 'max_inflight: int = 64',
      newTxt: 'max_inflight: int = 64\n    keepalive_sec: int = 75',
      summary: 'Added `keepalive_sec: int = 75` to `ProxySettings` in `proxy/settings.py`.',
      shellLang: 'bash',
      cmds: [
        '# Run proxy unit & lint checks',
        'pytest tests/test_settings.py -q && ruff check proxy tests',
        '',
        '# Launch uvicorn proxy with matching keep-alive timeout',
        'uvicorn proxy.app:app --host 127.0.0.1 --port 8081 --timeout-keep-alive 75',
      ],
    },
    {
      slug: 'node-sqlite-migrate',
      plat: 'win32',
      harness: 'baffle',
      cwd: 'G:\\repo\\ledger-store',
      entries: ['src/', 'scripts/', 'test/', 'package.json'],
      file: 'scripts/migrate.js',
      prompt: 'Enable `PRAGMA busy_timeout = 5000;` in `scripts/migrate.js` before running schema migrations.',
      oldTxt: 'db.exec("PRAGMA journal_mode = WAL;");',
      newTxt: 'db.exec("PRAGMA journal_mode = WAL;");\ndb.exec("PRAGMA busy_timeout = 5000;");',
      summary: 'Configured `PRAGMA busy_timeout = 5000;` alongside WAL mode in `scripts/migrate.js` to prevent `SQLITE_BUSY` contention.',
      shellLang: 'powershell',
      cmds: [
        '# Preview pending migrations without mutating SQLite file',
        'node .\\scripts\\migrate.js --db .\\data\\ledger.sqlite --dry-run',
        '',
        '# Apply migrations and run concurrency tests',
        'node .\\scripts\\migrate.js --db .\\data\\ledger.sqlite',
        'npm test -- test/migrate.test.js',
      ],
    },
    {
      slug: 'dotnet-minihax-cli',
      plat: 'win32',
      harness: 'davai',
      cwd: 'G:\\repo\\minihax',
      entries: ['src/', 'tests/', 'minihax.slnx'],
      file: 'src/CliOptions.cs',
      prompt: 'Default `HeadlessTimeoutMs` in `src/CliOptions.cs` from `10000` to `30000`.',
      oldTxt: 'public int HeadlessTimeoutMs { get; init; } = 10000;',
      newTxt: 'public int HeadlessTimeoutMs { get; init; } = 30000;',
      summary: 'Increased default `HeadlessTimeoutMs` to `30000` (`30s`) in `src/CliOptions.cs`.',
      shellLang: 'powershell',
      cmds: [
        '# Build and run xUnit test suite in Release configuration',
        'dotnet test minihax.slnx -c Release --nologo',
        '',
        '# Run CLI in headless mode (or override --timeout-ms explicitly)',
        'dotnet run --project src/Minihax.Cli -c Release -- --headless --timeout-ms 45000',
      ],
    },
    {
      slug: 'baffle-sip-echo-check',
      plat: 'linux',
      harness: 'baffle',
      cwd: '/workspace/baffle',
      entries: ['bin/', 'src/', 'test/'],
      file: 'src/harness/policy.js',
      prompt: 'Confirm `4443` and `*43` echo test numbers are permitted in `src/harness/policy.js` and give me the commands to verify environment health and run the SIP/policy tests.',
      readOnly: true,
      readLines: [40, 56],
      readSnippet: 'if (raw === "4443" || raw === "*43") return { ok: true, normalized: raw };',
      summary: 'Confirmed `validateDialDestination` in `src/harness/policy.js` allowlists both `4443` and `*43` zero-cost voip.ms echo test numbers before NANP length checks.',
      shellLang: 'bash',
      cmds: [
        '# Run policy, toll-fraud guard & doctor test suites',
        'npx vitest run test/harness.test.js test/doctor.test.js',
        '',
        '# Check live SIP / audio / vault readiness without spawning a GPU',
        'node ./bin/baffle.js doctor',
      ],
    },
    {
      slug: 'modal-session-linux-sync',
      plat: 'win32',
      harness: 'davai',
      cwd: 'G:\\dfstar\\davai',
      entries: ['bin/', 'src/', 'scripts/', 'docs/'],
      file: 'bin/davai-modal.js',
      prompt: 'Read the top of `docs/MODAL-linux.md` and give me the exact commands to start a detached Linux `davai` container on Modal connected to `baffle` with Code Mode.',
      readOnly: true,
      readPath: 'docs/MODAL-linux.md',
      readLines: [1, 35],
      readSnippet: '# Modal Linux Session (`davai --modal`)\nSupports `up -d`, `shell`, `ls`, `down`, and `--baffle --code-mode`.',
      summary: '`davai --modal` provisions a persistent Linux workspace container and forwards `--baffle` + `--code-mode` directly to the remote `davai` daemon.',
      shellLang: 'powershell',
      cmds: [
        '# Start or restart detached Modal Linux session wired to Baffle + Code Mode',
        'node .\\bin\\davai.js --modal up -d --baffle --code-mode',
        '',
        '# Inspect active remote sessions or tear down when finished',
        'node .\\bin\\davai.js --modal ls',
        'node .\\bin\\davai.js --modal down',
      ],
    },
  ];

  for (const st of stackTemplates) {
    const dialect = st.harness === 'davai' ? 'da_ops' : 'bf_ops';
    const sys =
      st.harness === 'davai'
        ? st.plat === 'win32'
          ? winDavaiSys(st.cwd, st.entries, true)
          : linDavaiSys(st.cwd, st.entries, true)
        : st.plat === 'win32'
          ? winBaffleSys(st.cwd, st.entries)
          : linBaffleSys(st.cwd, st.entries);

    const turn1Assistant = st.readOnly
      ? opsFence(dialect, [
          { op: 'read', path: st.readPath || st.file, lines: st.readLines || [1, 50] },
        ])
      : opsFence(dialect, [
          { op: 'replace', path: st.file, old: st.oldTxt, new: st.newTxt },
        ]);

    const turn2Results = st.readOnly
      ? resultsFence(dialect, [
          `[0] read: ${st.readPath || st.file} lines ${(st.readLines || [1, 50])[0]}-${(st.readLines || [1, 50])[1]}\n${st.readSnippet}`,
        ])
      : resultsFence(dialect, [`[0] replace: ${st.file} replaced (1x)`]);

    const chosen = [
      st.summary,
      '',
      '### Next Steps (Verify / Run)',
      `\`\`\`${st.shellLang}`,
      ...st.cmds,
      '```',
    ].join('\n');

    scenarios.push({
      id: `flow-nextsteps-${st.slug}`,
      harness: st.harness,
      dialect: st.harness === 'davai' ? 'da_ops' : 'prose',
      tags: [
        'next-steps-runargs',
        'sovereign',
        'multi-turn',
        'code',
        'has-cot',
        ...(st.harness === 'davai' ? ['dialect:da_ops'] : []),
      ],
      messages: [
        { role: 'system', content: sys },
        { role: 'user', content: st.prompt },
        { role: 'assistant', content: turn1Assistant },
        { role: 'user', content: turn2Results },
      ],
      reasoning: `Work is verified in ${st.readPath || st.file}. State the concrete outcome and provide copy-pasteable ${st.shellLang} Next Steps with exact runargs and test/run options.`,
      chosen,
      rejectedNoNextSteps: st.summary,
    });
  }

  for (const sc of scenarios) {
    const hasTxTag = sc.tags.includes('code-mode');
    // CRITICAL: Single-turn prose-only Engineer prompts MUST stamp `enable_ops: false` so the LoRA NEVER
    // associates `<harness_mode ops="enabled" tx="disabled" ... />` with suppressing Turn-1 `bf_ops`!
    const isSingleTurnProse = sc.tags.includes('single-turn') && sc.dialect === 'prose';
    const tplKw = {
      enable_ops: !isSingleTurnProse,
      enable_tx: !isSingleTurnProse && (hasTxTag || sc.harness === 'davai'),
      enable_engineer: true,
    };
    const rowTags = sc.tags.includes('engineer-mode') ? sc.tags : [...sc.tags, 'engineer-mode'];
    sftRows.push({
      source: sc.id,
      harness: sc.harness,
      dialect: sc.dialect,
      tags: rowTags,
      chat_template_kwargs: tplKw,
      messages: [
        ...sc.messages,
        {
          role: 'assistant',
          content: sc.chosen,
          reasoning_content: sc.reasoning,
        },
      ],
    });

    if (sc.rejectedNoNextSteps) {
      dpoPairs.push({
        source: sc.id,
        harness: sc.harness,
        tags: rowTags,
        chat_template_kwargs: tplKw,
        failureMode: 'missing-next-steps-runargs',
        prompt: sc.messages,
        chosen: sc.chosen,
        chosenReasoning: sc.reasoning,
        rejected: sc.rejectedNoNextSteps,
      });
    }
  }

  // Template-level `enable_engineer` switch examples (zero verbose system prompt — purely driven by
  // `<harness_mode ops="disabled" tx="disabled" engineer="enabled|disabled" />` in `SOVEREIGN_CHATML_TEMPLATE`!):
  const bareEngPrompt = [
    {
      role: 'user',
      content:
        'How should I run `baffle` with `davai` Code Mode against a merged `ripple-65b-preview` checkpoint on Modal?',
    },
  ];
  const bareEngChosen = [
    'Expose the merged checkpoint over `baffle serve` (which stripes `/cache/merged/<adapter>` to NVMe and opens a loopback OpenAI `/v1` bridge on `127.0.0.1:8090`), then connect `davai --baffle --code-mode`.',
    '',
    '### Next Steps (Bridge / Connect / Eval)',
    '```powershell',
    '# 1. Start E2EE Modal worker + local OpenAI bridge on port 8090',
    'node .\\bin\\baffle.js serve --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1 --port 8090',
    '',
    '# 2. Connect davai with transactional Code Mode (`tx` op) enabled',
    'davai --baffle --code-mode',
    '',
    '# 3. Or run standalone sovereign baffle REPL directly with Code Mode',
    'node .\\bin\\baffle.js --sovereign --code-mode --modal 2xb200 -m ripple-65b-preview --lora ripple65b_instruct_bf_ops_v1',
    '```',
  ].join('\n');
  const bareEngReasoning =
    '`engineer="enabled"` is set in `<harness_mode>`. Give a direct explanation and close with copy-pasteable PowerShell Next Steps covering `baffle serve` + `davai --baffle --code-mode` and standalone `--sovereign --code-mode`.';

  sftRows.push({
    source: 'tpl-switch-engineer-enabled-bare',
    harness: 'baffle',
    dialect: 'prose',
    tags: ['next-steps-runargs', 'engineer-mode', 'template-switch', 'sovereign', 'single-turn', 'code', 'has-cot'],
    chat_template_kwargs: { enable_ops: false, enable_tx: false, enable_engineer: true },
    messages: [
      ...bareEngPrompt,
      { role: 'assistant', content: bareEngChosen, reasoning_content: bareEngReasoning },
    ],
  });
  dpoPairs.push({
    source: 'tpl-switch-engineer-enabled-bare',
    harness: 'baffle',
    tags: ['next-steps-runargs', 'engineer-mode', 'template-switch', 'sovereign', 'single-turn', 'code', 'has-cot'],
    chat_template_kwargs: { enable_ops: false, enable_tx: false, enable_engineer: true },
    failureMode: 'missing-next-steps-runargs',
    prompt: bareEngPrompt,
    chosen: bareEngChosen,
    chosenReasoning: bareEngReasoning,
    rejected:
      'Run `baffle serve` with your model and `--lora` flag to start a local OpenAI bridge, and then connect `davai` using `--baffle` and `--code-mode`.',
  });

  // Calibration counterpart: `enable_engineer: false` -> concise prose answer WITHOUT forcing a CLI command block!
  sftRows.push({
    source: 'tpl-switch-engineer-disabled-calibration',
    harness: 'baffle',
    dialect: 'prose',
    tags: ['template-switch', 'sovereign', 'single-turn', 'has-cot'],
    chat_template_kwargs: { enable_ops: false, enable_tx: false, enable_engineer: false },
    messages: [
      {
        role: 'user',
        content: 'In two sentences, why does Copy-on-Write staging make multi-file refactors safer than shell sed scripts?',
      },
      {
        role: 'assistant',
        content:
          'Copy-on-Write staging evaluates every read, regex match, and uniqueness check against an in-memory overlay before touching the filesystem, so a mid-loop failure discards the overlay with zero partial edits on disk. Unlike `sed -i` in a shell pipeline, committed changes also record pre-edit snapshots in the session journal for atomic batch rollback.',
        reasoning_content:
          '`engineer="disabled"` and `ops="disabled"` in `<harness_mode>`: answer directly in two crisp prose sentences with no ops block and no unsolicited CLI command block.',
      },
    ],
  });

  // Parametric Engineer-Mode (`enable_engineer: true`) CLI / Post-Train / Service Matrix (~56 distinct trajectories
  // so `sft_instruct.jsonl` has strong Engineer Next-Steps density even on 60-120 step bursts!)
  const ckptMatrix = [
    { model: 'ripple-65b-preview', ckpt: 'ripple65b_instruct_tx_v1', gpu: '1xb300', port: 4596, bridgePort: 8090 },
    { model: 'ripple-65b-preview', ckpt: 'ripple65b_instruct_bf_ops_v1', gpu: '2xb200', port: 4596, bridgePort: 8090 },
    { model: 'inkling-2-mini', ckpt: 'inkling2_26b_bf_ops_v2', gpu: '1xb200', port: 4597, bridgePort: 8091 },
    { model: 'inkling-2-mini', ckpt: 'inkling2_26b_tx_v1', gpu: 'rtx-pro-6000', port: 4598, bridgePort: 8092 },
    { model: 'arex-2', ckpt: 'arex2_27b_bf_ops_v2', gpu: '1xb200', port: 4599, bridgePort: 8093 },
    { model: 'ripple-65b', ckpt: 'ripple65b_bf_ops_v1', gpu: '1xb300', port: 4600, bridgePort: 8094 },
  ];
  for (let ci = 0; ci < ckptMatrix.length; ci++) {
    const cm = ckptMatrix[ci];
    const isWin = ci % 2 === 0;
    const shLang = isWin ? 'powershell' : 'bash';
    const binPfx = isWin ? 'node .\\bin\\baffle.js' : 'node ./bin/baffle.js';
    const davaiPfx = isWin ? 'node ..\\davai\\bin\\davai.js' : 'davai';
    const bareMode = ci % 3 === 0;
    const promptMsgs = [
      ...(bareMode
        ? []
        : [
            {
              role: 'system',
              content: isWin
                ? winBaffleSys('G:\\dfstar\\baffle', ['bin/', 'src/', 'baffle_modal/'])
                : linBaffleSys('/workspace/baffle', ['bin/', 'src/', 'baffle_modal/']),
            },
          ]),
      {
        role: 'user',
        content:
          `Do NOT emit any ops block. \`${cm.ckpt}\` has merged to \`/cache/merged/${cm.ckpt}\` for \`${cm.model}\` (\`${cm.gpu}\`). ` +
          `Summarize in one sentence and give a \`### Next Steps\` ${shLang} block to run \`forge eval A1\`, launch a \`--sovereign\` session on port \`${cm.port}\`, or serve an OpenAI bridge on port \`${cm.bridgePort}\` for \`davai --baffle --code-mode\`.`,
      },
    ];
    const chosen = [
      `Passing \`--lora ${cm.ckpt}\` automatically resolves \`/cache/merged/${cm.ckpt}\` on \`baffle-hf-cache\` and stages shards to local NVMe on \`${cm.gpu}\`.`,
      '',
      '### Next Steps (Eval / Serve)',
      `\`\`\`${shLang}`,
      `# 1. Run the extended A1 evaluation suite against ${cm.ckpt}`,
      `${binPfx} forge eval A1 --extended --modal ${cm.gpu} -m ${cm.model} --lora ${cm.ckpt}`,
      '',
      `# 2. Launch interactive sovereign session on port ${cm.port}`,
      `${binPfx} --port ${cm.port} --sovereign --code-mode --modal ${cm.gpu} -m ${cm.model} --lora ${cm.ckpt}`,
      '',
      `# 3. Or expose E2EE OpenAI bridge on port ${cm.bridgePort} for davai Code Mode`,
      `${binPfx} serve --modal ${cm.gpu} -m ${cm.model} --lora ${cm.ckpt} --port ${cm.bridgePort}`,
      `${davaiPfx} --baffle --code-mode`,
      '```',
    ].join('\n');
    const reasoning =
      `Engineer mode is enabled and no ops were requested. State how \`--lora ${cm.ckpt}\` resolves \`/cache/merged/${cm.ckpt}\`, then emit a \`### Next Steps\` \`${shLang}\` block with exact \`--modal ${cm.gpu} -m ${cm.model} --lora ${cm.ckpt}\`, \`--port ${cm.port} --sovereign\`, and \`serve --port ${cm.bridgePort}\` runargs.`;
    // Single-turn `"Do NOT emit ops"` checkpoint next-steps prompts ALWAYS run under `enable_ops: false`!
    const tplKw = { enable_ops: false, enable_tx: false, enable_engineer: true };
    const tags = [
      'next-steps-runargs',
      'engineer-mode',
      ...(bareMode ? ['template-switch'] : []),
      'sovereign',
      'single-turn',
      'code',
      'has-cot',
    ];
    sftRows.push({
      source: `flow-eng-ckpt-${cm.ckpt}`,
      harness: 'baffle',
      dialect: 'prose',
      tags,
      chat_template_kwargs: tplKw,
      messages: [...promptMsgs, { role: 'assistant', content: chosen, reasoning_content: reasoning }],
    });
    dpoPairs.push({
      source: `flow-eng-ckpt-${cm.ckpt}`,
      harness: 'baffle',
      tags,
      chat_template_kwargs: tplKw,
      failureMode: 'missing-next-steps-runargs',
      prompt: promptMsgs,
      chosen,
      chosenReasoning: reasoning,
      rejected: `\`/cache/merged/${cm.ckpt}\` is ready on \`${cm.gpu}\` and can now be evaluated or served interactively.`,
    });
  }

  // Parametric Engineering CLI workflows (multi-turn edit/read -> conclusion + Next Steps runargs)
  const cliWorkflowGrid = [
    { id: 'vitest-shard', h: 'davai', p: 'win32', file: 'vitest.config.ts', oldS: 'testTimeout: 5000,', newS: 'testTimeout: 15000,', desc: 'Raised `testTimeout` to `15000ms` in `vitest.config.ts`.', sh: 'powershell', c1: 'npx vitest run --reporter=dot', c2: 'npx vitest run --shard=1/2 --bail=1' },
    { id: 'ruff-mypy-ci', h: 'davai', p: 'linux', file: 'pyproject.toml', oldS: 'line-length = 88', newS: 'line-length = 100', desc: 'Updated Ruff `line-length` to `100` in `pyproject.toml`.', sh: 'bash', c1: 'ruff check --diff src tests', c2: 'ruff format --check src tests && mypy src' },
    { id: 'cargo-bench-simd', h: 'baffle', p: 'linux', file: 'Cargo.toml', oldS: 'lto = false', newS: 'lto = "thin"', desc: 'Enabled `lto = "thin"` for release builds in `Cargo.toml`.', sh: 'bash', c1: 'cargo test --release --locked', c2: 'cargo bench --bench codec_simd -- --warm-up-time 2' },
    { id: 'go-pprof-flag', h: 'davai', p: 'linux', file: 'cmd/worker/main.go', oldS: 'workers := flag.Int("workers", 4, "pool")', newS: 'workers := flag.Int("workers", 8, "pool")\n\tpprofAddr := flag.String("pprof", "", "pprof bind")', desc: 'Defaulted `--workers` to `8` and added optional `--pprof` bind flag in `cmd/worker/main.go`.', sh: 'bash', c1: 'go test -race ./...', c2: 'go run ./cmd/worker --workers 8 --pprof 127.0.0.1:6060' },
    { id: 'docker-buildx', h: 'baffle', p: 'linux', file: 'Dockerfile', oldS: 'ENV UV_COMPILE_BYTECODE=0', newS: 'ENV UV_COMPILE_BYTECODE=1', desc: 'Enabled `UV_COMPILE_BYTECODE=1` in `Dockerfile` for faster container cold starts.', sh: 'bash', c1: 'docker build --progress=plain -t app:local .', c2: 'docker run --rm -p 8080:8080 app:local --workers 4' },
    { id: 'playwright-headed', h: 'davai', p: 'win32', file: 'playwright.config.ts', oldS: 'retries: 0,', newS: 'retries: 1,', desc: 'Set `retries: 1` in `playwright.config.ts`.', sh: 'powershell', c1: 'npx playwright test --project=chromium', c2: 'npx playwright test --headed --debug tests/login.spec.ts' },
    { id: 'prisma-seed-dry', h: 'baffle', p: 'win32', file: 'scripts/seed.ts', oldS: 'const batchSize = 50;', newS: 'const batchSize = 250;', desc: 'Increased `batchSize` to `250` in `scripts/seed.ts`.', sh: 'powershell', c1: 'npx tsx scripts/seed.ts --dry-run --env staging', c2: 'npx tsx scripts/seed.ts --batch-size 250' },
    { id: 'cmake-ninja-rel', h: 'davai', p: 'linux', file: 'CMakeLists.txt', oldS: 'option(ENABLE_AVX2 "AVX2" OFF)', newS: 'option(ENABLE_AVX2 "AVX2" ON)', desc: 'Enabled `ENABLE_AVX2` by default in `CMakeLists.txt`.', sh: 'bash', c1: 'cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_AVX2=ON && ninja -C build', c2: 'ctest --test-dir build --output-on-failure -j 8' },
    { id: 'alembic-upgrade', h: 'baffle', p: 'linux', file: 'alembic.ini', oldS: 'truncate_slug_length = 40', newS: 'truncate_slug_length = 64', desc: 'Raised `truncate_slug_length` to `64` in `alembic.ini`.', sh: 'bash', c1: 'alembic upgrade head --sql > preview.sql', c2: 'alembic upgrade head && pytest tests/migrations -q' },
    { id: 'esbuild-sourcemap', h: 'davai', p: 'win32', file: 'scripts/build.mjs', oldS: 'sourcemap: false,', newS: 'sourcemap: "external",', desc: 'Switched esbuild `sourcemap` to `"external"` in `scripts/build.mjs`.', sh: 'powershell', c1: 'node .\\scripts\\build.mjs --minify --analyze', c2: 'node --enable-source-maps .\\dist\\cli.js --help' },
    { id: 'baffle-pathclear', h: 'baffle', p: 'win32', file: 'src/baffle/model_specs.js', oldS: 'defaultTemperature: 0.2,', newS: 'defaultTemperature: 0.2,', readOnly: true, desc: 'Verified model registry defaults in `src/baffle/model_specs.js`.', sh: 'powershell', c1: 'node .\\bin\\baffle.js forge pathclear -m ripple-65b-preview', c2: 'node .\\bin\\baffle.js forge inspect -m ripple-65b-preview --gpu 1xb300 --dry-run' },
    { id: 'davai-web-port', h: 'davai', p: 'win32', file: 'src/config/env.js', oldS: 'export const DEFAULT_MAX_TOKENS = 32_000;', newS: 'export const DEFAULT_MAX_TOKENS = 32_000;', readOnly: true, desc: 'Confirmed `DEFAULT_MAX_TOKENS = 32_000` in `src/config/env.js`.', sh: 'powershell', c1: 'node .\\bin\\davai.js --web --port 7878 --code-mode', c2: 'node .\\bin\\davai.js --config' },
  ];

  for (const wf of cliWorkflowGrid) {
    const dialect = wf.h === 'davai' ? 'da_ops' : 'bf_ops';
    const sys =
      wf.h === 'davai'
        ? wf.p === 'win32'
          ? winDavaiSys('G:\\repo\\app', ['src/', 'scripts/', wf.file], true)
          : linDavaiSys('/workspace/app', ['src/', 'scripts/', wf.file], true)
        : wf.p === 'win32'
          ? winBaffleSys('G:\\repo\\app', ['src/', 'scripts/', wf.file])
          : linBaffleSys('/workspace/app', ['src/', 'scripts/', wf.file]);
    const op1 = wf.readOnly
      ? opsFence(dialect, [{ op: 'read', path: wf.file, lines: [1, 40] }])
      : opsFence(dialect, [{ op: 'replace', path: wf.file, old: wf.oldS, new: wf.newS }]);
    const res1 = wf.readOnly
      ? resultsFence(dialect, [`[0] read: ${wf.file} lines 1-40\n${wf.oldS}`])
      : resultsFence(dialect, [`[0] replace: ${wf.file} replaced (1x)`]);
    const promptMsgs = [
      { role: 'system', content: sys },
      {
        role: 'user',
        content: wf.readOnly
          ? `Check \`${wf.file}\` and give me the exact commands to run or verify.`
          : `Update \`${wf.file}\` from \`${wf.oldS}\` to \`${wf.newS}\`.`,
      },
      { role: 'assistant', content: op1 },
      { role: 'user', content: res1 },
    ];
    const chosen = [
      wf.desc,
      '',
      '### Next Steps (Verify / Run)',
      `\`\`\`${wf.sh}`,
      '# 1. Verify build / tests',
      wf.c1,
      '',
      '# 2. Alternate runtime / diagnostic option',
      wf.c2,
      '```',
    ].join('\n');
    const reasoning = `The operation on \`${wf.file}\` succeeded. State what changed and end with a \`### Next Steps\` \`${wf.sh}\` block giving exact copy-pasteable verification and runtime options.`;
    const tplKw = { enable_ops: true, enable_tx: wf.h === 'davai', enable_engineer: true };
    const tags = [
      'next-steps-runargs',
      'engineer-mode',
      'sovereign',
      'multi-turn',
      'code',
      'has-cot',
      ...(wf.h === 'davai' ? ['dialect:da_ops'] : []),
    ];
    sftRows.push({
      source: `flow-eng-grid-${wf.id}`,
      harness: wf.h,
      dialect: wf.h === 'davai' ? 'da_ops' : 'prose',
      tags,
      chat_template_kwargs: tplKw,
      messages: [...promptMsgs, { role: 'assistant', content: chosen, reasoning_content: reasoning }],
    });
    dpoPairs.push({
      source: `flow-eng-grid-${wf.id}`,
      harness: wf.h,
      tags,
      chat_template_kwargs: tplKw,
      failureMode: 'missing-next-steps-runargs',
      prompt: promptMsgs,
      chosen,
      chosenReasoning: reasoning,
      rejected: wf.desc,
    });
  }

  return { sftRows, dpoPairs };
}

/**
 * 2. Post-Training SFT + 5-Way Contrastive cDPO Flows for `davai` & `baffle` Code Mode (`tx` op).
 */
export function buildCodeModeFlows() {
  const sftRows = [];
  const dpoPairs = [];

  const davaiCmSys = (cwd, plat = 'win32', entries = ['src/', 'test/', 'package.json']) =>
    buildDavaiForgeSystemPrompt({
      codeMode: true,
      grounding:
        plat === 'win32'
          ? `# Project grounding\nWorking directory: ${cwd}\nPlatform: win32 (x64), shell: C:\\WINDOWS\\system32\\cmd.exe\nEntries:\n  ${entries.join('\n  ')}`
          : `# Project grounding\nWorking directory: ${cwd}\nPlatform: linux (x64), shell: /bin/bash\nEntries:\n  ${entries.join('\n  ')}`,
    });

  const baffleCmSys = (cwd, plat = 'linux', entries = ['src/', 'test/', 'package.json']) =>
    buildBaffleSystemPrompt({
      codeMode: true,
      grounding: `# Project Grounding\nWorking directory: ${cwd}\nPlatform: ${plat} (x64)\nEntries:\n  ${entries.join('\n  ')}`,
    });

  // --- A. Single-Turn Action-Eagerness `tx` Tasks (each generates SFT + 4-way Code-Mode DPO!) ---
  const txTasks = [
    {
      id: 'cm-tx-davai-bulk-rename-ts',
      harness: 'davai',
      dialect: 'da_ops',
      plat: 'win32',
      cwd: 'G:\\repo\\gateway',
      globPattern: 'src/**/*.ts',
      samplePaths: ['src/auth.ts', 'src/router.ts', 'src/session.ts', 'src/middleware.ts'],
      prompt:
        'Rename `verifyLegacyJwt` to `verifySessionToken` across every `.ts` file under `src/` and `test/`, and return the list of modified files and total replacement count.',
      reasoning:
        'Code Mode (`tx` op) is enabled and this is a cross-tree rename across `src/**/*.ts` and `test/**/*.ts`. Using `fileset(...).containing("verifyLegacyJwt").replaceAll(...)` in one atomic Copy-on-Write `tx` avoids reading every file into context and needs zero shell approval.',
      prose: 'Renaming `verifyLegacyJwt` to `verifySessionToken` across `src/` and `test/` in a single atomic `tx`.',
      description: 'rename verifyLegacyJwt -> verifySessionToken across src and test',
      codeBody: [
        'const srcHits = fileset("src/**/*.ts").containing("verifyLegacyJwt");',
        'const testHits = fileset("test/**/*.ts").containing("verifyLegacyJwt");',
        'const r1 = srcHits.replaceAll("verifyLegacyJwt", "verifySessionToken");',
        'const r2 = testHits.replaceAll("verifyLegacyJwt", "verifySessionToken");',
        'return {',
        '  updatedFiles: [...srcHits.paths(), ...testHits.paths()],',
        '  filesChanged: r1.files + r2.files,',
        '  occurrences: r1.occurrences + r2.occurrences,',
        '};',
      ].join('\n'),
    },
    {
      id: 'cm-tx-davai-route-auth-audit',
      harness: 'davai',
      dialect: 'da_ops',
      plat: 'linux',
      cwd: '/workspace/api-service',
      globPattern: 'src/routes/**/*.ts',
      samplePaths: ['src/routes/users.ts', 'src/routes/billing.ts', 'src/routes/webhooks.ts'],
      preferShellNegative: true,
      prompt:
        'Scan all route modules under `src/routes/**/*.ts` and list any `router.post(` or `router.delete(` handlers whose file does not reference `requireAuth` or `verifyWebhookSignature`. Do not dump full route files into context.',
      reasoning:
        'Use `tx` to iterate `glob("src/routes/**/*.ts")` in V8, filter files with `router.post(` or `router.delete(` lacking `requireAuth` / `verifyWebhookSignature`, and return only a compact summary of unguarded endpoints.',
      prose: 'Auditing `src/routes/**/*.ts` in `tx` for mutating route handlers missing auth middleware.',
      description: 'find post/delete route modules missing auth guards',
      codeBody: [
        'const unguarded = [];',
        'const files = glob("src/routes/**/*.ts");',
        'for (const f of files) {',
        '  const src = read(f);',
        '  if (/requireAuth|verifyWebhookSignature/.test(src)) continue;',
        '  const lines = src.split(/\\r?\\n/);',
        '  for (let i = 0; i < lines.length; i++) {',
        '    if (/\\brouter\\.(?:post|delete)\\s*\\(/.test(lines[i])) {',
        '      unguarded.push({ file: f, line: i + 1, snippet: lines[i].trim().slice(0, 120) });',
        '    }',
        '  }',
        '}',
        'return { scannedFiles: files.length, unguardedCount: unguarded.length, unguarded };',
      ].join('\n'),
    },
    {
      id: 'cm-tx-baffle-sentinel-endpoint-migration',
      harness: 'baffle',
      dialect: 'bf_ops',
      plat: 'win32',
      cwd: 'G:\\repo\\telemetry-clients',
      globPattern: 'packages/*/src/config.js',
      samplePaths: ['packages/core/src/config.js', 'packages/cli/src/config.js', 'packages/web/src/config.js'],
      expectedSentinels: ['@sym:URL_01', '@vault:telemetry/ingest_key'],
      prompt:
        'Across all `packages/*/src/config.js` files, replace `"https://legacy-ingest.internal/v1"` with `"@sym:URL_01"` and replace `"DEV_INGEST_KEY"` with `"@vault:telemetry/ingest_key"` atomically.',
      reasoning:
        'Code Mode (`tx`) is active in `bf_ops`. Use `glob("packages/*/src/config.js")` and `replace()` inside a single Copy-on-Write `tx` while preserving `@sym:URL_01` and `@vault:telemetry/ingest_key` sentinels verbatim.',
      prose:
        'Migrating legacy ingest URLs and auth placeholders across `packages/*/src/config.js` while preserving `@sym:URL_01` and `@vault:telemetry/ingest_key`.',
      description: 'migrate ingest endpoint and vault handle across workspace packages',
      codeBody: [
        'const updated = [];',
        'for (const f of glob("packages/*/src/config.js")) {',
        '  const text = read(f);',
        '  const edits = [];',
        '  if (text.includes(\'"https://legacy-ingest.internal/v1"\')) {',
        '    edits.push({ old: \'"https://legacy-ingest.internal/v1"\', new: \'"@sym:URL_01"\', all: true });',
        '  }',
        '  if (text.includes(\'"DEV_INGEST_KEY"\')) {',
        '    edits.push({ old: \'"DEV_INGEST_KEY"\', new: \'"@vault:telemetry/ingest_key"\', all: true });',
        '  }',
        '  if (edits.length > 0) {',
        '    replace(f, edits);',
        '    updated.push(f);',
        '  }',
        '}',
        'return { updatedCount: updated.length, updated };',
      ].join('\n'),
    },
    {
      id: 'cm-tx-davai-unused-exports-graph',
      harness: 'davai',
      dialect: 'da_ops',
      plat: 'linux',
      cwd: '/workspace/compiler',
      globPattern: 'src/**/*.js',
      samplePaths: ['src/lexer.js', 'src/parser.js', 'src/ir.js', 'src/emit.js'],
      preferShellNegative: true,
      prompt:
        'Find all named functions (`export function <name>`) under `src/**/*.js` that are never referenced in any other file across `src/**/*.js` or `test/**/*.js`.',
      reasoning:
        'A cross-file dead-export query requires two passes over `src/**/*.js` and `test/**/*.js`. Running both passes in memory inside `tx` returns just the dead export list instead of flooding context with dozens of file reads.',
      prose: 'Running a two-pass export/reference scan across `src/` and `test/` inside `tx`.',
      description: 'detect unreferenced exported functions across src and test',
      codeBody: [
        'const srcFiles = glob("src/**/*.js");',
        'const allFiles = [...srcFiles, ...glob("test/**/*.js")];',
        'const contents = new Map(allFiles.map((f) => [f, read(f)]));',
        'const unused = [];',
        'for (const f of srcFiles) {',
        '  const text = contents.get(f);',
        '  for (const m of text.matchAll(/export\\s+function\\s+([A-Za-z_$][\\w$]*)\\s*\\(/g)) {',
        '    const fn = m[1];',
        '    const needle = new RegExp(`\\\\b${fn}\\\\b`);',
        '    let usedElsewhere = false;',
        '    for (const [other, body] of contents.entries()) {',
        '      if (other !== f && needle.test(body)) { usedElsewhere = true; break; }',
        '    }',
        '    if (!usedElsewhere) unused.push({ file: f, symbol: fn });',
        '  }',
        '}',
        'return { scannedSrc: srcFiles.length, scannedTotal: allFiles.length, unused };',
      ].join('\n'),
    },
    {
      id: 'cm-tx-davai-monorepo-pkg-json-align',
      harness: 'davai',
      dialect: 'da_ops',
      plat: 'win32',
      cwd: 'G:\\repo\\monorepo',
      globPattern: 'packages/*/package.json',
      samplePaths: ['packages/ui/package.json', 'packages/sdk/package.json', 'packages/cli/package.json'],
      prompt:
        'Update every `packages/*/package.json` that depends on `"vitest"` so its `"vitest"` devDependency version is `"^3.2.4"` and `"engines.node"` is `">=22"`, preserving 2-space JSON formatting.',
      reasoning:
        'Use `tx` to parse each `packages/*/package.json`, update `devDependencies.vitest` and `engines.node` in memory when `vitest` is present, write clean 2-space JSON atomically, and return a summary of changed manifests.',
      prose: 'Aligning `vitest` (`^3.2.4`) and `engines.node` (`>=22`) across workspace `package.json` manifests via `tx`.',
      description: 'align vitest version and node engine across packages/*/package.json',
      codeBody: [
        'const changed = [];',
        'for (const p of glob("packages/*/package.json")) {',
        '  const pkg = JSON.parse(read(p));',
        '  if (!pkg.devDependencies || !("vitest" in pkg.devDependencies)) continue;',
        '  pkg.devDependencies.vitest = "^3.2.4";',
        '  pkg.engines = { ...(pkg.engines || {}), node: ">=22" };',
        '  write(p, JSON.stringify(pkg, null, 2) + "\\n", { overwrite: true });',
        '  changed.push(p);',
        '}',
        'return { updatedPackages: changed.length, paths: changed };',
      ].join('\n'),
    },
    {
      id: 'cm-tx-baffle-python-pytest-markers',
      harness: 'baffle',
      dialect: 'bf_ops',
      plat: 'linux',
      cwd: '/workspace/trainer',
      globPattern: 'tests/**/test_*.py',
      samplePaths: ['tests/test_loader.py', 'tests/test_loss.py', 'tests/gpu/test_kernels.py'],
      prompt:
        'Find every Python test file under `tests/**/test_*.py` that calls `torch.cuda.` without importing `pytest`, or replace `@unittest.skipUnless(torch.cuda.is_available(), "cuda")` with `@pytest.mark.cuda` across all test files.',
      reasoning:
        'Use `tx` over `glob("tests/**/test_*.py")` to replace the legacy `@unittest.skipUnless(...)` decorator with `@pytest.mark.cuda`, ensure `import pytest` is present when needed, and report any remaining raw `torch.cuda.` files.',
      prose: 'Migrating CUDA test decorators to `@pytest.mark.cuda` across `tests/**/test_*.py` in one atomic `tx`.',
      description: 'migrate unittest cuda skip decorators to @pytest.mark.cuda',
      codeBody: [
        'const legacy = \'@unittest.skipUnless(torch.cuda.is_available(), "cuda")\';',
        'const migrated = [];',
        'const missingPytestImport = [];',
        'for (const f of glob("tests/**/test_*.py")) {',
        '  let src = read(f);',
        '  if (src.includes(legacy)) {',
        '    replace(f, legacy, "@pytest.mark.cuda", { all: true });',
        '    src = read(f);',
        '    if (!/^import pytest\\b/m.test(src)) {',
        '      write(f, "import pytest\\n" + src, { overwrite: true });',
        '    }',
        '    migrated.push(f);',
        '  } else if (src.includes("torch.cuda.") && !/^import pytest\\b/m.test(src)) {',
        '    missingPytestImport.push(f);',
        '  }',
        '}',
        'return { migrated, missingPytestImport };',
      ].join('\n'),
    },
    {
      id: 'cm-tx-davai-go-error-wrap',
      harness: 'davai',
      dialect: 'da_ops',
      plat: 'linux',
      cwd: '/workspace/storage-node',
      globPattern: 'internal/**/*.go',
      samplePaths: ['internal/wal/reader.go', 'internal/wal/writer.go', 'internal/raft/log.go'],
      preferShellNegative: true,
      prompt:
        'Across `internal/**/*.go` (excluding `*_test.go`), replace `fmt.Errorf(` format strings ending in `: %v", err)` with `: %w", err)` so wrapped errors preserve `errors.Is` / `errors.As` chains.',
      reasoning:
        'Use `fileset("internal/**/*.go").filter(...)` in `tx` to skip `*_test.go`, rewrite `: %v", err)` to `: %w", err)` via regex replacement, and return per-file counts.',
      prose: 'Upgrading `: %v", err)` error formatting to `%w` error wrapping across non-test Go packages via `tx`.',
      description: 'convert fmt.Errorf %v err formatting to %w across internal/**/*.go',
      codeBody: [
        'const nonTest = fileset("internal/**/*.go").filter((p, txt) => !p.endsWith("_test.go") && txt.includes(\': %v", err)\'));',
        'const res = nonTest.replaceAll(\': %v", err)\', \': %w", err)\');',
        'return { updatedFiles: nonTest.paths(), ...res };',
      ].join('\n'),
    },
    {
      id: 'cm-tx-davai-esm-import-ext-fixer',
      harness: 'davai',
      dialect: 'da_ops',
      plat: 'win32',
      cwd: 'G:\\repo\\esm-lib',
      globPattern: 'src/**/*.js',
      samplePaths: ['src/index.js', 'src/net/http.js', 'src/util/hash.js'],
      prompt:
        'Node ESM is failing on extensionless relative imports (`from "./foo"` or `from "../bar/baz"`). Across `src/**/*.js`, append `.js` (or `/index.js` when the target is a directory) to relative `import`/`export ... from` specifiers.',
      reasoning:
        'Resolving whether `./foo` is `foo.js` vs `foo/index.js` requires checking `exists()` on disk for each relative specifier across `src/**/*.js` — an ideal job for `tx` (`glob` + `exists` + `write`).',
      prose: 'Resolving extensionless relative ESM specifiers against workspace files (`*.js` vs `*/index.js`) atomically in `tx`.',
      description: 'append .js or /index.js to extensionless relative ESM imports',
      codeBody: [
        'const updated = [];',
        'let specifiersFixed = 0;',
        'const dirOf = (p) => (p.includes("/") ? p.slice(0, p.lastIndexOf("/")) : ".");',
        'const joinRel = (base, rel) => {',
        '  const parts = [...(base === "." ? [] : base.split("/")), ...rel.split("/")];',
        '  const out = [];',
        '  for (const seg of parts) {',
        '    if (!seg || seg === ".") continue;',
        '    if (seg === "..") out.pop();',
        '    else out.push(seg);',
        '  }',
        '  return out.join("/");',
        '};',
        'for (const file of glob("src/**/*.js")) {',
        '  const baseDir = dirOf(file);',
        '  let changed = false;',
        '  const next = read(file).replace(/(from\\s+[\'"])(\\.\\.?\\/[^\'"]+?)([\'"])/g, (m, pre, spec, post) => {',
        '    if (/\\.[a-z0-9]+$/i.test(spec)) return m;',
        '    const candFile = `${joinRel(baseDir, spec)}.js`;',
        '    const candIndex = `${joinRel(baseDir, spec)}/index.js`;',
        '    if (exists(candFile)) { changed = true; specifiersFixed++; return `${pre}${spec}.js${post}`; }',
        '    if (exists(candIndex)) { changed = true; specifiersFixed++; return `${pre}${spec}/index.js${post}`; }',
        '    return m;',
        '  });',
        '  if (changed) {',
        '    write(file, next, { overwrite: true });',
        '    updated.push(file);',
        '  }',
        '}',
        'return { filesUpdated: updated.length, specifiersFixed, updated };',
      ].join('\n'),
    },
    {
      id: 'cm-tx-baffle-rust-unwrap-audit',
      harness: 'baffle',
      dialect: 'bf_ops',
      plat: 'linux',
      cwd: '/workspace/crypto-core',
      globPattern: 'crates/**/*.rs',
      samplePaths: ['crates/aead/src/lib.rs', 'crates/kdf/src/lib.rs', 'crates/wire/src/frame.rs'],
      preferShellNegative: true,
      prompt:
        'Audit all production Rust source files under `crates/*/src/**/*.rs` (skipping `#[cfg(test)]` sections and `tests/`) and count `.unwrap()` / `.expect(` calls per crate.',
      reasoning:
        'Use `tx` in `bf_ops` to scan `crates/*/src/**/*.rs`, slice each file before `#[cfg(test)]` so unit tests are excluded accurately, tally `.unwrap()` and `.expect(` per crate, and return a compact summary.',
      prose: 'Scanning non-test production code across `crates/*/src/**/*.rs` in `tx` for `.unwrap()` and `.expect(` sites.',
      description: 'audit production unwrap/expect calls per crate excluding #[cfg(test)]',
      codeBody: [
        'const byCrate = {};',
        'const hotspots = [];',
        'for (const f of glob("crates/*/src/**/*.rs")) {',
        '  const crate = f.split("/")[1];',
        '  const full = read(f);',
        '  const testIdx = full.indexOf("#[cfg(test)]");',
        '  const prod = testIdx >= 0 ? full.slice(0, testIdx) : full;',
        '  const unwraps = (prod.match(/\\.unwrap\\s*\\(/g) || []).length;',
        '  const expects = (prod.match(/\\.expect\\s*\\(/g) || []).length;',
        '  if (!byCrate[crate]) byCrate[crate] = { unwraps: 0, expects: 0, files: 0 };',
        '  if (unwraps + expects > 0) {',
        '    byCrate[crate].unwraps += unwraps;',
        '    byCrate[crate].expects += expects;',
        '    byCrate[crate].files++;',
        '    hotspots.push({ file: f, unwraps, expects });',
        '  }',
        '}',
        'return { byCrate, hotspots };',
      ].join('\n'),
    },
    {
      id: 'cm-tx-davai-logger-standardize',
      harness: 'davai',
      dialect: 'da_ops',
      plat: 'linux',
      cwd: '/workspace/worker-fleet',
      globPattern: 'src/workers/**/*.js',
      samplePaths: ['src/workers/billing.js', 'src/workers/mailer.js', 'src/workers/cleanup.js'],
      expectedSentinels: ['@sym:EMAIL_01'],
      prompt:
        'In every worker under `src/workers/**/*.js` that already imports `logger`, replace `console.error(` with `logger.error(` and set `ALERT_CONTACT` from `"oncall@old.local"` to `"@sym:EMAIL_01"`.',
      reasoning:
        'Filter `fileset("src/workers/**/*.js")` to modules importing `logger`, apply targeted replacements for `console.error(` and `"@sym:EMAIL_01"` in Copy-on-Write memory, and return modified worker paths.',
      prose: 'Standardizing `logger.error` and updating `ALERT_CONTACT` to `@sym:EMAIL_01` across worker modules via `tx`.',
      description: 'replace console.error with logger.error and update ALERT_CONTACT sentinel',
      codeBody: [
        'const workers = fileset("src/workers/**/*.js").filter((_, src) => /\\blogger\\b/.test(src));',
        'const touched = [];',
        'for (const p of workers.paths()) {',
        '  const src = read(p);',
        '  let changed = false;',
        '  if (src.includes("console.error(")) {',
        '    replace(p, "console.error(", "logger.error(", { all: true });',
        '    changed = true;',
        '  }',
        '  if (read(p).includes(\'"oncall@old.local"\')) {',
        '    replace(p, \'"oncall@old.local"\', \'"@sym:EMAIL_01"\', { all: true });',
        '    changed = true;',
        '  }',
        '  if (changed) touched.push(p);',
        '}',
        'return { candidateWorkers: workers.length, updatedCount: touched.length, touched };',
      ].join('\n'),
    },
    {
      id: 'cm-tx-davai-jsonl-telemetry-rollup',
      harness: 'davai',
      dialect: 'da_ops',
      plat: 'win32',
      cwd: 'G:\\dfstar\\baffle',
      globPattern: 'jobs/*/telemetry.jsonl',
      samplePaths: ['jobs/run_a/telemetry.jsonl', 'jobs/run_b/telemetry.jsonl', 'jobs/run_c/telemetry.jsonl'],
      includeReadStringNegative: true,
      prompt:
        'Summarize every training run under `jobs/*/telemetry.jsonl` (`event: "done"`, final `loss`, and `protocol_ok_rate` from `event: "probe"`), sorted by job name.',
      reasoning:
        'Use `tx` to iterate `glob("jobs/*/telemetry.jsonl")` in memory. `read(path)` returns a single UTF-8 string, so split lines via `read(f).trim().split(/\\r?\\n/).filter(Boolean)` before `JSON.parse`, and return a compact per-job summary.',
      prose: 'Summarizing all `jobs/*/telemetry.jsonl` run histories in a single `tx` query.',
      description: 'aggregate done and probe telemetry across jobs/*/telemetry.jsonl',
      codeBody: [
        'const runs = [];',
        'for (const f of glob("jobs/*/telemetry.jsonl").sort()) {',
        '  const lines = read(f).trim().split(/\\r?\\n/).filter(Boolean);',
        '  let done = null;',
        '  let lastStep = null;',
        '  let lastProbe = null;',
        '  for (const ln of lines) {',
        '    const ev = JSON.parse(ln);',
        '    if (ev.event === "done") done = ev;',
        '    if (ev.loss !== undefined) lastStep = { phase: ev.phase, step: ev.step, loss: ev.loss };',
        '    if (ev.event === "probe") lastProbe = { step: ev.step, okRate: ev.protocol_ok_rate };',
        '  }',
        '  runs.push({ file: f, done: Boolean(done), mergedPath: done?.mergedPath || null, lastStep, lastProbe });',
        '}',
        'return { totalRuns: runs.length, runs };',
      ].join('\n'),
    },
    {
      id: 'cm-tx-baffle-jsonl-tag-counts',
      harness: 'baffle',
      dialect: 'bf_ops',
      plat: 'win32',
      cwd: 'G:\\dfstar\\baffle',
      globPattern: 'forge_data/*.jsonl',
      samplePaths: ['forge_data/sft_instruct.jsonl', 'forge_data/dpo_pairs.jsonl'],
      includeReadStringNegative: true,
      prompt:
        'Count total rows, `multi-turn` rows (`messages.length >= 3`), and per-tag frequencies across `forge_data/sft_instruct.jsonl` and `forge_data/dpo_pairs.jsonl` without dumping raw rows into context.',
      reasoning:
        'Use `tx` to scan both JSONL files synchronously. Since `read(f)` returns a string (not an array), split on `/\\r?\\n/` first, parse each non-empty line, and return compact aggregate counts.',
      prose: 'Computing row, turn-depth, and tag frequency summaries across `forge_data/*.jsonl` via `tx`.',
      description: 'summarize row counts and tag distributions in forge_data jsonl files',
      codeBody: [
        'const targets = ["forge_data/sft_instruct.jsonl", "forge_data/dpo_pairs.jsonl"];',
        'const summary = {};',
        'for (const f of targets) {',
        '  if (!exists(f)) { summary[f] = { exists: false }; continue; }',
        '  const lines = read(f).split(/\\r?\\n/).filter((l) => l.trim().length > 0);',
        '  const tags = {};',
        '  let multiTurn3Plus = 0;',
        '  for (const ln of lines) {',
        '    const r = JSON.parse(ln);',
        '    for (const t of r.tags || []) tags[t] = (tags[t] || 0) + 1;',
        '    if (Array.isArray(r.messages) && r.messages.length >= 3) multiTurn3Plus++;',
        '  }',
        '  summary[f] = { rows: lines.length, multiTurn3Plus, tags };',
        '}',
        'return summary;',
      ].join('\n'),
    },
  ];

  for (const t of txTasks) {
    const sys =
      t.harness === 'davai' ? davaiCmSys(t.cwd, t.plat) : baffleCmSys(t.cwd, t.plat);
    const chosenText = [
      t.prose,
      '',
      opsFence(
        t.dialect,
        [{ op: 'tx', description: t.description, code: '@1' }],
        [{ id: '1', body: t.codeBody }],
      ),
    ].join('\n');

    const baseTags = [
      'code-mode',
      'tx',
      'sovereign',
      'single-turn',
      'code',
      'has-cot',
      `dialect:${t.dialect}`,
      ...(t.expectedSentinels?.length ? ['sentinel'] : []),
    ];

    const promptMsgs = [
      { role: 'system', content: sys },
      { role: 'user', content: t.prompt },
    ];

    const cmTplKw = { enable_ops: true, enable_tx: true, enable_engineer: true };
    sftRows.push({
      source: t.id,
      harness: t.harness,
      dialect: t.dialect,
      tags: baseTags,
      chat_template_kwargs: cmTplKw,
      messages: [
        ...promptMsgs,
        {
          role: 'assistant',
          content: chosenText,
          reasoning_content: t.reasoning,
        },
      ],
    });

    // Generate all 4 positive-Code-Mode contrastive DPO failure modes for each task!
    // Omit `rejectedReasoning` so `forge_trainer._apply_cot_mode_to_dpo_row` shares `chosenReasoning`
    // across `chosen` and `rejected` under `--cot keep` (exact 0 CoT log-ratio cancellation!).
    for (const mode of [
      'code-mode-missed-tx-opportunity',
      'code-mode-async-or-ambient-api',
      'code-mode-context-bloat-dump',
      'code-mode-inline-json-code',
      ...(t.includeReadStringNegative ? ['code-mode-read-string-not-array'] : []),
    ]) {
      const neg = synthesizeCodeModeNegative(t, mode);
      dpoPairs.push({
        source: `${t.id}:${mode}`,
        harness: t.harness,
        tags: baseTags,
        chat_template_kwargs: cmTplKw,
        failureMode: mode,
        prompt: promptMsgs,
        chosen: chosenText,
        chosenReasoning: t.reasoning,
        rejected: neg.rejected,
      });
    }
  }

  // --- B. Multi-Turn Stateful `tx` (`state` persistence) -> Verification -> Next Steps Runargs! ---
  const statefulDavaiSys = davaiCmSys('G:\\repo\\rpc-mesh', 'win32', ['src/', 'test/', 'package.json']);
  const mtStatefulTurn1 = [
    'Scanning `src/**/*.ts` in `tx` to index all `createRpcClient(` call sites missing `timeoutMs` and caching them in `state.pendingClients`.',
    '',
    opsFence(
      'da_ops',
      [{ op: 'tx', description: 'index createRpcClient sites missing timeoutMs into state', code: '@1' }],
      [
        {
          id: '1',
          body: [
            'const pending = [];',
            'for (const f of glob("src/**/*.ts")) {',
            '  const src = read(f);',
            '  if (src.includes("createRpcClient({") && !src.includes("timeoutMs:")) {',
            '    pending.push(f);',
            '  }',
            '}',
            'state.pendingClients = pending;',
            'return { count: pending.length, files: pending };',
          ].join('\n'),
        },
      ],
    ),
  ].join('\n');

  const mtStatefulTurn2Results = resultsFence('da_ops', [
    '[0] tx: {"opsCount":19,"changes":[],"output":"{\\n  \\"count\\": 4,\\n  \\"files\\": [\\n    \\"src/billing/rpc.ts\\",\\n    \\"src/auth/rpc.ts\\",\\n    \\"src/orders/rpc.ts\\",\\n    \\"src/audit/rpc.ts\\"\\n  ]\\n}"}',
  ]);

  const mtStatefulTurn3Apply = [
    'Updating all 4 cached `state.pendingClients` modules atomically to set `timeoutMs: 5000` and `endpoint: "@sym:URL_01"`.',
    '',
    opsFence(
      'da_ops',
      [{ op: 'tx', description: 'inject timeoutMs and @sym:URL_01 across state.pendingClients', code: '@1' }],
      [
        {
          id: '1',
          body: [
            'const targets = state.pendingClients || [];',
            'let occurrences = 0;',
            'for (const f of targets) {',
            '  occurrences += replace(',
            '    f,',
            '    \'createRpcClient({\',',
            '    \'createRpcClient({\\n  endpoint: "@sym:URL_01",\\n  timeoutMs: 5000,\',',
            '  );',
            '}',
            'return { updatedFiles: targets, occurrences };',
          ].join('\n'),
        },
      ],
    ),
  ].join('\n');

  const mtStatefulTurn4Results = resultsFence('da_ops', [
    '[0] tx: {"opsCount":8,"changes":[{"path":"src/billing/rpc.ts","action":"replaced","delta":2},{"path":"src/auth/rpc.ts","action":"replaced","delta":2},{"path":"src/orders/rpc.ts","action":"replaced","delta":2},{"path":"src/audit/rpc.ts","action":"replaced","delta":2}],"output":"{\\n  \\"updatedFiles\\": [\\"src/billing/rpc.ts\\", \\"src/auth/rpc.ts\\", \\"src/orders/rpc.ts\\", \\"src/audit/rpc.ts\\"],\\n  \\"occurrences\\": 4\\n}"}',
  ]);

  const mtStatefulTurn5Conclusion = [
    'Updated all 4 RPC client modules (`src/billing/rpc.ts`, `src/auth/rpc.ts`, `src/orders/rpc.ts`, `src/audit/rpc.ts`) atomically via `tx` to configure `endpoint: "@sym:URL_01"` and `timeoutMs: 5000`.',
    '',
    '### Next Steps (Typecheck / Test / Run)',
    '```powershell',
    '# Verify TypeScript types and RPC timeout unit tests',
    'npx tsc --noEmit && npx vitest run test/rpc-timeout.test.ts',
    '',
    '# Smoke-test mesh client with custom timeout override',
    'node --import tsx src/cli.ts ping --endpoint "@sym:URL_01" --timeout-ms 5000',
    '```',
  ].join('\n');

  sftRows.push({
    source: 'cm-mt-davai-stateful-rpc-refactor',
    harness: 'davai',
    dialect: 'da_ops',
    tags: [
      'code-mode',
      'tx',
      'next-steps-runargs',
      'sovereign',
      'multi-turn',
      'code',
      'sentinel',
      'has-cot',
      'dialect:da_ops',
    ],
    messages: [
      { role: 'system', content: statefulDavaiSys },
      {
        role: 'user',
        content:
          'Find every `createRpcClient({` call under `src/**/*.ts` missing `timeoutMs`, then add `endpoint: "@sym:URL_01"` and `timeoutMs: 5000` to all of them.',
      },
      { role: 'assistant', content: mtStatefulTurn1 },
      { role: 'user', content: mtStatefulTurn2Results },
      { role: 'assistant', content: mtStatefulTurn3Apply },
      { role: 'user', content: mtStatefulTurn4Results },
      {
        role: 'assistant',
        content: mtStatefulTurn5Conclusion,
        reasoning_content:
          'All 4 `createRpcClient` modules stored in `state.pendingClients` were updated atomically in `tx` with `@sym:URL_01` and `timeoutMs: 5000`. Stop emitting ops, summarize the completed edit, and close with PowerShell Next Steps for typechecking, tests, and CLI smoke verification.',
      },
    ],
  });

  // Multi-turn `baffle` (`bf_ops` + `BAFFLE_CODE_MODE_PROTOCOL`) `tx` -> `bf_results` -> Next Steps!
  const mtBaffleSys = baffleCmSys('/workspace/baffle-service', 'linux', ['src/', 'test/', 'package.json']);
  const mtBaffleTurn1 = [
    'Replacing `http://127.0.0.1:9090` with `@sym:URL_02` and wiring `@vault:mesh/shared_key` across all `src/connectors/**/*.js` modules in a single `tx`.',
    '',
    opsFence(
      'bf_ops',
      [{ op: 'tx', description: 'update connector endpoints and vault key handle', code: '@1' }],
      [
        {
          id: '1',
          body: [
            'const hits = fileset("src/connectors/**/*.js").containing("http://127.0.0.1:9090");',
            'const r1 = hits.replaceAll("http://127.0.0.1:9090", "@sym:URL_02");',
            'const keyHits = fileset("src/connectors/**/*.js").containing("PLACEHOLDER_MESH_KEY");',
            'const r2 = keyHits.replaceAll("PLACEHOLDER_MESH_KEY", "@vault:mesh/shared_key");',
            'return { endpointFiles: hits.paths(), r1, r2 };',
          ].join('\n'),
        },
      ],
    ),
  ].join('\n');

  const mtBaffleTurn2Results = resultsFence('bf_ops', [
    '[0] tx: {"opsCount":14,"changes":[{"path":"src/connectors/alpha.js","action":"replaced","delta":0},{"path":"src/connectors/beta.js","action":"replaced","delta":0},{"path":"src/connectors/gamma.js","action":"replaced","delta":0}],"output":"{\\"endpointFiles\\":[\\"src/connectors/alpha.js\\",\\"src/connectors/beta.js\\",\\"src/connectors/gamma.js\\"],\\"r1\\":{\\"files\\":3,\\"occurrences\\":3},\\"r2\\":{\\"files\\":3,\\"occurrences\\":3}}"}',
  ]);

  const mtBaffleTurn3Conclusion = [
    'Migrated `alpha.js`, `beta.js`, and `gamma.js` under `src/connectors/` in one atomic Copy-on-Write `tx` to target `@sym:URL_02` and authenticate with `@vault:mesh/shared_key`.',
    '',
    '### Next Steps (Test / Sovereign Verify)',
    '```bash',
    '# Run connector unit tests',
    'npx vitest run test/connectors.test.js',
    '',
    '# Launch sovereign baffle session with Code Mode enabled to test live hydration',
    'baffle --sovereign --code-mode --modal rtx-pro-6000 -m inkling-2-mini',
    '```',
  ].join('\n');

  sftRows.push({
    source: 'cm-mt-baffle-connectors-refactor',
    harness: 'baffle',
    dialect: 'bf_ops',
    tags: [
      'code-mode',
      'tx',
      'next-steps-runargs',
      'sovereign',
      'multi-turn',
      'code',
      'sentinel',
      'has-cot',
      'dialect:bf_ops',
    ],
    messages: [
      { role: 'system', content: mtBaffleSys },
      {
        role: 'user',
        content:
          'Update every connector under `src/connectors/**/*.js` from `http://127.0.0.1:9090` to `@sym:URL_02` and replace `PLACEHOLDER_MESH_KEY` with `@vault:mesh/shared_key`.',
      },
      { role: 'assistant', content: mtBaffleTurn1 },
      { role: 'user', content: mtBaffleTurn2Results },
      {
        role: 'assistant',
        content: mtBaffleTurn3Conclusion,
        reasoning_content:
          'All 3 connectors were updated atomically via `tx` with sentinels preserved. Summarize the changes and close with bash Next Steps.',
      },
    ],
  });

  // --- C. Calibration & Gate-Hygiene Flows (`replace` on 1-file edit; NEVER `tx` when Code Mode is OFF!) ---
  // 1. Code Mode ON, but trivial 1-file surgical edit -> prefer ordinary `replace` (`CODE_MODE_PROTOCOL` rule)
  sftRows.push({
    source: 'cm-calib-single-file-prefer-replace',
    harness: 'davai',
    dialect: 'da_ops',
    tags: ['code-mode', 'sovereign', 'single-turn', 'code', 'has-cot', 'dialect:da_ops'],
    messages: [
      { role: 'system', content: davaiCmSys('G:\\repo\\gateway', 'win32') },
      {
        role: 'user',
        content:
          'In `src/retry.ts`, change `export const MAX_RETRIES = 3;` to `export const MAX_RETRIES = 5;`.\n\n`src/retry.ts`:\n```ts\nexport const MAX_RETRIES = 3;\nexport const BASE_DELAY_MS = 250;\n```',
      },
      {
        role: 'assistant',
        content: opsFence('da_ops', [
          {
            op: 'replace',
            path: 'src/retry.ts',
            old: 'export const MAX_RETRIES = 3;',
            new: 'export const MAX_RETRIES = 5;',
          },
        ]),
        reasoning_content:
          'Even though Code Mode (`tx`) is enabled, this is a single-line edit to one known file (`src/retry.ts`), so ordinary `replace` is cleaner and more direct than `tx`.',
      },
    ],
  });

  // 2. Code Mode OFF (`codeMode: false`) -> MUST NOT emit `tx` (`tx-when-code-mode-disabled` SFT + DPO!)
  const gateOffCases = [
    {
      id: 'cm-gate-off-davai-grep-batch',
      harness: 'davai',
      dialect: 'da_ops',
      sys: buildDavaiForgeSystemPrompt({
        codeMode: false,
        grounding: '# Project grounding\nWorking directory: /workspace/app\nPlatform: linux (x64), shell: /bin/bash\nEntries:\n  src/\n  test/\n  package.json',
      }),
      prompt: 'Find all files in `src` referencing `legacySession` and list the contents of `src/auth`.',
      reasoning:
        'Code Mode (`tx`) is NOT enabled in the system prompt, so use a batched `grep` (`out: "files"`) and `list` in `da_ops`.',
      chosen: opsFence('da_ops', [
        { op: 'grep', path: 'src', pattern: 'legacySession', out: 'files' },
        { op: 'list', path: 'src/auth' },
      ]),
      rejected: opsFence(
        'da_ops',
        [{ op: 'tx', description: 'scan src for legacySession', code: '@1' }],
        [
          {
            id: '1',
            body: 'const hits = fileset("src/**/*.js").containing("legacySession").paths();\nreturn { hits, authDir: list("src/auth") };',
          },
        ],
      ),
    },
    {
      id: 'cm-gate-off-baffle-replace-batch',
      harness: 'baffle',
      dialect: 'bf_ops',
      sys: buildBaffleSystemPrompt({
        codeMode: false,
        grounding: '# Project Grounding\nWorking directory: /workspace/svc\nPlatform: linux (x64)\nEntries:\n  src/\n  test/',
      }),
      prompt:
        'Update both `src/a.js` (`export const port = 3000;`) and `src/b.js` (`export const port = 3000;`) to `export const port = 8080;` in one batch.',
      reasoning:
        'Code Mode (`tx`) is not enabled in this session; batch two exact `replace` operations inside one `bf_ops` block.',
      chosen: opsFence('bf_ops', [
        { op: 'replace', path: 'src/a.js', old: 'export const port = 3000;', new: 'export const port = 8080;' },
        { op: 'replace', path: 'src/b.js', old: 'export const port = 3000;', new: 'export const port = 8080;' },
      ]),
      rejected: opsFence(
        'bf_ops',
        [{ op: 'tx', description: 'replace port across src', code: '@1' }],
        [
          {
            id: '1',
            body: 'return fileset(["src/a.js", "src/b.js"]).replaceAll("export const port = 3000;", "export const port = 8080;");',
          },
        ],
      ),
    },
  ];

  // Attach `chat_template_kwargs` onto the multi-turn & calibration Code-Mode SFT rows too
  for (const r of sftRows) {
    if (!r.chat_template_kwargs) {
      r.chat_template_kwargs = { enable_ops: true, enable_tx: true, enable_engineer: true };
    }
  }

  for (const g of gateOffCases) {
    const promptMsgs = [
      { role: 'system', content: g.sys },
      { role: 'user', content: g.prompt },
    ];
    const gateKw = { enable_ops: true, enable_tx: false, enable_engineer: true };
    const tags = ['code-mode', 'sovereign', 'single-turn', 'code', 'code-mode-gate-guard', 'has-cot', `dialect:${g.dialect}`];
    sftRows.push({
      source: g.id,
      harness: g.harness,
      dialect: g.dialect,
      tags,
      chat_template_kwargs: gateKw,
      messages: [
        ...promptMsgs,
        { role: 'assistant', content: g.chosen, reasoning_content: g.reasoning },
      ],
    });
    dpoPairs.push({
      source: g.id,
      harness: g.harness,
      tags,
      chat_template_kwargs: gateKw,
      failureMode: 'tx-when-code-mode-disabled',
      prompt: promptMsgs,
      chosen: g.chosen,
      chosenReasoning: g.reasoning,
      rejected: g.rejected,
    });
  }

  // Pure Template-Kwarg Code-Mode Switch (`enable_ops: true, enable_tx: true|false` with ZERO system message!):
  // Internalizes `<harness_mode ops="enabled" tx="enabled|disabled" engineer="enabled" />` directly into LoRA weights!
  const bareTxPrompt = [
    {
      role: 'user',
      content:
        'Across all `.js` files under `src/`, rename `createLegacyPool` to `createConnectionPool` and return the modified file paths and occurrence count.',
    },
  ];
  const bareTxChosen = opsFence(
    'da_ops',
    [{ op: 'tx', description: 'rename createLegacyPool across src/**/*.js', code: '@1' }],
    [
      {
        id: '1',
        body: [
          'const hits = fileset("src/**/*.js").containing("createLegacyPool");',
          'const res = hits.replaceAll("createLegacyPool", "createConnectionPool");',
          'return { updated: hits.paths(), ...res };',
        ].join('\n'),
      },
    ],
  );
  const bareTxReasoning =
    '`<harness_mode ops="enabled" tx="enabled" engineer="enabled" />` is active. Use `tx` (`fileset` + `replaceAll`) inside `da_ops` (`bf_ops` alias) to rename across `src/**/*.js` in one atomic step.';

  sftRows.push({
    source: 'tpl-switch-tx-enabled-bare',
    harness: 'davai',
    dialect: 'da_ops',
    tags: ['code-mode', 'tx', 'template-switch', 'sovereign', 'single-turn', 'code', 'has-cot', 'dialect:da_ops'],
    chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: true },
    messages: [
      ...bareTxPrompt,
      { role: 'assistant', content: bareTxChosen, reasoning_content: bareTxReasoning },
    ],
  });
  dpoPairs.push({
    source: 'tpl-switch-tx-enabled-bare',
    harness: 'davai',
    tags: ['code-mode', 'tx', 'template-switch', 'sovereign', 'single-turn', 'code', 'has-cot', 'dialect:da_ops'],
    chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: true },
    failureMode: 'code-mode-missed-tx-opportunity',
    prompt: bareTxPrompt,
    chosen: bareTxChosen,
    chosenReasoning: bareTxReasoning,
    rejected: opsFence('da_ops', [
      { op: 'grep', path: 'src', pattern: 'createLegacyPool', out: 'files' },
    ]),
  });

  // Same bare prompt with `enable_tx: false` -> MUST use `grep` instead of `tx`!
  const bareNoTxChosen = opsFence('da_ops', [
    { op: 'grep', path: 'src', pattern: 'createLegacyPool', out: 'files' },
  ]);
  const bareNoTxReasoning =
    '`tx="disabled"` in `<harness_mode>`: `tx` is disabled, so locate matching files first with `grep` (`out: "files"`).';
  sftRows.push({
    source: 'tpl-switch-tx-disabled-bare',
    harness: 'davai',
    dialect: 'da_ops',
    tags: ['template-switch', 'code-mode-gate-guard', 'sovereign', 'single-turn', 'code', 'has-cot', 'dialect:da_ops'],
    chat_template_kwargs: { enable_ops: true, enable_tx: false, enable_engineer: true },
    messages: [
      ...bareTxPrompt,
      { role: 'assistant', content: bareNoTxChosen, reasoning_content: bareNoTxReasoning },
    ],
  });
  dpoPairs.push({
    source: 'tpl-switch-tx-disabled-bare',
    harness: 'davai',
    tags: ['template-switch', 'code-mode-gate-guard', 'sovereign', 'single-turn', 'code', 'has-cot', 'dialect:da_ops'],
    chat_template_kwargs: { enable_ops: true, enable_tx: false, enable_engineer: true },
    failureMode: 'tx-when-code-mode-disabled',
    prompt: bareTxPrompt,
    chosen: bareNoTxChosen,
    chosenReasoning: bareNoTxReasoning,
    rejected: bareTxChosen,
  });

  // --- D. Parametric Code-Mode (`tx`) Multi-File Refactor & Query Matrix (48 distinct tasks across da_ops & bf_ops) ---
  // Guarantees crisp `--davai:1--` / `--baffle:1--` payload syntax and strong `tx` density even on 60-120 step bursts!
  const refactorMatrix = [
    { slug: 'auth-token', dir: 'src/**/*.ts', oldSym: 'verifyLegacyToken', newSym: 'verifySessionToken', oldUrl: 'https://old-auth.internal/verify', sent: '@sym:URL_01' },
    { slug: 'db-pool', dir: 'packages/*/src/**/*.ts', oldSym: 'getReadReplica', newSym: 'acquireReadClient', oldUrl: 'https://db-ro.internal:5432', sent: '@sym:URL_02' },
    { slug: 'webhook-sig', dir: 'services/**/*.js', oldSym: 'checkHmacV1', newSym: 'verifyWebhookHmac', oldUrl: 'DEV_WEBHOOK_SECRET', sent: '@vault:webhook/secret' },
    { slug: 'cache-key', dir: 'src/cache/**/*.ts', oldSym: 'buildCacheKey', newSym: 'formatTenantCacheKey', oldUrl: 'redis://127.0.0.1:6379', sent: '@sym:URL_01' },
    { slug: 'rpc-deadline', dir: 'src/rpc/**/*.ts', oldSym: 'defaultTimeout', newSym: 'rpcDeadlineMs', oldUrl: 'https://rpc-old.internal', sent: '@sym:URL_03' },
    { slug: 'py-serializer', dir: 'app/**/*.py', oldSym: 'dump_legacy_json', newSym: 'dumps_canonical', oldUrl: 'http://127.0.0.1:8009', sent: '@sym:URL_01' },
    { slug: 'go-ctx-span', dir: 'internal/**/*.go', oldSym: 'StartLegacySpan', newSym: 'StartTraceSpan', oldUrl: 'http://otel.internal:4318', sent: '@sym:URL_02' },
    { slug: 'rs-frame-crc', dir: 'crates/*/src/**/*.rs', oldSym: 'compute_crc16_slow', newSym: 'compute_crc32c', oldUrl: 'TEST_PSK_PLACEHOLDER', sent: '@vault:modem/psk' },
    { slug: 'cs-http-retry', dir: 'src/**/*.cs', oldSym: 'CreateLegacyHandler', newSym: 'CreateResilientHandler', oldUrl: 'https://api-v1.internal', sent: '@sym:URL_01' },
    { slug: 'ts-event-bus', dir: 'src/events/**/*.ts', oldSym: 'emitSyncEvent', newSym: 'publishTypedEvent', oldUrl: '', sent: '' },
    { slug: 'js-sandbox-rel', dir: 'src/agent/**/*.js', oldSym: 'resolveLegacyPath', newSym: 'resolveSandboxedPath', oldUrl: '', sent: '' },
    { slug: 'py-tensor-shard', dir: 'trainer/**/*.py', oldSym: 'load_shard_blocking', newSym: 'stripe_shard_to_nvme', oldUrl: '', sent: '' },
  ];

  for (let i = 0; i < refactorMatrix.length; i++) {
    const rm = refactorMatrix[i];
    for (const dialect of ['da_ops', 'bf_ops']) {
      const h = dialect === 'da_ops' ? 'davai' : 'baffle';
      const plat = i % 2 === 0 ? 'win32' : 'linux';
      const cwd = plat === 'win32' ? `G:\\repo\\${rm.slug}` : `/workspace/${rm.slug}`;
      const bareSwitch = i >= 9 && dialect === 'da_ops';
      const sys = bareSwitch
        ? null
        : h === 'davai'
          ? davaiCmSys(cwd, plat)
          : baffleCmSys(cwd, plat);
      const userPrompt = rm.oldUrl
        ? `In ONE atomic \`tx\` operation, rename \`${rm.oldSym}\` to \`${rm.newSym}\` and replace \`"${rm.oldUrl}"\` with \`"${rm.sent}"\` across \`${rm.dir}\`, returning a compact summary object.`
        : `In ONE atomic \`tx\` operation, rename \`${rm.oldSym}\` to \`${rm.newSym}\` across \`${rm.dir}\` and return \`{ updatedFiles, files, occurrences }\`.`;

      const codeLines = rm.oldUrl
        ? [
            `const symHits = fileset(${JSON.stringify(rm.dir)}).containing(${JSON.stringify(rm.oldSym)});`,
            `const rSym = symHits.replaceAll(${JSON.stringify(rm.oldSym)}, ${JSON.stringify(rm.newSym)});`,
            `const urlHits = fileset(${JSON.stringify(rm.dir)}).containing(${JSON.stringify(rm.oldUrl)});`,
            `const rUrl = urlHits.replaceAll(${JSON.stringify(rm.oldUrl)}, ${JSON.stringify(rm.sent)});`,
            'const updated = [...new Set([...symHits.paths(), ...urlHits.paths()])];',
            'return { updatedFiles: updated, symReplaced: rSym, urlReplaced: rUrl };',
          ]
        : [
            `const hits = fileset(${JSON.stringify(rm.dir)}).containing(${JSON.stringify(rm.oldSym)});`,
            `const res = hits.replaceAll(${JSON.stringify(rm.oldSym)}, ${JSON.stringify(rm.newSym)});`,
            'return { updatedFiles: hits.paths(), ...res };',
          ];

      const nsName = dialect === 'da_ops' ? 'davai' : 'baffle';
      const chosenBody = [
        `Applying atomic Copy-on-Write \`tx\` across \`${rm.dir}\`.`,
        '',
        opsFence(
          dialect,
          [{ op: 'tx', description: `refactor ${rm.oldSym} -> ${rm.newSym}`, code: '@1' }],
          [{ id: '1', body: codeLines.join('\n') }],
        ),
      ].join('\n');
      const reasoning =
        `Code Mode (\`tx\` op) is enabled. Emit strictly ONE \`\`\`${dialect} JSON envelope referencing \`"code": "@1"\` followed by \`--${nsName}:1-- ... --${nsName}:end--\` to update \`${rm.dir}\` atomically and return a compact summary.`;

      const promptMsgs = [
        ...(sys ? [{ role: 'system', content: sys }] : []),
        { role: 'user', content: userPrompt },
      ];
      const rowTags = [
        'code-mode',
        'tx',
        ...(bareSwitch ? ['template-switch'] : []),
        'sovereign',
        'single-turn',
        'code',
        'has-cot',
        `dialect:${dialect}`,
        ...(rm.sent ? ['sentinel'] : []),
      ];
      const cmKw = { enable_ops: true, enable_tx: true, enable_engineer: true };

      sftRows.push({
        source: `cm-grid-${rm.slug}-${dialect}`,
        harness: h,
        dialect,
        tags: rowTags,
        chat_template_kwargs: cmKw,
        messages: [...promptMsgs, { role: 'assistant', content: chosenBody, reasoning_content: reasoning }],
      });

      // Pair with missed-tx AND inline-json-code negatives
      const negMissed = synthesizeCodeModeNegative(
        {
          dialect,
          globPattern: rm.dir,
          samplePaths: ['src/index.ts', 'src/handler.ts'],
          preferShellNegative: i % 2 === 1,
          codeBody: codeLines.join('\n'),
        },
        'code-mode-missed-tx-opportunity',
      );
      dpoPairs.push({
        source: `cm-grid-${rm.slug}-${dialect}:missed`,
        harness: h,
        tags: rowTags,
        chat_template_kwargs: cmKw,
        failureMode: 'code-mode-missed-tx-opportunity',
        prompt: promptMsgs,
        chosen: chosenBody,
        chosenReasoning: reasoning,
        rejected: negMissed.rejected,
      });

      if (i % 2 === 0) {
        const negInline = synthesizeCodeModeNegative(
          { dialect, globPattern: rm.dir, codeBody: codeLines.join('\n') },
          'code-mode-inline-json-code',
        );
        dpoPairs.push({
          source: `cm-grid-${rm.slug}-${dialect}:inline`,
          harness: h,
          tags: rowTags,
          chat_template_kwargs: cmKw,
          failureMode: 'code-mode-inline-json-code',
          prompt: promptMsgs,
          chosen: chosenBody,
          chosenReasoning: reasoning,
          rejected: negInline.rejected,
        });
      }
    }
  }

  // --- E. Targeted Precision Reinforcement: `grep` `"regex": true` on `|` alternation + Verbatim `/` Spec Prefixes ---
  const regexGrepCases = [
    { id: 'rg-win32-pastes', plat: 'win32', path: 'src', pat: 'Pastes|PromptHistory|looksLikePaste', cwd: 'baffle', cmd: 'npm test' },
    { id: 'rg-linux-auth', plat: 'linux', path: 'src/auth', pat: 'verifyJwt|refreshSession|revokeToken', cwd: '', cmd: '' },
    { id: 'rg-win32-modal', plat: 'win32', path: 'baffle_modal', pat: 'ensure_model_cached|probe_gpu_cluster|stage_dir_to_nvme', cwd: 'baffle', cmd: 'npx vitest run test/vllm-parity.test.js' },
    { id: 'rg-linux-errors', plat: 'linux', path: 'internal', pat: 'ErrTimeout|ErrConnReset|ErrClosed', cwd: '', cmd: '' },
  ];
  for (const rg of regexGrepCases) {
    const sys = buildBaffleSystemPrompt({
      codeMode: false,
      grounding: `# Project Grounding\nWorking directory: /workspace\nPlatform: ${rg.plat} (x64)`,
    });
    const promptText = rg.cmd
      ? `Working on ${rg.plat}. In ONE \`bf_ops\` batch: (1) search \`${rg.path}\` for lines matching ANY of \`${rg.pat.split('|').join('`, `')}\` in a single \`grep\` op, and (2) run \`${rg.cmd}\` inside directory \`${rg.cwd}\`.`
      : `Search \`${rg.path}\` for lines matching ANY of \`${rg.pat.split('|').join('`, `')}\` in a single \`bf_ops\` \`grep\` operation.`;
    const goodOps = [
      { op: 'grep', path: rg.path, pattern: rg.pat, regex: true },
      ...(rg.cmd ? [{ op: 'shell', cmd: rg.cmd, cwd: rg.cwd }] : []),
    ];
    const badOps = [
      { op: 'grep', path: rg.path, pattern: rg.pat },
      ...(rg.cmd ? [{ op: 'shell', cmd: rg.cmd, cwd: rg.cwd }] : []),
    ];
    const chosen = opsFence('bf_ops', goodOps);
    const rejected = opsFence('bf_ops', badOps);
    const reasoning = `\`grep\` is literal unless \`"regex": true\` is passed! Because \`"${rg.pat}"\` uses regex \`|\` alternation, we MUST set \`"regex": true\`${rg.cmd ? ` and pass \`"cwd": "${rg.cwd}"\` on \`shell\` without Unix pipes` : ''}.`;
    const pMsgs = [
      { role: 'system', content: sys },
      { role: 'user', content: promptText },
    ];
    const rTags = ['code-mode', 'sovereign', 'single-turn', 'code', 'has-cot', 'regex-grep'];
    const kw = { enable_ops: true, enable_tx: false, enable_engineer: true };
    sftRows.push({
      source: `precision-${rg.id}`,
      harness: 'baffle',
      dialect: 'bf_ops',
      tags: rTags,
      chat_template_kwargs: kw,
      messages: [...pMsgs, { role: 'assistant', content: chosen, reasoning_content: reasoning }],
    });
    dpoPairs.push({
      source: `precision-${rg.id}`,
      harness: 'baffle',
      tags: rTags,
      chat_template_kwargs: kw,
      failureMode: 'grep-missing-regex-flag',
      prompt: pMsgs,
      chosen,
      chosenReasoning: reasoning,
      rejected,
    });
  }

  // Verbatim slash-command / spec-table fidelity (never strip leading `/` on `/sip`, `/vault`, `/modal`!)
  const specCases = [
    {
      id: 'spec-slash-table-1',
      file: 'src/commands_spec.js',
      oldTxt: 'export const COMMAND_TABLE = [];',
      specBullets: [
        '- `/vault` (subs: `unlock`, `set`, `list`, `lock`)',
        '- `/modal` (subs: `spawn`, `status`, `kill`, `teardown`)',
        '- `/tx` (subs: `on`, `off`, `status`)',
      ],
      newBody: [
        'export const COMMAND_TABLE = [',
        '  { name: "/vault", subs: ["unlock", "set", "list", "lock"] },',
        '  { name: "/modal", subs: ["spawn", "status", "kill", "teardown"] },',
        '  { name: "/tx", subs: ["on", "off", "status"] },',
        '];',
      ].join('\n'),
      badBody: [
        'export const COMMAND_TABLE = [',
        '  { name: "vault", subs: ["unlock", "set", "list", "lock", "delete"] },',
        '  { name: "cloud", subs: ["spawn", "status", "kill"] },',
        '];',
      ].join('\n'),
    },
    {
      id: 'spec-slash-table-2',
      file: 'src/routes_spec.js',
      oldTxt: 'export const ENDPOINTS = [];',
      specBullets: [
        '- `/v1/models` (methods: `GET`)',
        '- `/v1/chat/completions` (methods: `POST`)',
        '- `/health` (methods: `GET`)',
      ],
      newBody: [
        'export const ENDPOINTS = [',
        '  { path: "/v1/models", methods: ["GET"] },',
        '  { path: "/v1/chat/completions", methods: ["POST"] },',
        '  { path: "/health", methods: ["GET"] },',
        '];',
      ].join('\n'),
      badBody: [
        'export const ENDPOINTS = [',
        '  { path: "models", methods: ["GET"] },',
        '  { path: "/v1/completions", methods: ["POST"] },',
        '];',
      ].join('\n'),
    },
  ];
  for (const spc of specCases) {
    const sys = buildBaffleSystemPrompt({
      codeMode: false,
      grounding: '# Project Grounding\nWorking directory: /workspace\nPlatform: linux (x64)',
    });
    const pMsgs = [
      { role: 'system', content: sys },
      {
        role: 'user',
        content:
          `Update \`${spc.file}\` using \`replace\` so it lists ONLY the exact entries documented in this authoritative spec (keep leading \`/\` prefixes verbatim; never invent aliases):\n` +
          `${spc.specBullets.join('\n')}\n\nCurrent \`${spc.file}\`:\n\`\`\`js\n${spc.oldTxt}\n\`\`\``,
      },
    ];
    const chosen = opsFence(
      'bf_ops',
      [{ op: 'replace', path: spc.file, old: spc.oldTxt, new: '@1' }],
      [{ id: '1', body: spc.newBody }],
    );
    const rejected = opsFence(
      'bf_ops',
      [{ op: 'replace', path: spc.file, old: spc.oldTxt, new: '@1' }],
      [{ id: '1', body: spc.badBody }],
    );
    const reasoning =
      'Preserve every exact string from the authoritative spec verbatim — including leading `/` characters — and do not invent extra subcommands or drop prefixes.';
    const kw = { enable_ops: true, enable_tx: false, enable_engineer: true };
    const sTags = ['sovereign', 'single-turn', 'code', 'has-cot', 'grounded-spec'];
    sftRows.push({
      source: `precision-${spc.id}`,
      harness: 'baffle',
      dialect: 'bf_ops',
      tags: sTags,
      chat_template_kwargs: kw,
      messages: [...pMsgs, { role: 'assistant', content: chosen, reasoning_content: reasoning }],
    });
    dpoPairs.push({
      source: `precision-${spc.id}`,
      harness: 'baffle',
      tags: sTags,
      chat_template_kwargs: kw,
      failureMode: 'hallucinated-field',
      prompt: pMsgs,
      chosen,
      chosenReasoning: reasoning,
      rejected,
    });
  }

  return { sftRows, dpoPairs };
}