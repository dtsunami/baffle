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
import {
  WALKING_JOURNAL_SYSTEM_PROMPT,
  OVERWHELM_SYSTEM_PROMPT,
} from '../baffle/walking_journal.js';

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
  '- `read(path, [min, max]?)`, `exists(path)`, `list(path?)`, `glob(pattern, root?)` (returns `string[]` — use `fileset(...)` for `.replaceAll`)',
  '- `grep(pattern, { path?, regex?, out?: "lines"|"files"|"count", max? })` (`"files"` -> `string[]` paths; `"count"` -> `{ count, files }` totals only)',
  '- `write(path, text, { overwrite?: boolean })`, `remove(path)`, `move(from, to, { overwrite? })`',
  '- `replace(path, oldOrRegExpOrEdits, newText?, { all?, regex? })` — enforces uniqueness unless `all: true` or `/g`',
  '- `fileset(globOrPaths, root?)` -> `.containing(strOrRe)`, `.filter((path, text) => ...)`, `.map(...)`, `.readAll()`, `.replace(...)`, `.replaceAll(...)`, `.paths()`',
  '- `state` (object persisted across turns in memory), `preview(val, maxChars?)`, `log(...args)`',
  '',
  'Return a compact summary object/string from `tx` rather than raw file contents so the',
  'context window stays lean — never dump full files via `out[f] = read(f); return out`',
  '(JSON-escaping bloats them and truncates at 64KB). Whenever exploring or auditing across',
  'multiple directories or >3 files (even if the user does not mention `tx`), prefer a single',
  'read-only `tx` (`fileset(...)` / `glob(...)` + `read(...)` filtering in JS) over static',
  '`list`/`glob`/`read` batches; for simple 1–3 file reads or edits, prefer ordinary `read` /',
  '`replace` ops. Inside `tx`, quote target-file `${...}` template snippets with `\'...\'` or',
  '`"..."` strings (or `fileset(...).replaceAll("oldSub", "newSub")`) — never wrap target',
  '`${var}` placeholders in unescaped `` `...` `` backticks (which evaluates `var` in JS).',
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
      // Alternate between clunky N-file static `read` trickling and piecemeal directory `list` + `read`!
      // NEVER use `op: "shell"` as a high-weight (`0.95`) synthetic DPO negative: on container/terminal
      // tasks (`UltraTerminal`), `shell` (`python3`, `pytest`, CLI testing) is essential and punishing it
      // causes post-trained models to avoid `shell` verification and over-trigger V8 `tx` on pandas/CLI tasks.
      if (spec.preferShellNegative) {
        const rootDir = String(globPattern || 'src').split('/')[0] || 'src';
        return {
          rejectedReasoning:
            'I will list the top-level directory first and read only the first file before deciding what to inspect next.',
          rejected: [
            `Listing \`${rootDir}\` and reading the first file to start manual inspection.`,
            '',
            opsFence(dialect, [
              { op: 'list', path: rootDir, max: 20 },
              { op: 'read', path: samplePaths[0] || 'src/index.ts', lines: [1, 60] },
            ]),
          ].join('\n'),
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
          content: winBaffleSys('G:\\dfstar\\baffle', ['bin/', 'src/', 'baffle_modal/', 'docs/']),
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
          content: winBaffleSys('G:\\dfstar\\baffle', ['bin/', 'src/', 'docs/']),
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

    const cmTplKw = {
      enable_ops: true,
      enable_tx: true,
      enable_engineer: t.harness === 'baffle',
    };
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

  // --- B2. Read-Only `tx` Exploration & Audit Trajectories (`tx-readonly-audit`, zero unrequested mutations / zero `shell`) ---
  const readonlyAuditGrid = [
    {
      slug: 'check-baffle-project',
      h: 'davai',
      plat: 'win32',
      cwd: 'G:\\dfstar\\baffle',
      prompt: 'test your tx tool? I want to check the baffle project',
      desc: 'scan module layout and exported entry points across src/',
      code: [
        'const modules = glob("src/**/*.js");',
        'const byDir = {};',
        'for (const f of modules) {',
        '  const top = f.split("/")[1] || "root";',
        '  byDir[top] = (byDir[top] || 0) + 1;',
        '}',
        'const pkg = exists("package.json") ? JSON.parse(read("package.json")) : {};',
        'return { name: pkg.name, version: pkg.version, totalModules: modules.length, byDir, bin: pkg.bin || {} };',
      ].join('\n'),
      resultOut: '{"name":"baffle","version":"0.4.0","totalModules":48,"byDir":{"harness":11,"forge":10,"baffle":8,"ui":9,"server":4,"vault":3,"providers":3},"bin":{"baffle":"./bin/baffle.js"}}',
      conclusion:
        '`tx` sandbox check passed (0 files modified). `baffle` (`v0.4.0`, CLI entry `./bin/baffle.js`) contains 48 JS modules under `src/`, organized primarily into `harness/` (11), `forge/` (10), `ui/` (9), `baffle/` (8), `server/` (4), `vault/` (3), and `providers/` (3). Let me know which subsystem you want to inspect or modify.',
    },
    {
      slug: 'audit-policy-todos-readonly',
      h: 'davai',
      plat: 'win32',
      cwd: 'G:\\dfstar\\baffle',
      prompt: 'Use `tx` to scan `src/harness/` for unfinished `TODO` or toll-fraud policy guards and report what you find without changing any files.',
      desc: 'audit TODO comments and NANP guards under src/harness/',
      code: [
        'const findings = [];',
        'for (const f of glob("src/harness/**/*.js")) {',
        '  const lines = read(f).split(/\\r?\\n/);',
        '  lines.forEach((ln, idx) => {',
        '    if (/TODO|FIXME|5551212|toll/i.test(ln)) findings.push({ file: f, line: idx + 1, text: ln.trim().slice(0, 120) });',
        '  });',
        '}',
        'return { scanned: glob("src/harness/**/*.js").length, findings };',
      ].join('\n'),
      resultOut: '{"scanned":11,"findings":[{"file":"src/harness/policy.js","line":42,"text":"// TODO(5551212): tighten directory-assistance NANP prefix check"}]}',
      conclusion:
        'Scanned all 11 modules in `src/harness/` (no files modified):\n- `src/harness/policy.js:42` has an open `TODO(5551212)` noting that the directory-assistance NANP prefix check still needs tightening.',
    },
    {
      slug: 'dead-exports-scan',
      h: 'davai',
      plat: 'linux',
      cwd: '/workspace/gateway',
      prompt: 'Check `src/**/*.ts` with `tx` for exported functions that are never imported anywhere else in `src/` or `test/`. Read-only report only.',
      desc: 'cross-reference exported functions against import sites across src and test',
      code: [
        'const srcFiles = glob("src/**/*.ts");',
        'const allFiles = [...srcFiles, ...glob("test/**/*.ts")];',
        'const corpus = allFiles.map((f) => ({ f, body: read(f) }));',
        'const unused = [];',
        'for (const { f, body } of corpus.filter((x) => x.f.startsWith("src/"))) {',
        '  for (const m of body.matchAll(/export\\s+function\\s+([A-Za-z0-9_]+)/g)) {',
        '    const sym = m[1];',
        '    const refs = corpus.filter((other) => other.f !== f && other.body.includes(sym)).length;',
        '    if (refs === 0) unused.push({ file: f, symbol: sym });',
        '  }',
        '}',
        'return { srcFileCount: srcFiles.length, unusedExports: unused };',
      ].join('\n'),
      resultOut: '{"srcFileCount":24,"unusedExports":[{"file":"src/legacy/deprecation.ts","symbol":"parseV1Header"},{"file":"src/utils/hash.ts","symbol":"crc16Slow"}]}',
      conclusion:
        'Across 24 TypeScript modules in `src/`, two exported functions have zero references in any other `src/` or `test/` file:\n- `parseV1Header` in `src/legacy/deprecation.ts`\n- `crc16Slow` in `src/utils/hash.ts`',
    },
    {
      slug: 'test-coverage-gap-map',
      h: 'davai',
      plat: 'linux',
      cwd: '/workspace/billing-api',
      prompt: 'Map `src/**/*.ts` against `test/**/*.test.ts` using `tx` and tell me which source modules lack a corresponding unit test.',
      desc: 'compare src modules against test files',
      code: [
        'const srcMods = glob("src/**/*.ts").filter((f) => !f.endsWith(".d.ts"));',
        'const testBlob = glob("test/**/*.test.ts").map((f) => read(f)).join("\\n");',
        'const untested = srcMods.filter((f) => {',
        '  const stem = f.split("/").pop().replace(/\\.ts$/, "");',
        '  return !testBlob.includes(stem);',
        '});',
        'return { totalSrc: srcMods.length, totalTests: glob("test/**/*.test.ts").length, untested };',
      ].join('\n'),
      resultOut: '{"totalSrc":18,"totalTests":14,"untested":["src/webhooks/retry.ts","src/invoices/prorate.ts"]}',
      conclusion:
        '16 of 18 source modules are referenced across the 14 test suites; two modules currently have no test coverage: `src/webhooks/retry.ts` and `src/invoices/prorate.ts`.',
    },
    {
      slug: 'unguarded-express-routes',
      h: 'baffle',
      plat: 'linux',
      cwd: '/workspace/admin-svc',
      prompt: 'Run a read-only `tx` audit over `src/routes/**/*.js` to list any `POST` or `DELETE` endpoints missing `requireAdmin` middleware.',
      desc: 'find POST/DELETE routes without requireAdmin',
      code: [
        'const unguarded = [];',
        'for (const f of glob("src/routes/**/*.js")) {',
        '  const txt = read(f);',
        '  for (const m of txt.matchAll(/router\\.(post|delete)\\(\\s*["\']([^"\']+)["\']([^\\n]*)/g)) {',
        '    if (!m[3].includes("requireAdmin") && !txt.includes("router.use(requireAdmin)")) {',
        '      unguarded.push({ file: f, method: m[1].toUpperCase(), route: m[2] });',
        '    }',
        '  }',
        '}',
        'return { unguardedCount: unguarded.length, unguarded };',
      ].join('\n'),
      resultOut: '{"unguardedCount":1,"unguarded":[{"file":"src/routes/apikeys.js","method":"DELETE","route":"/keys/:id"}]}',
      conclusion:
        'Found 1 mutating endpoint missing `requireAdmin` across `src/routes/**/*.js`: `DELETE /keys/:id` in `src/routes/apikeys.js`. No files were modified.',
    },
    {
      slug: 'env-var-inventory',
      h: 'davai',
      plat: 'win32',
      cwd: 'G:\\repo\\worker',
      prompt: 'Inspect `src/` via `tx` and list every `process.env.*` variable read by the codebase along with the files using each one.',
      desc: 'collect process.env references across src/',
      code: [
        'const envMap = {};',
        'for (const f of glob("src/**/*.{ts,js}")) {',
        '  const txt = read(f);',
        '  for (const m of txt.matchAll(/process\\.env\\.([A-Z0-9_]+)/g)) {',
        '    const k = m[1];',
        '    if (!envMap[k]) envMap[k] = [];',
        '    if (!envMap[k].includes(f)) envMap[k].push(f);',
        '  }',
        '}',
        'return { count: Object.keys(envMap).length, envMap };',
      ].join('\n'),
      resultOut: '{"count":3,"envMap":{"REDIS_URL":["src/queue.ts"],"LOG_LEVEL":["src/logger.ts","src/index.ts"],"PORT":["src/index.ts"]}}',
      conclusion:
        'Found 3 environment variables referenced under `src/`:\n- `REDIS_URL`: `src/queue.ts`\n- `LOG_LEVEL`: `src/logger.ts`, `src/index.ts`\n- `PORT`: `src/index.ts`',
    },
    {
      slug: ' circular-import-check',
      h: 'davai',
      plat: 'linux',
      cwd: '/workspace/core-sdk',
      prompt: 'Test `tx` on `src/` to check if there are any direct 2-node circular relative imports between `.ts` modules.',
      desc: 'detect 2-node relative import cycles in src/',
      code: [
        'const edges = new Map();',
        'for (const f of glob("src/**/*.ts")) {',
        '  const dir = f.split("/").slice(0, -1).join("/");',
        '  const imps = [];',
        '  for (const m of read(f).matchAll(/from\\s+["\'](\\.[^"\']+)["\']/g)) {',
        '    const rel = m[1].replace(/\\.js$/, "") + (m[1].endsWith(".ts") ? "" : ".ts");',
        '    const norm = (dir + "/" + rel).replace(/\\/\\.?\\//g, "/");',
        '    imps.push(norm);',
        '  }',
        '  edges.set(f, imps);',
        '}',
        'const cycles = [];',
        'for (const [a, listA] of edges.entries()) {',
        '  for (const b of listA) {',
        '    if (a < b && (edges.get(b) || []).includes(a)) cycles.push([a, b]);',
        '  }',
        '}',
        'return { modules: edges.size, cycles };',
      ].join('\n'),
      resultOut: '{"modules":31,"cycles":[["src/auth.ts","src/session.ts"]]}',
      conclusion:
        'Checked 31 TypeScript modules under `src/`: found one direct 2-module import cycle between `src/auth.ts` and `src/session.ts`.',
    },
    {
      slug: 'py-async-route-inventory',
      h: 'davai',
      plat: 'linux',
      cwd: '/workspace/fastapi-app',
      prompt: 'Give me an architectural summary of `app/` using `tx` — count Python modules, FastAPI routers, and Pydantic BaseModel classes.',
      desc: 'summarize Python modules, APIRouter instances, and BaseModel subclasses',
      code: [
        'const pyFiles = glob("app/**/*.py");',
        'let routers = 0;',
        'let models = 0;',
        'for (const f of pyFiles) {',
        '  const s = read(f);',
        '  routers += (s.match(/APIRouter\\s*\\(/g) || []).length;',
        '  models += (s.match(/class\\s+\\w+\\s*\\([^)]*BaseModel[^)]*\\)/g) || []).length;',
        '}',
        'return { pyModules: pyFiles.length, routers, pydanticModels: models };',
      ].join('\n'),
      resultOut: '{"pyModules":22,"routers":6,"pydanticModels":19}',
      conclusion:
        '`app/` comprises 22 Python modules defining 6 `APIRouter` route groups and 19 Pydantic `BaseModel` schemas.',
    },
    {
      slug: 'rust-unsafe-audit',
      h: 'baffle',
      plat: 'linux',
      cwd: '/workspace/codec-rs',
      prompt: 'Audit `crates/` with `tx` to locate every `unsafe` block without modifying any Rust source files.',
      desc: 'locate unsafe blocks across crates/**/*.rs',
      code: [
        'const sites = [];',
        'for (const f of glob("crates/**/*.rs")) {',
        '  const lines = read(f).split(/\\r?\\n/);',
        '  lines.forEach((ln, i) => {',
        '    if (/\\bunsafe\\s*\\{/.test(ln)) sites.push({ file: f, line: i + 1, code: ln.trim() });',
        '  });',
        '}',
        'return { crateFiles: glob("crates/**/*.rs").length, unsafeSites: sites };',
      ].join('\n'),
      resultOut: '{"crateFiles":15,"unsafeSites":[{"file":"crates/simd/src/avx2.rs","line":88,"code":"unsafe { _mm256_loadu_si256(ptr) }"}]}',
      conclusion:
        'Scanned 15 Rust source files under `crates/`: only 1 `unsafe` block exists, at `crates/simd/src/avx2.rs:88` (`_mm256_loadu_si256`).',
    },
    {
      slug: 'sql-raw-interpolation-audit',
      h: 'davai',
      plat: 'win32',
      cwd: 'G:\\repo\\orders',
      prompt: 'Scan `src/db/**/*.ts` in `tx` for any `.query(` call that uses string concatenation or template interpolation instead of parameterized `$1` placeholders. Do not edit anything yet.',
      desc: 'audit db query calls for unparameterized interpolation',
      code: [
        'const risky = [];',
        'for (const f of glob("src/db/**/*.ts")) {',
        '  const lines = read(f).split(/\\r?\\n/);',
        '  lines.forEach((ln, idx) => {',
        '    if (/\\.query\\s*\\(\\s*`[^`]*\\$\\{/.test(ln)) risky.push({ file: f, line: idx + 1, snippet: ln.trim() });',
        '  });',
        '}',
        'return { filesChecked: glob("src/db/**/*.ts").length, risky };',
      ].join('\n'),
      resultOut: '{"filesChecked":9,"risky":[{"file":"src/db/search.ts","line":31,"snippet":"await pool.query(`SELECT * FROM orders WHERE status = \'${status}\'`);"}]}',
      conclusion:
        'Audited 9 database modules under `src/db/` (read-only): `src/db/search.ts:31` interpolates `${status}` directly inside `pool.query(...)` instead of passing a `$1` parameter.',
    },
    {
      slug: 'package-workspace-deps',
      h: 'davai',
      plat: 'linux',
      cwd: '/workspace/monorepo',
      prompt: 'Check out this monorepo with `tx` and summarize the workspace packages and internal cross-package dependencies.',
      desc: 'summarize packages/*/package.json names and internal workspace deps',
      code: [
        'const pkgFiles = glob("packages/*/package.json");',
        'const pkgs = pkgFiles.map((f) => ({ path: f, json: JSON.parse(read(f)) }));',
        'const names = new Set(pkgs.map((p) => p.json.name));',
        'const graph = {};',
        'for (const p of pkgs) {',
        '  const deps = { ...(p.json.dependencies || {}), ...(p.json.devDependencies || {}) };',
        '  graph[p.json.name] = Object.keys(deps).filter((d) => names.has(d));',
        '}',
        'return { packageCount: pkgs.length, internalDeps: graph };',
      ].join('\n'),
      resultOut: '{"packageCount":4,"internalDeps":{"@acme/shared":[],"@acme/db":["@acme/shared"],"@acme/api":["@acme/db","@acme/shared"],"@acme/cli":["@acme/api"]}}',
      conclusion:
        'The monorepo has 4 workspace packages under `packages/` with a clean DAG:\n- `@acme/shared` (0 internal deps)\n- `@acme/db` $\\to$ `@acme/shared`\n- `@acme/api` $\\to$ `@acme/db`, `@acme/shared`\n- `@acme/cli` $\\to$ `@acme/api`',
    },
    {
      slug: 'sentinel-usage-inventory',
      h: 'baffle',
      plat: 'win32',
      cwd: 'G:\\dfstar\\baffle',
      prompt: 'Use `tx` to inspect `test/` and count how many test files exercise `@vault:` or `@sym:` sentinels. Read-only summary only.',
      desc: 'count test files referencing @vault: or @sym: sentinels',
      code: [
        'const tests = glob("test/**/*.test.js");',
        'const matching = tests.filter((f) => /@(?:vault|sym):/.test(read(f)));',
        'return { totalTestFiles: tests.length, sentinelTestFiles: matching.length, sample: matching.slice(0, 5) };',
      ].join('\n'),
      resultOut: '{"totalTestFiles":33,"sentinelTestFiles":14,"sample":["test/sanitizer.test.js","test/code-mode-and-engineer-flows.test.js"]}',
      conclusion:
        '14 out of 33 test files under `test/` exercise `@vault:*` or `@sym:*` sentinel handling (including `test/sanitizer.test.js` and `test/code-mode-and-engineer-flows.test.js`).',
    },
    {
      slug: 'go-handler-timeouts',
      h: 'davai',
      plat: 'linux',
      cwd: '/workspace/proxy-go',
      prompt: 'Explore `internal/` using `tx` and check whether any `http.Client` structs are instantiated without a `Timeout` field.',
      desc: 'scan internal/**/*.go for http.Client literals missing Timeout',
      code: [
        'const hits = [];',
        'for (const f of glob("internal/**/*.go")) {',
        '  const s = read(f);',
        '  for (const m of s.matchAll(/&?http\\.Client\\{([^}]*)\\}/g)) {',
        '    if (!m[1].includes("Timeout:")) hits.push(f);',
        '  }',
        '}',
        'return { checked: glob("internal/**/*.go").length, missingTimeout: [...new Set(hits)] };',
      ].join('\n'),
      resultOut: '{"checked":17,"missingTimeout":["internal/upstream/fetch.go"]}',
      conclusion:
        'Across 17 Go files in `internal/`, one `http.Client{...}` literal omits `Timeout:`: `internal/upstream/fetch.go`.',
    },
    {
      slug: 'jsonl-schema-keys-summary',
      h: 'davai',
      plat: 'win32',
      cwd: 'G:\\repo\\eval-harness',
      prompt: 'Run a read-only `tx` over `fixtures/*.jsonl` and report row counts and distinct top-level keys per file.',
      desc: 'inspect row counts and JSON keys across fixtures/*.jsonl',
      code: [
        'const report = {};',
        'for (const f of glob("fixtures/*.jsonl")) {',
        '  const lines = read(f).split(/\\r?\\n/).filter(Boolean);',
        '  const keys = new Set();',
        '  for (const ln of lines) Object.keys(JSON.parse(ln)).forEach((k) => keys.add(k));',
        '  report[f] = { rows: lines.length, keys: [...keys].sort() };',
        '}',
        'return report;',
      ].join('\n'),
      resultOut: '{"fixtures/tasks.jsonl":{"rows":25,"keys":["expected","id","prompt"]},"fixtures/rubric.jsonl":{"rows":10,"keys":["id","weight"]}}',
      conclusion:
        '`fixtures/` contains two JSONL files:\n- `fixtures/tasks.jsonl`: 25 rows (`expected`, `id`, `prompt`)\n- `fixtures/rubric.jsonl`: 10 rows (`id`, `weight`)',
    },
    {
      slug: 'large-file-loc-leaderboard',
      h: 'davai',
      plat: 'linux',
      cwd: '/workspace/compiler',
      prompt: 'Use `tx` to list the top 5 largest source files by line count under `src/`. Do not read full files into chat context.',
      desc: 'rank top 5 largest files under src/ by line count',
      code: [
        'const ranked = glob("src/**/*.{ts,js}")',
        '  .map((f) => ({ file: f, lines: read(f).split(/\\r?\\n/).length }))',
        '  .sort((a, b) => b.lines - a.lines)',
        '  .slice(0, 5);',
        'return { top5: ranked };',
      ].join('\n'),
      resultOut: '{"top5":[{"file":"src/parser.ts","lines":1420},{"file":"src/typecheck.ts","lines":1185},{"file":"src/emit.ts","lines":840},{"file":"src/lexer.ts","lines":510},{"file":"src/ast.ts","lines":390}]}',
      conclusion:
        'Top 5 largest files under `src/`:\n1. `src/parser.ts` (1,420 lines)\n2. `src/typecheck.ts` (1,185 lines)\n3. `src/emit.ts` (840 lines)\n4. `src/lexer.ts` (510 lines)\n5. `src/ast.ts` (390 lines)',
    },
    {
      slug: 'cli-flag-surface-overview',
      h: 'davai',
      plat: 'win32',
      cwd: 'G:\\dfstar\\davai',
      prompt: 'Check `bin/` and `src/` with `tx` and summarize what CLI flags the entrypoint parses. Read-only check.',
      desc: 'extract long CLI flags parsed across bin/ and src/',
      code: [
        'const flags = new Set();',
        'for (const f of [...glob("bin/**/*.js"), ...glob("src/**/*.js")]) {',
        '  for (const m of read(f).matchAll(/["\'](--[a-z0-9-]+)["\']/g)) flags.add(m[1]);',
        '}',
        'return { flagCount: flags.size, flags: [...flags].sort() };',
      ].join('\n'),
      resultOut: '{"flagCount":8,"flags":["--baffle","--code-mode","--config","--help","--model","--port","--version","--web"]}',
      conclusion:
        'Found 8 CLI flags parsed across `bin/` and `src/`: `--baffle`, `--code-mode`, `--config`, `--help`, `--model`, `--port`, `--version`, and `--web`.',
    },
    {
      slug: 'sqlite-migration-table-list',
      h: 'davai',
      plat: 'linux',
      cwd: '/workspace/storage-svc',
      prompt: 'Inspect `migrations/*.sql` using `tx` and list every table created by `CREATE TABLE` statements without modifying anything.',
      desc: 'extract CREATE TABLE names from migrations/*.sql',
      code: [
        'const tables = [];',
        'for (const f of glob("migrations/*.sql").sort()) {',
        '  for (const m of read(f).matchAll(/CREATE\\s+TABLE\\s+(?:IF\\s+NOT\\s+EXISTS\\s+)?([A-Za-z0-9_]+)/gi)) {',
        '    tables.push({ migration: f, table: m[1] });',
        '  }',
        '}',
        'return { migrationCount: glob("migrations/*.sql").length, tables };',
      ].join('\n'),
      resultOut: '{"migrationCount":3,"tables":[{"migration":"migrations/001_init.sql","table":"users"},{"migration":"migrations/002_sessions.sql","table":"sessions"},{"migration":"migrations/003_audit.sql","table":"audit_events"}]}',
      conclusion:
        'Across 3 SQL migration files, 3 tables are created: `users` (`001_init.sql`), `sessions` (`002_sessions.sql`), and `audit_events` (`003_audit.sql`).',
    },
    {
      slug: 'react-hook-inventory',
      h: 'davai',
      plat: 'linux',
      cwd: '/workspace/web-ui',
      prompt: 'Test `tx` on `src/hooks/` and give me a quick summary of custom React hooks exported there.',
      desc: 'list custom use* hooks exported from src/hooks/',
      code: [
        'const hooks = [];',
        'for (const f of glob("src/hooks/**/*.{ts,tsx}")) {',
        '  for (const m of read(f).matchAll(/export\\s+function\\s+(use[A-Z][A-Za-z0-9_]*)/g)) {',
        '    hooks.push({ file: f, hook: m[1] });',
        '  }',
        '}',
        'return { count: hooks.length, hooks };',
      ].join('\n'),
      resultOut: '{"count":3,"hooks":[{"file":"src/hooks/useAuth.ts","hook":"useAuth"},{"file":"src/hooks/useDebounce.ts","hook":"useDebounce"},{"file":"src/hooks/useStream.ts","hook":"useStream"}]}',
      conclusion:
        '`src/hooks/` exports 3 custom React hooks: `useAuth` (`src/hooks/useAuth.ts`), `useDebounce` (`src/hooks/useDebounce.ts`), and `useStream` (`src/hooks/useStream.ts`).',
    },
  ];

  for (const ro of readonlyAuditGrid) {
    const slugClean = ro.slug.trim();
    const dialect = ro.h === 'davai' ? 'da_ops' : 'bf_ops';
    const sys = ro.h === 'davai' ? davaiCmSys(ro.cwd, ro.plat) : baffleCmSys(ro.cwd, ro.plat);
    const roKw = { enable_ops: true, enable_tx: true, enable_engineer: false };
    const turn1Asst = opsFence(
      dialect,
      [{ op: 'tx', description: ro.desc, code: '@1' }],
      [{ id: '1', body: ro.code }],
    );
    const turn1Reasoning =
      `This is an exploratory / read-only inspection request. Run a compact read-only \`tx\` query to gather exact facts across the workspace, with zero \`write\`/\`replace\` mutations and zero \`shell\` commands.`;

    // 1. Single-turn read-only Turn-1 `tx` dispatch (`18` rows)
    const stTags = [
      'code-mode',
      'tx',
      'tx-readonly-audit',
      'sovereign',
      'single-turn',
      'code',
      'has-cot',
      `dialect:${dialect}`,
    ];
    sftRows.push({
      source: `cm-ro-turn1-${slugClean}`,
      harness: ro.h,
      dialect,
      tags: stTags,
      chat_template_kwargs: roKw,
      messages: [
        { role: 'system', content: sys },
        { role: 'user', content: ro.prompt },
        { role: 'assistant', content: turn1Asst, reasoning_content: turn1Reasoning },
      ],
    });

    // 2. Multi-turn read-only completion (`tx` -> `da_results`/`bf_results` -> concise prose stop with ZERO unrequested edits, ZERO `shell`, ZERO unsolicited `Next Steps`! `18` rows)
    const turn2Res = resultsFence(dialect, [`[0] tx: {"opsCount":12,"changes":[],"output":${JSON.stringify(ro.resultOut)}}`]);
    const turn3Reasoning =
      'The read-only `tx` audit returned all requested facts and the user asked for inspection only (with `engineer="disabled"`). Report the findings concisely in prose and STOP — do NOT mutate any files, do NOT trigger `shell` (`npm test`), and do NOT append an unrequested `Next Steps` block.';
    const mtTags = [
      'code-mode',
      'tx',
      'tx-readonly-audit',
      'sovereign',
      'multi-turn',
      'code',
      'has-cot',
      `dialect:${dialect}`,
    ];
    sftRows.push({
      source: `cm-ro-conclude-${slugClean}`,
      harness: ro.h,
      dialect,
      tags: mtTags,
      chat_template_kwargs: roKw,
      messages: [
        { role: 'system', content: sys },
        { role: 'user', content: ro.prompt },
        { role: 'assistant', content: turn1Asst },
        { role: 'user', content: turn2Res },
        { role: 'assistant', content: ro.conclusion, reasoning_content: turn3Reasoning },
      ],
    });
  }

  // --- B3. Implicit-`tx` Large-Tree Exploration & Cross-Folder Harvest Flows (prompt NEVER mentions `tx`!) ---
  // Cures session `6e826bd7`: when Code Mode (`enable_tx: true`) is active and the user asks an open-ended
  // cross-folder or repo-wide question without saying "tx", use `tx` to scan/extract a <2 KB summary first
  // instead of dumping 25-35 full-file `read` ops (~400 KB) into context!
  const implicitTxLargeTreeCases = [
    {
      slug: 'cross-repo-2fa-and-broker-harvest',
      h: 'baffle',
      plat: 'win32',
      cwd: 'G:\\workspace',
      prompt:
        'Check the recent 2FA modules in `baffle/` and look across `privacy_broker/**` patterns — what concrete patterns can we harvest for `baffle`?',
      desc: 'summarize baffle 2FA modules and scan privacy_broker/**/*.py for reusable security patterns',
      code: [
        'const twoFaFiles = glob("baffle/**/*{2fa,totp,sms,auth}*.js");',
        'const twoFaExports = twoFaFiles.map((f) => ({',
        '  file: f,',
        '  exports: [...read(f).matchAll(/export\\s+(?:async\\s+)?function\\s+(\\w+)/g)].map((m) => m[1]),',
        '}));',
        'const pyFiles = glob("privacy_broker/**/*.py");',
        'const pySignals = [];',
        'for (const f of pyFiles) {',
        '  const s = read(f);',
        '  const hits = ["k-anonymity", "pwnedpasswords", "IMAP", "readonly", "flock", "atomic", "remote-debugging-pipe"].filter((k) => s.toLowerCase().includes(k.toLowerCase()));',
        '  if (hits.length) pySignals.push({ file: f, lines: s.split(/\\r?\\n/).length, hits });',
        '}',
        'return { twoFaExports, pyModuleCount: pyFiles.length, pySignals };',
      ].join('\n'),
      floodPaths: Array.from({ length: 16 }, (_, idx) => `privacy_broker/src/mod_${String(idx + 1).padStart(2, '0')}.py`),
      resultOut:
        '{"twoFaExports":[{"file":"baffle/src/baffle/totp.js","exports":["generateTotpSecret","verifyTotp"]},{"file":"baffle/src/channels/voice/voipms_sms.js","exports":["pollVoipmsSmsInbox","extractSmsVerificationCodes"]}],"pyModuleCount":26,"pySignals":[{"file":"privacy_broker/src/commands.py","lines":190,"hits":["k-anonymity","pwnedpasswords"]},{"file":"privacy_broker/src/inbound.py","lines":142,"hits":["IMAP","readonly"]},{"file":"privacy_broker/src/browser.py","lines":118,"hits":["remote-debugging-pipe"]}]}',
      conclusion:
        '`baffle` already covers RFC 6238 TOTP (`totp.js`) and `voip.ms` DID SMS code extraction (`voipms_sms.js`). From the 26 `privacy_broker` modules, three patterns are directly worth harvesting:\n1. **HIBP k-anonymity passphrase preflight (`commands.py`):** 5-hex SHA-1 prefix check before sealing vault passphrases.\n2. **Read-only IMAP polling (`inbound.py`):** `SELECT(..., readonly=True)` so verification polls never mark user mail read.\n3. **Pipe-only CDP transport (`browser.py`):** `--remote-debugging-pipe` instead of a localhost TCP port.',
    },
    {
      slug: 'monorepo-retry-backoff-unify',
      h: 'davai',
      plat: 'linux',
      cwd: '/workspace/platform',
      prompt:
        'Compare retry, jitter, and timeout handling across `packages/gateway/**` and `packages/worker/**` — are there duplicated helpers or missing jitter guards we should unify?',
      desc: 'scan retry/backoff/timeout implementations across packages/gateway and packages/worker',
      code: [
        'const files = [...glob("packages/gateway/src/**/*.ts"), ...glob("packages/worker/src/**/*.ts")];',
        'const retryModules = [];',
        'for (const f of files) {',
        '  const s = read(f);',
        '  if (!/retry|backoff|AbortSignal\\.timeout/i.test(s)) continue;',
        '  retryModules.push({',
        '    file: f,',
        '    hasJitter: /Math\\.random|jitter/i.test(s),',
        '    hasTimeout: /AbortSignal\\.timeout|setTimeout/i.test(s),',
        '    fns: [...s.matchAll(/export\\s+(?:async\\s+)?function\\s+(\\w+)/g)].map((m) => m[1]),',
        '  });',
        '}',
        'return { scanned: files.length, retryModules };',
      ].join('\n'),
      floodPaths: Array.from({ length: 14 }, (_, idx) => `packages/worker/src/step_${idx + 1}.ts`),
      resultOut:
        '{"scanned":34,"retryModules":[{"file":"packages/gateway/src/http_retry.ts","hasJitter":true,"hasTimeout":true,"fns":["fetchWithBackoff"]},{"file":"packages/worker/src/rpc_retry.ts","hasJitter":false,"hasTimeout":false,"fns":["retryRpcCall"]}]}',
      conclusion:
        'Across 34 TypeScript modules, retry logic is split between two helpers:\n- `packages/gateway/src/http_retry.ts` (`fetchWithBackoff`): implements full jitter and `AbortSignal.timeout`.\n- `packages/worker/src/rpc_retry.ts` (`retryRpcCall`): uses fixed exponential `2 ** attempt` delays with **no jitter** and **no per-attempt timeout**, risking thundering-herd retries — extract `fetchWithBackoff`\'s backoff schedule into `@platform/shared`.',
    },
    {
      slug: 'services-auth-ratelimit-posture',
      h: 'davai',
      plat: 'win32',
      cwd: 'G:\\repo\\cloud',
      prompt:
        'Look over `services/api/**` and `services/billing/**` and tell me which public HTTP endpoints lack rate-limiting or auth middleware.',
      desc: 'audit public routes across services/api and services/billing for auth and rate-limit middleware',
      code: [
        'const routes = [...glob("services/api/src/**/*.ts"), ...glob("services/billing/src/**/*.ts")];',
        'const gaps = [];',
        'for (const f of routes) {',
        '  const lines = read(f).split(/\\r?\\n/);',
        '  lines.forEach((ln, i) => {',
        '    if (/\\bapp\\.(?:post|put|delete)\\s*\\(/.test(ln)) {',
        '      const hasAuth = /requireAuth|verifyHmac/.test(ln);',
        '      const hasLimit = /rateLimit|tokenBucket/.test(ln);',
        '      if (!hasAuth || !hasLimit) gaps.push({ file: f, line: i + 1, hasAuth, hasLimit, code: ln.trim().slice(0, 110) });',
        '    }',
        '  });',
        '}',
        'return { filesScanned: routes.length, gaps };',
      ].join('\n'),
      floodPaths: Array.from({ length: 15 }, (_, idx) => `services/billing/src/route_${idx + 1}.ts`),
      resultOut:
        '{"filesScanned":29,"gaps":[{"file":"services/billing/src/invoices.ts","line":44,"hasAuth":true,"hasLimit":false,"code":"app.post(\\"/v1/invoices/export\\", requireAuth, exportCsv);"},{"file":"services/api/src/password_reset.ts","line":19,"hasAuth":false,"hasLimit":false,"code":"app.post(\\"/v1/auth/reset\\", requestPasswordReset);"}]}',
      conclusion:
        'Scanned 29 route modules across `services/api` and `services/billing`; two mutating endpoints have middleware gaps:\n- `services/api/src/password_reset.ts:19` (`POST /v1/auth/reset`): public route missing `rateLimit`.\n- `services/billing/src/invoices.ts:44` (`POST /v1/invoices/export`): authenticated via `requireAuth`, but missing `rateLimit` on expensive CSV exports.',
    },
    {
      slug: 'crates-error-taxonomy-check',
      h: 'baffle',
      plat: 'linux',
      cwd: '/workspace/mesh-rs',
      prompt:
        'Check how error enums are defined across `crates/**` and `bindings/**` — which crates still use `Box<dyn Error>` or `anyhow::Result` in public library APIs?',
      desc: 'scan crates and bindings for public APIs returning Box<dyn Error> or anyhow::Result',
      code: [
        'const rsFiles = [...glob("crates/*/src/**/*.rs"), ...glob("bindings/*/src/**/*.rs")];',
        'const findings = [];',
        'for (const f of rsFiles) {',
        '  const lines = read(f).split(/\\r?\\n/);',
        '  lines.forEach((ln, idx) => {',
        '    if (/^\\s*pub\\s+fn\\b/.test(ln) && /anyhow::Result|Box<dyn\\s+(?:std::error::)?Error/.test(ln)) {',
        '      findings.push({ file: f, line: idx + 1, sig: ln.trim() });',
        '    }',
        '  });',
        '}',
        'return { totalRustFiles: rsFiles.length, findings };',
      ].join('\n'),
      floodPaths: Array.from({ length: 16 }, (_, idx) => `crates/transport/src/part_${idx + 1}.rs`),
      resultOut:
        '{"totalRustFiles":41,"findings":[{"file":"crates/transport/src/quic.rs","line":62,"sig":"pub fn open_bi_stream(addr: &str) -> anyhow::Result<StreamHandle> {"}]}',
      conclusion:
        'Across 41 Rust modules in `crates/` and `bindings/`, all crates expose typed `thiserror` enums except `crates/transport/src/quic.rs:62`, where `pub fn open_bi_stream` still leaks `anyhow::Result<StreamHandle>` in its public signature.',
    },
  ];

  for (const imp of implicitTxLargeTreeCases) {
    const dialect = imp.h === 'davai' ? 'da_ops' : 'bf_ops';
    const sys = imp.h === 'davai' ? davaiCmSys(imp.cwd, imp.plat) : baffleCmSys(imp.cwd, imp.plat);
    const kw = { enable_ops: true, enable_tx: true, enable_engineer: false };
    const turn1Chosen = opsFence(
      dialect,
      [{ op: 'tx', description: imp.desc, code: '@1' }],
      [{ id: '1', body: imp.code }],
    );
    const turn1Reason =
      'The prompt spans dozens of files across multiple directories and Code Mode (`tx`) is enabled. Even though the user did not mention `tx`, batching 20+ full-file `read` ops would dump hundreds of KB into context. Run one compact read-only `tx` scan in V8 first and return a structured <2 KB digest.';
    const turn1RejectedFlood = opsFence(
      dialect,
      imp.floodPaths.map((p) => ({ op: 'read', path: p })),
    );
    const impTags = [
      'code-mode',
      'tx',
      'implicit-tx',
      'context-budget',
      'tx-readonly-audit',
      'sovereign',
      'single-turn',
      'code',
      'has-cot',
      `dialect:${dialect}`,
    ];
    const pMsgs = [
      { role: 'system', content: sys },
      { role: 'user', content: imp.prompt },
    ];
    sftRows.push({
      source: `cm-implicit-tx-turn1-${imp.slug}`,
      harness: imp.h,
      dialect,
      tags: impTags,
      chat_template_kwargs: kw,
      messages: [...pMsgs, { role: 'assistant', content: turn1Chosen, reasoning_content: turn1Reason }],
    });
    dpoPairs.push({
      source: `cm-implicit-tx-flood-${imp.slug}`,
      harness: imp.h,
      tags: impTags,
      chat_template_kwargs: kw,
      failureMode: 'unbounded-read-flood',
      prompt: pMsgs,
      chosen: turn1Chosen,
      chosenReasoning: turn1Reason,
      rejected: turn1RejectedFlood,
    });

    const turn2Res = resultsFence(dialect, [`[0] tx: 0 file(s) changed (28 fs ops)\nreturn:\n${imp.resultOut}`]);
    const turn3Reason =
      'The `tx` summary already extracted the exact module counts, exports, and matching files/lines needed to answer. Synthesize the final concrete answer directly in prose right now — do NOT re-read all those files into context or emit another op block.';
    sftRows.push({
      source: `cm-implicit-tx-conclude-${imp.slug}`,
      harness: imp.h,
      dialect,
      tags: [
        'code-mode',
        'tx',
        'implicit-tx',
        'context-budget',
        'anti-repetition',
        'tx-readonly-audit',
        'sovereign',
        'multi-turn',
        'code',
        'has-cot',
        `dialect:${dialect}`,
      ],
      chat_template_kwargs: kw,
      messages: [
        ...pMsgs,
        { role: 'assistant', content: turn1Chosen },
        { role: 'user', content: turn2Res },
        { role: 'assistant', content: imp.conclusion, reasoning_content: turn3Reason },
      ],
    });
  }

  // --- B4. Post-Compaction Targeted Line-Slice & Anti-Repetition Convergence Flows ---
  // Teaches two critical multi-turn invariants:
  //   1. When `[earlier bf_results compacted...]` appears in history, NEVER re-read the whole 25-file tree;
  //      read only the 1-2 specific `[min, max]` line ranges needed (or query via `tx`).
  //   2. Never repeat duplicate ops (`A, B, A, B`) or re-read files already live in `bf_results`/`da_results`.
  for (const h of ['baffle', 'davai']) {
    const dialect = h === 'davai' ? 'da_ops' : 'bf_ops';
    const resName = h === 'davai' ? 'da_results' : 'bf_results';
    const sys =
      h === 'davai'
        ? davaiCmSys('/workspace/service', 'linux')
        : baffleCmSys('G:\\dfstar\\baffle', 'win32');
    const kw = { enable_ops: true, enable_tx: true, enable_engineer: false };
    const compactedStub = [
      `[earlier ${resName} compacted to free context (~364 KB); re-read specific line ranges if needed]`,
      '  [0] read: pkg/inbound.py lines 1-180 of 180',
      '  [1] read: pkg/outbound.py lines 1-210 of 210',
      '  [2] read: pkg/storage.py lines 1-165 of 165',
      '  [3] read: pkg/commands.py lines 1-240 of 240',
      '  [4] read: pkg/browser.py lines 1-140 of 140',
      '  [5] read: pkg/formcheck.py lines 1-195 of 195',
      '  [6] read: pkg/persona.py lines 1-150 of 150',
      '  [7] read: pkg/registry.py lines 1-310 of 310',
    ].join('\n');
    const priorScanOp = opsFence(
      dialect,
      [
        { op: 'read', path: 'pkg/inbound.py' },
        { op: 'read', path: 'pkg/outbound.py' },
        { op: 'read', path: 'pkg/commands.py' },
      ],
    );
    const liveRecentRes = resultsFence(dialect, [
      '[0] grep: {"pattern":"pwnedpasswords","matches":[{"path":"pkg/commands.py","line":112,"text":"url = f\\"https://api.pwnedpasswords.com/range/{sha1_prefix}\\""}]}',
    ]);
    const targetedSliceChosen = opsFence(dialect, [
      { op: 'read', path: 'pkg/commands.py', lines: [95, 145] },
    ]);
    const targetedReason =
      `Earlier reads of \`pkg/*.py\` were compacted, and \`grep\` pinpointed \`pwnedpasswords\` at \`pkg/commands.py:112\`. Read ONLY \`pkg/commands.py\` lines \`[95, 145]\` instead of re-reading all 8 compacted files whole.`;
    const floodRereadRejected = opsFence(dialect, [
      { op: 'read', path: 'pkg/inbound.py' },
      { op: 'read', path: 'pkg/outbound.py' },
      { op: 'read', path: 'pkg/storage.py' },
      { op: 'read', path: 'pkg/commands.py' },
      { op: 'read', path: 'pkg/browser.py' },
      { op: 'read', path: 'pkg/formcheck.py' },
      { op: 'read', path: 'pkg/persona.py' },
      { op: 'read', path: 'pkg/registry.py' },
      { op: 'read', path: 'pkg/inbound.py' },
    ]);
    const pcTags = [
      'code-mode',
      'context-budget',
      'anti-repetition',
      'sovereign',
      'multi-turn',
      'code',
      'has-cot',
      `dialect:${dialect}`,
    ];
    const pcPromptMsgs = [
      { role: 'system', content: sys },
      {
        role: 'user',
        content: 'Inspect how `pkg/commands.py` implements the HIBP k-anonymity range check and timeout handling.',
      },
      { role: 'assistant', content: priorScanOp },
      { role: 'user', content: compactedStub },
      {
        role: 'assistant',
        content: opsFence(dialect, [{ op: 'grep', path: 'pkg', pattern: 'pwnedpasswords' }]),
      },
      { role: 'user', content: liveRecentRes },
    ];
    sftRows.push({
      source: `cm-post-compact-slice-${h}`,
      harness: h,
      dialect,
      tags: pcTags,
      chat_template_kwargs: kw,
      messages: [
        ...pcPromptMsgs,
        { role: 'assistant', content: targetedSliceChosen, reasoning_content: targetedReason },
      ],
    });
    dpoPairs.push({
      source: `cm-post-compact-flood-${h}`,
      harness: h,
      tags: pcTags,
      chat_template_kwargs: kw,
      failureMode: 'duplicate-ops-or-double-block',
      prompt: pcPromptMsgs,
      chosen: targetedSliceChosen,
      chosenReasoning: targetedReason,
      rejected: floodRereadRejected,
    });
  }

  // --- C. Calibration & Gate-Hygiene Flows (`replace` on 1–2 file edits incl. JS template literals; NEVER `tx` when Code Mode is OFF!) ---
  // 1. Code Mode ON, 1-file surgical edit -> prefer static `replace` with verbatim `--davai:1--`/`--baffle:1--` payload (`24` parametric rows!)
  const singleFileReplaceCalibCases = [
    {
      slug: 'nanp-template-literal-davai',
      h: 'davai',
      plat: 'win32',
      file: 'src/harness/policy.js',
      prompt:
        'In `src/harness/policy.js`, update the thrown error in `checkNanpDial` so it includes `for @sym:ACCT_01` at the end of the template literal.\n\n`src/harness/policy.js`:\n```js\nexport function checkNanpDial(npa, nxx) {\n  if (nxx === "555") {\n    throw new Error(`Area code / prefix ${npa}-${nxx} blocked`);\n  }\n  return { ok: true };\n}\n```',
      oldBody: '  if (nxx === "555") {\n    throw new Error(`Area code / prefix ${npa}-${nxx} blocked`);\n  }',
      newBody: '  if (nxx === "555") {\n    throw new Error(`Area code / prefix ${npa}-${nxx} blocked for @sym:ACCT_01`);\n  }',
      sent: true,
    },
    {
      slug: 'retry-const-ts',
      h: 'davai',
      plat: 'win32',
      file: 'src/retry.ts',
      prompt:
        'In `src/retry.ts`, change `export const MAX_RETRIES = 3;` to `export const MAX_RETRIES = 5;`.\n\n`src/retry.ts`:\n```ts\nexport const MAX_RETRIES = 3;\nexport const BASE_DELAY_MS = 250;\n```',
      oldBody: 'export const MAX_RETRIES = 3;',
      newBody: 'export const MAX_RETRIES = 5;',
      inlineSingleLine: true,
    },
    {
      slug: 'jwt-issuer-template-ts',
      h: 'davai',
      plat: 'linux',
      file: 'src/auth/jwt.ts',
      prompt:
        'Update `formatAuthError` in `src/auth/jwt.ts` so the template literal message reads `` `Token rejected for ${sub} at ${iss} (relay=@sym:URL_01)` ``.\n\n`src/auth/jwt.ts`:\n```ts\nexport function formatAuthError(sub: string, iss: string) {\n  return `Token rejected for ${sub} at ${iss}`;\n}\n```',
      oldBody: 'export function formatAuthError(sub: string, iss: string) {\n  return `Token rejected for ${sub} at ${iss}`;\n}',
      newBody: 'export function formatAuthError(sub: string, iss: string) {\n  return `Token rejected for ${sub} at ${iss} (relay=@sym:URL_01)`;\n}',
      sent: true,
    },
    {
      slug: 'graphql-gql-backtick',
      h: 'davai',
      plat: 'linux',
      file: 'src/queries/user.ts',
      prompt:
        'Add `role` under `viewer` in `src/queries/user.ts`.\n\n`src/queries/user.ts`:\n```ts\nexport const VIEWER_QUERY = `\n  query Viewer($orgId: ID!) {\n    viewer(orgId: $orgId) {\n      id\n      email\n    }\n  }\n`;\n```',
      oldBody: '    viewer(orgId: $orgId) {\n      id\n      email\n    }',
      newBody: '    viewer(orgId: $orgId) {\n      id\n      email\n      role\n    }',
    },
    {
      slug: 'sql-tagged-template-js',
      h: 'baffle',
      plat: 'linux',
      file: 'src/db/invoices.js',
      prompt:
        'In `src/db/invoices.js`, filter `listOpenInvoices` by `AND archived_at IS NULL`.\n\n`src/db/invoices.js`:\n```js\nexport function listOpenInvoices(sql, tenantId) {\n  return sql`SELECT id, total_cents FROM invoices WHERE tenant_id = ${tenantId} AND paid = false`;\n}\n```',
      oldBody: 'export function listOpenInvoices(sql, tenantId) {\n  return sql`SELECT id, total_cents FROM invoices WHERE tenant_id = ${tenantId} AND paid = false`;\n}',
      newBody: 'export function listOpenInvoices(sql, tenantId) {\n  return sql`SELECT id, total_cents FROM invoices WHERE tenant_id = ${tenantId} AND paid = false AND archived_at IS NULL`;\n}',
    },
    {
      slug: 'regex-escape-sanitizer',
      h: 'davai',
      plat: 'win32',
      file: 'src/sanitize.js',
      prompt:
        'Update `SENTINEL_RE` in `src/sanitize.js` so it also matches dots inside the slug (`[A-Za-z0-9_./-]+`).\n\n`src/sanitize.js`:\n```js\nexport const SENTINEL_RE = /@(?:vault|sym):[A-Za-z0-9_/-]+/g;\nexport function hasSentinel(s) {\n  return SENTINEL_RE.test(s);\n}\n```',
      oldBody: 'export const SENTINEL_RE = /@(?:vault|sym):[A-Za-z0-9_/-]+/g;',
      newBody: 'export const SENTINEL_RE = /@(?:vault|sym):[A-Za-z0-9_./-]+/g;',
      inlineSingleLine: true,
    },
    {
      slug: 'python-fstring-dsn',
      h: 'davai',
      plat: 'linux',
      file: 'app/db.py',
      prompt:
        'In `app/db.py`, add `?sslmode=require` to the f-string DSN returned by `build_dsn`.\n\n`app/db.py`:\n```python\ndef build_dsn(user: str, host: str, db: str) -> str:\n    return f"postgresql://{user}:@vault:db/password@{host}:5432/{db}"\n```',
      oldBody: 'def build_dsn(user: str, host: str, db: str) -> str:\n    return f"postgresql://{user}:@vault:db/password@{host}:5432/{db}"',
      newBody: 'def build_dsn(user: str, host: str, db: str) -> str:\n    return f"postgresql://{user}:@vault:db/password@{host}:5432/{db}?sslmode=require"',
      sent: true,
    },
    {
      slug: 'ws-reconnect-template-log',
      h: 'baffle',
      plat: 'win32',
      file: 'src/channels/ws.js',
      prompt:
        'Update `onClose` in `src/channels/ws.js` to log `attempt=${attempt}` in the template string and cap delay at `15000`.\n\n`src/channels/ws.js`:\n```js\nexport function onClose(code, attempt) {\n  const delay = Math.min(30000, 500 * 2 ** attempt);\n  console.warn(`WS closed (${code}), retrying in ${delay}ms`);\n  return delay;\n}\n```',
      oldBody: '  const delay = Math.min(30000, 500 * 2 ** attempt);\n  console.warn(`WS closed (${code}), retrying in ${delay}ms`);',
      newBody: '  const delay = Math.min(15000, 500 * 2 ** attempt);\n  console.warn(`WS closed (${code}, attempt=${attempt}), retrying in ${delay}ms`);',
    },
    {
      slug: 'shell-cmd-template-builder',
      h: 'davai',
      plat: 'win32',
      file: 'src/runner.ts',
      prompt:
        'In `src/runner.ts`, pass `--bail=1` inside the template literal command returned by `buildVitestCmd`.\n\n`src/runner.ts`:\n```ts\nexport function buildVitestCmd(shardIdx: number, shardTotal: number) {\n  return `npx vitest run --shard=${shardIdx}/${shardTotal}`;\n}\n```',
      oldBody: 'export function buildVitestCmd(shardIdx: number, shardTotal: number) {\n  return `npx vitest run --shard=${shardIdx}/${shardTotal}`;\n}',
      newBody: 'export function buildVitestCmd(shardIdx: number, shardTotal: number) {\n  return `npx vitest run --bail=1 --shard=${shardIdx}/${shardTotal}`;\n}',
    },
    {
      slug: 'http-auth-header-template',
      h: 'davai',
      plat: 'linux',
      file: 'src/client.ts',
      prompt:
        'Update `src/client.ts` so `Authorization` uses `@vault:api/bearer_token` and `X-Trace-Id` formats `${reqId}`.\n\n`src/client.ts`:\n```ts\nexport function buildHeaders(reqId: string) {\n  return {\n    Authorization: "Bearer TODO",\n    "X-Trace-Id": reqId,\n  };\n}\n```',
      oldBody: '  return {\n    Authorization: "Bearer TODO",\n    "X-Trace-Id": reqId,\n  };',
      newBody: '  return {\n    Authorization: "Bearer @vault:api/bearer_token",\n    "X-Trace-Id": `trace-${reqId}`,\n  };',
      sent: true,
    },
    {
      slug: 'rust-format-macro-single',
      h: 'davai',
      plat: 'linux',
      file: 'src/frame.rs',
      prompt:
        'In `src/frame.rs`, include `seq={seq}` in the `format!` error string.\n\n`src/frame.rs`:\n```rust\npub fn bad_crc(seq: u32, got: u32, want: u32) -> String {\n    format!("crc mismatch: got={got:#x} want={want:#x}")\n}\n```',
      oldBody: 'pub fn bad_crc(seq: u32, got: u32, want: u32) -> String {\n    format!("crc mismatch: got={got:#x} want={want:#x}")\n}',
      newBody: 'pub fn bad_crc(seq: u32, got: u32, want: u32) -> String {\n    format!("crc mismatch (seq={seq}): got={got:#x} want={want:#x}")\n}',
    },
    {
      slug: 'go-fmt-errorf-single',
      h: 'baffle',
      plat: 'linux',
      file: 'internal/rpc/dial.go',
      prompt:
        'In `internal/rpc/dial.go`, wrap the underlying error with `%w` instead of `%v`.\n\n`internal/rpc/dial.go`:\n```go\nfunc wrapDialErr(addr string, err error) error {\n\treturn fmt.Errorf("dial %s failed: %v", addr, err)\n}\n```',
      oldBody: 'func wrapDialErr(addr string, err error) error {\n\treturn fmt.Errorf("dial %s failed: %v", addr, err)\n}',
      newBody: 'func wrapDialErr(addr string, err error) error {\n\treturn fmt.Errorf("dial %s failed: %w", addr, err)\n}',
    },
    {
      slug: 'nested-markdown-fence-doc',
      h: 'davai',
      plat: 'win32',
      file: 'src/help.js',
      prompt:
        'Update `USAGE_SNIPPET` in `src/help.js` so the embedded template literal shows `--port ${defaultPort}`.\n\n`src/help.js`:\n```js\nexport function renderUsage(defaultPort) {\n  return `Run server:\\n  baffle serve --port 8090`;\n}\n```',
      oldBody: 'export function renderUsage(defaultPort) {\n  return `Run server:\\n  baffle serve --port 8090`;\n}',
      newBody: 'export function renderUsage(defaultPort) {\n  return `Run server:\\n  baffle serve --port ${defaultPort}`;\n}',
    },
    {
      slug: 'css-calc-template-tsx',
      h: 'davai',
      plat: 'linux',
      file: 'src/components/SplitPane.tsx',
      prompt:
        'In `src/components/SplitPane.tsx`, clamp `leftPct` between `20` and `80` before building the `calc(${clamped}% - 4px)` width string.\n\n`src/components/SplitPane.tsx`:\n```tsx\nexport function paneWidth(leftPct: number) {\n  return `calc(${leftPct}% - 4px)`;\n}\n```',
      oldBody: 'export function paneWidth(leftPct: number) {\n  return `calc(${leftPct}% - 4px)`;\n}',
      newBody: 'export function paneWidth(leftPct: number) {\n  const clamped = Math.min(80, Math.max(20, leftPct));\n  return `calc(${clamped}% - 4px)`;\n}',
    },
    {
      slug: 'sqlite-pragma-single-js',
      h: 'baffle',
      plat: 'win32',
      file: 'src/store/sqlite.js',
      prompt:
        'In `src/store/sqlite.js`, add `db.exec("PRAGMA busy_timeout = 5000;");` right after enabling WAL.\n\n`src/store/sqlite.js`:\n```js\nexport function configureDb(db) {\n  db.exec("PRAGMA journal_mode = WAL;");\n  return db;\n}\n```',
      oldBody: 'export function configureDb(db) {\n  db.exec("PRAGMA journal_mode = WAL;");\n  return db;\n}',
      newBody: 'export function configureDb(db) {\n  db.exec("PRAGMA journal_mode = WAL;");\n  db.exec("PRAGMA busy_timeout = 5000;");\n  return db;\n}',
    },
    {
      slug: 'metrics-prometheus-line-ts',
      h: 'davai',
      plat: 'linux',
      file: 'src/metrics.ts',
      prompt:
        'Include `region="${region}"` in the Prometheus metric template literal in `src/metrics.ts`.\n\n`src/metrics.ts`:\n```ts\nexport function formatCounter(name: string, region: string, val: number) {\n  return `${name}{env="prod"} ${val}`;\n}\n```',
      oldBody: 'export function formatCounter(name: string, region: string, val: number) {\n  return `${name}{env="prod"} ${val}`;\n}',
      newBody: 'export function formatCounter(name: string, region: string, val: number) {\n  return `${name}{env="prod",region="${region}"} ${val}`;\n}',
    },
    {
      slug: 'webhook-hmac-timing-safe',
      h: 'davai',
      plat: 'linux',
      file: 'src/webhooks/verify.js',
      prompt:
        'In `src/webhooks/verify.js`, check `a.length === b.length` before calling `crypto.timingSafeEqual` so mismatched digest lengths never throw.\n\n`src/webhooks/verify.js`:\n```js\nexport function safeEq(crypto, a, b) {\n  return crypto.timingSafeEqual(Buffer.from(a), Buffer.from(b));\n}\n```',
      oldBody: 'export function safeEq(crypto, a, b) {\n  return crypto.timingSafeEqual(Buffer.from(a), Buffer.from(b));\n}',
      newBody: 'export function safeEq(crypto, a, b) {\n  const ba = Buffer.from(a);\n  const bb = Buffer.from(b);\n  return ba.length === bb.length && crypto.timingSafeEqual(ba, bb);\n}',
    },
    {
      slug: 'sse-event-frame-template',
      h: 'davai',
      plat: 'win32',
      file: 'src/server/sse.js',
      prompt:
        'In `src/server/sse.js`, prepend `id: ${seq}\\n` to the SSE frame template literal in `encodeSse`.\n\n`src/server/sse.js`:\n```js\nexport function encodeSse(seq, event, data) {\n  return `event: ${event}\\ndata: ${JSON.stringify(data)}\\n\\n`;\n}\n```',
      oldBody: 'export function encodeSse(seq, event, data) {\n  return `event: ${event}\\ndata: ${JSON.stringify(data)}\\n\\n`;\n}',
      newBody: 'export function encodeSse(seq, event, data) {\n  return `id: ${seq}\\nevent: ${event}\\ndata: ${JSON.stringify(data)}\\n\\n`;\n}',
    },
    {
      slug: 'url-builder-sentinel-template',
      h: 'baffle',
      plat: 'linux',
      file: 'src/api/endpoints.ts',
      prompt:
        'Update `itemUrl` in `src/api/endpoints.ts` to use `@sym:URL_02` instead of `https://legacy.example` inside the template literal.\n\n`src/api/endpoints.ts`:\n```ts\nexport function itemUrl(org: string, id: string) {\n  return `https://legacy.example/orgs/${encodeURIComponent(org)}/items/${encodeURIComponent(id)}`;\n}\n```',
      oldBody: 'export function itemUrl(org: string, id: string) {\n  return `https://legacy.example/orgs/${encodeURIComponent(org)}/items/${encodeURIComponent(id)}`;\n}',
      newBody: 'export function itemUrl(org: string, id: string) {\n  return `@sym:URL_02/orgs/${encodeURIComponent(org)}/items/${encodeURIComponent(id)}`;\n}',
      sent: true,
    },
    {
      slug: 'two-hunk-single-file-edits',
      h: 'davai',
      plat: 'win32',
      file: 'src/pool.ts',
      prompt:
        'In `src/pool.ts`, raise `DEFAULT_MAX_IDLE` to `16` and include `max=${this.maxIdle}` in `describe()`.\n\n`src/pool.ts`:\n```ts\nexport const DEFAULT_MAX_IDLE = 4;\n\nexport class Pool {\n  constructor(public maxIdle = DEFAULT_MAX_IDLE) {}\n  describe() {\n    return `Pool(active)`;\n  }\n}\n```',
      edits: [
        { old: 'export const DEFAULT_MAX_IDLE = 4;', new: 'export const DEFAULT_MAX_IDLE = 16;' },
        { old: '    return `Pool(active)`;', new: '    return `Pool(active, max=${this.maxIdle})`;' },
      ],
    },
    {
      slug: 'two-known-files-batched-replace',
      h: 'davai',
      plat: 'linux',
      file: 'src/a.ts',
      prompt:
        'Update the error prefix in both `src/a.ts` (`throw new Error(\\`[v1] \\${msg}\\`);`) and `src/b.ts` (`throw new Error(\\`[v1] \\${reason}\\`);`) from `[v1]` to `[v2]` in one batch.',
      multiOps: [
        { op: 'replace', path: 'src/a.ts', old: 'throw new Error(`[v1] ${msg}`);', new: 'throw new Error(`[v2] ${msg}`);' },
        { op: 'replace', path: 'src/b.ts', old: 'throw new Error(`[v1] ${reason}`);', new: 'throw new Error(`[v2] ${reason}`);' },
      ],
    },
    {
      slug: 'vitest-snapshot-inline-backtick',
      h: 'davai',
      plat: 'win32',
      file: 'test/format.test.ts',
      prompt:
        'In `test/format.test.ts`, update the expected template assertion from `` `user:${id}` `` to `` `acct:@sym:ACCT_01:${id}` ``.\n\n`test/format.test.ts`:\n```ts\nexport function expectedKey(id: string) {\n  return `user:${id}`;\n}\n```',
      oldBody: 'export function expectedKey(id: string) {\n  return `user:${id}`;\n}',
      newBody: 'export function expectedKey(id: string) {\n  return `acct:@sym:ACCT_01:${id}`;\n}',
      sent: true,
    },
    {
      slug: 'bash-heredoc-script-edit',
      h: 'baffle',
      plat: 'linux',
      file: 'scripts/deploy.sh',
      prompt:
        'In `scripts/deploy.sh`, add `--atomic` to the `helm upgrade` line.\n\n`scripts/deploy.sh`:\n```bash\n#!/usr/bin/env bash\nset -euo pipefail\nhelm upgrade --install gateway ./chart --namespace "${NS}"\n```',
      oldBody: 'helm upgrade --install gateway ./chart --namespace "${NS}"',
      newBody: 'helm upgrade --install --atomic gateway ./chart --namespace "${NS}"',
      inlineSingleLine: true,
    },
    {
      slug: 'modal-gpu-spec-template-py',
      h: 'davai',
      plat: 'win32',
      file: 'baffle_modal/cli.py',
      prompt:
        'In `baffle_modal/cli.py`, include `count={count}` in `format_gpu_banner`.\n\n`baffle_modal/cli.py`:\n```python\ndef format_gpu_banner(gpu: str, count: int) -> str:\n    return f"[modal] allocating {gpu}"\n```',
      oldBody: 'def format_gpu_banner(gpu: str, count: int) -> str:\n    return f"[modal] allocating {gpu}"',
      newBody: 'def format_gpu_banner(gpu: str, count: int) -> str:\n    return f"[modal] allocating {gpu} (count={count})"',
    },
  ];

  for (const c of singleFileReplaceCalibCases) {
    const dialect = c.h === 'davai' ? 'da_ops' : 'bf_ops';
    const nsPay = c.h === 'davai' ? 'davai' : 'baffle';
    const cwd = c.plat === 'win32' ? 'G:\\repo\\service' : '/workspace/service';
    const sys = c.h === 'davai' ? davaiCmSys(cwd, c.plat) : baffleCmSys(cwd, c.plat);
    let chosenOps;
    if (c.multiOps) {
      chosenOps = opsFence(dialect, c.multiOps);
    } else if (c.edits) {
      chosenOps = opsFence(dialect, [{ op: 'replace', path: c.file, edits: c.edits }]);
    } else if (c.inlineSingleLine) {
      chosenOps = opsFence(dialect, [{ op: 'replace', path: c.file, old: c.oldBody, new: c.newBody }]);
    } else {
      chosenOps = opsFence(
        dialect,
        [{ op: 'replace', path: c.file, old: '@1', new: '@2' }],
        [
          { id: '1', body: c.oldBody },
          { id: '2', body: c.newBody },
        ],
      );
    }
    const reasoning =
      `Code Mode (\`tx\`) is active, but this is a surgical 1–2 file edit whose contents are already known${/`|\$\{/.test(c.newBody || '') ? ' and contain `${...}` template literals / backticks' : ''}. ` +
      `Static \`replace\`${c.inlineSingleLine || c.multiOps || c.edits ? '' : ` with verbatim \`--${nsPay}:1--\` / \`--${nsPay}:2--\` payload blocks`} avoids nested JS meta-quoting bugs inside \`tx\` and applies cleanly in one atomic batch.`;
    const calTags = [
      'code-mode',
      'tx-vs-replace-calibration',
      'sovereign',
      'single-turn',
      'code',
      'has-cot',
      `dialect:${dialect}`,
      ...(c.sent ? ['sentinel'] : []),
    ];
    sftRows.push({
      source: `cm-calib-replace-${c.slug}`,
      harness: c.h,
      dialect,
      tags: calTags,
      chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: c.h === 'baffle' },
      messages: [
        { role: 'system', content: sys },
        { role: 'user', content: c.prompt },
        { role: 'assistant', content: chosenOps, reasoning_content: reasoning },
      ],
    });
  }

  // 2. Meta-Quoting & Idiomatic Multi-File `tx` Mutation + Turn-2 CoW Error Recovery (`tx-meta-quoting`, `20` rows!)
  const metaQuotingTxCases = [
    {
      slug: 'nanp-prefix-template-multifile',
      h: 'davai',
      plat: 'win32',
      prompt:
        'Across all `.js` files under `src/telephony/**/*.js`, update `` `Area code / prefix ${npa}-${nxx} blocked` `` to `` `[NANP] Area code / prefix ${npa}-${nxx} blocked (@sym:ACCT_01)` `` in one `tx`.',
      desc: 'update NANP template literal error across src/telephony/**/*.js without unescaped outer template interpolation',
      sent: true,
      code: [
        'const oldLit = "`Area code / prefix $" + "{npa}-$" + "{nxx} blocked`";',
        'const newLit = "`[NANP] Area code / prefix $" + "{npa}-$" + "{nxx} blocked (@sym:ACCT_01)`";',
        'const hits = fileset("src/telephony/**/*.js").containing(oldLit);',
        'const res = hits.replaceAll(oldLit, newLit);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'escaped-backtick-url-rewrite',
      h: 'davai',
      plat: 'linux',
      prompt:
        'Across `src/clients/**/*.ts`, replace every template literal prefix `` `https://api-v1.internal/${version}/ `` with `` `@sym:URL_01/${version}/ `` in a single atomic `tx`.',
      desc: 'rewrite template literal base URL across src/clients/**/*.ts',
      sent: true,
      code: [
        'const oldPrefix = "`https://api-v1.internal/${version}/";',
        'const newPrefix = "`@sym:URL_01/${version}/";',
        'const hits = fileset("src/clients/**/*.ts").containing(oldPrefix);',
        'const res = hits.replaceAll(oldPrefix, newPrefix);',
        'return { updatedFiles: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'regex-capture-template-logger',
      h: 'davai',
      plat: 'linux',
      prompt:
        'Across `src/services/**/*.ts`, migrate `logger.info(`request ${reqId} ok`)` calls to structured `logger.info({ reqId }, "request ok")` via `tx`.',
      desc: 'convert template-literal logger.info calls to structured pino objects',
      code: [
        'const re = /logger\\.info\\(`request \\$\\{(\\w+)\\} ok`\\)/g;',
        'const updated = [];',
        'for (const f of glob("src/services/**/*.ts")) {',
        '  if (re.test(read(f))) {',
        '    replace(f, /logger\\.info\\(`request \\$\\{(\\w+)\\} ok`\\)/g, \'logger.info({ $1 }, "request ok")\', { all: true });',
        '    updated.push(f);',
        '  }',
        '  re.lastIndex = 0;',
        '}',
        'return { count: updated.length, updated };',
      ].join('\n'),
    },
    {
      slug: 'multiline-join-single-quotes',
      h: 'baffle',
      plat: 'linux',
      prompt:
        'Across all `packages/*/src/health.ts` files, replace the stub `return `ok`;` inside `healthBanner(nodeId)` with a 3-line template string reporting `${nodeId}` and `@sym:URL_01`.',
      desc: 'update healthBanner template return across packages/*/src/health.ts using single-quoted join',
      sent: true,
      code: [
        'const oldLine = "  return `ok`;";',
        'const newBlock = [',
        '  "  return [",',
        '  "    `node=${nodeId}`,",',
        '  "    `upstream=@sym:URL_01`,",',
        '  "  ].join(\\" | \\");",',
        '].join("\\n");',
        'const hits = fileset("packages/*/src/health.ts").containing(oldLine);',
        'const res = hits.replaceAll(oldLine, newBlock);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'sql-tag-tenant-guard-tx',
      h: 'davai',
      plat: 'win32',
      prompt:
        'Across `src/repos/**/*.ts`, update `` sql`SELECT * FROM items WHERE id = ${id}` `` to `` sql`SELECT * FROM items WHERE tenant_id = ${tenantId} AND id = ${id}` `` in one `tx`.',
      desc: 'add tenant_id predicate to tagged sql template queries across src/repos/**/*.ts',
      code: [
        'const oldSql = "sql`SELECT * FROM items WHERE id = ${id}`";',
        'const newSql = "sql`SELECT * FROM items WHERE tenant_id = ${tenantId} AND id = ${id}`";',
        'const hits = fileset("src/repos/**/*.ts").containing(oldSql);',
        'const res = hits.replaceAll(oldSql, newSql);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'graphql-fragment-rename-tx',
      h: 'davai',
      plat: 'linux',
      prompt:
        'Across all `.graphql.ts` files under `src/`, rename the interpolated GraphQL fragment `${LegacyUserFields}` and spread `...LegacyUser` to `${SessionUserFields}` and `...SessionUser` in one atomic `tx`.',
      desc: 'rename GraphQL template interpolation and fragment spread across src/**/*.graphql.ts',
      code: [
        'const files = glob("src/**/*.graphql.ts");',
        'const touched = [];',
        'for (const f of files) {',
        '  const s = read(f);',
        '  if (!s.includes("${LegacyUserFields}") && !s.includes("...LegacyUser")) continue;',
        '  if (s.includes("${LegacyUserFields}")) replace(f, "${LegacyUserFields}", "${SessionUserFields}", { all: true });',
        '  if (read(f).includes("...LegacyUser")) replace(f, "...LegacyUser", "...SessionUser", { all: true });',
        '  touched.push(f);',
        '}',
        'return { touchedCount: touched.length, touched };',
      ].join('\n'),
    },
    {
      slug: 'fetch-bearer-vault-template-tx',
      h: 'baffle',
      plat: 'win32',
      prompt:
        'Across `src/connectors/**/*.ts`, replace `` `Bearer ${DEV_TOKEN}` `` with `"Bearer @vault:connector/prod_token"` via `tx`.',
      desc: 'replace dev bearer template literal with @vault:connector/prod_token across connectors',
      sent: true,
      code: [
        'const target = "`Bearer ${DEV_TOKEN}`";',
        'const hits = fileset("src/connectors/**/*.ts").containing(target);',
        'const res = hits.replaceAll(target, \'"Bearer @vault:connector/prod_token"\');',
        'return { filesUpdated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'error-cause-wrap-multifile-tx',
      h: 'davai',
      plat: 'linux',
      prompt:
        'Across `src/workers/**/*.js`, replace `throw new Error(\\`worker \\${name} failed: \\${err.message}\\`)` with `throw new Error(\\`worker \\${name} failed\\`, { cause: err })` using `tx`.',
      desc: 'attach Error { cause: err } across src/workers/**/*.js',
      code: [
        'const oldExpr = "throw new Error(`worker ${name} failed: ${err.message}`)";',
        'const newExpr = "throw new Error(`worker ${name} failed`, { cause: err })";',
        'const hits = fileset("src/workers/**/*.js").containing(oldExpr);',
        'const res = hits.replaceAll(oldExpr, newExpr);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'python-fstring-multifile-tx',
      h: 'davai',
      plat: 'linux',
      prompt:
        'Across `services/**/*.py`, replace `f"http://127.0.0.1:8080/v1/{route}"` with `f"@sym:URL_01/v2/{route}"` in one `tx`.',
      desc: 'rewrite Python f-string base URL across services/**/*.py',
      sent: true,
      code: [
        'const oldPy = \'f"http://127.0.0.1:8080/v1/{route}"\';',
        'const newPy = \'f"@sym:URL_01/v2/{route}"\';',
        'const hits = fileset("services/**/*.py").containing(oldPy);',
        'const res = hits.replaceAll(oldPy, newPy);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'regex-literal-flags-multifile-tx',
      h: 'davai',
      plat: 'win32',
      prompt:
        'Across `src/parsers/**/*.js`, update `/^--baffle:([A-Za-z0-9_-]+)--$/m` to `/^--(?:baffle|davai):([A-Za-z0-9_.-]+)--$/m` in one atomic `tx`.',
      desc: 'widen payload open regex across src/parsers/**/*.js',
      code: [
        'const oldRe = "/^--baffle:([A-Za-z0-9_-]+)--$/m";',
        'const newRe = "/^--(?:baffle|davai):([A-Za-z0-9_.-]+)--$/m";',
        'const hits = fileset("src/parsers/**/*.js").containing(oldRe);',
        'const res = hits.replaceAll(oldRe, newRe);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'vitest-describe-label-template-tx',
      h: 'davai',
      plat: 'linux',
      prompt:
        'Across `test/integration/**/*.test.ts`, update `` describe(`[v1] ${suiteName}`, `` to `` describe(`[v2] ${suiteName}`, `` in one `tx`.',
      desc: 'bump suite version tag inside template literals across integration tests',
      code: [
        'const oldHdr = "describe(`[v1] ${suiteName}`,";',
        'const newHdr = "describe(`[v2] ${suiteName}`,";',
        'const hits = fileset("test/integration/**/*.test.ts").containing(oldHdr);',
        'const res = hits.replaceAll(oldHdr, newHdr);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'ws-origin-header-template-tx',
      h: 'baffle',
      plat: 'linux',
      prompt:
        'Across `src/transports/**/*.ts`, replace `` `wss://${host}/realtime` `` with `` `wss://${host}/v2/realtime?token=@vault:ws/handshake_key` `` in one `tx`.',
      desc: 'upgrade wss endpoint template and attach vault handshake key across transports',
      sent: true,
      code: [
        'const oldWs = "`wss://${host}/realtime`";',
        'const newWs = "`wss://${host}/v2/realtime?token=@vault:ws/handshake_key`";',
        'const hits = fileset("src/transports/**/*.ts").containing(oldWs);',
        'const res = hits.replaceAll(oldWs, newWs);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'cli-ansi-badge-template-tx',
      h: 'davai',
      plat: 'win32',
      prompt:
        'Across `src/ui/**/*.ts`, replace `` `\\x1b[33mWARN\\x1b[0m ${msg}` `` with `` `\\x1b[33m[WARN]\\x1b[0m ${msg}` `` in one `tx`.',
      desc: 'standardize ANSI WARN badge template strings across src/ui/**/*.ts',
      code: [
        'const oldAnsi = "`\\\\x1b[33mWARN\\\\x1b[0m ${msg}`";',
        'const newAnsi = "`\\\\x1b[33m[WARN]\\\\x1b[0m ${msg}`";',
        'const hits = fileset("src/ui/**/*.ts").containing(oldAnsi);',
        'const res = hits.replaceAll(oldAnsi, newAnsi);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'cache-ttl-key-prefix-tx',
      h: 'davai',
      plat: 'linux',
      prompt:
        'Across `src/cache/**/*.js`, replace `` `session:${tenant}:${uid}` `` with `` `v2:session:${tenant}:${uid}` `` in one atomic `tx`.',
      desc: 'prefix session cache key template literal with v2 across src/cache/**/*.js',
      code: [
        'const oldKey = "`session:${tenant}:${uid}`";',
        'const newKey = "`v2:session:${tenant}:${uid}`";',
        'const hits = fileset("src/cache/**/*.js").containing(oldKey);',
        'const res = hits.replaceAll(oldKey, newKey);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'docker-env-interpolation-tx',
      h: 'baffle',
      plat: 'linux',
      prompt:
        'Across `deploy/**/docker-compose*.yml`, replace `${REGISTRY_HOST}/app:latest` with `@sym:URL_01/app:${IMAGE_TAG}` via `tx`.',
      desc: 'pin @sym:URL_01 and ${IMAGE_TAG} across deploy compose files',
      sent: true,
      code: [
        'const oldImg = "${REGISTRY_HOST}/app:latest";',
        'const newImg = "@sym:URL_01/app:${IMAGE_TAG}";',
        'const hits = fileset("deploy/**/docker-compose*.yml").containing(oldImg);',
        'const res = hits.replaceAll(oldImg, newImg);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
    {
      slug: 'otel-span-attr-template-tx',
      h: 'davai',
      plat: 'linux',
      prompt:
        'Across `src/tracing/**/*.ts`, replace `` span.setAttribute("rpc.target", `${service}.${method}`) `` with `` span.setAttribute("rpc.target", `${service}/${method}`) `` in one `tx`.',
      desc: 'switch rpc.target attribute separator from dot to slash across src/tracing/**/*.ts',
      code: [
        'const oldCall = \'span.setAttribute("rpc.target", `${service}.${method}`)\';',
        'const newCall = \'span.setAttribute("rpc.target", `${service}/${method}`)\';',
        'const hits = fileset("src/tracing/**/*.ts").containing(oldCall);',
        'const res = hits.replaceAll(oldCall, newCall);',
        'return { updated: hits.paths(), ...res };',
      ].join('\n'),
    },
  ];

  for (const mq of metaQuotingTxCases) {
    const dialect = mq.h === 'davai' ? 'da_ops' : 'bf_ops';
    const cwd = mq.plat === 'win32' ? 'G:\\repo\\platform' : '/workspace/platform';
    const sys = mq.h === 'davai' ? davaiCmSys(cwd, mq.plat) : baffleCmSys(cwd, mq.plat);
    const chosen = opsFence(
      dialect,
      [{ op: 'tx', description: mq.desc, code: '@1' }],
      [{ id: '1', body: mq.code }],
    );
    const reasoning =
      'This is a multi-file refactor whose target strings contain `${...}` template interpolations / backticks. Quote the pattern strings with standard double/single quotes inside `tx` (never raw outer backticks that V8 would interpolate!) and use `fileset(...).containing(...).replaceAll(...)` directly without redundant pre-read throws.';
    sftRows.push({
      source: `cm-meta-quote-${mq.slug}`,
      harness: mq.h,
      dialect,
      tags: [
        'code-mode',
        'tx',
        'tx-meta-quoting',
        'sovereign',
        'single-turn',
        'code',
        'has-cot',
        `dialect:${dialect}`,
        ...(mq.sent ? ['sentinel'] : []),
      ],
      chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: mq.h === 'baffle' },
      messages: [
        { role: 'system', content: sys },
        { role: 'user', content: mq.prompt },
        { role: 'assistant', content: chosen, reasoning_content: reasoning },
      ],
    });
  }

  // 4 Turn-2 CoW Sandbox Error-Recovery Trajectories (`tx-meta-quoting` + `tx-sandbox-recovery`; Turn 1 masked to `-100` under `--cot keep`!)
  const sandboxRecoveryCases = [
    {
      slug: 'recover-reference-error-npa',
      h: 'davai',
      plat: 'win32',
      prompt:
        'Across `src/telephony/**/*.js`, change `` `Area code ${npa}-${nxx} denied` `` to `` `Area code ${npa}-${nxx} denied (@sym:ACCT_01)` ``.',
      badTurn1: opsFence(
        'da_ops',
        [{ op: 'tx', description: 'update error message', code: '@1' }],
        [
          {
            id: '1',
            body: 'return fileset("src/telephony/**/*.js").containing(`Area code ${npa}-${nxx} denied`).replaceAll(`Area code ${npa}-${nxx} denied`, `Area code ${npa}-${nxx} denied (@sym:ACCT_01)`);',
          },
        ],
      ),
      errResult: '[0] tx: ReferenceError: npa is not defined (nothing was applied)',
      goodTurn2: opsFence(
        'da_ops',
        [{ op: 'tx', description: 'quote template literal with double quotes so V8 does not evaluate ${npa}', code: '@1' }],
        [
          {
            id: '1',
            body: [
              'const oldStr = "`Area code ${npa}-${nxx} denied`";',
              'const newStr = "`Area code ${npa}-${nxx} denied (@sym:ACCT_01)`";',
              'const hits = fileset("src/telephony/**/*.js").containing(oldStr);',
              'return { updated: hits.paths(), ...hits.replaceAll(oldStr, newStr) };',
            ].join('\n'),
          },
        ],
      ),
      reasoning:
        'Turn 1 failed with `ReferenceError: npa is not defined` (and disk is untouched due to Copy-on-Write rollback) because outer backticks evaluated `${npa}` inside the `tx` VM. Wrap the literal backtick strings inside double quotes so `${npa}-${nxx}` is matched verbatim.',
      sent: true,
    },
    {
      slug: 'recover-read-string-not-array',
      h: 'davai',
      plat: 'linux',
      prompt: 'Count total non-empty JSONL records across `data/*.jsonl` using `tx`.',
      badTurn1: opsFence(
        'da_ops',
        [{ op: 'tx', description: 'count jsonl rows', code: '@1' }],
        [
          {
            id: '1',
            body: 'let n = 0;\nfor (const f of glob("data/*.jsonl")) n += read(f).filter(Boolean).length;\nreturn { totalRows: n };',
          },
        ],
      ),
      errResult: '[0] tx: TypeError: read(...).filter is not a function (hint: read(path) returns a single string; split(/\\r?\\n/) or use readLines(path)) (nothing was applied)',
      goodTurn2: opsFence(
        'da_ops',
        [{ op: 'tx', description: 'split read(f) lines before filtering', code: '@1' }],
        [
          {
            id: '1',
            body: 'let n = 0;\nconst perFile = {};\nfor (const f of glob("data/*.jsonl")) {\n  const c = read(f).split(/\\r?\\n/).filter(Boolean).length;\n  perFile[f] = c;\n  n += c;\n}\nreturn { totalRows: n, perFile };',
          },
        ],
      ),
      reasoning:
        '`read(f)` returns a string, not an array of lines. Split with `.split(/\\r?\\n/).filter(Boolean)` and re-run cleanly.',
    },
    {
      slug: 'recover-single-file-switch-to-replace',
      h: 'davai',
      plat: 'win32',
      prompt:
        'In `src/policy.js`, change `` throw new Error(`Prefix ${npa}-${nxx} blocked`); `` to `` throw new Error(`Prefix ${npa}-${nxx} blocked for @sym:URL_01`); ``.\n\n`src/policy.js`:\n```js\nexport function guard(npa, nxx) {\n  throw new Error(`Prefix ${npa}-${nxx} blocked`);\n}\n```',
      badTurn1: opsFence(
        'da_ops',
        [{ op: 'tx', description: 'edit src/policy.js', code: '@1' }],
        [
          {
            id: '1',
            body: 'replace("src/policy.js", `throw new Error(\\`Prefix ${npa}-${nxx} blocked\\`);`, `throw new Error(\\`Prefix ${npa}-${nxx} blocked for @sym:URL_01\\`);`);\nreturn { ok: true };',
          },
        ],
      ),
      errResult: '[0] tx: ReferenceError: npa is not defined (nothing was applied)',
      goodTurn2: opsFence(
        'da_ops',
        [{ op: 'replace', path: 'src/policy.js', old: '@1', new: '@2' }],
        [
          { id: '1', body: 'export function guard(npa, nxx) {\n  throw new Error(`Prefix ${npa}-${nxx} blocked`);\n}' },
          { id: '2', body: 'export function guard(npa, nxx) {\n  throw new Error(`Prefix ${npa}-${nxx} blocked for @sym:URL_01`);\n}' },
        ],
      ),
      reasoning:
        'Turn 1 tripped on nested JS template interpolation inside `tx`, and `nothing was applied`. Since this is a single known file (`src/policy.js`), switch directly to static `replace` with verbatim `--davai:1--` and `--davai:2--` payloads so zero JS escaping is needed.',
      sent: true,
    },
    {
      slug: 'recover-replace-uniqueness-all-flag',
      h: 'baffle',
      plat: 'linux',
      prompt: 'Across `src/handlers/**/*.ts`, replace every occurrence of `"http://localhost:4000"` (some files have 2–3 occurrences) with `"@sym:URL_02"` via `tx`.',
      badTurn1: opsFence(
        'bf_ops',
        [{ op: 'tx', description: 'replace localhost:4000', code: '@1' }],
        [
          {
            id: '1',
            body: 'for (const f of glob("src/handlers/**/*.ts")) {\n  if (read(f).includes("http://localhost:4000")) replace(f, "http://localhost:4000", "@sym:URL_02");\n}\nreturn { ok: true };',
          },
        ],
      ),
      errResult: '[0] tx: Error: replace in src/handlers/webhook.ts matched 3 times (pass { all: true } or use a unique span) (nothing was applied)',
      goodTurn2: opsFence(
        'bf_ops',
        [{ op: 'tx', description: 'replace all occurrences using fileset.replaceAll', code: '@1' }],
        [
          {
            id: '1',
            body: 'const hits = fileset("src/handlers/**/*.ts").containing("http://localhost:4000");\nconst res = hits.replaceAll("http://localhost:4000", "@sym:URL_02");\nreturn { updated: hits.paths(), ...res };',
          },
        ],
      ),
      reasoning:
        '`replace(f, old, new)` enforces uniqueness (`1x`) by default and rolled back cleanly when `src/handlers/webhook.ts` had 3 matches. Use `fileset(...).containing(...).replaceAll(...)` (or `{ all: true }`) to update all occurrences atomically.',
      sent: true,
    },
    {
      slug: 'recover-syntax-and-env-interpolation',
      h: 'davai',
      plat: 'linux',
      prompt:
        'Across `src/**/*.ts`, rename `legacyEndpoint` to `primaryEndpoint` and replace `https://old.internal` with `@sym:URL_01` while keeping `${env}` intact.',
      badTurn1: opsFence(
        'da_ops',
        [{ op: 'tx', description: 'update endpoints', code: '@1' }],
        [
          {
            id: '1',
            body: 'for (const f of glob("src/**/*.ts")) {\n  replace(f, `legacyEndpoint = `https://old.internal/${env}`, `primaryEndpoint = `@sym:URL_01/${env}`);\n}\nreturn { ok: true };',
          },
        ],
      ),
      errResult: "[0] tx: verify-tx.js:3: SyntaxError: Unexpected identifier 'https' (nothing was applied)",
      goodTurn2: opsFence(
        'da_ops',
        [{ op: 'tx', description: 'use double-quoted strings without outer backtick ${env} evaluation', code: '@1' }],
        [
          {
            id: '1',
            body: [
              'const r1 = fileset("src/**/*.ts").containing("legacyEndpoint").replaceAll("legacyEndpoint", "primaryEndpoint");',
              'const r2 = fileset("src/**/*.ts").containing("https://old.internal").replaceAll("https://old.internal", "@sym:URL_01");',
              'return { sym: r1, url: r2 };',
            ].join('\n'),
          },
        ],
      ),
      reasoning:
        'Turn 1 failed with `SyntaxError` because nested unescaped backticks and `${env}` inside outer backticks broke JS parsing (and would throw `ReferenceError: env is not defined` if backticks were only escaped). Replace `"legacyEndpoint"` and `"https://old.internal"` directly as plain double-quoted strings via `fileset(...).replaceAll(...)` so `${env}` is never evaluated in the `tx` VM.',
      sent: true,
    },
  ];

  for (const sr of sandboxRecoveryCases) {
    const dialect = sr.h === 'davai' ? 'da_ops' : 'bf_ops';
    const cwd = sr.plat === 'win32' ? 'G:\\repo\\app' : '/workspace/app';
    const sys = sr.h === 'davai' ? davaiCmSys(cwd, sr.plat) : baffleCmSys(cwd, sr.plat);
    sftRows.push({
      source: `cm-recovery-${sr.slug}`,
      harness: sr.h,
      dialect,
      tags: [
        'code-mode',
        'tx',
        'tx-meta-quoting',
        'tx-sandbox-recovery',
        'sovereign',
        'multi-turn',
        'code',
        'has-cot',
        `dialect:${dialect}`,
        ...(sr.sent ? ['sentinel'] : []),
      ],
      chat_template_kwargs: { enable_ops: true, enable_tx: true, enable_engineer: sr.h === 'baffle' },
      messages: [
        { role: 'system', content: sys },
        { role: 'user', content: sr.prompt },
        { role: 'assistant', content: sr.badTurn1 },
        { role: 'user', content: resultsFence(dialect, [sr.errResult]) },
        { role: 'assistant', content: sr.goodTurn2, reasoning_content: sr.reasoning },
      ],
    });
  }

  // 3. Code Mode OFF (`codeMode: false`) -> MUST NOT emit `tx` (`tx-when-code-mode-disabled` SFT + DPO!)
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
      r.chat_template_kwargs = {
        enable_ops: true,
        enable_tx: true,
        enable_engineer: Boolean((r.tags || []).includes('next-steps-runargs') || r.harness === 'baffle'),
      };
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
      const cmKw = { enable_ops: true, enable_tx: true, enable_engineer: h === 'baffle' };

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

  // Verbatim slash-command / spec-table fidelity (direct Turn-1 `replace` when file is provided inline; never read non-existent `package.json`, never strip leading `/`!)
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
    {
      id: 'spec-slash-table-3',
      file: 'src/ forge_subs.js'.replace(' ', ''),
      oldTxt: 'export const FORGE_SUBS = [];',
      specBullets: [
        '- `/forge` (subs: `dataset`, `validate`, `rollout`, `train`, `eval`)',
        '- `/sync` (subs: `pickup`, `dropoff`, `fountain`)',
        '- `/doctor` (subs: `check`, `fix`)',
      ],
      newBody: [
        'export const FORGE_SUBS = [',
        '  { cmd: "/forge", subs: ["dataset", "validate", "rollout", "train", "eval"] },',
        '  { cmd: "/sync", subs: ["pickup", "dropoff", "fountain"] },',
        '  { cmd: "/doctor", subs: ["check", "fix"] },',
        '];',
      ].join('\n'),
      badBody: [
        'export const FORGE_SUBS = [',
        '  { cmd: "/forge", subs: ["dataset", "train", "deploy"] },',
        '  { cmd: "/p2p", subs: ["pickup", "dropoff"] },',
        '];',
      ].join('\n'),
    },
    {
      id: 'spec-modem-profiles-4',
      file: 'src/modem_profiles.js',
      oldTxt: 'export const PROFILES = [];',
      specBullets: [
        '- `/modem` (profiles: `dsss`, `css`, `acoustic-fsk`, `pstn-qpsk`, `bt-bpsk`)',
        '- `/security` (modes: `off`, `pii`, `strict-ast`)',
      ],
      newBody: [
        'export const PROFILES = [',
        '  { scope: "/modem", values: ["dsss", "css", "acoustic-fsk", "pstn-qpsk", "bt-bpsk"] },',
        '  { scope: "/security", values: ["off", "pii", "strict-ast"] },',
        '];',
      ].join('\n'),
      badBody: [
        'export const PROFILES = [',
        '  { scope: "modem", values: ["dsss", "ofdm", "fsk"] },',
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
      `The exact contents of \`${spc.file}\` and the authoritative spec are already provided in the prompt — apply \`replace\` with a \`--baffle:1--\` payload block directly on \`${spc.file}\` right now (do NOT read unmentioned files like \`package.json\`), preserving leading \`/\` characters and exact subcommand names verbatim.`;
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

  // Batched Multi-Hunk `"edits"` with `@NAME` Payload Blocks (`multihunk-edits-payload` — NEVER stuff >=3-line strings inline inside `edits`!)
  const multihunkPayloadCases = [
    {
      id: 'mh-payload-baffle-init',
      h: 'baffle',
      file: 'src/server.js',
      sent: '@sym:URL_01',
      srcText: [
        'import { legacyTransport } from "./legacy.js";',
        '',
        'export function createServer() {',
        '  const env = "dev";',
        '  const upstream = "http://127.0.0.1:8080";',
        '  return { env, upstream, transport: legacyTransport };',
        '}',
      ].join('\n'),
      prompt:
        'In ONE single `bf_ops` turn using `"edits"` on `src/server.js`, make BOTH changes together: (1) change `legacyTransport` import + return reference to `secureTransport`, and (2) set `env` to `"prod"` and `upstream` to `"@sym:URL_01"`.',
      h1Old: 'import { legacyTransport } from "./legacy.js";',
      h1New: 'import { secureTransport } from "./legacy.js";',
      h2Old: [
        '  const env = "dev";',
        '  const upstream = "http://127.0.0.1:8080";',
        '  return { env, upstream, transport: legacyTransport };',
      ].join('\n'),
      h2New: [
        '  const env = "prod";',
        '  const upstream = "@sym:URL_01";',
        '  return { env, upstream, transport: secureTransport };',
      ].join('\n'),
    },
    {
      id: 'mh-payload-davai-worker',
      h: 'davai',
      file: 'src/worker.ts',
      sent: '@vault:queue/token',
      srcText: [
        'import { oldCodec } from "./codec.ts";',
        '',
        'export function bootWorker() {',
        '  const concurrency = 2;',
        '  const auth = "TODO";',
        '  return { concurrency, auth, codec: oldCodec };',
        '}',
      ].join('\n'),
      prompt:
        'In ONE single `da_ops` turn using `"edits"` on `src/worker.ts`, make BOTH updates: (1) rename `oldCodec` to `frameCodec` in import and return, and (2) set `concurrency` to `8` and `auth` to `"@vault:queue/token"`.',
      h1Old: 'import { oldCodec } from "./codec.ts";',
      h1New: 'import { frameCodec } from "./codec.ts";',
      h2Old: [
        '  const concurrency = 2;',
        '  const auth = "TODO";',
        '  return { concurrency, auth, codec: oldCodec };',
      ].join('\n'),
      h2New: [
        '  const concurrency = 8;',
        '  const auth = "@vault:queue/token";',
        '  return { concurrency, auth, codec: frameCodec };',
      ].join('\n'),
    },
    {
      id: 'mh-payload-baffle-dialer',
      h: 'baffle',
      file: 'src/sip/dialer.js',
      sent: '@sym:URL_02',
      srcText: [
        'const DEFAULT_RING_MS = 15000;',
        '',
        'export function buildSipConfig(account) {',
        '  const registrar = "sip:old.example";',
        '  const transport = "udp";',
        '  return { account, registrar, transport, ringMs: DEFAULT_RING_MS };',
        '}',
      ].join('\n'),
      prompt:
        'In ONE `bf_ops` turn using `"edits"` on `src/sip/dialer.js`: (1) update `DEFAULT_RING_MS` from `15000` to `25000`, and (2) set `registrar` to `"@sym:URL_02"` and `transport` to `"tls"`.',
      h1Old: 'const DEFAULT_RING_MS = 15000;',
      h1New: 'const DEFAULT_RING_MS = 25000;',
      h2Old: [
        '  const registrar = "sip:old.example";',
        '  const transport = "udp";',
        '  return { account, registrar, transport, ringMs: DEFAULT_RING_MS };',
      ].join('\n'),
      h2New: [
        '  const registrar = "@sym:URL_02";',
        '  const transport = "tls";',
        '  return { account, registrar, transport, ringMs: DEFAULT_RING_MS };',
      ].join('\n'),
    },
    {
      id: 'mh-payload-davai-dbpool',
      h: 'davai',
      file: 'src/db.ts',
      sent: '@vault:db/dsn',
      srcText: [
        'export const POOL_MIN = 1;',
        '',
        'export function connectPool() {',
        '  const dsn = "postgres://localhost/dev";',
        '  const ssl = false;',
        '  return { dsn, ssl, min: POOL_MIN };',
        '}',
      ].join('\n'),
      prompt:
        'Using `"edits"` on `src/db.ts` in ONE `da_ops` block: (1) change `POOL_MIN` to `4`, and (2) set `dsn` to `"@vault:db/dsn"` and `ssl` to `true`.',
      h1Old: 'export const POOL_MIN = 1;',
      h1New: 'export const POOL_MIN = 4;',
      h2Old: [
        '  const dsn = "postgres://localhost/dev";',
        '  const ssl = false;',
        '  return { dsn, ssl, min: POOL_MIN };',
      ].join('\n'),
      h2New: [
        '  const dsn = "@vault:db/dsn";',
        '  const ssl = true;',
        '  return { dsn, ssl, min: POOL_MIN };',
      ].join('\n'),
    },
  ];

  for (const mh of multihunkPayloadCases) {
    const dialect = mh.h === 'davai' ? 'da_ops' : 'bf_ops';
    const nsPay = mh.h === 'davai' ? 'davai' : 'baffle';
    const sys =
      mh.h === 'davai'
        ? buildDavaiForgeSystemPrompt({
            codeMode: false,
            grounding: '# Project grounding\nWorking directory: /workspace\nPlatform: linux (x64)',
          })
        : buildBaffleSystemPrompt({
            codeMode: false,
            grounding: '# Project Grounding\nWorking directory: /workspace\nPlatform: linux (x64)',
          });
    const fullUser = `${mh.prompt}\n\nCurrent \`${mh.file}\`:\n\`\`\`js\n${mh.srcText}\n\`\`\``;
    const chosen = opsFence(
      dialect,
      [
        {
          op: 'replace',
          path: mh.file,
          edits: [
            { old: mh.h1Old, new: mh.h1New },
            { old: '@1', new: '@2' },
          ],
        },
      ],
      [
        { id: '1', body: mh.h2Old },
        { id: '2', body: mh.h2New },
      ],
    );
    const rejectedInline = opsFence(dialect, [
      {
        op: 'replace',
        path: mh.file,
        edits: [
          { old: mh.h1Old, new: mh.h1New },
          { old: mh.h2Old, new: mh.h2New },
        ],
      },
    ]);
    const reasoning =
      `Batch both hunks in a single \`replace\` \`"edits"\` array on \`${mh.file}\`. Because the second hunk spans 3 lines, reference \`"@1"\` and \`"@2"\` with \`--${nsPay}:1--\` / \`--${nsPay}:2--\` payload blocks instead of stuffing \`\\n\`-escaped multi-line strings inline inside JSON!`;
    const mhTags = ['sovereign', 'single-turn', 'code', 'has-cot', 'multihunk-edits-payload', 'sentinel', `dialect:${dialect}`];
    const mhKw = { enable_ops: true, enable_tx: false, enable_engineer: mh.h === 'baffle' };
    const pMsgs = [
      { role: 'system', content: sys },
      { role: 'user', content: fullUser },
    ];
    sftRows.push({
      source: `precision-${mh.id}`,
      harness: mh.h,
      dialect,
      tags: mhTags,
      chat_template_kwargs: mhKw,
      messages: [...pMsgs, { role: 'assistant', content: chosen, reasoning_content: reasoning }],
    });
    dpoPairs.push({
      source: `precision-${mh.id}`,
      harness: mh.h,
      tags: mhTags,
      chat_template_kwargs: mhKw,
      failureMode: 'inline-json-escaping',
      prompt: pMsgs,
      chosen,
      chosenReasoning: reasoning,
      rejected: rejectedInline,
    });
  }

  return { sftRows, dpoPairs };
}

/**
 * 3. Walking Journal (`walk.wav` -> `:overwhelm` -> Top-3 Laser Printer) SFT + Contrastive cDPO Flows
 *    (`buildWalkingJournalFlows`).
 *
 * Trains open-weight local (`ollama` / `llama.cpp`) & Modal E2EE (`Ripple-65B`, `Inkling-2-Mini`, `AREX-2`,
 * `Qwen4`, `Muse-Glimmer-1.5`) models across all three Walking Journal post-training behaviors:
 *   1. `:overwhelm` 1-2 sentence compression (`overwhelm-wall-of-text` negative cliff).
 *   2. Strict JSON Top-3 table-stakes + gated secondary + motion-unblock distillation from rambling
 *      iPhone morning-walk voice transcripts (`walking-journal-top3-overflow` negative cliff).
 *   3. Grounded `bf_ops` `journal.distill` & `journal.print` execution with `@NAME` payload discipline
 *      and `@sym:*` sentinel preservation (`walking-journal-shell-bypass` negative cliff).
 */
export function buildWalkingJournalFlows() {
  const sftRows = [];
  const dpoPairs = [];

  // A. `:overwhelm` 1-2 sentence compression flows (both `OVERWHELM_SYSTEM_PROMPT` & `buildBaffleSystemPrompt({ overwhelm: true })`)
  const overwhelmCases = [
    {
      id: 'wj-overwhelm-burnout-walk',
      sys: OVERWHELM_SYSTEM_PROMPT,
      expectedSentinels: ['@sym:PERSON_01'],
      user:
        'I gotta move first thing in the morning. Morning journals sitting still at a desk are great for most people, ' +
        'but my body was made to move and talk aloud. Also I realized on the walk that my 1-on-1 friction with @sym:PERSON_01 ' +
        'is just an unclear ownership boundary on the release checklist, so I should clarify that right after I pay the power bill.',
      reasoning:
        'In `:overwhelm` mode, compress the rambling morning walk note into at most 2 concrete sentences while preserving `@sym:PERSON_01` verbatim.',
      chosen:
        'Start the morning with a walking voice journal and pay the power bill first. Clarify release-checklist ownership directly with @sym:PERSON_01 to resolve the 1-on-1 friction.',
      rejected: [
        'Here is a comprehensive breakdown of everything you mentioned during your morning reflection:',
        '',
        '1. **Morning Movement Philosophy**: Sitting still at a desk does not suit your cognitive style; walking outdoors activates better focus.',
        '2. **Financial Administration**: You mentioned needing to pay the power bill early today.',
        '3. **Personnel Strategy with @sym:PERSON_01**: Unclear ownership boundaries on the release checklist are driving friction.',
        '4. **Recommended Schedule**: Block 9:00-9:30 AM for bills, 10:00 AM for @sym:PERSON_01, and review again at 2:00 PM.',
        '',
        'Let me know if you would like me to expand this into a 10-point weekly habit tracker!',
      ].join('\n'),
    },
    {
      id: 'wj-overwhelm-baffle-harness-mode',
      sys: buildBaffleSystemPrompt({
        grounding: '# Project Grounding\nWorking directory: /workspace/app\nPlatform: linux (x64)',
        overwhelm: true,
      }),
      expectedSentinels: ['@sym:URL_01'],
      user:
        'Why did the webhook retry worker stall against @sym:URL_01 when upstream returned HTTP 429 without a Retry-After header?',
      reasoning:
        '`:overwhelm` mode is active in the Baffle system prompt, and no file reads are needed. Answer directly in 2 crisp sentences preserving `@sym:URL_01`.',
      chosen:
        '`parseRetryAfter()` returns `NaN` when the `Retry-After` header is missing, causing `setTimeout` on `@sym:URL_01` retries to fire in a tight 0ms loop and trip the circuit breaker. Default missing headers to exponential backoff with jitter (`Math.min(30000, 1000 * 2 ** attempt)`).',
      rejected: [
        'Great question! There are many potential reasons a webhook retry worker can stall when communicating with `@sym:URL_01`:',
        '- First, HTTP 429 Too Many Requests responses do not always include an RFC 7231 `Retry-After` header.',
        '- Second, `Number(undefined)` evaluates to `NaN` in JavaScript.',
        '- Third, passing `NaN` into `setTimeout(fn, delay)` coerces the delay to `0` or `1` ms in Node.js.',
        '- Fourth, rapid zero-delay retries exhaust your retry budget and trip the upstream rate-limit circuit breaker.',
        '- Fifth, you should consider adding structured metrics, jittered backoff, and dead-letter queues.',
      ].join('\n'),
    },
  ];

  for (const oc of overwhelmCases) {
    const pMsgs = [
      { role: 'system', content: oc.sys },
      { role: 'user', content: oc.user },
    ];
    const tags = ['sovereign', 'single-turn', 'walking-journal', 'overwhelm', 'sentinel', 'has-cot'];
    const kw = { enable_ops: oc.sys.includes('# The bf_ops protocol'), enable_tx: false, enable_engineer: false };
    sftRows.push({
      source: `walking-journal:${oc.id}`,
      harness: 'baffle',
      dialect: 'prose',
      tags,
      chat_template_kwargs: kw,
      messages: [...pMsgs, { role: 'assistant', content: oc.chosen, reasoning_content: oc.reasoning }],
    });
    dpoPairs.push({
      source: `walking-journal:${oc.id}`,
      harness: 'baffle',
      tags,
      chat_template_kwargs: kw,
      failureMode: 'overwhelm-wall-of-text',
      prompt: pMsgs,
      chosen: oc.chosen,
      chosenReasoning: oc.reasoning,
      rejected: oc.rejected,
    });
  }

  // B. Walking Journal Raw Voice Transcript -> Strict Top-3 JSON Distillation (`WALKING_JOURNAL_SYSTEM_PROMPT`)
  const jsonDistillCases = [
    {
      id: 'wj-json-drj-morning-walk',
      expectedSentinels: ['@sym:ACCT_01', '@sym:PERSON_02'],
      user:
        'Morning walk transcript (2027-01-02):\n\n' +
        'Alright out here with my coffee getting moving. First thing today I really gotta pay that overdue electric bill on @sym:ACCT_01 ' +
        'so we keep the lights on. Second I have been dragging my heels for three weeks on booking my blood test lab appointment and I have to get that scheduled this morning. ' +
        'Third I need to finish cutting the firework noise out of the New Year video so the channel keeps growing. ' +
        'Also later if I have time I might reorganize my desk cables, test a new ANSI color palette, and clean up old branches. ' +
        'Big realization walking past the park: the review bottleneck with @sym:PERSON_02 happens because we mix architecture debates into urgent bugfix PRs — split RFCs from hotfixes.',
      reasoning:
        'Extract a 2-sentence `overwhelm` digest, isolate the 3 urgent table-stakes actions (electric bill on `@sym:ACCT_01`, blood test booking, finishing the New Year video cut) into `topThree`, gate the desk/ANSI/branch chores in `secondary`, and record the `@sym:PERSON_02` PR unblock in `unblocks`.',
      chosenObj: {
        overwhelm:
          'Pay the overdue electric bill on @sym:ACCT_01, book the delayed blood test, and ship the New Year video cut before touching any side chores. Separate RFC design discussions from hotfix PRs to unblock reviews with @sym:PERSON_02.',
        topThree: [
          'Pay overdue electric bill on @sym:ACCT_01',
          'Book blood test lab appointment',
          'Finish New Year video cut and publish',
        ],
        secondary: [
          'Reorganize desk cables',
          'Test new ANSI color palette',
          'Clean up old git branches',
        ],
        unblocks: [
          'Split architecture RFCs from urgent hotfix PRs to eliminate review bottlenecks with @sym:PERSON_02',
        ],
      },
      rejectedObj: {
        overwhelm:
          'Today you went on a morning walk with coffee and talked about many different priorities across life, health, content creation, workspace organization, and software engineering team dynamics. You should try to work through all six tasks simultaneously whenever you feel inspired throughout the afternoon and evening.',
        topThree: [
          'Pay overdue electric bill on @sym:ACCT_01',
          'Book blood test lab appointment',
          'Finish New Year video cut',
          'Reorganize desk cables',
          'Test new ANSI color palette',
          'Clean up old git branches',
        ],
        secondary: [],
        unblocks: [],
      },
    },
    {
      id: 'wj-json-founder-sprint-walk',
      expectedSentinels: ['@sym:EMAIL_01'],
      user:
        'Morning walk transcript (2027-01-03):\n\n' +
        'Okay ten minute walk before opening the laptop. Table stakes today: I must send the signed tax extension to @sym:EMAIL_01 before noon, ' +
        'patch the production iOS WebCrypto unlock timeout, and call the clinic to confirm tomorrow\'s physical. ' +
        'Down the road I want to experiment with a dark-green e-ink theme and read that new MoE quantization paper. ' +
        'Walking made it obvious why our onboarding felt heavy — we asked for four settings before showing the first live QR.',
      reasoning:
        'Keep `topThree` strictly to the 3 non-negotiable deadlines (tax extension to `@sym:EMAIL_01`, production iOS WebCrypto fix, clinic confirmation call), move the theme and paper reading into `secondary`, and capture the zero-config QR onboarding realization in `unblocks`.',
      chosenObj: {
        overwhelm:
          'Send the signed tax extension to @sym:EMAIL_01, ship the iOS WebCrypto timeout patch, and confirm tomorrow\'s clinic appointment first. Defer theme experiments and reading until all three table-stakes items are checked off.',
        topThree: [
          'Send signed tax extension to @sym:EMAIL_01 before noon',
          'Patch production iOS WebCrypto unlock timeout',
          'Call clinic to confirm physical appointment',
        ],
        secondary: [
          'Experiment with dark-green e-ink theme',
          'Read MoE quantization paper',
        ],
        unblocks: [
          'Show the live onboarding QR immediately on launch instead of gating behind four setup fields',
        ],
      },
      rejectedObj: {
        overwhelm:
          'You have five things on your mind today including taxes for @sym:EMAIL_01, iOS bugs, a clinic call, e-ink themes, and reading papers. Here are all five in your top list so nothing gets left out.',
        topThree: [
          'Send signed tax extension to @sym:EMAIL_01',
          'Patch iOS WebCrypto timeout',
          'Call clinic',
          'Build dark-green e-ink theme',
          'Read MoE quantization paper',
        ],
        secondary: [],
        unblocks: [],
      },
    },
  ];

  for (const jc of jsonDistillCases) {
    const pMsgs = [
      { role: 'system', content: WALKING_JOURNAL_SYSTEM_PROMPT },
      { role: 'user', content: jc.user },
    ];
    const chosen = JSON.stringify(jc.chosenObj, null, 2);
    const rejected = `Sure! Here is your list for today:\n${JSON.stringify(jc.rejectedObj, null, 2)}`;
    const tags = ['sovereign', 'single-turn', 'walking-journal', 'top-three', 'sentinel', 'has-cot'];
    const kw = { enable_ops: false, enable_tx: false, enable_engineer: false };
    sftRows.push({
      source: `walking-journal:${jc.id}`,
      harness: 'baffle',
      dialect: 'prose',
      tags,
      chat_template_kwargs: kw,
      messages: [...pMsgs, { role: 'assistant', content: chosen, reasoning_content: jc.reasoning }],
    });
    dpoPairs.push({
      source: `walking-journal:${jc.id}`,
      harness: 'baffle',
      tags,
      chat_template_kwargs: kw,
      failureMode: 'walking-journal-top3-overflow',
      prompt: pMsgs,
      chosen,
      chosenReasoning: jc.reasoning,
      rejected,
    });
  }

  // C. Grounded `bf_ops` `journal.distill` & `journal.print` Agentic Flows
  const winSys = buildBaffleSystemPrompt({
    grounding:
      '# Project Grounding\nWorking directory: G:\\notes\\2027\nPlatform: win32 (x64)\nEntries:\n  walk.wav\n  today.md',
  });
  const walkOpsPrompt = [
    { role: 'system', content: winSys },
    {
      role: 'user',
      content:
        'Distill my morning voice memo `walk.wav` into `today.md` (and `today-print.html`) and print the physical Top-3 sheet on laser printer `Canon-LBP`.',
    },
  ];
  const walkOpsChosen = opsFence('bf_ops', [
    {
      op: 'journal.distill',
      audioPath: 'walk.wav',
      outPath: 'today.md',
      htmlPath: 'today-print.html',
      title: 'Walking Journal',
    },
    {
      op: 'journal.print',
      markdownPath: 'today.md',
      printer: 'Canon-LBP',
    },
  ]);
  const walkOpsRejected = opsFence('bf_ops', [
    {
      op: 'shell',
      cmd: 'whisper walk.wav > today.md && notepad /p today.md',
    },
  ]);
  const walkOpsReasoning =
    'Use the dedicated `journal.distill` op on `walk.wav` to transcribe and write the Top-3 gated `today.md` + `today-print.html`, followed by `journal.print` targeting `Canon-LBP` rather than an unverified `shell` pipeline.';
  const walkOpsTags = ['sovereign', 'single-turn', 'walking-journal', 'code', 'engineer-mode', 'dialect:bf_ops', 'has-cot'];
  const walkOpsKw = { enable_ops: true, enable_tx: false, enable_engineer: true };

  sftRows.push({
    source: 'walking-journal:bf-ops-audio-distill-print',
    harness: 'baffle',
    dialect: 'bf_ops',
    tags: walkOpsTags,
    chat_template_kwargs: walkOpsKw,
    messages: [
      ...walkOpsPrompt,
      { role: 'assistant', content: walkOpsChosen, reasoning_content: walkOpsReasoning },
    ],
  });
  dpoPairs.push({
    source: 'walking-journal:bf-ops-audio-distill-print',
    harness: 'baffle',
    tags: walkOpsTags,
    chat_template_kwargs: walkOpsKw,
    failureMode: 'walking-journal-shell-bypass',
    prompt: walkOpsPrompt,
    chosen: walkOpsChosen,
    chosenReasoning: walkOpsReasoning,
    rejected: walkOpsRejected,
  });

  // Multi-line transcript `journal.distill` using `--baffle:1--` payload block + sentinel preservation
  const inlineWalkNotes = [
    'Out walking at sunrise before sitting at the desk.',
    '1. Pay property tax installment on @sym:ACCT_01 before 5pm.',
    '2. Schedule annual blood panel at the lab.',
    '3. Ship the iPhone Baffle Pocket Walking Journal update.',
    'Later backlog: sort garage shelves and test new microphone windscreen.',
  ].join('\n');

  const payloadPrompt = [
    { role: 'system', content: winSys },
    {
      role: 'user',
      content: `Distill these multi-line morning walk notes into \`today.md\` using \`journal.distill\` (keep \`@sym:ACCT_01\` intact):\n\n${inlineWalkNotes}`,
    },
  ];
  const payloadChosen = opsFence(
    'bf_ops',
    [{ op: 'journal.distill', transcript: '@1', outPath: 'today.md', title: 'Walking Journal' }],
    [{ id: '1', body: inlineWalkNotes }],
  );
  const payloadRejected = opsFence('bf_ops', [
    { op: 'journal.distill', transcript: inlineWalkNotes, outPath: 'today.md', title: 'Walking Journal' },
  ]);
  const payloadReasoning =
    'Emit `journal.distill` writing to `today.md`, passing the 5-line transcript via a `--baffle:1--` payload block (`"@1"`) rather than inline JSON newline escaping, and preserving `@sym:ACCT_01` verbatim.';
  const payloadTags = ['sovereign', 'single-turn', 'walking-journal', 'sentinel', 'code', 'dialect:bf_ops', 'has-cot'];

  sftRows.push({
    source: 'walking-journal:bf-ops-multiline-transcript-payload',
    harness: 'baffle',
    dialect: 'bf_ops',
    tags: payloadTags,
    chat_template_kwargs: walkOpsKw,
    messages: [
      ...payloadPrompt,
      { role: 'assistant', content: payloadChosen, reasoning_content: payloadReasoning },
    ],
  });
  dpoPairs.push({
    source: 'walking-journal:bf-ops-multiline-transcript-payload',
    harness: 'baffle',
    tags: payloadTags,
    chat_template_kwargs: walkOpsKw,
    failureMode: 'inline-json-escaping',
    prompt: payloadPrompt,
    chosen: payloadChosen,
    chosenReasoning: payloadReasoning,
    rejected: payloadRejected,
  });

  return { sftRows, dpoPairs };
}