import { describe, expect, it } from 'vitest';
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
import {
  parseForgeDistillArgs,
  formatForgeDistillDryRun,
  perturbSeedPrompt,
  ForgeDistillController,
  DISTILL_DATASET_PRESETS,
  validateDatasetRecord,
  validateForgeJsonlFile,
} from '../src/forge/distill.js';
import { parseForgeTrainArgs, ForgeTrainController } from '../src/forge/client.js';
import { buildForgeDataset } from '../src/forge/dataset.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { scanForRawSecrets } from '../src/baffle/leak_guard.js';

const tmpHome = () => fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-stage-'));

describe('forge distill --stage-only', () => {
  it('parses the stage flags and defaults the staged output into forge_data', () => {
    const home = tmpHome();
    const cfg = parseForgeDistillArgs(['--preset', 'agentic_xl', '--count', '200', '--stage-only'], { home });
    expect(cfg.stageOnly).toBe(true);
    expect(cfg.count).toBe(200);
    expect(cfg.preset).toBe('agentic_xl');
    expect(cfg.outStaged).toBe(path.join(home, 'forge_data', 'staged_seeds.jsonl'));
  });

  it('accepts --seeds-only as an alias and honours --out-staged', () => {
    const home = tmpHome();
    const cfg = parseForgeDistillArgs(['--seeds-only', '--out-staged', '/tmp/mix.jsonl'], { home });
    expect(cfg.stageOnly).toBe(true);
    expect(cfg.outStaged).toBe('/tmp/mix.jsonl');
  });

  it('defaults to a full run when the flag is absent', () => {
    const cfg = parseForgeDistillArgs([], { home: tmpHome() });
    expect(cfg.stageOnly).toBe(false);
  });

  it('dry-run card advertises zero GPU spend in stage mode', () => {
    const home = tmpHome();
    const staged = formatForgeDistillDryRun(parseForgeDistillArgs(['--stage-only'], { home }));
    expect(staged).toMatch(/STAGE ONLY/);
    expect(staged).toMatch(/zero teacher GPU spend/);
    expect(staged).not.toMatch(/dpo_distilled\.jsonl/);

    const full = formatForgeDistillDryRun(parseForgeDistillArgs([], { home }));
    expect(full).not.toMatch(/STAGE ONLY/);
    expect(full).toMatch(/dpo_distilled\.jsonl/);
  });

  it('stages local seeds, reports the realized mixture, and names zero-yield sources', async () => {
    const home = tmpHome();
    const seedsFile = path.join(home, 'seeds.jsonl');
    fs.writeFileSync(
      seedsFile,
      [
        { repo: 'a/one', kind: 'agentic', messages: [{ role: 'user', content: 'Refactor the streaming parser in src/router.js to handle partial reads.' }] },
        { repo: 'a/one', kind: 'general', messages: [{ role: 'user', content: 'Explain the trade-offs of sliding window attention versus full attention.' }] },
        { repo: 'b/two', kind: 'tool', messages: [{ role: 'user', content: 'Call the weather API for Berlin and summarise the next three days.' }] },
      ]
        .map((r) => JSON.stringify(r))
        .join('\n') + '\n',
      'utf8',
    );

    const cfg = parseForgeDistillArgs(
      ['--stage-only', '--seeds', seedsFile, '--count', '50'],
      { home },
    );
    // A source configured in the preset that contributes nothing must be surfaced, not absorbed.
    cfg.sources = [
      { repo: 'a/one', config: null, split: 'train', weight: 0.5, kind: 'agentic' },
      { repo: 'b/two', config: null, split: 'train', weight: 0.3, kind: 'tool' },
      { repo: 'c/ghost', config: null, split: 'train', weight: 0.2, kind: 'agentic' },
    ];

    const res = await new ForgeDistillController(cfg).run();

    expect(res.staged).toBe(true);
    expect(res.totalPrompts).toBe(3);
    expect(res.bySource['a/one']).toBe(2);
    expect(res.bySource['b/two']).toBe(1);
    expect(res.emptySources).toEqual(['c/ghost']);
    expect(res.byMode.bf_ops + res.byMode.chat).toBe(3);
    // All three local seeds are single-turn.
    expect(res.multiTurnSeeds).toBe(0);
    expect(res.multiTurnBySource['a/one']).toBeUndefined();

    // Corpus profile describes the upstream rows, not our sampling.
    expect(res.corpusProfile['a/one'].normalized).toBe(2);
    expect(res.corpusProfile['a/one'].staged).toBe(2);
    expect(res.corpusProfile['a/one'].maxUserTurns).toBe(1);
    expect(res.corpusProfile['a/one'].multiUserTurnRows).toBe(0);
    expect(res.corpusProfile['a/one'].endsOnUser).toBe(2);
    expect(res.corpusProfile['c/ghost']).toBeUndefined();

    const staged = fs
      .readFileSync(cfg.outStaged, 'utf8')
      .trim()
      .split('\n')
      .map((l) => JSON.parse(l));
    expect(staged).toHaveLength(3);
    for (const row of staged) {
      expect(row.seedId).toBeTruthy();
      expect(['bf_ops', 'chat']).toContain(row.mode);
      expect(row.messages[row.messages.length - 1].role).toBe('user');
    }
  });

  it('bounds per-source streaming time, with a sane default and a floor', () => {
    const home = tmpHome();
    expect(parseForgeDistillArgs([], { home }).perSourceTimeoutS).toBe(900);
    expect(parseForgeDistillArgs(['--per-source-timeout', '120'], { home }).perSourceTimeoutS).toBe(120);
    // Too small a budget would abandon every source before it opened a stream.
    expect(parseForgeDistillArgs(['--per-source-timeout', '1'], { home }).perSourceTimeoutS).toBe(30);
  });

  it('--even-weights equalizes preset weights for inspection', () => {
    const home = tmpHome();
    const skewed = parseForgeDistillArgs(['--preset', 'agentic_xl'], { home });
    const weights = skewed.sources.map((s) => s.weight);
    expect(Math.max(...weights)).toBeGreaterThan(Math.min(...weights));

    const even = parseForgeDistillArgs(['--preset', 'agentic_xl', '--even-weights'], { home });
    const w = even.sources.map((s) => s.weight);
    expect(Math.max(...w) - Math.min(...w)).toBeLessThan(1e-9);
    expect(w.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
    // Must not mutate the exported preset object.
    expect(DISTILL_DATASET_PRESETS.agentic_xl[0].weight).toBe(0.26);
  });

  it('profiles multi-turn by USER turns, not raw message count', async () => {
    const home = tmpHome();
    const seedsFile = path.join(home, 'seeds.jsonl');
    fs.writeFileSync(
      seedsFile,
      JSON.stringify({
        repo: 'multi/turn',
        messages: [
          { role: 'user', content: 'First request: list the open connections on the gateway.' },
          { role: 'assistant', content: 'There are four open connections on the gateway right now.' },
          { role: 'user', content: 'Now close the two that have been idle for over ten minutes.' },
        ],
      }) + '\n',
      'utf8',
    );
    const cfg = parseForgeDistillArgs(['--stage-only', '--seeds', seedsFile], { home });
    const res = await new ForgeDistillController(cfg).run();

    expect(res.corpusProfile['multi/turn'].maxUserTurns).toBe(2);
    expect(res.corpusProfile['multi/turn'].multiUserTurnRows).toBe(1);
    expect(res.multiTurnSeeds).toBe(1);
  });

  it('--dump-normalized writes pre-perturbation seeds, distinct from staged output', async () => {
    const home = tmpHome();
    const seedsFile = path.join(home, 'seeds.jsonl');
    const raw = {
      repo: 'a/one',
      kind: 'general',
      messages: [{ role: 'user', content: 'Describe the retry budget for the ingest worker.' }],
    };
    fs.writeFileSync(seedsFile, JSON.stringify(raw) + '\n', 'utf8');

    const dumpPath = path.join(home, 'normalized.jsonl');
    const cfg = parseForgeDistillArgs(
      ['--stage-only', '--seeds', seedsFile, '--dump-normalized', dumpPath],
      { home },
    );
    const res = await new ForgeDistillController(cfg).run();

    expect(res.dumpNormalized).toBe(dumpPath);
    const dumped = JSON.parse(fs.readFileSync(dumpPath, 'utf8').trim());
    expect(dumped.messages[0].content).toBe(raw.messages[0].content);

    // The staged row is perturbed; the dump is not. They must not be identical.
    const stagedRow = JSON.parse(fs.readFileSync(cfg.outStaged, 'utf8').trim());
    expect(stagedRow.messages).not.toEqual(dumped.messages);
  });

  it('never dispatches teachers in stage mode', async () => {
    const home = tmpHome();
    const seedsFile = path.join(home, 'seeds.jsonl');
    fs.writeFileSync(
      seedsFile,
      JSON.stringify({ repo: 'a/one', messages: [{ role: 'user', content: 'Write a debounce helper with no third-party dependencies.' }] }) + '\n',
      'utf8',
    );
    const cfg = parseForgeDistillArgs(['--stage-only', '--seeds', seedsFile], { home });

    const ctl = new ForgeDistillController(cfg);
    ctl._runModalSubprocessCalled = false;
    const res = await ctl.run();

    // The Modal batch writes these two temp files; in stage mode they must never appear.
    expect(fs.existsSync(path.join(cfg.outDir, '_perturbed_prompts_batch.jsonl'))).toBe(false);
    expect(fs.existsSync(path.join(cfg.outDir, '_teacher_replies_batch.jsonl'))).toBe(false);
    expect(fs.existsSync(cfg.outSft)).toBe(false);
    expect(res.acceptedSft).toBe(0);
  });
});

describe('seed scrubbing happens before anything leaves the host', () => {
  it('perturbSeedPrompt replaces live credentials and emails with sentinels', () => {
    const leaky = [
      { role: 'user', content: 'Deploy with key sk-proj-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA and ping ops@internal.example.com about it.' },
    ];
    const out = perturbSeedPrompt({ id: 'leaky_01', messages: leaky, kind: 'agentic' });
    const blob = out.messages.map((m) => m.content).join('\n');

    expect(blob).not.toContain('ops@internal.example.com');
    expect(blob).not.toContain('sk-proj-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA');
    expect(blob).toMatch(/@sym:/);
    expect(scanForRawSecrets(blob).clean).toBe(true);
  });

  it('scrubbing is deterministic for an identical seed', () => {
    const seed = {
      id: 'det_01',
      kind: 'general',
      messages: [{ role: 'user', content: 'Summarise the retry policy for the ingest pipeline.' }],
    };
    const a = perturbSeedPrompt(seed);
    const b = perturbSeedPrompt(seed);
    expect(a.seedId).toBe(b.seedId);
    expect(a.mode).toBe(b.mode);
    expect(a.messages).toEqual(b.messages);
  });

  it('existing @sym:*/@vault:* tokens survive a second scrub unchanged', () => {
    const sanitizer = new SentinelSanitizer({ level: 'pii' });
    const once = sanitizer.scrub('endpoint @sym:URL_01 auth @vault:service/api_token');
    expect(sanitizer.scrub(once)).toBe(once);
  });

  it('never absorbs sentence-final punctuation into expectedSentinels or eats outer parens on phones', () => {
    const out = perturbSeedPrompt({
      id: 'punct_01',
      repo: 'nvidia/Nemotron-SFT-Agentic-v2',
      kind: 'agentic',
      messages: [
        {
          role: 'user',
          content: 'My email is mary.johnson@senior.net. Resend the code to (555-123-4567).',
        },
      ],
    });
    expect(out.expectedSentinels).toContain('@sym:EMAIL_01');
    expect(out.expectedSentinels).toContain('@sym:PHONE_01');
    expect(out.expectedSentinels).not.toContain('@sym:EMAIL_01.');
    expect(out.messages[out.messages.length - 1].content).toContain('(@sym:PHONE_01)');
    expect(validateDatasetRecord(out, { kind: 'staged' }).ok).toBe(true);
  });

  it('never wraps non-software roleplay/grocery prompts in bf_ops mode even when kind=tool/agentic', () => {
    for (let i = 0; i < 20; i++) {
      const out = perturbSeedPrompt(
        {
          id: `grocery_${i}`,
          repo: 'Salesforce/xlam-function-calling-60k',
          kind: 'tool',
          messages: [{ role: 'user', content: 'Order 3 cartons of milk and 2 loaves of bread from Safeway.' }],
        },
        { bfOpsWrapRate: 1.0 },
      );
      expect(out.mode).toBe('chat');
      expect(out.tags).toContain('tool-schema');
      expect(out.tags).not.toContain('code');
    }
  });

  it('attaches slice tags (`mcp`, `alfworld`, `sovereign`) and forwards train `--include-tags` / `--exclude-tags`', () => {
    const toucan = perturbSeedPrompt({
      id: 'tc_01',
      repo: 'Agent-Ark/Toucan-1.5M',
      kind: 'agentic',
      messages: [{ role: 'user', content: 'Refactor the parser in src/index.ts to handle empty inputs.' }],
    });
    expect(toucan.tags).toContain('mcp');
    expect(toucan.tags).toContain('src:toucan-1.5m');
    expect(toucan.tags).toContain('code');

    const home = tmpHome();
    const ds = buildForgeDataset({ homeRoot: home, outDir: path.join(home, 'forge_data'), includeSeeds: true });
    expect(ds.sftRows.every((r) => Array.isArray(r.tags) && r.tags.includes('sovereign'))).toBe(true);
    expect(validateForgeJsonlFile(path.join(home, 'forge_data', 'sft_trajectories.jsonl')).ok).toBe(true);
    expect(validateForgeJsonlFile(path.join(home, 'forge_data', 'dpo_pairs.jsonl')).ok).toBe(true);

    const trainCfg = parseForgeTrainArgs(
      ['-m', 'ripple-65b', '--exclude-tags', 'mcp,alfworld', '--include-tags', 'sovereign,code'],
      { home },
    );
    expect(trainCfg.excludeTags).toBe('mcp,alfworld');
    expect(trainCfg.includeTags).toBe('sovereign,code');
    const spec = new ForgeTrainController(trainCfg).buildModalSpawnSpec({ includeJobId: false });
    expect(spec.args).toContain('--exclude-tags');
    expect(spec.args).toContain('mcp,alfworld');
    expect(spec.args).toContain('--include-tags');
    expect(spec.args).toContain('sovereign,code');
  });

  it('validator catches malformed sentinels, foreign harness tags, and non-software bf_ops wraps', () => {
    const badSentinel = validateDatasetRecord({
      seedId: 'bad_1',
      mode: 'chat',
      expectedSentinels: ['@sym:EMAIL_01.'],
      messages: [{ role: 'user', content: 'Contact @sym:EMAIL_01.' }],
    });
    expect(badSentinel.ok).toBe(false);
    expect(badSentinel.issues[0]).toMatch(/malformed expectedSentinel/);

    const badTag = validateDatasetRecord({
      seedId: 'bad_2',
      mode: 'chat',
      messages: [{ role: 'user', content: 'Answer inside <search> query </search> and <answer> ok </answer>.' }],
    });
    expect(badTag.ok).toBe(false);
    expect(badTag.issues[0]).toMatch(/foreign tool\/RL harness tag/);

    const badBfOps = validateDatasetRecord({
      seedId: 'bad_3',
      mode: 'bf_ops',
      messages: [
        {
          role: 'user',
          content: 'Order 3 cartons of milk.\n\nImplement this directly in `src/index.ts` using a `bf_ops` `write` operation.',
        },
      ],
    });
    expect(badBfOps.ok).toBe(false);
    expect(badBfOps.issues[0]).toMatch(/non-software prompt wrapped in `bf_ops`/);

    const poisonedOmission = validateDatasetRecord({
      messages: [
        { role: 'system', content: 'sys' },
        { role: 'user', content: 'Fix router' },
        { role: 'assistant', content: '[…earlier turns omitted for context window…]' },
        { role: 'user', content: 'Continue' },
        { role: 'assistant', content: 'Done.' },
      ],
    });
    expect(poisonedOmission.ok).toBe(false);
    expect(poisonedOmission.issues[0]).toMatch(/synthetic context-omission placeholder/);
  });

  it('bounds long session histories without emitting assistant omission stubs and stages ripple-65b-preview cleanly', () => {
    const home = tmpHome();
    const sDir = path.join(home, 'sessions', 's1');
    fs.mkdirSync(sDir, { recursive: true });
    const events = [];
    for (let t = 0; t < 18; t++) {
      events.push(JSON.stringify({ type: 'user', text: `Turn ${t}: ${'x'.repeat(600)}` }));
      events.push(
        JSON.stringify({
          type: 'assistant',
          text: '```bf_ops\n{"ops":[{"op":"read","path":"src/a.js","lines":[1,20]}]}\n```',
        }),
      );
    }
    fs.writeFileSync(path.join(sDir, 'transcript.jsonl'), events.join('\n') + '\n', 'utf8');

    const dataDir = path.join(home, 'forge_data');
    fs.mkdirSync(dataDir, { recursive: true });
    fs.writeFileSync(
      path.join(dataDir, 'sft_distilled.jsonl'),
      Array.from({ length: 24 }, (_, idx) =>
        JSON.stringify({
          source: `distill:chat_${idx}`,
          harness: 'distilled',
          dialect: 'chat',
          tags: ['distilled', 'mode:chat', 'has-cot', 'code'],
          messages: [
            { role: 'system', content: 'You are a concise systems engineer.' },
            { role: 'user', content: `Explain lock-free ring buffer invariant #${idx}.` },
            {
              role: 'assistant',
              content: `Invariant #${idx}: single-producer head advances with release semantics.`,
              reasoning_content: 'Check acquire/release ordering.',
            },
          ],
        }),
      ).join('\n') + '\n',
      'utf8',
    );

    const ds = buildForgeDataset({
      sessionsDir: path.join(home, 'sessions'),
      outDir: dataDir,
      maxPromptChars: 4500,
      includeSeeds: true,
    });
    // Zero assistant turns may contain the synthetic omission placeholder!
    for (const row of ds.sftRows) {
      for (const m of row.messages) {
        if (m.role === 'assistant') {
          expect(m.content).not.toBe('[…earlier turns omitted for context window…]');
        }
      }
    }
    expect(ds.baffleGroundedChatCount).toBeGreaterThan(0);
    expect(ds.instructSftCount).toBeGreaterThan(0);
    expect(ds.dpoByMode['unnecessary-ops-on-chat']).toBeGreaterThan(0);
    expect(validateForgeJsonlFile(path.join(dataDir, 'sft_trajectories.jsonl')).ok).toBe(true);
    expect(validateForgeJsonlFile(path.join(dataDir, 'sft_instruct.jsonl')).ok).toBe(true);

    // Non-base Ripple-65B-Preview (`ripple_instruct`) auto-selects `--cot keep`, `r=32`, `lr=5e-5`, `16k` ctx, and `sft_instruct.jsonl`!
    const trainCfg = parseForgeTrainArgs(['-m', 'ripple-65b-preview'], { home });
    expect(trainCfg.baseModel).toBe('ricursiveAI/Ripple-65B-Preview');
    expect(trainCfg.adapterName).toBe('ripple65b_instruct_bf_ops_v1');
    expect(trainCfg.cotMode).toBe('keep');
    expect(trainCfg.loraRank).toBe(32);
    expect(trainCfg.learningRate).toBe(5e-5);
    expect(trainCfg.maxSeqLength).toBe(16384);
    expect(trainCfg.sftFile).toBe(path.join(dataDir, 'sft_instruct.jsonl'));
  });
});