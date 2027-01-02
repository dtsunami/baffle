/**
 * Code Mode (`tx`) Full Parity & Sentinel-Safe Interactive REPL Suite (`test/tx.test.js`).
 *
 * Mirrors `davai/test/tx.test.js` across:
 *   1. `BAFFLE_CODE_MODE` / `--code-mode` gate & system prompt baseline.
 *   2. Copy-on-Write `StagedFS` execution, cross-realm `RegExp`, conflict-marker & NUL verification,
 *      Sandbox + `.bfignore` jail, `@sym:*` / `@vault:*` sentinel safety, V8 timeout, and batch rollback.
 *   3. Interactive operator + LLM shared `tx` REPL (`runOperatorTx`), atomic turn-boundary queueing,
 *      live `/tx` slash commands (`on`, `off`, `state`, `--clear-state`, `--prompt`), `<TxPane>`
 *      viewport/surrogate helpers, and zero-plaintext `--resume` persistence (`tx-state.json`).
 */
import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { Sandbox, BfIgnore } from '../src/harness/sandbox.js';
import { Journal } from '../src/harness/journal.js';
import { normalizeBfBatch } from '../src/harness/planner.js';
import { executeBfBatch, formatBfResults } from '../src/harness/executor.js';
import { buildBaffleSystemPrompt } from '../src/harness/prompt.js';
import { TX_STATE_FILE, evaluateBfTx, restoreBaffleTxSession } from '../src/harness/tx.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { Vault } from '../src/vault/secretbox.js';
import {
  loadBaffleConfig,
  createBaffleSession,
  setBaffleCodeMode,
} from '../src/session/bootstrap.js';
import { parseBaffleArgs } from '../bin/baffle.js';
import { handleSlashCommand } from '../src/ui/commands.js';
import { completeSlashCommand } from '../src/ui/App.js';
import { formatPreviewBlock, safeSlice, truncateInline } from '../src/ui/TxPane.js';

let base;
let root;
let ctx;

function run(rawOps, extra = {}) {
  const { ops, errors } = normalizeBfBatch(rawOps);
  if (errors.length) {
    return Promise.resolve({ status: 'plan-failed', results: [], errors });
  }
  return executeBfBatch(ops, { ...ctx, ...extra });
}

const read = (p) => fs.readFileSync(path.join(root, p), 'utf8');
const exists = (p) => fs.existsSync(path.join(root, p));

beforeEach(() => {
  base = fs.mkdtempSync(path.join(os.tmpdir(), 'baffle-tx-'));
  fs.mkdirSync(path.join(base, 'project'), { recursive: true });
  root = fs.realpathSync(path.join(base, 'project'));
  fs.writeFileSync(path.join(root, '.bfignore'), 'secret.txt\n');
  fs.writeFileSync(path.join(root, 'secret.txt'), 'top-secret\n');
  fs.mkdirSync(path.join(root, 'src'), { recursive: true });
  fs.writeFileSync(
    path.join(root, 'src', 'one.js'),
    'export function oldHelper(x) {\n  return x + 1;\n}\n',
  );
  fs.writeFileSync(
    path.join(root, 'src', 'two.js'),
    'import { oldHelper } from "./one.js";\nexport const v = oldHelper(2);\n',
  );
  fs.writeFileSync(path.join(root, 'src', 'three.js'), 'export const untouched = true;\n');

  const sessionDir = path.join(base, 'session');
  fs.mkdirSync(sessionDir, { recursive: true });
  ctx = {
    sandbox: new Sandbox({ cwd: root, roDirs: [], ignore: BfIgnore.fromDir(root) }),
    journal: new Journal({ dir: sessionDir }),
    sanitizer: new SentinelSanitizer({ level: 'pii' }),
    vault: null,
    cfg: { codeMode: true },
    txState: {},
    shellTimeout: 5000,
  };
});

afterEach(() => {
  try {
    fs.rmSync(base, { recursive: true, force: true });
  } catch {
    /* ignore */
  }
});

describe('BAFFLE_CODE_MODE gate and prompt baseline', () => {
  it('defaults codeMode to false and leaves buildBaffleSystemPrompt byte-identical when off', () => {
    const savedHome = process.env.BAFFLE_HOME;
    const savedMode = process.env.BAFFLE_CODE_MODE;
    process.env.BAFFLE_HOME = base;
    delete process.env.BAFFLE_CODE_MODE;
    try {
      const cfgOff = loadBaffleConfig({ cwd: root });
      expect(cfgOff.codeMode).toBe(false);

      const cfgOn = loadBaffleConfig({ cwd: root, overrides: { BAFFLE_CODE_MODE: 'true' } });
      expect(cfgOn.codeMode).toBe(true);

      const baseline = buildBaffleSystemPrompt({ grounding: 'GROUND' });
      const explicitOff = buildBaffleSystemPrompt({ grounding: 'GROUND', codeMode: false });
      const withTx = buildBaffleSystemPrompt({ grounding: 'GROUND', codeMode: true });
      expect(explicitOff).toBe(baseline);
      expect(baseline).not.toContain('"tx"');
      expect(withTx).toContain('Code Mode (`tx` op — enabled)');
    } finally {
      if (savedHome === undefined) delete process.env.BAFFLE_HOME;
      else process.env.BAFFLE_HOME = savedHome;
      if (savedMode === undefined) delete process.env.BAFFLE_CODE_MODE;
      else process.env.BAFFLE_CODE_MODE = savedMode;
    }
  });

  it('supports --code-mode CLI flag', () => {
    expect(parseBaffleArgs(['--code-mode', 'refactor']).overrides.BAFFLE_CODE_MODE).toBe('true');
  });

  it('refuses tx at plan time when codeMode is disabled or omitted', async () => {
    const outOff = await run([{ op: 'tx', code: 'return 1;' }], { cfg: { codeMode: false } });
    expect(outOff.status).toBe('plan-failed');
    expect(outOff.errors[0].message).toMatch(/BAFFLE_CODE_MODE/);

    const outUnset = await run([{ op: 'tx', code: 'return 1;' }], { cfg: {} });
    expect(outUnset.status).toBe('plan-failed');
    expect(outUnset.errors[0].message).toMatch(/requires Code Mode/);
  });
});

describe('tx Copy-on-Write execution, sandbox, verification, and rollback', () => {
  it('performs bulk fileset queries and refactors in one step with compact unescaped output', async () => {
    const out = await run([
      {
        op: 'tx',
        description: 'rename oldHelper to newHelper',
        code: `
          const hits = fileset("src/**/*.js").containing("oldHelper");
          const res = hits.replaceAll("oldHelper", "newHelper");
          return { paths: hits.paths(), ...res };
        `,
      },
    ]);
    expect(out.status).toBe('ok');
    expect(read('src/one.js')).toContain('function newHelper(x)');
    expect(read('src/two.js')).toContain('newHelper(2)');
    expect(read('src/three.js')).toBe('export const untouched = true;\n');

    const formatted = formatBfResults(out);
    expect(formatted).toContain('2 file(s) changed');
    expect(formatted).toContain('src/one.js replaced');
    expect(formatted).toContain('src/two.js replaced');
    expect(formatted).toContain('return:\n{\n  "paths": [\n    "src/one.js"');
    expect(formatted).toContain('"occurrences": 3');

    // Fluent chaining on `fileset(...).replaceAll(...).replaceAll(...)` + top-level `readAll(...)`
    const chained = await run([
      {
        op: 'tx',
        description: 'chain two replaceAll calls and summarize via top-level readAll',
        code: `
          const res = fileset("src/**/*.js")
            .replaceAll("newHelper", "finalHelper")
            .replaceAll("untouched = true", "untouched = false");
          const allEntries = readAll("src");
          return {
            res,
            touched: res.paths(),
            count: allEntries.length,
            finalFiles: allEntries.filter((e) => e.content.includes("finalHelper")).map((e) => e.path),
          };
        `,
      },
    ]);
    expect(chained.status).toBe('ok');
    expect(read('src/one.js')).toContain('finalHelper');
    expect(read('src/two.js')).toContain('finalHelper(2)');
    expect(read('src/three.js')).toContain('untouched = false');
    const parsedChain = JSON.parse(chained.results[0].result.output);
    expect(parsedChain.res).toEqual({ files: 3, occurrences: 4 });
    expect(parsedChain.touched).toEqual(['src/one.js', 'src/two.js', 'src/three.js']);
    expect(parsedChain.count).toBe(3);
    expect(parsedChain.finalFiles).toEqual(['src/one.js', 'src/two.js']);
  });

  it('supports RegExp literals inside the VM context across realms for replace, grep, and fileset', async () => {
    const out = await run([
      {
        op: 'tx',
        code: `
          replace("src/one.js", /oldHelper\\((\\w+)\\)/, "newHelper($1)");
          const g = grep(/newHelper/, { path: "src", out: "files" });
          const f = fileset("src/**/*.js").containing(/newHelper/).paths();
          return { g, f };
        `,
      },
    ]);
    expect(out.status).toBe('ok');
    expect(read('src/one.js')).toContain('function newHelper(x)');
    expect(JSON.parse(out.results[0].result.output)).toEqual({
      g: ['src/one.js'],
      f: ['src/one.js'],
    });
  });

  it('leaves disk completely untouched if the script throws mid-loop or introduces conflict markers', async () => {
    const out = await run([
      {
        op: 'tx',
        code: `
          write("src/created.js", "export const x = 1;\\n");
          replace("src/one.js", "oldHelper", "halfway");
          replace("src/two.js", "nonexistent_symbol", "boom");
        `,
      },
    ]);
    expect(out.status).toBe('plan-failed');
    expect(out.errors[0].message).toMatch(/not found in src\/two\.js/);
    expect(exists('src/created.js')).toBe(false);
    expect(read('src/one.js')).toContain('oldHelper');

    const conflict = await run([
      {
        op: 'tx',
        code: 'write("src/one.js", "<<<<<<< HEAD\\nbroken\\n>>>>>>> branch\\n", { overwrite: true });',
      },
    ]);
    expect(conflict.status).toBe('plan-failed');
    expect(conflict.errors[0].message).toMatch(/conflict marker/);
    expect(read('src/one.js')).toContain('oldHelper');
  });

  it('rolls back committed tx changes if a subsequent op in the batch fails at apply time', async () => {
    const out = await run([
      {
        op: 'tx',
        code: `
          replace("src/one.js", "oldHelper", "renamedInTx");
          write("src/added.js", "export const ok = 1;\\n");
        `,
      },
      {
        op: 'write',
        path: 'src/corrupt.js',
        text: 'bad\0nul',
      },
    ]);
    expect(out.status).toBe('apply-failed');
    expect(read('src/one.js')).toContain('oldHelper');
    expect(exists('src/added.js')).toBe(false);
    expect(exists('src/corrupt.js')).toBe(false);
  });

  it('enforces Sandbox write jail, .bfignore, live-channel @vault lock guard, literal placeholder passthrough, and blocks ambient Node globals', async () => {
    const escapeWrite = await run([{ op: 'tx', code: 'write("../outside.txt", "nope");' }]);
    expect(escapeWrite.status).toBe('plan-failed');
    expect(escapeWrite.errors[0].message).toMatch(/writes confined/);

    const ignoredRead = await run([{ op: 'tx', code: 'return read("secret.txt");' }]);
    expect(ignoredRead.status).toBe('plan-failed');
    expect(ignoredRead.errors[0].message).toMatch(/\.bfignore/);

    // 1. Live secret-consuming channel ops (`browse.fill`, `shell`, `modem.send`, etc.) MUST reject when vault is locked!
    const lockedChannel = await run([
      { op: 'browse.fill', target: 'Password', value: '@' + 'vault:api/key' },
    ]);
    expect(lockedChannel.status).toBe('plan-failed');
    expect(lockedChannel.errors[0].message).toMatch(/Vault is locked/);

    // 2. Filesystem & `tx` ops editing code/docs/regexes containing literal `@vault:*` placeholders
    //    or `/@vault:/g` regexes succeed without false-positive vault lock errors, preserving placeholders verbatim!
    fs.writeFileSync(
      path.join(root, 'src', 'trainer_stub.py'),
      'def push():\n    raise ValueError("requires HF_TOKEN or ' + '@' + 'vault:hf/token")\n',
    );
    const placeholderTx = await run([
      {
        op: 'tx',
        code: [
          'const hits = read("src/trainer_stub.py").match(/@vault:/g) || [];',
          'replace("src/trainer_stub.py", "def push():", "def push_model():");',
          'write("src/doc_stub.md", "Manage entries (`@vault:slug`) and example `@vault:prod/jwt`.\\n");',
          'return { hits: hits.length };',
        ].join('\n'),
      },
      {
        op: 'replace',
        path: 'src/doc_stub.md',
        old: 'Manage entries (`@vault:slug`)',
        new: 'Manage Argon2id entries (`@vault:slug`)',
      },
    ]);
    expect(placeholderTx.status).toBe('ok');
    expect(read('src/trainer_stub.py')).toContain('def push_model():');
    expect(read('src/trainer_stub.py')).toContain('@' + 'vault:hf/token');
    expect(read('src/doc_stub.md')).toContain('Manage Argon2id entries (`' + '@' + 'vault:slug`)');

    // 3. Even when the vault IS unlocked and holds `hf/token`, editing an existing file that already
    //    contains literal `@vault:hf/token` on disk preserves that placeholder instead of leaking the secret!
    const unlockedVault = new Vault({ file: path.join(base, 'vault.enc'), fastForTests: true });
    await unlockedVault.unlock('unlock-pass');
    await unlockedVault.set('hf/token', 'hf_RealSecretTokenShouldNeverReplaceDocLiteral99');
    await unlockedVault.set('deploy/fresh', 'FreshInjectedSecret123');
    const unlockedSanitizer = new SentinelSanitizer({ level: 'pii', vault: unlockedVault });
    const unlockedEdit = await run(
      [
        {
          op: 'tx',
          code: [
            'replace("src/trainer_stub.py", "def push_model():", "def push_to_hub():");',
            'write("src/injected.env", "TOKEN=@vault:deploy/fresh\\nDOC=@vault:unregistered/example\\n");',
          ].join('\n'),
        },
      ],
      { vault: unlockedVault, sanitizer: unlockedSanitizer },
    );
    expect(unlockedEdit.status).toBe('ok');
    expect(read('src/trainer_stub.py')).toContain('@' + 'vault:hf/token');
    expect(read('src/trainer_stub.py')).not.toContain('hf_RealSecretTokenShouldNeverReplaceDocLiteral99');
    expect(read('src/injected.env')).toContain('TOKEN=FreshInjectedSecret123');
    expect(read('src/injected.env')).toContain('DOC=' + '@' + 'vault:unregistered/example');
    unlockedVault.wipe();

    const ambient = await run([
      {
        op: 'tx',
        code: 'return [typeof process, typeof require, typeof fetch, typeof setTimeout];',
      },
    ]);
    expect(ambient.status).toBe('ok');
    expect(JSON.parse(ambient.results[0].result.output)).toEqual([
      'undefined',
      'undefined',
      'undefined',
      'undefined',
    ]);
  });

  it('terminates infinite loops via V8 timeout without touching disk and honors BAFFLE_TX_TIMEOUT_MS', async () => {
    const out = await run(
      [{ op: 'tx', code: 'write("src/never.js", "x"); while (true) {}' }],
      { txTimeoutMs: 60 },
    );
    expect(out.status).toBe('plan-failed');
    expect(out.errors[0].message).toMatch(/timed out/i);
    expect(exists('src/never.js')).toBe(false);

    const savedHome = process.env.BAFFLE_HOME;
    const savedTxTimeout = process.env.BAFFLE_TX_TIMEOUT_MS;
    const savedDavaiTxTimeout = process.env.DAVAI_TX_TIMEOUT_MS;
    process.env.BAFFLE_HOME = base;
    delete process.env.BAFFLE_TX_TIMEOUT_MS;
    delete process.env.DAVAI_TX_TIMEOUT_MS;
    try {
      expect(loadBaffleConfig({ cwd: root }).txTimeoutMs).toBe(5000);
      expect(
        loadBaffleConfig({ cwd: root, overrides: { DAVAI_TX_TIMEOUT_MS: '12000' } }).txTimeoutMs,
      ).toBe(12000);
      expect(
        loadBaffleConfig({
          cwd: root,
          overrides: { BAFFLE_TX_TIMEOUT_MS: '25_000', DAVAI_TX_TIMEOUT_MS: '12000' },
        }).txTimeoutMs,
      ).toBe(25000);
      expect(
        loadBaffleConfig({ cwd: root, overrides: { BAFFLE_TX_TIMEOUT_MS: '0' } }).txTimeoutMs,
      ).toBe(5000);

      process.env.BAFFLE_TX_TIMEOUT_MS = '45';
      const cfgFromEnv = loadBaffleConfig({ cwd: root, overrides: { BAFFLE_CODE_MODE: 'true' } });
      expect(cfgFromEnv.txTimeoutMs).toBe(45);

      const envTimedOut = await run(
        [{ op: 'tx', code: 'write("src/never-env.js", "x"); while (true) {}' }],
        { cfg: cfgFromEnv },
      );
      expect(envTimedOut.status).toBe('plan-failed');
      expect(envTimedOut.errors[0].message).toMatch(/timed out/i);
      expect(exists('src/never-env.js')).toBe(false);
    } finally {
      if (savedHome === undefined) delete process.env.BAFFLE_HOME;
      else process.env.BAFFLE_HOME = savedHome;
      if (savedTxTimeout === undefined) delete process.env.BAFFLE_TX_TIMEOUT_MS;
      else process.env.BAFFLE_TX_TIMEOUT_MS = savedTxTimeout;
      if (savedDavaiTxTimeout === undefined) delete process.env.DAVAI_TX_TIMEOUT_MS;
      else process.env.DAVAI_TX_TIMEOUT_MS = savedDavaiTxTimeout;
    }
  });

  it('persists state across turns without leaking dry-run mutations on failed batches', async () => {
    const sharedState = {};
    const ok1 = await run(
      [{ op: 'tx', code: 'state.files = glob("src/**/*.js"); return state.files.length;' }],
      { txState: sharedState },
    );
    expect(ok1.status).toBe('ok');
    expect(sharedState.files).toHaveLength(3);

    const bad = await run(
      [
        { op: 'tx', code: 'state.files.push("corrupted");' },
        { op: 'replace', path: 'src/one.js', old: 'missing', new: 'x' },
      ],
      { txState: sharedState },
    );
    expect(bad.status).toBe('plan-failed');
    expect(sharedState.files).toHaveLength(3);
  });

  it('composes cleanly with earlier write/move and later replace ops in one batch', async () => {
    const out = await run([
      { op: 'write', path: 'src/generated.js', text: 'export const count = 1;\n' },
      { op: 'move', from: 'src/generated.js', to: 'src/moved.js' },
      { op: 'tx', code: 'replace("src/moved.js", "count = 1", "count = 2");' },
      { op: 'replace', path: 'src/moved.js', old: 'count = 2', new: 'count = 3' },
    ]);
    expect(out.status).toBe('ok');
    expect(exists('src/generated.js')).toBe(false);
    expect(read('src/moved.js')).toBe('export const count = 3;\n');
  });

  it('truncates oversized return values without splitting UTF-16 surrogate pairs', async () => {
    const out = await run([
      { op: 'tx', code: 'return "a".repeat(63999) + "🚀" + "b".repeat(100);' },
    ]);
    expect(out.status).toBe('ok');
    const s = out.results[0].result.output;
    expect(s.length).toBe(63_999);
    const last = s.charCodeAt(s.length - 1);
    expect(last < 0xd800 || last > 0xdbff).toBe(true);
  });

  it('supports .paths() on fileset().replaceAll() and .replace() return objects while keeping JSON output compact', () => {
    const { staged, rawReturn } = evaluateBfTx(
      {
        op: 'tx',
        code: `
          const renamed = fileset('src/**/*.js').replaceAll('oldHelper', 'modernHelper');
          return { stats: renamed, touched: renamed.paths() };
        `,
      },
      { sandbox: new Sandbox({ cwd: root }), txState: {} },
    );
    expect(rawReturn.stats).toEqual({ files: 2, occurrences: 3 });
    expect(JSON.stringify(rawReturn.stats)).toBe('{"files":2,"occurrences":3}');
    expect(rawReturn.touched).toEqual(['src/one.js', 'src/two.js']);
    expect(staged.mutations.size).toBe(2);
  });
});

describe('operator interactive tx REPL, turn-boundary queueing, and sentinel-safe --resume', () => {
  let savedHome;

  beforeEach(() => {
    savedHome = process.env.BAFFLE_HOME;
    process.env.BAFFLE_HOME = path.join(base, 'bf-home');
  });

  afterEach(() => {
    if (savedHome === undefined) delete process.env.BAFFLE_HOME;
    else process.env.BAFFLE_HOME = savedHome;
  });

  it('evaluates single-line expressions immediately when idle, scrubs PII/secrets, and records transcript', async () => {
    fs.writeFileSync(
      path.join(root, 'src', 'contact.js'),
      'export const owner = "alice@corp.internal";\n',
    );
    const session = await createBaffleSession({
      cwd: root,
      overrides: { BAFFLE_CODE_MODE: 'true' },
      vaultPassphrase: 'test-vault-passphrase',
      fastForTests: true,
      providerOverride: { name: 'mock', model: 'm1', async *send() {} },
    });
    try {
      await session.vault.set('deploy/token', 'SuperSecretDeployToken777');
      const applied = [];
      session.agent.on('tx-applied', (ev) => applied.push(ev));

      // Operator queries using literal PII -> automatically scrubbed to @sym:EMAIL_01 and matched against StagedFS!
      const res = session.agent.runOperatorTx(
        'state.hits = fileset("src/**/*.js").containing("alice@corp.internal").paths()',
      );
      expect(res.queued).toBe(false);
      expect(res.entry.ok).toBe(true);
      expect(res.entry.output).toContain('src/contact.js');
      expect(session.agent.txState.hits).toEqual(['src/contact.js']);
      expect(applied).toHaveLength(1);
      expect(applied[0].immediate).toBe(true);

      // Operator injects @vault:deploy/token via tx -> disk gets real secret, logs/messages keep @vault sentinel!
      const res2 = session.agent.runOperatorTx(
        'state.owner = read("src/contact.js"); write("src/deployed.txt", "@vault:deploy/token\\n"); return "ok";',
      );
      expect(res2.entry.ok).toBe(true);
      expect(read('src/deployed.txt')).toBe('SuperSecretDeployToken777\n');

      const snap = session.agent.txSnapshot();
      expect(snap.stateKeys).toEqual(['hits', 'owner']);
      expect(snap.entries).toHaveLength(2);
      expect(JSON.stringify(snap)).not.toContain('alice@corp.internal');
      expect(JSON.stringify(snap)).not.toContain('SuperSecretDeployToken777');

      // Raw disk files (`transcript.jsonl` + `tx-state.json`) MUST contain ZERO raw PII or vault secrets!
      const rawTranscript = fs.readFileSync(path.join(session.dir, 'transcript.jsonl'), 'utf8');
      const rawStateFile = fs.readFileSync(path.join(session.dir, TX_STATE_FILE), 'utf8');
      expect(rawTranscript).not.toContain('alice@corp.internal');
      expect(rawTranscript).not.toContain('SuperSecretDeployToken777');
      expect(rawTranscript).toContain('@sym:EMAIL_01');
      expect(rawStateFile).not.toContain('alice@corp.internal');
      expect(rawStateFile).toContain('@sym:EMAIL_01');
    } finally {
      await session.teardown('test-done');
    }
  });

  it('queues operator tx mid-turn and applies it atomically at the turn boundary alongside LLM tx', async () => {
    const holder = { session: null };
    let callCount = 0;
    const seenMessages = [];

    const provider = {
      name: 'mock',
      model: 'm1',
      async *send({ messages }) {
        seenMessages.push(
          messages
            .flatMap((m) => m.content)
            .map((c) => c.text)
            .join('\n'),
        );
        callCount++;
        if (callCount === 1) {
          // Operator runs `tx` mid-stream during Turn 1!
          const q = holder.session.agent.runOperatorTx(
            'state.seed = 40; replace("src/three.js", "true", "false"); return state.seed;',
          );
          expect(q.queued).toBe(true);
          expect(q.position).toBe(1);
          // Disk & txState MUST NOT mutate while Turn 1 is still in flight:
          expect(holder.session.agent.txState.seed).toBeUndefined();
          expect(read('src/three.js')).toBe('export const untouched = true;\n');

          // Model ends Turn 1 without ops — queued operator tx must keep the loop alive for Turn 2!
          yield { t: 'text', delta: 'Initial check done.' };
          yield { t: 'usage', in: 50, out: 10, contextIn: 50 };
          yield { t: 'stop', reason: 'end_turn' };
          return;
        }
        if (callCount === 2) {
          // Turn 2: operator's tx has applied atomically at the turn boundary!
          expect(holder.session.agent.txState.seed).toBe(40);
          expect(read('src/three.js')).toBe('export const untouched = false;\n');
          yield {
            t: 'text',
            delta:
              '```bf_ops\n{"ops": [{"op": "tx", "description": "consume operator state", "code": "@1"}]}\n' +
              '--baffle:1--\nstate.total = state.seed + 2;\nreturn state.total;\n--baffle:end--\n```',
          };
          yield { t: 'usage', in: 80, out: 20, contextIn: 80 };
          yield { t: 'stop', reason: 'end_turn' };
          return;
        }
        yield { t: 'text', delta: 'All done: total is 42.' };
        yield { t: 'usage', in: 100, out: 10, contextIn: 100 };
        yield { t: 'stop', reason: 'end_turn' };
      },
    };

    const session = await createBaffleSession({
      cwd: root,
      overrides: { BAFFLE_CODE_MODE: 'true' },
      fastForTests: true,
      providerOverride: provider,
    });
    holder.session = session;
    try {
      const queuedEvents = [];
      const appliedEvents = [];
      session.agent.on('tx-queued', (e) => queuedEvents.push(e));
      session.agent.on('tx-applied', (e) => appliedEvents.push(e));

      await session.agent.run('cooperate with me');

      expect(queuedEvents).toHaveLength(1);
      expect(appliedEvents).toHaveLength(1);
      expect(appliedEvents[0].immediate).toBe(false);
      expect(session.agent.txState.total).toBe(42);

      // Turn 2's prompt included the operator's REPL script and return value:
      expect(seenMessages[1]).toContain('The operator ran a `tx` script in the shared Code Mode REPL:');
      expect(seenMessages[1]).toContain('return:\n40');

      // Unified REPL transcript holds both operator and agent entries in chronological order:
      const snap = session.agent.txSnapshot();
      expect(snap.entries.map((e) => e.origin)).toEqual(['operator', 'agent']);
      expect(snap.entries[1].output).toBe('42');
    } finally {
      await session.teardown('test-done');
    }
  });

  it('toggles LLM Code Mode live via setBaffleCodeMode and /tx slash commands (immediate or staged mid-turn)', async () => {
    const session = await createBaffleSession({
      cwd: root,
      fastForTests: true,
      providerOverride: { name: 'mock', model: 'm1', async *send() {} },
    });
    try {
      expect(session.cfg.codeMode).toBe(false);
      expect(session.agent.systemPrompt).not.toContain('Code Mode (`tx` op — enabled)');

      // Enable while idle -> rebuilds systemPrompt immediately:
      const onRes = setBaffleCodeMode(session, true);
      expect(onRes.staged).toBe(false);
      expect(onRes.applied).toBe(true);
      expect(session.cfg.codeMode).toBe(true);
      expect(session.agent.systemPrompt).toContain('Code Mode (`tx` op — enabled)');

      // Disable while busy -> stages for next turn boundary without mutating in-flight systemPrompt:
      session.agent.busy = true;
      const offStaged = setBaffleCodeMode(session, false);
      expect(offStaged.staged).toBe(true);
      expect(session.agent.pendingSystemPrompt).not.toBeNull();
      expect(session.agent.systemPrompt).toContain('Code Mode (`tx` op — enabled)');
      session.agent.busy = false;

      // Slash commands: `/tx on`, `/tx <expr>`, `/tx --state`, `/tx --prompt`
      const pushed = [];
      await handleSlashCommand('/tx on', { session, push: (m) => pushed.push(m), exit: () => {} });
      await handleSlashCommand('/tx state.answer = 21 * 2', { session, push: (m) => pushed.push(m), exit: () => {} });
      await handleSlashCommand('/tx --state', { session, push: (m) => pushed.push(m), exit: () => {} });
      await handleSlashCommand('/tx --prompt', { session, push: (m) => pushed.push(m), exit: () => {} });

      expect(pushed.some((m) => m.text.includes('answer = 42'))).toBe(true);
      expect(pushed.some((m) => m.text.includes('ACTIVE in system prompt'))).toBe(true);
    } finally {
      await session.teardown('test-done');
    }
  });

  it('persists txState + txHistory across `baffle --resume` (including VM Map/Set and /tx --clear-state)', async () => {
    let turnCall = 0;
    const provider1 = {
      name: 'mock',
      model: 'm1',
      async *send() {
        turnCall++;
        if (turnCall === 1) {
          yield {
            t: 'text',
            delta:
              '```bf_ops\n' +
              '{"ops":[{"op":"tx","description":"populate state","code":"@1"}]}\n' +
              '--baffle:1--\n' +
              'state.map = new Map([["a", 1]]);\n' +
              'state.set = new Set(["x", "y"]);\n' +
              'state.count = (state.seed || 0) + 5;\n' +
              'return state.count;\n' +
              '--baffle:end--\n```',
          };
          yield { t: 'usage', in: 40, out: 20, contextIn: 40 };
          yield { t: 'stop', reason: 'end_turn' };
          return;
        }
        yield { t: 'text', delta: 'Done.' };
        yield { t: 'usage', in: 60, out: 5, contextIn: 60 };
        yield { t: 'stop', reason: 'end_turn' };
      },
    };

    const s1 = await createBaffleSession({
      cwd: root,
      overrides: { BAFFLE_CODE_MODE: 'true' },
      fastForTests: true,
      providerOverride: provider1,
    });
    s1.agent.runOperatorTx('state.seed = 37');
    await s1.agent.run('compute total');
    const s1Dir = s1.dir;
    const s1Id = s1.id;
    await s1.teardown('done-1');

    // Ephemeral teardown wipes in-RAM txState while leaving sentinel-scrubbed tx-state.json on disk:
    expect(s1.agent.txState).toEqual({});
    expect(fs.existsSync(path.join(s1Dir, TX_STATE_FILE))).toBe(true);

    const restored = restoreBaffleTxSession(s1Dir);
    expect(restored.state).toEqual({
      seed: 37,
      map: { a: 1 },
      set: ['x', 'y'],
      count: 42,
    });
    expect(restored.history.map((h) => h.origin)).toEqual(['operator', 'agent']);
    expect(restored.history[1].output).toBe('42');

    // Resume into a brand-new session (`createBaffleSession({ resume: s1Id })`):
    const s2 = await createBaffleSession({
      cwd: root,
      resume: s1Id,
      overrides: { BAFFLE_CODE_MODE: 'true' },
      fastForTests: true,
      providerOverride: { name: 'mock', model: 'm1', async *send() {} },
    });
    try {
      // Resumed agent sees `state.count === 42`, replayed operator-tx in messages, and monotonic `seq === 3`:
      expect(s2.agent.messages.some((m) => m.content[0].text.includes('state.seed = 37'))).toBe(true);
      const step2 = s2.agent.runOperatorTx('state.count + 8');
      expect(step2.entry.output).toBe('50');
      expect(step2.entry.seq).toBe(3);

      // `/tx --clear-state` removes `tx-state.json` on disk so subsequent resume stays cleared:
      await handleSlashCommand('/tx --clear-state', {
        session: s2,
        push: () => {},
        exit: () => {},
      });
    } finally {
      await s2.teardown('done-2');
    }

    expect(fs.existsSync(path.join(s2.dir, TX_STATE_FILE))).toBe(false);
    expect(restoreBaffleTxSession(s2.dir).state).toEqual({});
  });

  it('completes /tx subcommands and bounds TxPane previews in both lines and columns', () => {
    const comp = completeSlashCommand('/tx ', 4);
    expect(comp.items.map((i) => i.label)).toContain('on');
    expect(comp.items.map((i) => i.label)).toContain('--clear-state');

    // Single-line 10KB JSON string must clip columns so Ink never wraps past stdout.rows:
    const hugeLine = JSON.stringify({ payload: 'x'.repeat(10_000) });
    const prev = formatPreviewBlock(hugeLine, { maxLines: 4, maxCols: 60 });
    expect(prev.lines).toHaveLength(1);
    expect(prev.lines[0].length).toBeLessThanOrEqual(60);
    expect(prev.truncated).toBe(true);

    // Surrogate pair boundary safety:
    expect(safeSlice('abc🚀def', 4)).toBe('abc');
    expect(truncateInline('hello\nworld', 8).length).toBeLessThanOrEqual(8);
  });
});