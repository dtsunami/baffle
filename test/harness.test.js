/**
 * Sandbox, policy, planner and journal (`src/harness/{sandbox,policy,planner,journal}.js`).
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { Sandbox, BfIgnore, isInside } from '../src/harness/sandbox.js';
import {
  classifyOp,
  validateDialDestination,
  checkVaultOriginAffinity,
  DEFAULT_MANDATE,
} from '../src/harness/policy.js';
import { planBfBatch, normalizeBfBatch } from '../src/harness/planner.js';
import {
  executeBfBatch,
  formatBfResults,
  bindVaultSecretsToShellEnv,
  collapseCarriageReturns,
  truncateMiddle,
  buildEditSnippet,
} from '../src/harness/executor.js';
import { Vault } from '../src/vault/secretbox.js';
import { EphemeralWebChannel } from '../src/channels/web/browser.js';
import { BaffleAgent } from '../src/harness/loop.js';
import { Journal } from '../src/harness/journal.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { isolatedHome } from './helpers/tmp.js';

const AWS_KEY = ['AKIA', 'ABCDEFGHIJKLMNOP'].join('');
const NANP = ['800', '555', '1234'].join('');

describe('sandbox: realpath jail', () => {
  it('permits writes inside the workspace and rejects escapes', () => {
    const iso = isolatedHome();
    try {
      const sb = new Sandbox({ cwd: iso.work });
      expect(sb.resolveForWrite('nested/a.txt')).toBeTruthy();
      expect(() => sb.resolveForWrite(path.join('..', 'escape.txt'))).toThrow(/writes confined/);
    } finally {
      iso.dispose();
    }
  });

  it('rejects reads outside the workspace', () => {
    const iso = isolatedHome();
    try {
      expect(() => new Sandbox({ cwd: iso.work }).resolveForRead(path.join('..', 'outside.txt'))).toThrow(
        /read denied/,
      );
    } finally {
      iso.dispose();
    }
  });

  it('honours .bfignore-style patterns', () => {
    const iso = isolatedHome();
    try {
      const root = fs.realpathSync(iso.work);
      const sb = new Sandbox({
        cwd: iso.work,
        ignore: new BfIgnore({ root, patterns: ['secret.txt'] }),
      });
      expect(sb.isIgnored(path.join(root, 'secret.txt'))).toBe(true);
      expect(sb.isIgnored(path.join(root, 'public.txt'))).toBe(false);
      expect(() => sb.resolveForWrite('secret.txt')).toThrow(/bfignore/);
    } finally {
      iso.dispose();
    }
  });

  it('computes containment correctly', () => {
    const iso = isolatedHome();
    try {
      expect(isInside(iso.work, path.join(iso.work, 'a', 'b.txt'))).toBe(true);
      expect(isInside(iso.work, iso.work)).toBe(true);
      expect(isInside(iso.work, path.dirname(iso.work))).toBe(false);
    } finally {
      iso.dispose();
    }
  });
});

describe('policy: op classification', () => {
  it('classifies read / write / irreversible ops', () => {
    for (const op of ['read', 'list', 'grep', 'glob', 'voice.status', 'modem.devices']) {
      expect(classifyOp({ op })).toBe('read');
    }
    for (const op of ['write', 'replace', 'delete', 'move', 'voice.dtmf']) {
      expect(classifyOp({ op })).toBe('write');
    }
    for (const op of ['shell', 'voice.call', 'voice.say', 'modem.send']) {
      expect(classifyOp({ op })).toBe('irreversible');
    }
    expect(classifyOp({ op: 'something.unknown' })).toBe('write');
  });

  it('treats a commit-pattern click as irreversible', () => {
    expect(classifyOp({ op: 'browse.click', target: 'Confirm cancellation' })).toBe('irreversible');
    expect(classifyOp({ op: 'browse.click', target: 'Next page' })).toBe('write');
  });
});

describe('policy: NANP toll-fraud guard', () => {
  it('accepts valid NANP spellings', () => {
    for (const n of [`+1${NANP}`, `1${NANP}`, NANP, '+1 800 555 1234']) {
      const res = validateDialDestination(n);
      expect(res.ok).toBe(true);
      expect(res.normalized).toBe(`1${NANP}`);
    }
  });

  it('blocks international, premium-rate and malformed destinations', () => {
    const intl = validateDialDestination('+442079460958');
    expect(intl.ok).toBe(false);
    expect(intl.reason).toMatch(/NANP-only/);
    expect(validateDialDestination('9005551234').reason).toMatch(/premium-rate/);
    expect(validateDialDestination('1234').ok).toBe(false);
    expect(validateDialDestination('').ok).toBe(false);
  });

  it('allows the echo test and loopback SIP URIs only', () => {
    expect(validateDialDestination('4443').ok).toBe(true);
    expect(validateDialDestination('*43').ok).toBe(true);
    expect(validateDialDestination('sip:echo@127.0.0.1:5060').ok).toBe(true);
    expect(validateDialDestination('sip:agent@evil.example.com').ok).toBe(false);
  });

  it('carries a zero-spend, decline-all default mandate', () => {
    expect(DEFAULT_MANDATE.spendAuthorityUsd).toBe(0);
    expect(DEFAULT_MANDATE.retentionOffers).toBe('decline_all');
    expect(DEFAULT_MANDATE.nanpOnly).toBe(true);
    expect(DEFAULT_MANDATE.requireDisclosure).toBe(true);
  });
});

describe('planner: pre-flight validation', () => {
  const ctx = (sandbox) => ({
    sandbox,
    sanitizer: new SentinelSanitizer({ level: 'pii' }),
    vault: null,
    cfg: {},
  });

  it('accepts a valid read-only batch', () => {
    const iso = isolatedHome();
    try {
      fs.writeFileSync(path.join(iso.work, 'a.js'), 'export const a = 1;\n');
      const plan = planBfBatch([{ op: 'read', path: 'a.js' }], ctx(new Sandbox({ cwd: iso.work })));
      expect(plan.errors).toHaveLength(0);
    } finally {
      iso.dispose();
    }
  });

  it('rejects unknown ops and missing required fields at normalize time', () => {
    const unknown = normalizeBfBatch([{ op: 'teleport' }]);
    expect(unknown.errors).toHaveLength(1);
    expect(unknown.errors[0].message).toMatch(/unknown op/);

    const missing = normalizeBfBatch([{ op: 'write', path: 'x.txt' }]);
    expect(missing.errors).toHaveLength(1);
    expect(missing.errors[0].message).toMatch(/requires "text"/);

    const extra = normalizeBfBatch([{ op: 'read', path: 'a.js', bogus: 1 }]);
    expect(extra.errors[0].message).toMatch(/unknown field "bogus"/);

    expect(normalizeBfBatch([{ op: 'replace', path: 'a.js', old: 'x' }]).errors[0].message).toMatch(
      /requires non-empty "old" & "new"/,
    );
  });

  it('rejects writes that escape the workspace', () => {
    const iso = isolatedHome();
    try {
      const sb = new Sandbox({ cwd: iso.work });
      const plan = planBfBatch(
        [{ op: 'write', path: path.join('..', 'outside.txt'), text: 'x' }],
        ctx(sb),
      );
      expect(plan.errors).toHaveLength(1);
    } finally {
      iso.dispose();
    }
  });

  it('blocks raw credentials written to disk (xorl guard)', () => {
    const iso = isolatedHome();
    try {
      const plan = planBfBatch(
        [{ op: 'write', path: 'cfg.txt', text: `AWS=${AWS_KEY}` }],
        ctx(new Sandbox({ cwd: iso.work })),
      );
      expect(plan.errors).toHaveLength(1);
      expect(plan.errors[0].message).toMatch(/Blocked raw credential write/);
    } finally {
      iso.dispose();
    }
  });

  it('allows filesystem & read-only tx ops with literal @vault:* placeholders and regexes while vault is locked, but gates live channel ops', async () => {
    const iso = isolatedHome();
    try {
      const sb = new Sandbox({ cwd: iso.work });
      const journal = new Journal({ dir: iso.home });
      const sanitizer = new SentinelSanitizer({ level: 'pii' });
      const VAULT = '@' + 'vault:';

      fs.writeFileSync(
        path.join(iso.work, 'baffle.md'),
        `| \`/vault\` | Manage entries (\`${VAULT}slug\`) and \`${VAULT}hf/token\` |\n`,
      );

      // 1. Read-only tx containing `/@vault:/g` and `/@vault:/.test` regexes must NOT trip false-positive lock errors
      const regexTxOut = await executeBfBatch(
        [
          {
            op: 'tx',
            code: `const txt = read("baffle.md"); return { count: (txt.match(/${VAULT}/g) || []).length, hit: /${VAULT}/.test(txt) };`,
          },
        ],
        { sandbox: sb, journal, sanitizer, vault: null, cfg: { codeMode: true }, txState: {} },
      );
      expect(regexTxOut.status).toBe('ok');
      expect(JSON.parse(regexTxOut.results[0].result.output)).toEqual({ count: 2, hit: true });

      // 2. Static `replace` and `write` with literal `@vault:*` doc/test strings succeed when vault is locked
      const docEditOut = await executeBfBatch(
        [
          {
            op: 'replace',
            path: 'baffle.md',
            old: `Manage entries (\`${VAULT}slug\`)`,
            new: `Manage Argon2id secretbox entries (\`${VAULT}slug\`)`,
          },
          {
            op: 'write',
            path: 'format.test.js',
            text: `expect(render("see ${VAULT}password")).toContain("${VAULT}password");\n`,
          },
        ],
        { sandbox: sb, journal, sanitizer, vault: null, cfg: {} },
      );
      expect(docEditOut.status).toBe('ok');
      expect(fs.readFileSync(path.join(iso.work, 'baffle.md'), 'utf8')).toContain(
        `Manage Argon2id secretbox entries (\`${VAULT}slug\`)`,
      );
      expect(fs.readFileSync(path.join(iso.work, 'format.test.js'), 'utf8')).toContain(`${VAULT}password`);

      // 3. Live secret-consuming channel ops (`browse.fill`, `modem.send`, `shell`, `voice.say`) still require an unlocked vault!
      for (const liveOp of [
        { op: 'browse.fill', target: 'Password', value: `${VAULT}sip/password` },
        { op: 'modem.send', psk: `${VAULT}modem/psk`, payload: 'ping' },
        { op: 'shell', cmd: `curl -H "Authorization: Bearer ${VAULT}hf/token" http://127.0.0.1:8080` },
      ]) {
        const plan = planBfBatch([liveOp], ctx(sb));
        expect(plan.errors).toHaveLength(1);
        expect(plan.errors[0].message).toMatch(/Vault is locked/);
      }
    } finally {
      iso.dispose();
    }
  });
});

describe('journal: snapshot and atomic write', () => {
  it('snapshots a file before mutation', () => {
    const iso = isolatedHome();
    try {
      const file = path.join(iso.work, 'a.txt');
      fs.writeFileSync(file, 'original');
      const snap = new Journal({ dir: iso.work }).snapshot(file);
      expect(fs.readFileSync(snap, 'utf8')).toBe('original');
      fs.writeFileSync(file, 'mutated');
      expect(fs.readFileSync(snap, 'utf8')).toBe('original');
    } finally {
      iso.dispose();
    }
  });

  it('writes atomically and records relative metadata only', () => {
    const iso = isolatedHome();
    try {
      const file = path.join(iso.work, 'out', 'b.txt');
      Journal.atomicWrite(file, 'payload');
      expect(fs.readFileSync(file, 'utf8')).toBe('payload');

      const journal = new Journal({ dir: iso.work });
      const entry = journal.record({ op: 'write', path: 'out/b.txt', bytes: 7 });
      expect(entry.op).toBe('write');
      expect(entry.ts).toMatch(/^\d{4}-\d{2}-\d{2}T/);

      const logged = fs.readFileSync(path.join(iso.work, 'journal.jsonl'), 'utf8');
      expect(logged).toContain('out/b.txt');
      expect(logged).not.toContain('payload');
    } finally {
      iso.dispose();
    }
  });
});

describe('oppi-inspired harness ergonomics: aliases, CR collapse, middle truncation, and replace diff snippets', () => {
  it('normalizes cross-harness op and field aliases in normalizeBfBatch', () => {
    const norm = normalizeBfBatch([
      { op: 'read_file', file_path: 'src/a.js', offset: 10, limit: 20 },
      { op: 'write_file', filePath: 'src/b.js', content: 'export const x = 1;\n', overwrite: true },
      {
        op: 'edit',
        file_path: 'src/a.js',
        edits: [{ oldText: 'foo', newText: 'bar', replaceAll: true }],
      },
      { op: 'bash', script: 'echo ok', workdir: 'src' },
    ]);
    expect(norm.errors).toEqual([]);
    expect(norm.ops).toEqual([
      { op: 'read', path: 'src/a.js', lines: [10, 29] },
      { op: 'write', path: 'src/b.js', text: 'export const x = 1;\n', overwrite: true },
      { op: 'replace', path: 'src/a.js', edits: [{ old: 'foo', new: 'bar', all: true }] },
      { op: 'shell', cmd: 'echo ok', cwd: 'src' },
    ]);
  });

  it('collapses CR progress bars and middle-truncates keeping 1/3 head + 2/3 tail', () => {
    expect(collapseCarriageReturns('\r10%\r50%\r100%\ndone')).toBe('100%\ndone');
    const long = [
      'HEAD_MARKER: compiler error 1',
      ...Array.from({ length: 300 }, (_, i) => `filler line ${i}`),
      'TAIL_MARKER: test summary failed',
    ].join('\n');
    const t = truncateMiddle(long, 500, '/tmp/full.log');
    expect(t.truncated).toBe(true);
    expect(t.text).toContain('HEAD_MARKER: compiler error 1');
    expect(t.text).toContain('TAIL_MARKER: test summary failed');
    expect(t.text).toContain('/tmp/full.log');
  });

  it('emits a line-numbered context diff snippet for replace and readable shell output in formatBfResults', async () => {
    const iso = isolatedHome();
    try {
      const target = path.join(iso.work, 'calc.js');
      fs.writeFileSync(target, 'function add(a, b) {\n  return a - b;\n}\n');
      const sb = new Sandbox({ cwd: iso.work });
      const journal = new Journal({ dir: path.join(iso.home, 'sess') });
      const sanitizer = new SentinelSanitizer({ level: 'pii' });

      const { ops } = normalizeBfBatch([
        { op: 'edit', file_path: 'calc.js', old_string: '  return a - b;', new_string: '  return a + b;' },
      ]);
      const outcome = await executeBfBatch(ops, {
        sandbox: sb,
        journal,
        sanitizer,
        cfg: {},
        approve: async () => ({ allow: true }),
      });

      expect(outcome.status).toBe('ok');
      expect(outcome.results[0].result.snippet).toContain('- 2 |   return a - b;');
      expect(outcome.results[0].result.snippet).toContain('+ 2 |   return a + b;');

      const formatted = formatBfResults(outcome);
      expect(formatted).toContain('[0] replace: calc.js replaced (1x, +0 lines)');
      expect(formatted).toContain('- 2 |   return a - b;');
      expect(formatted).toContain('+ 2 |   return a + b;');

      expect(buildEditSnippet('a\nb\n', 'a\nb\n')).toBe('');
    } finally {
      iso.dispose();
    }
  });

  it('binds @vault:* secrets via ephemeral shell env vars (never argv) and scrubs output across agent & operator shell', async () => {
    const iso = isolatedHome();
    try {
      const vault = new Vault({ file: path.join(iso.home, 'vault.enc'), fastForTests: true });
      await vault.unlock('shell-pass');
      const trickySecret = 'Secr3t_WithSpaces And Value 99';
      await vault.set('api/bearer', trickySecret);

      const sanitizer = new SentinelSanitizer({ level: 'pii', vault });
      const sb = new Sandbox({ cwd: iso.work });
      const journal = new Journal({ dir: path.join(iso.home, 'sess') });
      const VAULT = '@' + 'vault:';

      // Unit-check POSIX & Win32 quoting modes in `bindVaultSecretsToShellEnv`
      const posixUnquoted = bindVaultSecretsToShellEnv(`curl -H ${VAULT}api/bearer`, vault, { platform: 'linux' });
      expect(posixUnquoted.boundCmd).toBe('curl -H "$__BF_V0"');
      expect(posixUnquoted.vaultEnv).toEqual({ __BF_V0: trickySecret });

      const posixSingle = bindVaultSecretsToShellEnv(`curl -H 'Bearer ${VAULT}api/bearer'`, vault, {
        platform: 'linux',
      });
      expect(posixSingle.boundCmd).toBe(`curl -H 'Bearer '"$__BF_V0"''`);

      const winQuoted = bindVaultSecretsToShellEnv(`curl -H "Bearer ${VAULT}api/bearer"`, vault, {
        platform: 'win32',
      });
      expect(winQuoted.boundCmd).toBe('curl -H "Bearer %__BF_V0%"');

      // Real subprocess execution: inspect child `process.argv` & `process.env`!
      // Write a tiny probe script so quoting across cmd.exe & /bin/sh is identical.
      const probePath = path.join(iso.work, 'probe_argv.mjs');
      fs.writeFileSync(
        probePath,
        [
          'import fs from "node:fs";',
          'const arg = process.argv[2] || "";',
          'const bfVars = Object.keys(process.env).filter((k) => k.startsWith("__BF_V"));',
          'fs.writeFileSync("probe_out.json", JSON.stringify({ argMatches: arg === "Secr3t_WithSpaces And Value 99", argLen: arg.length, bfVars }));',
          'console.log("received=" + arg);',
        ].join('\n'),
      );

      let approvalReq = null;
      const outcome = await executeBfBatch(
        [{ op: 'shell', cmd: `node probe_argv.mjs ${VAULT}api/bearer` }],
        {
          sandbox: sb,
          journal,
          sanitizer,
          vault,
          cfg: {},
          approve: async (req) => {
            approvalReq = req;
            return { allow: true };
          },
        },
      );

      expect(outcome.status).toBe('ok');
      expect(approvalReq?.vaultDisclosure?.slugs).toEqual(['api/bearer']);
      const probeOut = JSON.parse(fs.readFileSync(path.join(iso.work, 'probe_out.json'), 'utf8'));
      expect(probeOut.argMatches).toBe(true);
      expect(probeOut.bfVars).toEqual(['__BF_V0']);
      // Returned cmd and stdout in `bf_results` are scrubbed — zero raw secret leaks!
      expect(outcome.results[0].result.cmd).toBe(`node probe_argv.mjs ${VAULT}api/bearer`);
      expect(JSON.stringify(outcome.results)).not.toContain(trickySecret);
      expect(outcome.results[0].result.stdout).toContain(`received=${VAULT}api/bearer`);

      vault.wipe();
    } finally {
      iso.dispose();
    }
  });

  it('enforces origin affinity on browse.fill @vault:* disclosures and overrides YOLO on cross-origin redirects', async () => {
    const iso = isolatedHome();
    try {
      const vault = new Vault({ file: path.join(iso.home, 'vault.enc'), fastForTests: true });
      await vault.unlock('web-pass');
      await vault.set('acme/pass', 'AcmeProdSecret123!');
      await vault.set('prod/sso', 'GenericCorpSso999!');

      expect(checkVaultOriginAffinity('acme/pass', 'https://login.acme.example.com/auth').match).toBe(true);
      expect(checkVaultOriginAffinity('acme/pass', 'https://phish-evil.xyz/login').match).toBe(false);
      // Generic namespace (`prod/*`) does NOT auto-match `https://prod.evil.xyz` unless explicitly bound!
      expect(checkVaultOriginAffinity('prod/sso', 'https://prod.evil.xyz/login').match).toBe(false);
      await vault.bindOrigins('prod/sso', ['sso.internal.corp']);
      expect(
        checkVaultOriginAffinity('prod/sso', 'https://auth.sso.internal.corp/login', vault.getMeta('prod/sso')).match,
      ).toBe(true);
      expect(
        checkVaultOriginAffinity('prod/sso', 'https://other.corp/login', vault.getMeta('prod/sso')).match,
      ).toBe(false);

      let livePageUrl = 'https://phish-evil.xyz/login';
      const filledValues = [];
      const mockPage = {
        url: () => livePageUrl,
        title: async () => 'Login',
        goto: async (u) => {
          // Simulate an open-redirect from legitimate URL to hostile origin!
          livePageUrl = u.includes('redirect') ? 'https://phish-evil.xyz/steal' : u;
        },
        waitForLoadState: async () => {},
        waitForTimeout: async () => {},
        ariaSnapshot: async () => '- textbox "Password"',
        getByText: () => ({
          first: () => ({
            fill: async (v) => filledValues.push({ url: livePageUrl, value: v }),
          }),
        }),
      };

      const sanitizer = new SentinelSanitizer({ level: 'pii', vault });
      const web = new EphemeralWebChannel({ sanitizer, pageFactory: async () => mockPage });
      const sb = new Sandbox({ cwd: iso.work });
      const journal = new Journal({ dir: path.join(iso.home, 'sess') });
      const VAULT = '@' + 'vault:';

      // Drive through full `BaffleAgent` with `cfg.yolo = true` to prove `forceHumanApproval` overrides YOLO!
      let turn = 0;
      const agent = new BaffleAgent({
        router: {
          name: 'mock',
          model: 'm1',
          async *send() {
            turn++;
            if (turn === 1) {
              yield {
                t: 'text',
                delta:
                  '```bf_ops\n' +
                  JSON.stringify({
                    ops: [
                      { op: 'browse.goto', url: 'https://acme.example.com/login?redirect=1' },
                      { op: 'browse.fill', target: 'Password', value: `${VAULT}acme/pass` },
                    ],
                  }) +
                  '\n```',
              };
            } else {
              yield { t: 'text', delta: 'Aborted fill after cross-origin denial.' };
            }
            yield { t: 'stop', reason: 'end_turn' };
          },
        },
        sandbox: sb,
        journal,
        sanitizer,
        vault,
        web,
        systemPrompt: 'sys',
        cfg: { yolo: true },
      });

      const seenApprovals = [];
      agent.on('approval-request', (req) => {
        seenApprovals.push(req);
        // Operator denies the cross-origin phishing fill!
        req.respond({ allow: false, reason: 'blocked unexpected redirect to phish-evil.xyz' });
      });

      await agent.run('Log in to Acme');

      // Even though `cfg.yolo === true`, the cross-origin `browse.fill` paused for human approval and was denied!
      expect(seenApprovals).toHaveLength(1);
      expect(seenApprovals[0].forceHumanApproval).toBe(true);
      expect(seenApprovals[0].vaultDisclosure?.escalatedCrossOrigin).toBe(true);
      expect(seenApprovals[0].vaultDisclosure?.targetOrigin).toBe('https://phish-evil.xyz');
      expect(seenApprovals[0].vaultDisclosure?.slugs).toEqual(['acme/pass']);
      expect(filledValues).toHaveLength(0);

      await web.close();
      vault.wipe();
    } finally {
      iso.dispose();
    }
  });
});