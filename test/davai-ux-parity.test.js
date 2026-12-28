import { describe, it } from 'vitest';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { renderMarkdown } from '../src/ui/markdown.js';
import { colors } from '../src/ui/theme.js';
import { tokenizeInput } from '../src/ui/highlight.js';
import { completeInput, completeSlashCommand, SLASH_COMMANDS } from '../src/ui/complete.js';
import { tokenizeRawInput, applyEditorEvent, createEditorState } from '../src/ui/editor.js';
import {
  stepThinkBudget,
  stepOutBudget,
  parseThinkBudget,
  formatThinkBudget,
} from '../src/ui/budgets.js';
import {
  ThroughputTracker,
  renderSparkline,
  buildThroughputChart,
  buildContextTrend,
} from '../src/ui/throughput.js';
import { Artifacts, suggestName } from '../src/context/artifacts.js';
import { Sandbox } from '../src/harness/sandbox.js';
import { Journal } from '../src/harness/journal.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { BaffleAgent } from '../src/harness/loop.js';
import { pinContextSegment, dropContextSegment, runManualCompact } from '../src/session/perf_context.js';
import { startMonitorServer } from '../src/server/monitor_server.js';
import { parseBaffleArgs } from '../bin/baffle.js';

const VAULT_PREFIX = '@' + 'vault:';
const SYM_PREFIX = '@' + 'sym:';

describe('Davai UX parity upgrades for Baffle TUI & Agent Web GUI', () => {
  it('renders ANSI markdown & syntax-highlighted fenced blocks cleanly', () => {
    const out = renderMarkdown('# Title\n\nUse `bf_ops` and:\n```js\nconst x = 42;\n```');
    assert.ok(out.includes('Title'));
    assert.ok(out.includes('const'));
    assert.ok(out.includes('42'));
  });

  it('tokenizes slash commands, @paths, vault/sym sentinels, pastes, and $sh commands', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-hl-'));
    try {
      fs.writeFileSync(path.join(tmp, 'hello.js'), 'export const a = 1;\n');
      const sandbox = new Sandbox({ cwd: tmp });

      const sample =
        `Inspect @hello.js and @missing.js with ${VAULT_PREFIX}api/token and ${SYM_PREFIX}ID_01 [[paste#1: 12 lines]]`;
      const promptSpans = tokenizeInput(sample, { sandbox });
      const sliceOf = (s) => sample.slice(s.start, s.end);
      const existingAt = promptSpans.find((s) => sliceOf(s) === '@hello.js');
      const missingAt = promptSpans.find((s) => sliceOf(s) === '@missing.js');
      const vaultSpan = promptSpans.find((s) => sliceOf(s) === `${VAULT_PREFIX}api/token`);
      const symSpan = promptSpans.find((s) => sliceOf(s) === `${SYM_PREFIX}ID_01`);
      const pasteSpan = promptSpans.find((s) => sliceOf(s).startsWith('[[paste#1'));

      assert.equal(existingAt?.underline, true);
      assert.equal(missingAt?.underline, false);
      assert.equal(vaultSpan?.color, colors.warn);
      assert.equal(symSpan?.color, colors.op);
      assert.equal(pasteSpan?.color, colors.op);

      const slashSpans = tokenizeInput('/modal spawn 2xb200', { sandbox });
      assert.equal(slashSpans[0].color, colors.accent);
      assert.equal(slashSpans[0].bold, true);

      const shText = '$ node -v && definitely_not_a_real_binary_xyz';
      const shSpans = tokenizeInput(shText, { sandbox });
      const nodeSpan = shSpans.find((s) => shText.slice(s.start, s.end) === 'node');
      const badSpan = shSpans.find((s) => shText.slice(s.start, s.end) === 'definitely_not_a_real_binary_xyz');
      assert.equal(nodeSpan?.color, colors.ok);
      assert.equal(badSpan?.color, colors.err);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('supports unified Tab completion for slash subcommands, @paths, vault slugs, and $sh executables', () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-cmp-'));
    try {
      fs.mkdirSync(path.join(tmp, 'src'));
      fs.writeFileSync(path.join(tmp, 'src', 'index.js'), '');
      const sandbox = new Sandbox({ cwd: tmp });
      const session = {
        sandbox,
        vault: { unlocked: true, list: () => ['sip/password', 'github/pat'] },
        cfg: { home: tmp },
      };

      assert.ok(SLASH_COMMANDS.some((c) => c.cmd === '/think'));
      assert.ok(SLASH_COMMANDS.some((c) => c.cmd === '/artifacts'));
      assert.equal(completeSlashCommand('/moda', 5).value, '/modal ');

      const sub = completeInput('/modal sp', 9, session);
      // `sp` now prefixes both `spawn` and `spec` — completion must not guess; a unique prefix resolves.
      assert.equal(sub.value, '/modal sp');
      const subUnique = completeInput('/modal spa', 10, session);
      assert.equal(subUnique.value, '/modal spawn ');
      const subSpec = completeInput('/modal spe', 10, session);
      assert.equal(subSpec.value, '/modal spec ');

      const atPath = completeInput('check @sr', 9, session);
      assert.equal(atPath.value, 'check @src/');

      const vInput = `use ${VAULT_PREFIX}si`;
      const vaultRef = completeInput(vInput, vInput.length, session);
      assert.equal(vaultRef.value, `use ${VAULT_PREFIX}sip/password `);

      const shPath = completeInput('$ cat sr', 8, session);
      assert.equal(shPath.value, '$ cat src/');
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('parses Alt+A actNow, Alt+Arrow / Alt+=/- / modified SGR wheel budget chords in editor.js', () => {
    const evAct = tokenizeRawInput('\x1ba');
    assert.deepEqual(evAct, [{ type: 'actNow', via: 'key' }]);
    const rAct = applyEditorEvent(createEditorState(), evAct[0]);
    assert.deepEqual(rAct.effect, { type: 'actNow', via: 'key' });

    const evAltUp = tokenizeRawInput('\x1b[1;3A');
    assert.deepEqual(evAltUp, [{ type: 'budgetStep', target: 'think', dir: 'up' }]);
    assert.deepEqual(applyEditorEvent(createEditorState(), evAltUp[0]).effect, {
      type: 'budgetStep',
      target: 'think',
      dir: 'up',
      via: 'key',
    });

    const evWheel = tokenizeRawInput('\x1b[<68;10;10M');
    assert.deepEqual(evWheel, [{ type: 'wheel', dir: 'up', shift: true, alt: false, ctrl: false }]);
    assert.deepEqual(applyEditorEvent(createEditorState(), evWheel[0]).effect, {
      type: 'budgetStep',
      target: 'think',
      dir: 'up',
      via: 'wheel',
    });

    assert.equal(stepThinkBudget(null, -1), 32768);
    assert.equal(stepThinkBudget(0, 1), 512);
    assert.equal(parseThinkBudget('4k'), 4096);
    assert.equal(formatThinkBudget(null), 'auto');
    assert.equal(stepOutBudget(16384, 1), 32768);
  });

  it('tracks live streaming tok/s buckets, phase accumulator, sparklines, and charts', () => {
    const tracker = new ThroughputTracker();
    tracker.startTurn({ turn: 1, provider: 'modal-e2ee', model: 'ripple-65b-preview', now: 1000 });
    tracker.record('thinking', 'a'.repeat(400), 1200);
    tracker.record('text', 'b'.repeat(800), 2100);
    tracker.reconcileUsage({ out: 320, contextIn: 8192 });
    tracker.endTurn(2600);

    const snap = tracker.snapshot(2600);
    assert.ok(snap.avgTps > 0);
    assert.ok(snap.buckets.length >= 2);
    const spark = renderSparkline(snap.series, { width: 8 });
    assert.equal(spark.length, snap.series.length);
    const chart = buildThroughputChart(snap.buckets, { width: 24, height: 6 });
    assert.equal(chart.lines.length, 6);

    const trend = buildContextTrend([
      { ctx: 4000, tps: 180 },
      { ctx: 16000, tps: 140 },
    ]);
    assert.ok(trend.length >= 1);
  });

  it('captures artifacts with sentinel hydration and supports context pin/drop protection', async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-art-'));
    try {
      const sandbox = new Sandbox({ cwd: tmp });
      const journal = new Journal({ dir: path.join(tmp, '.journal') });
      const sanitizer = new SentinelSanitizer({ level: 'pii' });
      const rawEmail = ['dev-notify', 'example.org'].join('@');
      const scrubbed = sanitizer.scrub(`Contact ${rawEmail} for deploy`);
      assert.ok(scrubbed.includes(SYM_PREFIX));

      const artifacts = new Artifacts();
      const item = artifacts.add({ lang: 'js', body: `// owner: ${scrubbed}\nexport const ok = true;\n` });
      assert.equal(suggestName(item), 'artifact-1.js');
      const saved = artifacts.save(1, 'out.js', { sandbox, journal, sanitizer });
      assert.equal(saved.path, 'out.js');
      const diskText = fs.readFileSync(path.join(tmp, 'out.js'), 'utf8');
      assert.ok(diskText.includes(rawEmail));

      const fakeSession = {
        cfg: { model: 'claude-sonnet-4-5' },
        modalManager: { status: () => ({}) },
        pastes: { items: new Map() },
        agent: {
          systemPrompt: 'sys',
          messages: [
            { role: 'user', content: [{ type: 'text', text: 'first' }] },
            { role: 'assistant', content: [{ type: 'text', text: 'ok' }] },
            { role: 'user', content: [{ type: 'text', text: '```bf_results\n' + 'x'.repeat(5000) + '\n```' }] },
            { role: 'assistant', content: [{ type: 'text', text: 'step2' }] },
            { role: 'user', content: [{ type: 'text', text: 'tail1' }] },
            { role: 'assistant', content: [{ type: 'text', text: 'tail2' }] },
            { role: 'user', content: [{ type: 'text', text: 'tail3' }] },
            { role: 'assistant', content: [{ type: 'text', text: 'tail4' }] },
            { role: 'user', content: [{ type: 'text', text: 'tail5' }] },
            { role: 'assistant', content: [{ type: 'text', text: 'tail6' }] },
            { role: 'user', content: [{ type: 'text', text: 'tail7' }] },
          ],
        },
      };
      pinContextSegment(fakeSession, 3, true);
      assert.equal(dropContextSegment(fakeSession, 3).ok, false);
      runManualCompact(fakeSession, 100);
      assert.ok(fakeSession.agent.messages[2].content[0].text.includes('xxxxx'));

      pinContextSegment(fakeSession, 3, false);
      const dropRes = dropContextSegment(fakeSession, 3);
      assert.equal(dropRes.ok, true);
      assert.ok(dropRes.freedTokens > 0);
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('supports operator $sh execution, actNow preemption, and Agent Web GUI routes (/agent.html & /api/agent/*)', async () => {
    const cliArgs = parseBaffleArgs(['--web', '--copy-url']);
    assert.equal(cliArgs.port, 45960);
    assert.equal(cliArgs.copyWebUrl, true);

    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-web-'));
    let srv = null;
    try {
      const sandbox = new Sandbox({ cwd: tmp });
      const journal = new Journal({ dir: path.join(tmp, '.journal') });
      const sanitizer = new SentinelSanitizer({ level: 'pii' });
      let callCount = 0;
      const router = {
        name: 'mock',
        model: 'mock-1',
        chaffCount: 0,
        pickAdapter() {
          return this;
        },
        async *send({ signal, chatTemplateKwargs }) {
          callCount++;
          if (callCount === 1) {
            yield { t: 'thinking', delta: 'long internal thought...' };
            await new Promise((resolve, reject) => {
              signal.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), { name: 'AbortError' })), {
                once: true,
              });
            });
          } else {
            assert.equal(chatTemplateKwargs.enable_thinking, false);
            yield { t: 'text', delta: 'Acted immediately!\n```py\nprint("hi")\n```' };
            yield { t: 'usage', in: 20, out: 12 };
          }
        },
      };

      const agent = new BaffleAgent({
        router,
        sandbox,
        journal,
        sanitizer,
        vault: { unlocked: false },
        audit: { append() {} },
        cfg: { maxTokens: 16384 },
        systemPrompt: 'test',
      });

      const preemptEvents = [];
      const capturedArtifacts = new Artifacts();
      agent.on('thinking', () => {
        setTimeout(() => agent.actNow('skip straight to answer'), 10);
      });
      agent.on('turn-preempted', (e) => preemptEvents.push(e));
      agent.on('artifact', (a) => capturedArtifacts.add(a));

      await agent.run('hello');
      assert.equal(preemptEvents.length, 1);
      assert.equal(preemptEvents[0].reason, 'act-now');
      assert.equal(capturedArtifacts.items.length, 1);
      assert.equal(capturedArtifacts.items[0].lang, 'py');

      const shRes = await agent.runOperatorShell('node -e "console.log(21*2)"');
      assert.equal(shRes.ok, true);
      assert.ok(shRes.stdout.includes('42'));

      const fakeSession = {
        id: 'sess-web-test',
        agent,
        router,
        sandbox,
        journal,
        sanitizer,
        vault: { unlocked: false },
        cfg: { maxTokens: 16384 },
        pastes: { items: new Map() },
        artifacts: capturedArtifacts,
        throughput: new ThroughputTracker(),
        modalManager: { status: () => ({ state: 'stopped', gpu: '2xb200' }) },
      };
      srv = await startMonitorServer({ port: 0, session: fakeSession });

      // Unauthenticated probe without ephemeral Web GUI key is gated with 401
      const unauthHtml = await fetch(srv.agentUrl);
      assert.equal(unauthHtml.status, 401);
      const unauthApi = await fetch(`${srv.url}/api/agent/state`);
      assert.equal(unauthApi.status, 401);

      // Opening `agentAuthUrl` (`?key=...`) mints an HttpOnly SameSite=Strict session cookie
      const htmlRes = await fetch(srv.agentAuthUrl);
      assert.equal(htmlRes.status, 200);
      const sessionCookie = (htmlRes.headers.get('set-cookie') || '').split(';')[0];
      assert.ok(sessionCookie.startsWith('bf_web_sess='));
      const htmlTxt = await htmlRes.text();
      assert.ok(htmlTxt.includes('Baffle Agent Workbench'));
      assert.ok(htmlTxt.includes('history.replaceState'));

      const stateRes = await fetch(`${srv.url}/api/agent/state`, {
        headers: { cookie: sessionCookie },
      });
      const stateJson = await stateRes.json();
      assert.equal(stateJson.ok, true);
      assert.equal(stateJson.artifacts.length, 1);

      const budgetRes = await fetch(`${srv.url}/api/agent/budget`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', cookie: sessionCookie },
        body: JSON.stringify({ thinkBudget: '2k', maxTokens: 32768 }),
      });
      const budgetJson = await budgetRes.json();
      assert.equal(budgetJson.ok, true);
      assert.equal(fakeSession.cfg.thinkBudget, 2048);
      assert.equal(fakeSession.cfg.maxTokens, 32768);

      // Favicon is linked in agent.html and served at /favicon.svg
      assert.ok(htmlTxt.includes('rel="icon"'));
      assert.ok(htmlTxt.includes('data-cat="pastes"'));
      assert.ok(htmlTxt.includes('live-spinner-mount'));
      const favRes = await fetch(`${srv.url}/favicon.svg`);
      assert.equal(favRes.status, 200);
      assert.ok((await favRes.text()).includes('<svg'));
    } finally {
      await srv?.close();
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it('redacts pastes as [paste #N] in prompts & steers, logs redacted paste events, and supports session naming (CLI, /name, GUI & session.name op)', async () => {
    const { createBaffleSession } = await import('../src/session/bootstrap.js');
    const { handleSlashCommand } = await import('../src/ui/commands.js');
    const { analyzeSessionContext } = await import('../src/session/perf_context.js');
    const tmpHome = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-paste-name-home-'));
    const tmpWork = fs.mkdtempSync(path.join(os.tmpdir(), 'bf-paste-name-work-'));
    const prevHome = process.env.BAFFLE_HOME;
    process.env.BAFFLE_HOME = tmpHome;
    let sess = null;
    let srv = null;
    try {
      const cliNamed = parseBaffleArgs(['--name', 'incident-42', '--web']);
      assert.equal(cliNamed.name, 'incident-42');
      assert.equal(cliNamed.overrides.BAFFLE_SESSION_NAME, 'incident-42');

      let stepCount = 0;
      const seenWireMessages = [];
      const mockProvider = {
        name: 'mock',
        model: 'mock-1',
        async *send({ messages }) {
          stepCount++;
          seenWireMessages.push(JSON.parse(JSON.stringify(messages)));
          if (stepCount === 1) {
            // Queue a mid-turn steer containing a 2nd multi-line paste with PII
            const cap2 = sess.pastes.capture(
              `Steer stacktrace for ${['alice.ops', 'corp.example'].join('@')}\n  at auth.js:42`,
              { sanitizer: sess.sanitizer },
            );
            assert.equal(cap2.sentinel, '[paste #2]');
            sess.agent.steer(`Also check ${cap2.sentinel}`, { interrupt: false });
            // Emit LLM `session.name` tool op on Turn 1!
            yield {
              t: 'text',
              delta: '```bf_ops\n{"ops":[{"op":"session.name","name":"auth-fix"}]}\n```',
            };
          } else {
            yield { t: 'text', delta: 'All pastes reviewed and session named.' };
          }
          yield { t: 'usage', in: 40, out: 12 };
          yield { t: 'stop', reason: 'end_turn' };
        },
      };

      sess = await createBaffleSession({
        cwd: tmpWork,
        name: 'initial-tab',
        fastForTests: true,
        providerOverride: mockProvider,
      });
      assert.equal(sess.name, 'initial-tab');
      assert.equal(sess.tabTitle, 'baffle-initial-tab');

      srv = await startMonitorServer({ port: 0, home: tmpHome, session: sess });
      const hdrs = { 'content-type': 'application/json', ...srv.authHeaders };

      // 1. Capture multi-line paste via Web GUI `/api/agent/paste` containing raw email PII
      const rawSecretEmail = ['secret.user', 'domain.example'].join('@');
      const pasteRes = await (
        await fetch(`${srv.url}/api/agent/paste`, {
          method: 'POST',
          headers: hdrs,
          body: JSON.stringify({ text: `Error contacting ${rawSecretEmail}\n  at handler.js:10` }),
        })
      ).json();
      assert.equal(pasteRes.ok, true);
      assert.equal(pasteRes.captured, true);
      assert.equal(pasteRes.sentinel, '[paste #1]');
      assert.ok(!pasteRes.redactedText.includes(rawSecretEmail));
      assert.ok(pasteRes.redactedText.includes(SYM_PREFIX));

      // 2. Run prompt referencing `[paste #1]` (and trigger mid-run steer referencing `[paste #2]`)
      await sess.agent.run(`Please debug ${pasteRes.sentinel}`);

      // LLM `session.name` op renamed the session to `auth-fix` -> `baffle-auth-fix`
      assert.equal(sess.name, 'auth-fix');
      assert.equal(sess.tabTitle, 'baffle-auth-fix');

      // Both prompt and steer kept `[paste #1]` / `[paste #2]` sentinels while attaching dedicated `paste` segments
      const ctx = analyzeSessionContext(sess);
      assert.equal(ctx.buckets.paste.count, 2);
      const userMsgs = sess.agent.messages.filter((m) => m.role === 'user' && m._kind !== 'paste');
      assert.ok(userMsgs.some((m) => m.content[0].text.includes('Please debug [paste #1]')));
      assert.ok(userMsgs.some((m) => m.content[0].text.includes('Also check [paste #2]')));

      // Disk `transcript.jsonl` stores ONLY redacted paste text (zero raw PII!)
      const rawTranscript = fs.readFileSync(path.join(sess.dir, 'transcript.jsonl'), 'utf8');
      assert.ok(!rawTranscript.includes(rawSecretEmail));
      assert.ok(!rawTranscript.includes('alice.ops'));
      const parsedEvents = rawTranscript.trim().split('\n').map((l) => JSON.parse(l));
      const pasteEvents = parsedEvents.filter((e) => e.type === 'paste');
      assert.equal(pasteEvents.length, 2);
      assert.equal(pasteEvents[0].sentinel, '[paste #1]');
      assert.equal(pasteEvents[1].sentinel, '[paste #2]');

      // 3. `/api/agent/state` returns redacted pastes in `transcript` & `pastes` (never unredacted!)
      const stJson = await (await fetch(`${srv.url}/api/agent/state`, { headers: srv.authHeaders })).json();
      assert.equal(stJson.tabTitle, 'baffle-auth-fix');
      const guiPastes = stJson.transcript.filter((t) => t.role === 'paste');
      assert.equal(guiPastes.length, 2);
      assert.ok(!JSON.stringify(guiPastes).includes(rawSecretEmail));
      assert.ok(guiPastes[0].text.includes(SYM_PREFIX));

      // 4. Rename from TUI (`/name`) and from Web GUI (`/api/agent/name`)
      const outMsgs = [];
      await handleSlashCommand('/name tui-audit', {
        session: sess,
        push: (m) => outMsgs.push(m.text),
        exit: () => {},
      });
      assert.equal(sess.tabTitle, 'baffle-tui-audit');

      const guiRename = await (
        await fetch(`${srv.url}/api/agent/name`, {
          method: 'POST',
          headers: hdrs,
          body: JSON.stringify({ name: 'gui-ops' }),
        })
      ).json();
      assert.equal(guiRename.ok, true);
      assert.equal(guiRename.tabTitle, 'baffle-gui-ops');
      const metaOnDisk = JSON.parse(fs.readFileSync(path.join(sess.dir, 'meta.json'), 'utf8'));
      assert.equal(metaOnDisk.name, 'gui-ops');
      assert.equal(metaOnDisk.tabTitle, 'baffle-gui-ops');

      // 5. `findBaffleSession` resolves by session name (`gui-ops` or `baffle-gui-ops`), `--resume` replays `session-name` events without TDZ on `sessionObj`, and `/api/agent/nudge` works when idle
      const { findBaffleSession, createBaffleSession: createResumedSession } = await import('../src/session/bootstrap.js');
      assert.equal(findBaffleSession(tmpHome, 'gui-ops')?.id, sess.id);
      assert.equal(findBaffleSession(tmpHome, 'baffle-gui-ops')?.id, sess.id);

      const resumedNamed = await createResumedSession({
        cwd: tmpWork,
        resume: sess.id,
        fastForTests: true,
        providerOverride: sess.router.primaryProvider,
      });
      try {
        assert.equal(resumedNamed.name, 'gui-ops');
        assert.equal(resumedNamed.tabTitle, 'baffle-gui-ops');
        assert.equal(resumedNamed.resumed?.id, sess.id);
      } finally {
        await resumedNamed.teardown('test');
      }

      const nudgeRes = await (
        await fetch(`${srv.url}/api/agent/nudge`, {
          method: 'POST',
          headers: hdrs,
          body: JSON.stringify({ note: 'Continue verification.' }),
        })
      ).json();
      assert.equal(nudgeRes.ok, true);
      assert.equal(nudgeRes.nudged, true);
    } finally {
      await srv?.close();
      await sess?.teardown('test');
      if (prevHome === undefined) delete process.env.BAFFLE_HOME;
      else process.env.BAFFLE_HOME = prevHome;
      fs.rmSync(tmpHome, { recursive: true, force: true });
      fs.rmSync(tmpWork, { recursive: true, force: true });
    }
  });
});