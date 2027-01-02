/**
 * Dr. J Walking Journal (`walk.wav` -> `:overwhelm` -> Top-3 Laser Printer) across:
 *   1. Isomorphic `walking_journal.js` (Top-3 table-stakes gating, `:overwhelm`, AirPrint HTML, `today.md`)
 *   2. iPhone `Baffle Pocket` HTTPS PWA + Native `PocketBundle` (`/api/journal/*` + Local/Modal LLM router)
 *   3. `baffle` Harness (`journal.distill`, `journal.print`, `/journal`, `/overwhelm`, `--overwhelm`)
 *   4. `baffle forge` Post-Training SFT + Contrastive cDPO flows (`buildWalkingJournalFlows`)
 */
import { describe, it, expect } from 'vitest';
import fs from 'node:fs';
import https from 'node:https';
import path from 'node:path';

import {
  condenseOverwhelm,
  extractWalkingJournalOffline,
  parseJournalPlanFromLlm,
  toggleJournalTask,
  formatJournalMarkdown,
  formatJournalAnsiCard,
  renderPrintableJournalHtml,
} from '../src/baffle/walking_journal.js';
import { pcm16ToWavBuffer } from '../src/audio/devices.js';
import { startPocketServer } from '../src/server/pocket_server.js';
import { BaffleRouter } from '../src/baffle/router.js';
import { SentinelSanitizer } from '../src/baffle/sanitizer.js';
import { Vault } from '../src/vault/secretbox.js';
import { Sandbox } from '../src/harness/sandbox.js';
import { Journal } from '../src/harness/journal.js';
import { classifyOp } from '../src/harness/policy.js';
import { normalizeBfBatch, planBfBatch } from '../src/harness/planner.js';
import { executeBfBatch } from '../src/harness/executor.js';
import { createBaffleSession } from '../src/session/bootstrap.js';
import { handleSlashCommand } from '../src/ui/commands.js';
import { parseBaffleArgs } from '../bin/baffle.js';
import {
  buildWalkingJournalFlows,
  buildForgeDataset,
  validateDatasetRecord,
  validateForgeJsonlFile,
  DPO_FAILURE_MODE_WEIGHTS,
} from '../src/forge/index.js';
import { isolatedHome } from './helpers/tmp.js';

function httpsRequest(urlStr, caPem, { method = 'GET', body = null } = {}) {
  return new Promise((resolve, reject) => {
    const payload = body ? Buffer.from(JSON.stringify(body), 'utf8') : null;
    const req = https.request(
      urlStr,
      {
        method,
        ca: caPem,
        rejectUnauthorized: true,
        headers: payload
          ? { 'content-type': 'application/json', 'content-length': String(payload.length) }
          : {},
      },
      (res) => {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () =>
          resolve({
            status: res.statusCode,
            headers: res.headers,
            body: Buffer.concat(chunks),
          }),
        );
      },
    );
    req.on('error', reject);
    if (payload) req.write(payload);
    req.end();
  });
}

describe('1. Isomorphic Walking Journal, :overwhelm Condenser & Top-3 Table-Stakes Lock', () => {
  it('condenses rambling notes to <= 2 sentences, extracts Top 3, and gates secondary tasks until 3/3 done', () => {
    const ramble = [
      'Alright out walking first thing in the morning with my coffee.',
      'First I gotta pay the electric bill on @sym:ACCT_01 so we keep a roof over our heads.',
      'Second I have been dragging my heels on booking a blood test at the clinic and I need to schedule that today.',
      'Third I need to finish cutting the fireworks noise so we grow the channel.',
      'Also later I want to reorganize my desk drawer and test a new retro font.',
      'Big realization while moving: talking through personnel friction with @sym:PERSON_01 unblocked the sprint plan.',
    ].join(' ');

    const short = condenseOverwhelm(ramble);
    expect(short.length).toBeGreaterThan(20);
    expect(short.length).toBeLessThanOrEqual(280);
    expect(short.split(/(?<=[.!?])\s+/).length).toBeLessThanOrEqual(2);

    const plan = extractWalkingJournalOffline(ramble, { date: '2027-01-02' });
    expect(plan.topThree).toHaveLength(3);
    expect(plan.topDoneCount).toBe(0);
    expect(plan.topComplete).toBe(false);
    expect(plan.secondaryUnlocked).toBe(false);
    expect(plan.secondary.length).toBeGreaterThanOrEqual(1);
    expect(plan.unblocks.some((u) => u.includes('@sym:PERSON_01'))).toBe(true);

    // Secondary backlog MUST refuse check-off before Top 3 are complete ("or else the day didn't day")
    const blocked = toggleJournalTask(plan, 'sec-1');
    expect(blocked.ok).toBe(false);
    expect(blocked.gated).toBe(true);
    expect(blocked.reason).toContain("day didn't day");

    // Check off Top 1, 2, 3 -> unlocks secondary!
    const t1 = toggleJournalTask(plan, 'top-1');
    expect(t1.ok).toBe(true);
    expect(t1.plan.topDoneCount).toBe(1);
    expect(t1.plan.secondaryUnlocked).toBe(false);

    const t2 = toggleJournalTask(t1.plan, 'top-2');
    const t3 = toggleJournalTask(t2.plan, 'top-3');
    expect(t3.plan.topComplete).toBe(true);
    expect(t3.plan.secondaryUnlocked).toBe(true);

    const secOk = toggleJournalTask(t3.plan, 'sec-1');
    expect(secOk.ok).toBe(true);
    expect(secOk.plan.secondary[0].done).toBe(true);

    const md = formatJournalMarkdown(secOk.plan);
    expect(md).toContain('DANG, DUDE. ALL DONE.');
    expect(md).toContain('- [x] **');

    const ansi = formatJournalAnsiCard(secOk.plan);
    expect(ansi).toContain('DANG, DUDE. I DID ALL THAT.');

    const html = renderPrintableJournalHtml(secOk.plan, { autoPrint: true });
    expect(html).toContain('TOP THREE //');
    expect(html).toContain('window.print()');
  });
});

describe('2. iPhone Baffle Pocket HTTPS Walking Journal + Local/Modal Router + Laser Printer Spooler', () => {
  it('serves tab-walk & /shared/walking_journal.js, distills audio via Local/Modal router, and auto-prints', async () => {
    const iso = isolatedHome();
    const vault = new Vault({ file: path.join(iso.home, 'vault.enc'), fastForTests: true });
    await vault.unlock('walk-pass');
    const sanitizer = new SentinelSanitizer({ level: 'pii', vault });

    // Mock Modal E2EE / Local open-weight provider routed via BaffleRouter
    const mockModalProvider = {
      name: 'modal-e2ee(1xb200)',
      model: 'ricursiveAI/Ripple-65B-Preview',
      async *send({ system }) {
        if (system.includes(':overwhelm') && !system.includes('topThree')) {
          yield {
            t: 'text',
            delta: 'Pay the bill and book the blood test before noon. Finish the video cut right after.',
          };
          return;
        }
        yield {
          t: 'text',
          delta: JSON.stringify({
            overwhelm:
              'Knock out the overdue bill, blood test booking, and channel upload before touching side tasks.',
            topThree: ['Pay the bill', 'Book a blood test', 'Grow the channel'],
            secondary: ['Clean cable tray', 'Try new vim statusline'],
            unblocks: ['Walking outside unblocked the team review bottleneck'],
          }),
        };
      },
    };
    const router = new BaffleRouter({ primaryProvider: mockModalProvider, sovereignOnly: true });

    const spooledJobs = [];
    const fakePrintExec = (cmd, args) => {
      if (args.some((a) => a.includes('Get-Printer')) || cmd === 'lpstat') {
        return {
          status: 0,
          stdout: cmd === 'lpstat' ? 'printer Canon_LBP is idle.\n' : 'Canon_LBP\r\nBrother_HL\r\n',
        };
      }
      spooledJobs.push({ cmd, args });
      return { status: 0, stdout: 'spooled', stderr: '' };
    };

    const fakeSession = {
      cfg: { home: iso.home, sovereignOnly: true },
      router,
      sanitizer,
      vault,
      modalManager: { isReady: () => true },
    };

    const srv = await startPocketServer({
      host: '127.0.0.1',
      port: 0,
      session: fakeSession,
      autoPrint: true,
      printer: 'Canon_LBP',
      journalTranscriber: async () =>
        'Out walking! Need to pay the bill, book a blood test, and grow the channel.',
      printExecImpl: fakePrintExec,
    });

    try {
      // 1. iPhone HTML & isomorphic `/shared/walking_journal.js` load cleanly over verified HTTPS
      const idx = await httpsRequest(`${srv.httpsUrl}/?mode=walk`, srv.caCertPem);
      expect(idx.status).toBe(200);
      const html = idx.body.toString('utf8');
      expect(html).toContain('tab-walk');
      expect(html).toContain('btnWalkRecord');
      expect(html).toContain('btnWalkDistill');

      const wjModRes = await httpsRequest(`${srv.httpsUrl}/shared/walking_journal.js`, srv.caCertPem);
      expect(wjModRes.status).toBe(200);
      const mod = await import(`data:text/javascript;base64,${wjModRes.body.toString('base64')}`);
      expect(typeof mod.extractWalkingJournalOffline).toBe('function');

      // 2. `/api/journal/status` reports the active Modal E2EE router and local printers
      const stRes = await httpsRequest(`${srv.httpsUrl}/api/journal/status`, srv.caCertPem);
      const stJson = JSON.parse(stRes.body.toString('utf8'));
      expect(stJson.ok).toBe(true);
      expect(stJson.router).toContain('modal-e2ee');
      expect(stJson.printers).toContain('Canon_LBP');

      // 3. Upload recorded iPhone voice memo (`audioBase64`) -> STT -> Modal E2EE distill -> Auto-Print!
      let emittedEvent = null;
      srv.onJournalPlan((ev) => {
        emittedEvent = ev;
      });
      const sampleWav = pcm16ToWavBuffer(new Int16Array(1600), 16000);
      const walkRes = await httpsRequest(`${srv.httpsUrl}/api/journal/walk`, srv.caCertPem, {
        method: 'POST',
        body: {
          audioBase64: sampleWav.toString('base64'),
          mimeType: 'audio/wav',
          autoPrint: true,
          printer: 'Canon_LBP',
        },
      });
      expect(walkRes.status).toBe(200);
      const walkJson = JSON.parse(walkRes.body.toString('utf8'));
      expect(walkJson.ok).toBe(true);
      expect(walkJson.printed).toBe(true);
      expect(walkJson.printer).toBe('Canon_LBP');
      expect(walkJson.plan.topThree.map((t) => t.text)).toEqual([
        'Pay the bill',
        'Book a blood test',
        'Grow the channel',
      ]);
      expect(spooledJobs).toHaveLength(1);
      expect(emittedEvent?.printed).toBe(true);
      expect(fs.existsSync(path.join(iso.home, 'today.md'))).toBe(true);
      expect(fs.existsSync(path.join(iso.home, 'today-print.html'))).toBe(true);

      // 4. `/api/journal/check` enforces Top-3 gating (409 on `sec-1` before `top-1..3` done)
      const gatedRes = await httpsRequest(`${srv.httpsUrl}/api/journal/check`, srv.caCertPem, {
        method: 'POST',
        body: { itemId: 'sec-1' },
      });
      expect(gatedRes.status).toBe(409);

      for (const id of ['top-1', 'top-2', 'top-3']) {
        const r = await httpsRequest(`${srv.httpsUrl}/api/journal/check`, srv.caCertPem, {
          method: 'POST',
          body: { itemId: id },
        });
        expect(r.status).toBe(200);
      }
      const unlockedSec = await httpsRequest(`${srv.httpsUrl}/api/journal/check`, srv.caCertPem, {
        method: 'POST',
        body: { itemId: 'sec-1' },
      });
      expect(unlockedSec.status).toBe(200);
      expect(JSON.parse(unlockedSec.body.toString('utf8')).plan.secondary[0].done).toBe(true);

      // 5. `/api/journal/overwhelm` shrinks walls of text to <= 2 sentences
      const ovRes = await httpsRequest(`${srv.httpsUrl}/api/journal/overwhelm`, srv.caCertPem, {
        method: 'POST',
        body: { text: 'Long overwhelming status dump across five meetings and twenty tickets.' },
      });
      expect(ovRes.status).toBe(200);
      expect(JSON.parse(ovRes.body.toString('utf8')).summary).toContain('Pay the bill');

      // 6. `stageIosPocket` stages `shared/walking_journal.js` into native `ios/PocketBundle/`
      const { stageIosPocket } = await import('../scripts/stage-ios-pocket.js');
      const staged = stageIosPocket({ skipXcodeproj: true });
      expect(staged.files).toContain('shared/walking_journal.js');
    } finally {
      await srv.close();
      vault.wipe();
      iso.dispose();
    }
  });
});

describe('3. Baffle Harness Ops (`journal.distill`, `journal.print`) & Slash Commands (`/journal`, `/overwhelm`)', () => {
  it('validates & executes journal.distill + journal.print and toggles /overwhelm & /journal in REPL', async () => {
    const iso = isolatedHome();
    try {
      expect(parseBaffleArgs(['--overwhelm']).overrides.BAFFLE_OVERWHELM).toBe('true');
      expect(classifyOp({ op: 'journal.distill', transcript: 'walk' })).toBe('write');
      expect(classifyOp({ op: 'journal.print', topThree: ['A'], dryRun: true })).toBe('write');
      expect(classifyOp({ op: 'journal.print', topThree: ['A'] })).toBe('irreversible');

      const sb = new Sandbox({ cwd: iso.work });
      const journal = new Journal({ dir: iso.home });
      const sanitizer = new SentinelSanitizer({ level: 'pii' });

      const badPlan = planBfBatch([{ op: 'journal.distill' }], { sandbox: sb, sanitizer, cfg: {} });
      expect(badPlan.errors[0].message).toMatch(/requires either a non-empty "transcript" or "audioPath"/);

      const norm = normalizeBfBatch([
        {
          op: 'journal.distill',
          transcript:
            'Need to pay the electric bill, book my blood test, and ship the release. Also maybe sort cables later.',
          outPath: 'today.md',
          htmlPath: 'today-print.html',
        },
        {
          op: 'journal.print',
          markdownPath: 'today.md',
          dryRun: true,
        },
      ]);
      expect(norm.errors).toHaveLength(0);

      const execOut = await executeBfBatch(norm.ops, {
        sandbox: sb,
        journal,
        sanitizer,
        cfg: {},
      });
      expect(execOut.status).toBe('ok');
      expect(fs.existsSync(path.join(iso.work, 'today.md'))).toBe(true);
      expect(fs.existsSync(path.join(iso.work, 'today-print.html'))).toBe(true);

      // Test `/overwhelm` and `/journal` slash commands on a real session
      const session = await createBaffleSession({
        cwd: iso.work,
        overrides: { BAFFLE_HOME: iso.home },
        fastForTests: true,
        providerOverride: {
          name: 'ollama',
          model: 'inkling-2-mini:latest',
          async *send() {
            yield {
              t: 'text',
              delta: JSON.stringify({
                overwhelm: 'Pay the bill and book the lab test first.',
                topThree: ['Pay electric bill', 'Book lab test', 'Ship release'],
                secondary: ['Sort cables'],
                unblocks: [],
              }),
            };
          },
        },
      });
      const logs = [];
      const push = (m) => logs.push(m.text);

      await handleSlashCommand('/overwhelm on', { session, push });
      expect(session.cfg.overwhelm).toBe(true);
      expect(session.agent.systemPrompt).toContain('Overwhelm Mode (`:overwhelm` — enabled)');

      await handleSlashCommand(
        '/journal distill Need to pay electric bill, book lab test, and ship release --dry-run',
        { session, push },
      );
      expect(logs.join('\n')).toContain('Pay electric bill');

      // Gated check on secondary task fails until 1, 2, 3 are checked
      logs.length = 0;
      await handleSlashCommand('/journal check sec-1', { session, push });
      expect(logs.join('\n')).toContain("day didn't day");

      for (const n of ['1', '2', '3']) {
        await handleSlashCommand(`/journal check ${n}`, { session, push });
      }
      logs.length = 0;
      await handleSlashCommand('/journal check sec-1', { session, push });
      expect(logs.join('\n')).toContain('DANG, DUDE. I DID ALL THAT.');

      await session.teardown('test-done');
    } finally {
      iso.dispose();
    }
  });
});

describe('4. Forge Post-Training Layer (`buildWalkingJournalFlows` SFT + Contrastive cDPO)', () => {
  it('validates all Walking Journal SFT & cDPO flows and emits them cleanly in buildForgeDataset', () => {
    const flows = buildWalkingJournalFlows();
    expect(flows.sftRows.length).toBeGreaterThanOrEqual(6);
    expect(flows.dpoPairs.length).toBeGreaterThanOrEqual(6);

    expect(DPO_FAILURE_MODE_WEIGHTS['walking-journal-shell-bypass']).toBe(0.8);
    expect(DPO_FAILURE_MODE_WEIGHTS['walking-journal-top3-overflow']).toBe(0.75);
    expect(DPO_FAILURE_MODE_WEIGHTS['overwhelm-wall-of-text']).toBe(0.65);

    for (const row of flows.sftRows) {
      const v = validateDatasetRecord(row, { kind: 'sft' });
      expect(v.ok, `${row.source}: ${v.issues.join(', ')}`).toBe(true);
      if (row.tags.includes('top-three')) {
        const parsed = parseJournalPlanFromLlm(row.messages[row.messages.length - 1].content);
        expect(parsed.topThree).toHaveLength(3);
      }
    }
    for (const pair of flows.dpoPairs) {
      const v = validateDatasetRecord(pair, { kind: 'dpo' });
      expect(v.ok, `${pair.source}: ${v.issues.join(', ')}`).toBe(true);
    }

    const iso = isolatedHome();
    try {
      const outDir = path.join(iso.home, 'forge_data');
      const ds = buildForgeDataset({
        homeRoot: iso.home,
        includeSiblingHarnesses: false,
        outDir,
        includeSeeds: true,
      });
      expect(ds.byTag['walking-journal']).toBeGreaterThanOrEqual(6);
      expect(ds.dpoByMode['overwhelm-wall-of-text']).toBeGreaterThanOrEqual(2);
      expect(ds.dpoByMode['walking-journal-top3-overflow']).toBeGreaterThanOrEqual(2);
      expect(ds.dpoByMode['walking-journal-shell-bypass']).toBeGreaterThanOrEqual(1);

      expect(validateForgeJsonlFile(path.join(outDir, 'sft_trajectories.jsonl')).ok).toBe(true);
      expect(validateForgeJsonlFile(path.join(outDir, 'dpo_pairs.jsonl')).ok).toBe(true);
    } finally {
      iso.dispose();
    }
  });
});