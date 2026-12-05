/**
 * Session, Vault, Sanitizer & Security Posture Slash Commands (`src/ui/commands/vault_posture.js`).
 */
import { OBFUSCATE_LEVELS } from '../../baffle/sanitizer.js';

export async function handleVaultAndPostureCommand(cmdLower, rest, argStr, deps) {
  const { session, push, exit, helpText } = deps;

  switch (cmdLower) {
    case '/help': {
      push({ role: 'system', text: helpText });
      return true;
    }

    case '/exit':
    case '/quit': {
      await session.teardown('operator-exit');
      exit();
      return true;
    }

    case '/clear': {
      session.agent.messages = [];
      push({ role: 'system', text: 'Cleared in-memory conversation context.' });
      return true;
    }

    case '/history': {
      const n = Math.max(1, Math.min(200, parseInt(rest[0], 10) || 15));
      const entries = session.history.recent(n);
      if (!entries.length) {
        push({ role: 'system', text: 'No prompts recorded yet.' });
        return true;
      }
      push({
        role: 'system',
        text: [`Recent prompts (${entries.length} of ${session.history.length}):`,
          ...entries.map((e) => {
            const when = new Date(e.at).toLocaleString();
            const preview = e.text.length > 80 ? e.text.slice(0, 77) + '…' : e.text;
            return `  ${String(e.n).padStart(3)}  ${when}  ${preview.replace(/\n/g, ' ⏎ ')}`;
          }),
          '',
          '↑/↓ arrows or ctrl+r to search · /replay <n> to run one again',
        ].join('\n'),
      });
      return true;
    }

    case '/replay': {
      const n = parseInt(rest[0], 10);
      if (!Number.isFinite(n) || n === 0) {
        push({ role: 'system', text: 'Usage: /replay <n> — see /history for indices.' });
        return true;
      }
      const text = session.history.at(n);
      if (!text) {
        push({ role: 'system', text: `No prompt at index ${n}.` });
        return true;
      }
      push({ role: 'system', text: `Replaying prompt #${n < 0 ? session.history.length + n + 1 : n}: ${text.slice(0, 120)}${text.length > 120 ? '…' : ''}` });
      // Re-submit through the normal path so pastes/history/steer all apply.
      await deps.onReplay?.(text);
      return true;
    }

    case '/doctor': {
      const { runDoctor, formatDoctorReport } = await import('../../doctor.js');
      const report = await runDoctor({ cwd: session.sandbox.writeRoot, home: session.cfg.home });
      const live = [
        '',
        'live session',
        `  ${session.id} · provider=${session.router.name}/${session.router.model}`,
        `  vault=${session.vault.unlocked ? 'UNLOCKED' : 'locked'} · obfuscate=${session.sanitizer.level} · ${session.sanitizer.symbolCount} @sym sentinels`,
        `  sip=${session.voice.status().mode} · modal=${session.modalManager.status().state} · p2p=${session.p2pSession ? 'CONNECTED' : 'idle'}`,
      ].join('\n');
      push({ role: 'system', text: formatDoctorReport(report) + live });
      return true;
    }

    case '/status': {
      const vStatus = session.voice.status();
      const mStatus = session.modalManager.status();
      const auditRes = session.audit.verify();
      const p2p = session.p2pSession
        ? `CONNECTED (${session.p2pSession.peerIp}:${session.p2pSession.peerPort} · SAS: ${session.p2pSession.sas})`
        : 'idle';
      push({
        role: 'system',
        text: [
          `Session ${session.id} (${process.platform}/${process.arch})`,
          `  Vault       : ${session.vault.unlocked ? `UNLOCKED (${session.vault.list().length} secrets)` : 'LOCKED'}`,
          `  Obfuscator  : level=${session.sanitizer.level} · ${session.sanitizer.symbolCount} active @sym:* sentinels`,
          `  Code Mode   : ${session.cfg.codeMode ? 'ON' : 'OFF'} (${Object.keys(session.agent.txState || {}).length} state key(s), ${session.agent.txHistory?.length || 0} tx run(s))`,
          `  Router      : ${session.router.name} (${session.router.model}) · shard=${session.router.sharding} · chaff=${session.router.chaffCount}`,
          `  Modal E2EE  : ${mStatus.state}${mStatus.workerPubKeyFp ? ` (X25519 fp ${mStatus.workerPubKeyFp})` : ''}`,
          `  SIP Line    : ${vStatus.mode}${vStatus.registered ? ` REGISTERED @ ${vStatus.server}` : ''}${vStatus.call ? ` · CALL ${vStatus.call.state}` : ''}`,
          `  P2P CellUp  : ${p2p}`,
          `  Audit Chain : ${auditRes.ok ? `VERIFIED (${auditRes.count} links, head ${auditRes.headHash.slice(0, 12)}…)` : `BROKEN: ${auditRes.reason}`}`,
        ].join('\n'),
      });
      return true;
    }

    case '/audit': {
      const res = session.audit.verify();
      push({
        role: 'system',
        text: res.ok
          ? `✓ SHA-256 Receipt Chain intact: ${res.count} entries · head ${res.headHash}`
          : `✗ Receipt Chain TAMPERED at #${res.brokenAt}: ${res.reason}`,
      });
      return true;
    }

    case '/vault': {
      const sub = (rest[0] || '').toLowerCase();
      if (sub === 'unlock') {
        const pass = argStr.replace(/^unlock\s+/i, '');
        if (!pass) {
          push({ role: 'error', text: 'Usage: /vault unlock <passphrase>' });
          return true;
        }
        const info = await session.vault.unlock(pass);
        if (session.priorDir) {
          const { SessionKeymap } = await import('../../baffle/keymap.js');
          const pk = new SessionKeymap({ sessionDir: session.priorDir, sessionId: session.resumed?.id, vault: session.vault });
          if (pk.exists) session.sanitizer.loadMap(await pk.load());
        }
        push({
          role: 'system',
          text: info.created
            ? `✓ Created & unlocked new ${info.kdf} vault (${session.vault.file})`
            : `✓ Unlocked ${info.kdf} vault (${info.count} @vault:* secrets in RAM; wiped on exit)`,
        });
        return true;
      }
      if (sub === 'set') {
        const slug = rest[1];
        const val = argStr.replace(/^set\s+\S+\s+/i, '');
        if (!slug || !val) {
          push({ role: 'error', text: 'Usage: /vault set <slug> <secret>' });
          return true;
        }
        await session.vault.set(slug, val);
        push({ role: 'system', text: `✓ Stored @vault:${slug} (literal occurrences auto-scrubbed)` });
        return true;
      }
      if (sub === 'list') {
        if (!session.vault.unlocked) {
          push({ role: 'error', text: 'Vault is locked — run `/vault unlock <pass>` first.' });
          return true;
        }
        const slugs = session.vault.list();
        push({
          role: 'system',
          text: slugs.length ? slugs.map((s) => `  @vault:${s}`).join('\n') : 'Vault is empty.',
        });
        return true;
      }
      if (sub === 'wipe' || sub === 'lock') {
        session.vault.wipe();
        push({ role: 'system', text: '✓ Wiped unlocked master key and secrets from RAM.' });
        return true;
      }
      push({ role: 'info', text: 'Usage: /vault <unlock <pass> | set <slug> <val> | list | lock>' });
      return true;
    }

    case '/obfuscate': {
      const sub = (rest[0] || '').toLowerCase();
      if (sub === 'term') {
        const term = argStr.replace(/^term\s+/i, '').trim();
        const sym = session.sanitizer.registerTerm(term, 'ENTITY');
        push({ role: 'system', text: `✓ Registered custom sensitive term -> ${sym}` });
        return true;
      }
      if (OBFUSCATE_LEVELS.includes(sub)) {
        session.sanitizer.setLevel(sub);
        push({
          role: 'system',
          text: `✓ Sentinel obfuscation level set to "${sub}" (${session.sanitizer.symbolCount} active @sym:* tokens)`,
        });
        return true;
      }
      push({ role: 'info', text: `Current: ${session.sanitizer.level} · Options: ${OBFUSCATE_LEVELS.join(' | ')} | term <word>` });
      return true;
    }

    case '/shard': {
      const on = (rest[0] || '').toLowerCase() === 'on';
      session.router.setSharding(on);
      push({
        role: 'system',
        text: `✓ Multi-provider ZDR turn sharding: ${on ? `ON (${session.router.targets.length} providers)` : 'OFF'}`,
      });
      return true;
    }

    case '/chaff': {
      const k = Number(rest[0] ?? 0);
      session.router.setChaff(k);
      push({ role: 'system', text: `✓ Synthetic chaff decoys per real turn: k=${k}` });
      return true;
    }

    case '/tx':
    case '/repl':
    case '/codemode': {
      const trimmedArg = argStr.trim();
      const sub = (rest[0] || '').toLowerCase();

      if (!trimmedArg) {
        if (deps.openTxPane) {
          deps.openTxPane();
          return true;
        }
        const snap = session.agent?.txSnapshot?.() || { stateKeys: [], entries: [], queued: [] };
        push({
          role: 'info',
          text:
            `Code Mode (\`tx\` op): ${session.cfg.codeMode ? 'ON' : 'OFF'} · ` +
            `${snap.stateKeys.length} state key(s) · ${snap.entries.length} REPL run(s)` +
            (snap.queued.length ? ` · ${snap.queued.length} queued` : '') +
            ' · Usage: /tx <on | off | state | --clear-state | --prompt | JS snippet>',
        });
        return true;
      }

      if (sub === 'status') {
        const snap = session.agent?.txSnapshot?.() || { stateKeys: [], entries: [], queued: [] };
        push({
          role: 'info',
          text:
            `Code Mode (\`tx\` op): ${session.cfg.codeMode ? 'ON' : 'OFF'} · ` +
            `${snap.stateKeys.length} state key(s) · ${snap.entries.length} REPL run(s)` +
            (snap.queued.length ? ` · ${snap.queued.length} queued` : ''),
        });
        return true;
      }

      if (/^(--on|on|--enable|enable|--off|off|--disable|disable)$/i.test(trimmedArg)) {
        const want = /^(--on|on|--enable|enable)$/i.test(trimmedArg);
        const { setBaffleCodeMode } = await import('../../session/bootstrap.js');
        const r = setBaffleCodeMode(session, want);
        session.agent?.logEvent?.('code-mode', { enabled: want, staged: r.staged });
        push({
          role: 'system',
          text: want
            ? r.staged
              ? '✓ Code Mode (`tx` op) ON — staged for next turn boundary (preserves in-flight prompt cache).'
              : '✓ Code Mode (`tx` op) ON — transactional Copy-on-Write JS sandbox enabled in system prompt & planner.'
            : r.staged
              ? '✓ Code Mode (`tx` op) OFF — staged for next turn boundary.'
              : '✓ Code Mode (`tx` op) OFF — LLM `tx` protocol removed from system prompt.',
        });
        return true;
      }

      if (trimmedArg === '--prompt' || trimmedArg === 'prompt') {
        const { BAFFLE_CODE_MODE_PROTOCOL } = await import('../../harness/prompt.js');
        push({
          role: 'info',
          text: [
            `Code Mode LLM Addendum — ${session.cfg.codeMode ? 'ACTIVE in system prompt' : 'INACTIVE (enable with /tx on or --code-mode)'}`,
            '',
            BAFFLE_CODE_MODE_PROTOCOL,
          ].join('\n'),
        });
        return true;
      }

      if (trimmedArg === '--state' || trimmedArg === 'state') {
        const snap = session.agent?.txSnapshot?.() || { stateKeys: [], statePreview: {}, queued: [] };
        const keys = snap.stateKeys || [];
        const lines = [
          `Code Mode REPL state (${keys.length} key${keys.length === 1 ? '' : 's'}${snap.queued?.length ? `, ${snap.queued.length} queued` : ''})`,
          ...(keys.length
            ? keys.map((k) => {
                const pv = session.sanitizer
                  ? session.sanitizer.hydrate(String(snap.statePreview[k] ?? ''), { includeVault: false })
                  : String(snap.statePreview[k] ?? '');
                return `  ${k} = ${pv}`;
              })
            : ['  (empty)']),
        ];
        push({ role: 'info', text: lines.join('\n') });
        return true;
      }

      if (trimmedArg === '--clear-state' || trimmedArg === 'clear-state') {
        if (session.agent?.txState) {
          for (const k of Object.keys(session.agent.txState)) delete session.agent.txState[k];
        }
        const { saveBaffleTxState } = await import('../../harness/tx.js');
        saveBaffleTxState(session.dir, session.agent?.txState, session.sanitizer);
        session.agent?.logEvent?.('tx-state-clear', {});
        push({ role: 'system', text: '✓ Cleared Code Mode `tx` state.' });
        return true;
      }

      let expandedCode = trimmedArg;
      if (session.pastes) {
        const exp = session.pastes.expand(trimmedArg);
        expandedCode = exp.text;
        for (const p of exp.referenced) {
          expandedCode = expandedCode.replace(`[paste#${p.n}]`, p.text);
        }
      }
      push({ role: 'user', text: `tx ${expandedCode}` });
      const res = session.agent.runOperatorTx(expandedCode);
      // If invoked outside App.js (no `tx-applied` / `tx-queued` TUI listener attached), emit summary directly.
      if (session.agent.listenerCount('tx-applied') === 0 && session.agent.listenerCount('tx-queued') === 0) {
        if (res.queued) {
          push({ role: 'info', text: `⏳ tx queued (#${res.position}) for next turn boundary.` });
        } else if (res.entry?.ok) {
          const outText = res.entry.output ?? JSON.stringify(res.entry.changes || []);
          const hydratedOut = session.sanitizer
            ? session.sanitizer.hydrate(String(outText), { includeVault: false })
            : String(outText);
          push({ role: 'system', text: `✓ tx (${res.entry.opsCount} fs ops): ${hydratedOut}` });
        } else {
          push({ role: 'error', text: `✗ tx failed (no changes written): ${res.entry?.error || 'failed'}` });
        }
      }
      return true;
    }

    case '/sovereign': {
      const on = (rest[0] || '').toLowerCase() === 'on';
      session.router.setSovereignOnly(on);
      push({
        role: 'system',
        text: on
          ? '✓ Sovereign-only egress lock ON — third-party cloud APIs blocked; only local (`ollama`/`llamacpp`) or E2EE Modal (`modal-e2ee`) permitted.'
          : '✓ Sovereign-only egress lock OFF.',
      });
      return true;
    }

    default:
      return false;
  }
}