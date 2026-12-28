/**
 * `/model`, `/forge` & `/modal` Slash Commands (`src/ui/commands/model_forge.js`).
 *
 * Uses the unified `parseForgeTrainArgs` & `model_specs.js` registry so CLI `baffle forge ...`
 * and interactive `/forge ...` share 100% identical flags, defaults, and preflight modes!
 */
import path from 'node:path';

export async function handleModelForgeModalCommand(cmdLower, rest, deps) {
  const { session, push } = deps;

  switch (cmdLower) {
    case '/model': {
      const { createProviderAdapter } = await import('../../providers/index.js');
      const { getModelSpec } = await import('../../baffle/model_specs.js');
      const sub = (rest[0] || '').toLowerCase();
      if (!sub) {
        if (deps.openModelPane) {
          deps.openModelPane();
          return true;
        }
        push({
          role: 'info',
          text: `Active route: ${session.router.name} · ${session.router.model}\nUsage: /model <provider:model | inkling-2-mini | arex-2 | pair <architect> <executor> | unpair | teardown [--all]>`,
        });
        return true;
      }
      if (sub === 'teardown') {
        const { resolveModalCli } = await import('../../baffle/modal_ephemeral.js');
        const { teardownModalApps } = await import('../../baffle/modal_reaper.js');
        const includeAll = rest.includes('--all') || rest.includes('-a');
        const dryRun = rest.includes('--dry-run') || rest.includes('-n');
        const explicitIds = rest.slice(1).filter((x) => !x.startsWith('-'));
        if (!dryRun) {
          await session.modalManager.kill();
          if (
            session.activeForgeJob &&
            session.activeForgeJob.state !== 'done' &&
            session.activeForgeJob.state !== 'error'
          ) {
            await session.activeForgeJob.hardKill();
          }
        }
        const cli = resolveModalCli();
        const res = teardownModalApps({
          cmd: cli.cmd,
          prefixArgs: cli.prefixArgs,
          appIds: explicitIds,
          includeAll,
          dryRun,
        });
        if (!res.ok) {
          push({ role: 'error', text: `Modal teardown error: ${res.error}` });
          return true;
        }
        if (dryRun) {
          push({
            role: 'system',
            text: res.matched.length
              ? `Dry run — would destroy ${res.matched.length} Modal app(s): ${res.matched.map((r) => `${r.app_id} (${r.description || r.state})`).join(', ')}`
              : 'Dry run — 0 active Modal app instances matched.',
          });
          return true;
        }
        push({
          role: 'system',
          text: res.stopped.length
            ? `✓ Destroyed ${res.stopped.length} Modal app instance(s): ${res.stopped.map((r) => `${r.app_id}${r.description ? ` (${r.description})` : ''}`).join(', ')}`
            : '✓ Local session Modal state cleared; 0 active remote Modal app instances found.',
        });
        return true;
      }
      if (sub === 'unpair') {
        session.router.setExecutor(null);
        push({ role: 'system', text: '✓ Cleared Architect -> Executor handoff pair.' });
        return true;
      }
      if (sub === 'effort' && rest[1]) {
        const eff = rest[1].toLowerCase();
        const asInt = /^\d+$/.test(eff) ? Number(eff) : NaN;
        const validNamed = ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'].includes(eff);
        const validInt = Number.isInteger(asInt) && asInt >= 1 && asInt <= 100;
        if (!validNamed && !validInt) {
          push({
            role: 'error',
            text: 'Usage: /model effort <none | minimal | low | medium | high | xhigh | max | 1..100>',
          });
          return true;
        }
        session.modalManager.reasoningEffort = eff;
        push({ role: 'system', text: `✓ Set Modal reasoning_effort = "${eff}"` });
        return true;
      }
      const makePairSlotAdapter = (specStr) => {
        const low = specStr.toLowerCase();
        if (low === 'modal' || low.startsWith('modal:')) {
          if (!session.modalManager?.isReady()) {
            throw new Error('Modal E2EE worker is not running — spawn it first (`/modal spawn 1xb200 inkling-2-mini`)');
          }
          const ad = session.modalManager.asProviderAdapter();
          ad.isModalRef = true;
          return ad;
        }
        if (specStr.includes(':')) {
          const [prov, ...mParts] = specStr.split(':');
          const pLower = prov.toLowerCase();
          if (['anthropic', 'openrouter', 'gemini', 'openai', 'grok', 'ollama', 'llamacpp'].includes(pLower)) {
            return createProviderAdapter({
              provider: pLower,
              model: mParts.join(':'),
              apiKey: session.cfg.keys[pLower],
              maxTokens: session.cfg?.maxTokens,
              streamTimeout: session.cfg?.streamTimeoutMs,
              liveCfg: session.cfg,
            });
          }
        }
        if (low.includes('gguf')) {
          return createProviderAdapter({ provider: 'llamacpp', model: specStr, liveCfg: session.cfg });
        }
        const resolvedId = getModelSpec(specStr).id.toLowerCase();
        if (
          session.modalManager?.isReady() &&
          String(session.modalManager.model || '').toLowerCase() === resolvedId
        ) {
          const ad = session.modalManager.asProviderAdapter();
          ad.isModalRef = true;
          return ad;
        }
        if (low.startsWith('inkling') || low.startsWith('qwen') || low.startsWith('arex')) {
          return createProviderAdapter({ provider: 'ollama', model: specStr, liveCfg: session.cfg });
        }
        return createProviderAdapter({
          provider: session.cfg.provider,
          model: specStr,
          apiKey: session.cfg.keys[session.cfg.provider],
          maxTokens: session.cfg?.maxTokens,
          streamTimeout: session.cfg?.streamTimeoutMs,
          liveCfg: session.cfg,
        });
      };
      if (sub === 'pair' && rest[1] && rest[2]) {
        const archAdapter = makePairSlotAdapter(rest[1]);
        const execAdapter = makePairSlotAdapter(rest[2]);
        session.router.setPrimary(archAdapter);
        session.router.setExecutor(execAdapter);
        push({
          role: 'system',
          text: `✓ Configured Architect -> Executor handoff: Turn 0 [${archAdapter.name}/${archAdapter.model}] -> Follow-Up Ops [${execAdapter.name}/${execAdapter.model}]`,
        });
        return true;
      }
      const parseSpec = (specStr) => {
        if (specStr.includes(':')) {
          const [prov, ...mParts] = specStr.split(':');
          const pLower = prov.toLowerCase();
          if (['anthropic', 'openrouter', 'gemini', 'openai', 'grok', 'ollama', 'llamacpp'].includes(pLower)) {
            return { provider: pLower, model: mParts.join(':') };
          }
        }
        if (specStr.toLowerCase().includes('gguf')) return { provider: 'llamacpp', model: specStr };
        if (
          specStr.toLowerCase().startsWith('inkling') ||
          specStr.toLowerCase().startsWith('qwen') ||
          specStr.toLowerCase().startsWith('arex')
        ) {
          return { provider: 'ollama', model: specStr };
        }
        return { provider: session.cfg.provider, model: specStr };
      };
      const spec = parseSpec(rest[0]);
      session.cfg.provider = spec.provider;
      session.cfg.model = spec.model;
      session.router.setPrimary(
        createProviderAdapter({
          ...spec,
          apiKey: session.cfg.keys[spec.provider],
          maxTokens: session.cfg?.maxTokens,
          streamTimeout: session.cfg?.streamTimeoutMs,
          liveCfg: session.cfg,
        }),
      );
      session.router.setExecutor(null);
      push({ role: 'system', text: `✓ Switched primary model -> ${spec.provider}/${spec.model}` });
      return true;
    }

    case '/forge': {
      const sub = (rest[0] || 'profiles').toLowerCase();
      const {
        SOVEREIGN_MODEL_PROFILES,
        buildForgeDataset,
        parseForgeDistillArgs,
        formatForgeDistillDryRun,
        ForgeDistillController,
        runForgeEval,
        formatForgeEvalCard,
        ForgeTrainController,
        parseForgeTrainArgs,
        formatForgeDryRunSummary,
        listForgeJobs,
        summarizeForgeTelemetry,
        pushForgeControl,
      } = await import('../../forge/index.js');
      if (sub === 'template' || sub === 'templates' || sub === 'chat-template') {
        const { getTemplateEntry, formatChatTemplateTerminalGuide } = await import('../../forge/template_renderer.js');
        const showRaw = rest.includes('--raw') || rest.includes('--jinja');
        const targetModel =
          rest.slice(1).find((x) => !x.startsWith('-')) || session.router?.model || 'deepseek-v4.1-flash-1214';
        if (showRaw) {
          const entry = getTemplateEntry(targetModel);
          push({ role: 'system', text: `# ${entry.fileName} (${entry.defaultModel})\n${entry.source}` });
          return true;
        }
        push({
          role: 'system',
          text: formatChatTemplateTerminalGuide({ modelOrTemplate: targetModel, color: false }).trimEnd(),
        });
        return true;
      }
      if (sub === 'profiles') {
        const lines = Object.entries(SOVEREIGN_MODEL_PROFILES).map(
          ([k, p]) =>
            `  ${k.padEnd(20)} ${p.id} (${p.architecture})\n` +
            `    ├─ Params/Disk : ${p.totalParams || '-'} · active ${p.activeParams || '-'} · ${p.diskFootprint || 'cloud/local'}\n` +
            `    └─ Recommended : ${p.recommendedGpu}${p.watchouts ? `\n    ⚠ Watchout     : ${p.watchouts}` : ''}`,
        );
        push({ role: 'system', text: `Baffle Forge Sovereign Model Profiles:\n${lines.join('\n')}` });
        return true;
      }
      if (sub === 'harvest' || sub === 'scenarios' || sub === 'workstyle') {
        const { harvestSessionScenarios } = await import('../../forge/session_harvest.js');
        const outDir = path.join(session.cfg.home, 'forge_data');
        const verifiedOnly = rest.includes('--verified-only');
        const mIdx = rest.findIndex((x) => x === '-m' || x === '--model');
        const modelFilter = mIdx !== -1 && rest[mIdx + 1] ? rest[mIdx + 1] : '';
        session.scenarioRecorder?.flushOpenEpisode?.({ endedReason: 'manual-harvest' });
        const res = harvestSessionScenarios({
          sessionsDir: path.join(session.cfg.home, 'sessions'),
          extraSessionsDirs: [path.join(session.cfg.home, 'imported_sessions', 'baffle')],
          modelFilter,
          verifiedOnly,
          outDir,
        });
        push({
          role: 'system',
          text:
            `✓ Harvested workstyle scenarios across ${res.scannedSessions} session(s)\n` +
            `  Episodes      : ${res.recordedEpisodesFound} recorded + ${res.legacyEpisodesReconstructed} legacy\n` +
            `  Rollout tasks : ${res.rolloutTaskCount} -> ${res.writtenFiles?.scenariosPath}\n` +
            `  Workstyle SFT : ${res.sftRowCount} -> ${res.writtenFiles?.sftPath}`,
        });
        return true;
      }
      if (sub === 'dataset') {
        const { archiveLocalSiblingSessionsToBaffle } = await import('../../forge/multi_harvest.js');
        const outDir = rest[1] && !rest[1].startsWith('--') ? rest[1] : path.join(session.cfg.home, 'forge_data');
        const sessionsDir = path.join(session.cfg.home, 'sessions');
        const importedRootDir = path.join(session.cfg.home, 'imported_sessions');
        const baffleOnly = rest.includes('--baffle-only');
        const keepDavaiDialect = rest.includes('--keep-davai-dialect');
        if (rest.includes('--archive-davai') || rest.includes('--archive-siblings')) {
          archiveLocalSiblingSessionsToBaffle({ destRootDir: importedRootDir });
        }
        const ds = buildForgeDataset({
          sessionsDir,
          importedRootDir,
          includeSiblingHarnesses: !baffleOnly,
          unifyDavaiTxToBaffle: !keepDavaiDialect,
          outDir,
          returnRows: false,
        });
        const breakdown = Object.entries(ds.byHarness || {})
          .map(([h, n]) => `${h}=${n}`)
          .join(', ');
        push({
          role: 'system',
          text:
            `✓ Synthesized sentinel-safe multi-harness Forge dataset in ${outDir}\n` +
            `  Scanned sessions : ${ds.scannedSessions} (${ds.dedupedPrefixTurns} prefix sub-turns + ${ds.dedupedDuplicateRows} duplicate rows deduped; skipped ${ds.skippedRawSecretTurns} raw-secret turns)\n` +
            `  Harness SFT breakdown : ${breakdown || 'seeds only'}\n` +
            `  SFT trajectories : ${ds.sftCount} (${(ds.sftBytes / (1024 * 1024)).toFixed(2)} MB) -> sft_trajectories.jsonl\n` +
            `  Contrastive DPO  : ${ds.dpoCount} (${(ds.dpoBytes / (1024 * 1024)).toFixed(2)} MB) -> dpo_pairs.jsonl`,
        });
        return true;
      }
      if (sub === 'distill') {
        const cfg = parseForgeDistillArgs(rest.slice(1), { home: session.cfg.home });
        if (cfg.dryRun) {
          push({ role: 'system', text: formatForgeDistillDryRun(cfg).trimEnd() });
          return true;
        }
        push({ role: 'system', text: formatForgeDistillDryRun(cfg).trimEnd() });
        const ctl = new ForgeDistillController(cfg);
        const res = await ctl.run();
        const rejNote = Object.entries(res.rejectedByReason || {})
          .sort((a, b) => b[1] - a[1])
          .map(([k, n]) => `${k}=${n}`)
          .join(', ');
        push({
          role: 'system',
          text:
            `✓ Sovereign Modal distillation complete: ${res.acceptedSft}/${res.totalPrompts} SFT rows -> ${res.outSft} · ${res.emittedDpo} natural cDPO pairs -> ${res.outDpo}` +
            (rejNote ? `\n  Rejected candidates: ${rejNote}` : ''),
        });
        return true;
      }
      if (sub === 'eval') {
        const arm = (rest[1] || 'A1').toUpperCase() === 'A0' ? 'A0' : 'A1';
        const hasFrontier = rest.includes('--frontier');
        const hasExtended = rest.includes('--extended') || rest.includes('--all');
        const suite =
          hasFrontier && hasExtended
            ? 'mega'
            : hasFrontier
              ? 'frontier'
              : hasExtended
                ? 'extended'
                : rest.includes('--code-mode')
                  ? 'code-mode'
                  : rest.includes('--core')
                    ? 'core'
                    : 'full';
        const { reduceBoostGridState } = await import('../BoostTilesPane.js');
        let flowStore = null;
        if (deps.openModalFlowPane) {
          const { createModalFlowStore } = await import('../ModalFlowPane.js');
          flowStore = createModalFlowStore({
            mode: 'eval',
            title: `Baffle Forge Eval [${arm}/${suite}]`,
            phase: 'running evaluation suite',
            model: session.router.model,
            lora: session.modalManager?.activeLora || '',
            gpu: session.modalManager?.isReady() ? session.modalManager.gpuConfig.gpu : session.router.name,
            verbose: rest.includes('--verbose') || rest.includes('-V'),
          });
          deps.openModalFlowPane(flowStore);
        } else {
          push({ role: 'system', text: `Running Baffle Forge Ablation Eval [${arm}] against ${session.router.name}/${session.router.model}…` });
        }
        try {
          const rep = await runForgeEval({
            adapter: session.router,
            arm,
            suite,
            padContext: rest.includes('--pad-context'),
            evalBothCot: rest.includes('--eval-both-cot'),
            onProgress: flowStore
              ? (ev) => {
                  if (ev.type === 'suite-start') {
                    flowStore.patch({ taskTotal: ev.totalTasks, taskDone: 0, taskRows: [] });
                  } else if (ev.type === 'task-start') {
                    flowStore.patch({
                      phase: `evaluating ${ev.id}`,
                      activeTask: {
                        id: ev.id,
                        index: ev.index,
                        total: ev.total,
                        bucketTokens: ev.bucketTokens,
                        thinkingChars: 0,
                        textChars: 0,
                        preview: '',
                        ttftMs: null,
                        tokPerSec: 0,
                      },
                    });
                  } else if (ev.type === 'task-stream') {
                    flowStore.patch((prev) => ({
                      activeTask: prev.activeTask
                        ? {
                            ...prev.activeTask,
                            ttftMs: ev.ttftMs,
                            tokPerSec: ev.tokPerSec,
                            thinkingChars: ev.thinkingChars,
                            textChars: ev.textChars,
                            preview: ev.preview,
                          }
                        : null,
                    }));
                  } else if (ev.type === 'task-boost-grid') {
                    flowStore.patch((prev) => ({
                      boostGrid: reduceBoostGridState(prev.boostGrid, ev.boostEvent),
                    }));
                  } else if (ev.type === 'task-done') {
                    flowStore.patch((prev) => ({
                      taskDone: ev.index,
                      activeTask: null,
                      boostGrid: null,
                      taskRows: [...prev.taskRows, ev.row],
                    }));
                  }
                }
              : undefined,
          });
          deps.closeModalFlowPane?.();
          push({
            role: 'system',
            text: formatForgeEvalCard(rep, {
              lora: session.modalManager?.activeLora || null,
              color: false,
              verbose: rest.includes('--verbose') || rest.includes('-V'),
            }),
          });
        } finally {
          deps.closeModalFlowPane?.();
        }
        return true;
      }
      if (sub === 'jobs' || sub === 'list') {
        const jobs = listForgeJobs(session.cfg.home);
        if (!jobs.length) {
          push({ role: 'info', text: 'No local Forge training jobs recorded yet.' });
          return true;
        }
        push({
          role: 'system',
          text:
            'Recent Baffle Forge Training Jobs (`~/.baffle/forge_jobs/`):\n' +
            jobs
              .slice(0, 12)
              .map(
                (j) =>
                  `  ${(j.jobId || '?').padEnd(32)} adapter=${j.adapterName || '-'} · sft=${j.sftSteps ?? '-'} steps (loss=${j.sftLoss?.toFixed?.(4) ?? '-'}) · $${j.costUsd ?? '-'}`,
              )
              .join('\n'),
        });
        return true;
      }
      if (sub === 'diag') {
        const jobs = listForgeJobs(session.cfg.home);
        const target = rest[1] ? jobs.find((j) => (j.jobId || '').includes(rest[1])) : jobs[0];
        if (!target) {
          push({ role: 'error', text: 'No matching Forge job telemetry found.' });
          return true;
        }
        const d = summarizeForgeTelemetry(target.dir);
        push({
          role: 'system',
          text: [
            `Forge Telemetry Diagnostics — ${target.jobId}`,
            d.sft
              ? `  SFT (${d.sft.steps} steps): loss ${d.sft.firstLoss} -> ${d.sft.lastLoss} (EMA ${d.sft.lastEma}, min ${d.sft.minLoss}) · steady ${d.sft.steadyStepMs}ms/it · peak ${d.sft.peakVramGiB} GiB`
              : '  SFT: no ticks',
            d.dpo
              ? `  DPO (${d.dpo.steps} steps): loss ${d.dpo.firstLoss} -> ${d.dpo.lastLoss} · margin=${d.dpo.lastRewardMargin ?? '-'} · acc=${d.dpo.lastRewardAcc ?? '-'}`
              : '  DPO: none',
            ...(d.opd
              ? [`  OPD (${d.opd.steps} steps): loss ${d.opd.firstLoss} -> ${d.opd.lastLoss} (EMA ${d.opd.lastEma}) · steady ${d.opd.steadyStepMs}ms/it`]
              : []),
          ].join('\n'),
        });
        return true;
      }
      if (sub === 'ctl' && rest[1] && rest[2]) {
        const jid = rest[1];
        const act = rest[2].toLowerCase();
        const payload =
          act === 'pause'
            ? { paused: true }
            : act === 'resume'
              ? { paused: false }
              : act === 'stop'
                ? { stop_early: true, paused: false }
                : act === 'ckpt'
                  ? { save_checkpoint: true }
                  : act === 'lr'
                    ? { lr_scale: Number(rest[3] || 1.0) }
                    : null;
        if (!payload) {
          push({ role: 'error', text: 'Usage: /forge ctl <jobId> <pause|resume|stop|ckpt|lr <mult>>' });
          return true;
        }
        const ack = await pushForgeControl(jid, payload);
        push({ role: 'system', text: `✓ Pushed live control to ${jid}: ${JSON.stringify(ack)}` });
        return true;
      }
      if (['train', 'resume', 'merge', 'inspect', 'cache', 'push', 'opd'].includes(sub)) {
        const parsed = parseForgeTrainArgs(rest.slice(1), {
          sub,
          home: session.cfg.home,
        });
        const ctl = new ForgeTrainController({
          ...parsed,
          vault: session.vault,
        });
        if (parsed.dryRun) {
          push({ role: 'system', text: formatForgeDryRunSummary(ctl).trimEnd() });
          return true;
        }
        session.activeForgeJob = ctl;
        session.emitForgeJob?.(ctl);

        if (deps.openForgePane && !parsed.inspectOnly && !parsed.cacheOnly && !parsed.pushOnly) {
          deps.openForgePane(ctl);
          ctl.start().catch((err) => {
            push({ role: 'error', text: `Forge train error: ${err.message}` });
          });
          return true;
        }

        const done = await ctl.start();
        push({ role: 'system', text: `✓ Forge ${sub} complete: ${JSON.stringify(done, null, 2)}` });
        return true;
      }
      if (sub === 'studio') {
        if (session.activeForgeJob && deps.openForgePane) {
          deps.openForgePane(session.activeForgeJob);
          return true;
        }
        push({ role: 'info', text: 'No active Forge job in this session — launch one with `/forge train --smoke` or `/forge train --merge`!' });
        return true;
      }
      push({
        role: 'info',
        text: 'Usage: /forge <profiles | harvest [--verified-only] [-m <mdl>] | dataset | cache -m <mdl> | inspect -m <mdl> | train [...] | resume | merge | studio | jobs | diag [id] | ctl <id> <pause|resume|stop|ckpt|lr> | eval [A0|A1]>',
      });
      return true;
    }

    case '/modal': {
      const sub = (rest[0] || 'status').toLowerCase();
      if (sub === 'hf-token' && rest[1]) {
        if (!session.vault.unlocked) {
          push({ role: 'error', text: 'Unlock vault first (`/vault unlock <pass>`) to store @vault:hf/token encrypted.' });
          return true;
        }
        await session.vault.set('hf/token', rest[1]);
        push({ role: 'system', text: '✓ Stored HuggingFace token in @vault:hf/token (injected in-RAM on cold cache, then wiped).' });
        return true;
      }
      if (sub === 'logs') {
        deps.toggleModalLogs?.();
        return true;
      }
      if (sub === 'spec') {
        const mgr = session.modalManager;
        if (!mgr?.isReady?.()) {
          push({ role: 'error', text: 'No Modal worker running — spawn one first (`/modal spawn 1xb200 <model>`).' });
          return true;
        }
        const updates = {};
        const num = (v) => (v === undefined || v === '' ? undefined : Number(v));
        for (let i = 1; i < rest.length; i++) {
          const [k, v] = String(rest[i]).split('=');
          if (k === 'temp' || k === 'temperature') updates.temperature = num(v);
          else if (k === 'top_p' || k === 'topP') updates.topP = num(v);
          else if (k === 'top_k' || k === 'topK') updates.topK = num(v);
          else if (k === 'min_p' || k === 'minP') updates.minP = num(v);
          else if (k === 'typical_p' || k === 'typicalP') updates.typicalP = num(v);
          else if (k === 'presence_penalty' || k === 'presencePenalty') updates.presencePenalty = num(v);
          else if (k === 'repetition_penalty' || k === 'repetitionPenalty') updates.repetitionPenalty = num(v);
          else if (k === 'effort' || k === 'reasoning_effort' || k === 'reasoningEffort') updates.reasoningEffort = v;
          else if (k === 'reset' || k === 'resetBaseline') updates.resetBaseline = true;
          else if (k === 'clear' || k === 'clearAll') updates.clearAll = true;
        }
        if (!Object.keys(updates).length) {
          push({ role: 'info', text: 'Usage: /modal spec temp=0.3 top_k=64 top_p=0.95 min_p=0 effort=high | reset | clear' });
          return true;
        }
        const ack = await mgr.updateSpecControl(updates);
        push({
          role: 'system',
          text: `⚡ spec_control ${ack.remoteApplied ? 'applied live (E2EE)' : 'local only'} · seq=${ack.specParams?.seq ?? '?'} · eff=${JSON.stringify(ack.specParams?.effective || {})}`,
        });
        return true;
      }
      if (sub === 'engine') {
        const mgr = session.modalManager;
        const updates = {};
        const num = (v) => (v === undefined || v === '' ? undefined : Number(v));
        for (let i = 1; i < rest.length; i++) {
          const [k, v] = String(rest[i]).split('=');
          if (k === 'util' || k === 'gpu_memory_utilization') updates.gpuMemoryUtilization = num(v);
          else if (k === 'seqs' || k === 'max_num_seqs') updates.maxNumSeqs = num(v);
          else if (k === 'batched' || k === 'max_num_batched_tokens') updates.maxNumBatchedTokens = num(v);
          else if (k === 'kv' || k === 'kv_cache_dtype') updates.kvCacheDtype = v === 'auto' ? null : v;
          else if (k === 'prefix' || k === 'enable_prefix_caching') updates.enablePrefixCaching = v !== '0' && v !== 'false';
          else if (k === 'eager' || k === 'enforce_eager') updates.enforceEager = v !== '0' && v !== 'false';
          else if (k === 'ctx' || k === 'max_model_len') updates.maxModelLen = num(v);
        }
        if (!Object.keys(updates).length) {
          push({ role: 'info', text: 'Usage: /modal engine util=0.95 seqs=32 batched=2048 kv=fp8 prefix=1 eager=0 ctx=131072 (staged for next spawn)' });
          return true;
        }
        const r = mgr.updateEngineParams(updates);
        push({
          role: 'system',
          text: `⚙ engine params ${r.pending ? 'staged — apply on next /modal spawn' : 'applied'} · ${JSON.stringify(r.engineParams)}`,
        });
        return true;
      }
      if (sub === 'spawn' || sub === 'up') {
        const { MODAL_GPU_CONFIGS, defaultGpuForModel, getModelSpec, resolveHfModelId } = await import(
          '../../baffle/modal_ephemeral.js'
        );
        const useSnapshot = rest.includes('--gpu-snapshot') || rest.includes('--snapshot');
        const pos = rest.slice(1).filter((x) => !x.startsWith('-'));
        let gpu;
        let model;
        let lora;
        if (pos[0] && MODAL_GPU_CONFIGS[pos[0].toLowerCase()]) {
          gpu = pos[0].toLowerCase();
          model = pos[1] || undefined;
          lora = pos[2] || undefined;
        } else if (pos[1] && MODAL_GPU_CONFIGS[pos[1].toLowerCase()]) {
          model = pos[0] || undefined;
          gpu = pos[1].toLowerCase();
          lora = pos[2] || undefined;
        } else {
          model = pos[0] || undefined;
          lora = pos[1] || undefined;
        }
        const targetModel = model ? resolveHfModelId(model) : session.modalManager.model;
        const targetGpu = gpu || (model ? defaultGpuForModel(targetModel) : session.modalManager.gpuConfig.gpu);
        const effLora =
          lora ||
          session.modalManager.activeLora ||
          getModelSpec(targetModel).defaultAdapter ||
          undefined;
        push({
          role: 'system',
          text: `Spawning ephemeral E2EE Modal cluster [${targetGpu.toUpperCase()}${useSnapshot ? ' · GPU-SNAPSHOT' : ''}] for ${targetModel}${effLora && effLora !== 'none' && effLora !== 'base' ? ` (checkpoint: ${effLora})` : ''}…`,
        });
        const logSink = deps.pushModalLog || ((l) => push({ role: 'dim', text: `  [modal] ${l}` }));
        const st = await session.modalManager.spawn({
          gpu,
          model,
          lora,
          ...(useSnapshot ? { gpuSnapshot: true } : {}),
          onLog: logSink,
        });
        const ckptBadge = st.lora ? ` · ${st.servingMerged ? 'merged' : 'lora'}=${st.lora}` : '';
        const specBadge = st.speculative ? ` · spec=${st.speculative}` : '';
        const ctxBadge = st.maxModelLen ? ` · ctx=${Math.round(st.maxModelLen / 1024)}k` : '';
        push({
          role: 'system',
          text:
            `✓ Modal E2EE READY in ${(st.timings.spinupTotalMs / 1000).toFixed(2)}s ` +
            `(alloc ${st.timings.containerAllocMs}ms · hfCache ${st.timings.hfCacheMs}ms [offline=${st.timings.cachedOffline}] · vllmInit ${st.timings.vllmInitMs}ms)\n` +
            `  ${st.gpuLabel} (TP=${st.tensorParallel}) · ${st.model}${ckptBadge}${specBadge}${ctxBadge} · RAM X25519 fp=${st.workerPubKeyFp}`,
        });
        return true;
      }
      if (sub === 'bench') {
        const gpu = rest[1] || '4xh100';
        const model = rest[2] || undefined;
        push({ role: 'system', text: `Benchmarking full Modal E2EE Spin-Up -> Streaming TTFT -> Teardown [${gpu.toUpperCase()}]…` });
        const r = await session.modalManager.benchmarkLifecycle({
          gpu,
          model,
          onLog: (l) => push({ role: 'dim', text: `  [modal] ${l}` }),
        });
        push({
          role: 'system',
          text: [
            `Modal E2EE Lifecycle Benchmark — ${r.gpuLabel} · ${r.model}`,
            `  Spin-Up Total   : ${r.spinupTotalMs} ms (${(r.spinupTotalMs / 1000).toFixed(2)}s) [HF_HUB_OFFLINE=${r.cachedOffline}]`,
            `    ├─ Alloc/Boot : ${r.containerAllocMs} ms`,
            `    ├─ HF Volume  : ${r.hfCacheMs} ms`,
            `    └─ vLLM TP=4  : ${r.vllmInitMs} ms`,
            `  E2EE Warm Ping  : TTFT ${r.firstTurnTtftMs} ms · ${r.tokPerSec} tok/s (${r.streamTotalMs} ms total)`,
            `  Teardown Total  : ${r.teardownTotalMs} ms (E2EE /shutdown RPC ${r.shutdownRpcMs} ms + proc exit ${r.procExitMs} ms)`,
          ].join('\n'),
        });
        return true;
      }
      if (sub === 'kill' || sub === 'down' || sub === 'teardown') {
        const td = await session.modalManager.kill();
        if (sub === 'teardown') {
          const { resolveModalCli } = await import('../../baffle/modal_ephemeral.js');
          const { teardownModalApps } = await import('../../baffle/modal_reaper.js');
          const includeAll = rest.includes('--all') || rest.includes('-a');
          const explicitIds = rest.slice(1).filter((x) => !x.startsWith('-'));
          if (
            session.activeForgeJob &&
            session.activeForgeJob.state !== 'done' &&
            session.activeForgeJob.state !== 'error'
          ) {
            await session.activeForgeJob.hardKill();
          }
          const cli = resolveModalCli();
          const res = teardownModalApps({
            cmd: cli.cmd,
            prefixArgs: cli.prefixArgs,
            appIds: explicitIds,
            includeAll,
          });
          const extra = res.stopped?.length
            ? ` · swept ${res.stopped.length} remote app(s): ${res.stopped.map((r) => r.app_id).join(', ')}`
            : '';
          push({
            role: 'system',
            text: `✓ Destroyed ephemeral Modal GPU cluster & wiped X25519 keys in ${td.teardownTotalMs}ms${extra}.`,
          });
          return true;
        }
        push({
          role: 'system',
          text: `✓ Destroyed ephemeral Modal GPU cluster & wiped X25519 keys in ${td.teardownTotalMs}ms (RPC ${td.shutdownRpcMs}ms + exit ${td.procExitMs}ms).`,
        });
        return true;
      }
      if (sub === 'status') {
        const st = session.modalManager.status();
        const hw = st.lastHw || {};
        const lines = [
          `Modal ${st.state} · ${st.gpuLabel || st.gpu} (TP=${st.tensorParallel}) · ${st.model}${st.lora ? ` · ${st.servingMerged ? 'merged' : 'lora'}=${st.lora}` : ''}${st.speculative ? ` · ⚡${st.speculative}` : ''}`,
          `  ctx ${st.maxModelLen} · uptime ${st.uptimeSec}s · idle-kill ${st.idleKillSec}s${st.workerPubKeyFp ? ` · fp=${st.workerPubKeyFp}` : ''}`,
          `  engine ${JSON.stringify(st.engineParams || {})}`,
          `  sampling ${JSON.stringify(st.specParams?.effective || {})}`,
        ];
        if (hw && Object.keys(hw).length) {
          lines.push(
            `  hw gen ${hw.genWindowTokPerSec ?? '—'} tok/s · prompt ${hw.promptWindowTokPerSec ?? '—'} tok/s · KV ${hw.kvUsagePct ?? '—'}% · prefix ${hw.prefixHitPct ?? '—'}% · ${hw.runningReqs ?? 0} run/${hw.waitingReqs ?? 0} wait`,
            `  spec accept ${hw.specWindowAcceptRate != null ? `${(hw.specWindowAcceptRate * 100).toFixed(1)}%` : '—'} (window) · ${hw.specAcceptRate != null ? `${(hw.specAcceptRate * 100).toFixed(1)}%` : '—'} (cum) · E[L] ${hw.specWindowAcceptLen ?? '—'} · SM ${hw.smUtilPct ?? '—'}% · HBM ${hw.hbmBwUtilPct ?? '—'}% · ${hw.vramUsedGiB ?? '—'}/${hw.vramTotalGiB ?? '—'} GiB`,
          );
        }
        push({ role: 'system', text: lines.join('\n') });
        return true;
      }
      push({ role: 'system', text: JSON.stringify(session.modalManager.status(), null, 2) });
      return true;
    }

    default:
      return false;
  }
}