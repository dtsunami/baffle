/**
 * Obfuscated Multi-Provider Sharding Router + ZDR Enforcement (`ARTEX` `llmpool` pattern).
 *
 * Features:
 *   1. OpenRouter Zero-Data-Retention enforcement: injects `provider: { data_collection: "deny" }`
 *      into OpenRouter requests so OpenRouter hard-routes only to ZDR upstream endpoints.
 *   2. Turn-by-turn provider sharding (`/shard on`): rotates requests across configured
 *      uncorrelated ZDR providers (`anthropic`, `gemini`, `openrouter`, `openai`, `ollama`,
 *      or `modal-e2ee`) so no single cloud lab captures the full multi-turn trajectory.
 *   3. Chaff decoy dispatch (`/chaff k`): fires k jittered synthetic decoy prompts alongside
 *      real turns to poison behavioral profiling.
 */
import { fireChaffDecoys } from './chaff.js';
import { isSovereignOpenWeightModel } from './model_specs.js';

const FIRST_PARTY_CLOUD_PROVIDERS = new Set(['anthropic', 'gemini', 'openai', 'grok']);

export class BaffleRouter {
  /**
   * @param {{
   *   primaryProvider: object,
   *   poolFactory?: (spec: {provider: string, model?: string}) => object,
   *   availableTargets?: {provider: string, model: string}[],
   *   sharding?: boolean,
   *   chaffCount?: number,
   *   zdrStrict?: boolean,
   *   modalManager?: import('./modal_ephemeral.js').ModalEphemeralManager|null,
   *   onRoute?: (info: object) => void
   * }} opts
   */
  constructor(opts) {
    this.primary = opts.primaryProvider;
    this.executorProvider = opts.executorProvider || null; // Optional Architect -> Executor handoff (e.g. Inkling-2-Mini -> Qwen3.8-27B)
    this.sovereignOnly = Boolean(opts.sovereignOnly); // Blocks third-party cloud APIs; permits only local (`ollama`/`llamacpp`) or `modal-e2ee`!
    this.poolFactory = opts.poolFactory || null;
    this.targets = opts.availableTargets || [];
    this.sharding = Boolean(opts.sharding);
    this.chaffCount = Math.max(0, Math.min(4, Number(opts.chaffCount || 0)));
    this.zdrStrict = opts.zdrStrict !== false;
    this.modalManager = opts.modalManager || null;
    this.canaryRegistry = opts.canaryRegistry || null;
    this.canaryCallbackUrl = opts.canaryCallbackUrl || '';
    this.onRoute = opts.onRoute || null;
    this.turnCursor = 0;
  }

  get name() {
    if (this.executorProvider) {
      const archName =
        this.primary?.isModalRef && this.modalManager?.isReady()
          ? `modal-e2ee(${this.modalManager.gpuConfig.gpu})`
          : this.primary.name;
      const execName =
        this.executorProvider?.isModalRef && this.modalManager?.isReady()
          ? `modal-e2ee(${this.modalManager.gpuConfig.gpu})`
          : this.executorProvider.name;
      return `pair(${archName}->${execName})`;
    }
    if (this.modalManager?.isReady()) return `modal-e2ee(${this.modalManager.gpuConfig.gpu})`;
    return this.sharding ? `shard(${this.targets.length || 1})` : this.primary.name;
  }

  get model() {
    if (this.executorProvider) {
      const archM = this.modalManager?.isReady() && this.primary?.isModalRef ? this.modalManager.model : this.primary.model;
      const execM =
        this.executorProvider?.isModalRef && this.modalManager?.isReady()
          ? this.modalManager.model
          : this.executorProvider.model;
      return `${archM} + ${execM}`;
    }
    if (this.modalManager?.isReady()) {
      const ckpt = this.modalManager.activeLora ? `+${this.modalManager.activeLora}` : '';
      return `${this.modalManager.model}${ckpt}`;
    }
    return this.primary.model;
  }

  setPrimary(adapter) {
    this.primary = adapter;
  }

  setExecutor(adapterOrNull) {
    this.executorProvider = adapterOrNull || null;
  }

  setSovereignOnly(on) {
    this.sovereignOnly = Boolean(on);
  }

  setSharding(on) {
    this.sharding = Boolean(on);
  }

  setChaff(k) {
    const n = Number(k);
    if (!Number.isInteger(n) || n < 0 || n > 4) {
      throw new Error('Chaff count must be an integer between 0 and 4');
    }
    this.chaffCount = n;
  }

  /**
   * Pick the adapter for the next turn.
   * Supports Architect -> Executor split (e.g. frontier Architect on Turn 0 -> 479 tok/s Modal E2EE Inkling Executor on follow-up steps, or vice versa!).
   */
  pickAdapter({ isFollowUpStep = false } = {}) {
    if (this.executorProvider) {
      const chosen = isFollowUpStep ? this.executorProvider : this.primary;
      if (chosen?.isModalRef && this.modalManager?.isReady()) {
        return this.modalManager.asProviderAdapter();
      }
      return chosen;
    }

    // If an ephemeral E2EE Modal worker is spawned & active, route confidential turns to it first.
    if (this.modalManager?.isReady()) {
      return this.modalManager.asProviderAdapter();
    }

    if (!this.sharding || !this.poolFactory || this.targets.length <= 1) {
      return this.primary;
    }

    const idx = this.turnCursor++ % this.targets.length;
    const target = this.targets[idx];
    return this.poolFactory(target);
  }

  async *boost(boostOpts = {}) {
    if (this.modalManager?.state === 'spawning' && this.modalManager.activeSpawnPromise) {
      await this.modalManager.activeSpawnPromise;
    }
    const adapter = this.pickAdapter({ isFollowUpStep: Boolean(boostOpts.isFollowUpStep) });
    if (typeof adapter.boost !== 'function') {
      throw new Error(`Active provider "${adapter.name}" does not expose native /e2ee/chat/boost multiplexing`);
    }
    yield* adapter.boost(boostOpts);
  }

  async *send({
    system,
    messages,
    signal,
    maxTokens = undefined,
    temperature = undefined,
    reasoningEffort = undefined,
    isFollowUpStep = false,
    chatTemplateKwargs = undefined,
  }) {
    // If an E2EE Modal cluster is actively mid-spawn, await its readiness instead of silently
    // leaking the operator's first prompt to the fallback cloud provider!
    if (this.modalManager?.state === 'spawning' && this.modalManager.activeSpawnPromise) {
      await this.modalManager.activeSpawnPromise;
    }
    const adapter = this.pickAdapter({ isFollowUpStep });
    const isSovereign =
      adapter.name.startsWith('modal-e2ee') ||
      adapter.name === 'ollama' ||
      adapter.name === 'llamacpp';

    if (this.sovereignOnly && !isSovereign) {
      throw new Error(
        `Sovereign-only mode is active — blocked outbound call to cloud provider "${adapter.name}". ` +
          `Spawn E2EE Modal (\`/modal spawn 1xb200 inkling-2-mini\`) or switch to local \`ollama\` / \`llamacpp\`.`,
      );
    }

    if (!isSovereign) {
      const chosenForStep = this.executorProvider
        ? isFollowUpStep
          ? this.executorProvider
          : this.primary
        : this.primary;
      if (
        this.modalManager?.stoppedUnexpectedly &&
        (!this.executorProvider || chosenForStep?.isModalRef)
      ) {
        const gpu = this.modalManager.gpuConfig?.gpu || '1xb200';
        const mdl = this.modalManager.model || adapter.model || 'muse-glimmer-1.5-30b';
        throw new Error(
          `Ephemeral Modal worker for "${mdl}" stopped (idle timeout or container exit) — blocked silent fallback to cloud provider "${adapter.name}". ` +
            `Respawn with \`/modal spawn ${gpu} ${mdl}\` (or run \`/modal kill\` to acknowledge cloud routing).`,
        );
      }
      if (
        FIRST_PARTY_CLOUD_PROVIDERS.has(adapter.name) &&
        isSovereignOpenWeightModel(adapter.model)
      ) {
        const gpu = this.modalManager?.gpuConfig?.gpu || '1xb200';
        throw new Error(
          `Sovereign open-weight model "${adapter.model}" cannot be served by cloud provider "${adapter.name}" (Modal worker is ${this.modalManager?.state || 'not running'}). ` +
            `Spawn E2EE Modal (\`/modal spawn ${gpu} ${adapter.model}\` or launch with \`--modal ${gpu}\`) or switch to local \`ollama\` / \`llamacpp\`.`,
        );
      }
    }

    const quarantined = this.canaryRegistry?.state?.quarantinedProviders?.find(
      (q) => q.provider === adapter.name,
    );
    if (quarantined) {
      throw new Error(
        `Provider "${adapter.name}" is QUARANTINED — leaked Dragos prompt-theft canary ${quarantined.canaryId} (${quarantined.quarantinedAt}).`,
      );
    }

    this.onRoute?.({
      provider: adapter.name,
      model: adapter.model,
      sharded: this.sharding && this.targets.length > 1,
      chaff: this.chaffCount,
      zdr: this.zdrStrict,
      sovereignOnly: this.sovereignOnly,
    });

    if (this.chaffCount > 0 && !isSovereign) {
      // Fire jittered synthetic decoys asynchronously without blocking TTFT of the real turn.
      fireChaffDecoys({
        count: this.chaffCount,
        adapter,
        signal,
        canaryRegistry: this.canaryRegistry,
        callbackBaseUrl: this.canaryCallbackUrl,
      }).catch(() => {
        /* chaff failures never interrupt real work */
      });
    }

    yield* adapter.send({
      system,
      messages,
      signal,
      ...(maxTokens !== undefined ? { maxTokens } : {}),
      ...(temperature !== undefined ? { temperature } : {}),
      ...(reasoningEffort !== undefined ? { reasoningEffort } : {}),
      ...(chatTemplateKwargs ? { chatTemplateKwargs } : {}),
    });
  }

  async countTokens(args) {
    return this.primary.countTokens ? this.primary.countTokens(args) : null;
  }
}