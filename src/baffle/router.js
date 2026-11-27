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
    this.onRoute = opts.onRoute || null;
    this.turnCursor = 0;
  }

  get name() {
    if (this.modalManager?.isReady()) return `modal-e2ee(${this.modalManager.gpuConfig.gpu})`;
    if (this.executorProvider) return `pair(${this.primary.name}->${this.executorProvider.name})`;
    return this.sharding ? `shard(${this.targets.length || 1})` : this.primary.name;
  }

  get model() {
    if (this.modalManager?.isReady()) return this.modalManager.model;
    if (this.executorProvider) return `${this.primary.model} + ${this.executorProvider.model}`;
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
   * Supports Architect -> Executor split (`Inkling-2-Mini` plans/diagnoses on turn 0 -> `Qwen3.8-27B` or tuned LoRA executes follow-up op turns).
   */
  pickAdapter({ isFollowUpStep = false } = {}) {
    // If an ephemeral E2EE Modal worker is spawned & active, route confidential turns to it first.
    if (this.modalManager?.isReady()) {
      return this.modalManager.asProviderAdapter();
    }

    if (this.executorProvider && isFollowUpStep) {
      return this.executorProvider;
    }

    if (!this.sharding || !this.poolFactory || this.targets.length <= 1) {
      return this.primary;
    }

    const idx = this.turnCursor++ % this.targets.length;
    const target = this.targets[idx];
    return this.poolFactory(target);
  }

  async *send({ system, messages, signal, isFollowUpStep = false }) {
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
      }).catch(() => {
        /* chaff failures never interrupt real work */
      });
    }

    yield* adapter.send({ system, messages, signal });
  }

  async countTokens(args) {
    return this.primary.countTokens ? this.primary.countTokens(args) : null;
  }
}