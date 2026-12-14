/**
 * YAML Maneuver & Standing Mandate Engine (`src/maneuvers/engine.js` — `baffle.md` §7 / §8 Phase 4).
 *
 * Implements `countervail/PLAN.md` §2–3:
 *   1. Loads declarative YAML maneuvers (`maneuvers/*.yaml`) with zero external YAML npm dependency!
 *   2. Enforces all anti-abuse invariants in code before launching a run:
 *        - Proof-of-Relationship required (`billingProof` or `accountIdentity` must be supplied).
 *        - Per-target daily rate cap (`maxRunsPerTargetPerDay = 3`).
 *        - Standing Mandate defaults (`retentionOffers: 'decline_all'`, `spendAuthorityUsd: 0.00`,
 *          `requireDisclosure: true`).
 *   3. Creates a linked thread in `AdversarialSwitchboard` + tamper-evident SHA-256 receipt in
 *      `AuditChain`, so every maneuver run streams live to `/sip.html`, forwards escalations to
 *      the user's cell phone, and supports 1-click Baffle Agent attachment!
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { DEFAULT_MANDATE } from '../harness/policy.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
export const BUILTIN_MANEUVERS_DIR = path.resolve(HERE, '..', '..', 'maneuvers');

/**
 * Minimal, deterministic indentation-aware YAML subset parser for `maneuvers/*.yaml`
 * (supports top-level scalars, nested key/value maps, string arrays `- item`, booleans, numbers, comments).
 */
export function parseManeuverYaml(yamlText) {
  const doc = {};
  const stack = [{ indent: -1, container: doc, key: null }];

  const parseScalar = (raw) => {
    const s = raw.replace(/\s+#.*$/, '').trim();
    if (!s) return '';
    if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
      return s.slice(1, -1);
    }
    if (s === 'true') return true;
    if (s === 'false') return false;
    if (s === 'null') return null;
    if (/^-?\d+(\.\d+)?$/.test(s)) return Number(s);
    return s;
  };

  for (const rawLine of String(yamlText || '').split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const indent = rawLine.search(/\S/);

    while (stack.length > 1 && indent <= stack[stack.length - 1].indent) {
      stack.pop();
    }
    const parent = stack[stack.length - 1];

    if (trimmed.startsWith('- ')) {
      const val = parseScalar(trimmed.slice(2));
      if (parent.key && !Array.isArray(parent.container[parent.key])) {
        parent.container[parent.key] = [];
      }
      const targetArr = Array.isArray(parent.container)
        ? parent.container
        : parent.container[parent.key];
      if (Array.isArray(targetArr)) targetArr.push(val);
      continue;
    }

    const colonIdx = trimmed.indexOf(':');
    if (colonIdx === -1) continue;
    const key = trimmed.slice(0, colonIdx).trim();
    const rest = trimmed.slice(colonIdx + 1).replace(/\s+#.*$/, '').trim();

    if (rest === '') {
      parent.container[key] = {};
      stack.push({ indent, container: parent.container[key], key: null, owner: parent.container, ownerKey: key });
      // Allow immediate `- item` children under `key:` to convert `{}` -> `[]`
      stack[stack.length - 1] = {
        indent,
        container: parent.container,
        key,
      };
    } else {
      const target =
        parent.key && typeof parent.container[parent.key] === 'object' && !Array.isArray(parent.container[parent.key])
          ? parent.container[parent.key]
          : parent.container;
      target[key] = parseScalar(rest);
    }
  }

  return doc;
}

export function validateManeuverSchema(def) {
  const errors = [];
  if (!def || typeof def !== 'object') return ['Maneuver must be an object'];
  if (!def.maneuver || typeof def.maneuver !== 'string') errors.push('Missing `maneuver` id');
  if (!Array.isArray(def.strategies) || def.strategies.length === 0) {
    errors.push('Maneuver requires non-empty `strategies` list');
  }
  if (!Array.isArray(def.inputs) || def.inputs.length === 0) {
    errors.push('Maneuver requires non-empty `inputs` list');
  }
  if (!def.mandate || typeof def.mandate !== 'object') {
    errors.push('Maneuver requires `mandate` defaults');
  }
  return errors;
}

export class ManeuverEngine {
  /**
   * @param {{
   *   home: string,
   *   maneuversDir?: string,
   *   sanitizer?: import('../baffle/sanitizer.js').SentinelSanitizer|null,
   *   audit?: import('../harness/audit.js').AuditChain|null,
   *   switchboard?: import('../channels/voice/switchboard.js').AdversarialSwitchboard|null,
   *   maxRunsPerTargetPerDay?: number
   * }} opts
   */
  constructor(opts) {
    this.home = opts.home;
    this.maneuversDir = opts.maneuversDir || BUILTIN_MANEUVERS_DIR;
    this.sanitizer = opts.sanitizer || null;
    this.audit = opts.audit || null;
    this.switchboard = opts.switchboard || null;
    this.maxRunsPerTargetPerDay = opts.maxRunsPerTargetPerDay || 3;

    this.runsDir = path.join(this.home, 'maneuver_runs');
    fs.mkdirSync(this.runsDir, { recursive: true });
  }

  listCatalog() {
    if (!fs.existsSync(this.maneuversDir)) return [];
    const files = fs
      .readdirSync(this.maneuversDir)
      .filter((f) => f.endsWith('.yaml') || f.endsWith('.yml'))
      .sort();

    const out = [];
    for (const f of files) {
      const raw = fs.readFileSync(path.join(this.maneuversDir, f), 'utf8');
      const parsed = parseManeuverYaml(raw);
      const errors = validateManeuverSchema(parsed);
      out.push({
        file: f,
        valid: errors.length === 0,
        errors,
        ...parsed,
      });
    }
    return out;
  }

  getManeuver(id) {
    return this.listCatalog().find((m) => m.maneuver === id) || null;
  }

  /**
   * Start a Standing-Mandate-governed maneuver run with anti-abuse proof-of-relationship & rate-limit checks.
   */
  async startRun({
    maneuverId,
    target,
    proofOfRelationship,
    inputs = {},
    mandateOverrides = {},
    attachSession = null,
  }) {
    const spec = this.getManeuver(maneuverId);
    if (!spec) {
      throw new Error(
        `Unknown maneuver "${maneuverId}". Available: ${this.listCatalog().map((m) => m.maneuver).join(', ')}`,
      );
    }

    const cleanTarget = String(target || inputs.vendor || inputs.destination || '').trim();
    if (!cleanTarget) {
      throw new Error(`Maneuver "${maneuverId}" requires a target vendor/number`);
    }

    const proof = String(
      proofOfRelationship || inputs.billing_proof || inputs.proof_of_relationship || inputs.account_identity || '',
    ).trim();
    if (spec.requireProofOfRelationship !== false && proof.length < 4) {
      throw new Error(
        `Anti-abuse gate: Maneuver "${maneuverId}" requires proofOfRelationship (e.g. account ID, invoice/confirmation ref, or billing record).`,
      );
    }

    // Per-target 24h anti-harassment rate limit
    const recentForTarget = this.listRuns().filter(
      (r) =>
        r.targetKey === cleanTarget.toLowerCase() &&
        Date.now() - Date.parse(r.createdAt) < 86_400_000,
    );
    if (recentForTarget.length >= this.maxRunsPerTargetPerDay) {
      throw new Error(
        `Anti-abuse rate limit: target "${cleanTarget}" already has ${recentForTarget.length} maneuver runs in the last 24h (cap=${this.maxRunsPerTargetPerDay}).`,
      );
    }

    const effectiveMandate = {
      ...DEFAULT_MANDATE,
      retentionOffers: spec.mandate?.retention_offers || 'decline_all',
      spendAuthorityUsd: Number(spec.mandate?.spend_authority ?? 0),
      downgradeInstead: Boolean(spec.mandate?.downgrade_instead ?? false),
      pauseInstead: Boolean(spec.mandate?.pause_instead ?? false),
      requireDisclosure: true,
      ...mandateOverrides,
    };

    const runId = `mnv_${Date.now().toString(36)}_${crypto.randomBytes(2).toString('hex')}`;
    const scrub = (v) => (this.sanitizer ? this.sanitizer.scrubValue(v) : v);

    let threadId = null;
    if (this.switchboard) {
      const thr = this.switchboard.createThread({
        kind: 'maneuver',
        remote: cleanTarget,
        callerName: cleanTarget,
        subject: `[${maneuverId}] ${cleanTarget}`,
        source: 'maneuver-engine',
        maneuverId,
        status: 'running',
        disposition: spec.strategies[0],
      });
      threadId = thr.id;
      this.switchboard.appendThreadEvent(threadId, {
        type: 'maneuver.started',
        detail: `Started ${maneuverId} (strategies: ${spec.strategies.join(' -> ')}) · spendAuthority=$${effectiveMandate.spendAuthorityUsd}`,
      });
    }

    const receipt = this.audit?.append('maneuver.start', {
      runId,
      maneuverId,
      target: scrub(cleanTarget),
      strategies: spec.strategies,
      mandate: {
        retentionOffers: effectiveMandate.retentionOffers,
        spendAuthorityUsd: effectiveMandate.spendAuthorityUsd,
      },
    });

    const doc = scrub({
      runId,
      maneuverId,
      title: spec.title || maneuverId,
      target: cleanTarget,
      targetKey: cleanTarget.toLowerCase(),
      proofProvided: true,
      inputs: { ...inputs, proof_of_relationship: proof },
      strategies: spec.strategies,
      activeStrategy: spec.strategies[0],
      mandate: effectiveMandate,
      escalateWhen: spec.escalate_when || [],
      successCriteria: spec.success_criteria || [],
      state: 'active',
      threadId,
      receiptHash: receipt?.hash || null,
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    });

    fs.writeFileSync(path.join(this.runsDir, `${runId}.json`), JSON.stringify(doc, null, 2) + '\n');

    if (attachSession && threadId && this.switchboard) {
      await this.switchboard.attachAgentToThread(threadId, {
        session: attachSession,
        mandate: effectiveMandate,
        goal: `Execute maneuver "${maneuverId}" against "${cleanTarget}" walking strategies in order (${spec.strategies.join(' -> ')}). Escalate to cell forward if any trigger fires (${(spec.escalate_when || []).join(', ')}).`,
      });
    }

    return doc;
  }

  listRuns() {
    if (!fs.existsSync(this.runsDir)) return [];
    return fs
      .readdirSync(this.runsDir)
      .filter((f) => f.endsWith('.json'))
      .sort()
      .reverse()
      .map((f) => {
        try {
          return JSON.parse(fs.readFileSync(path.join(this.runsDir, f), 'utf8'));
        } catch {
          return null;
        }
      })
      .filter(Boolean);
  }

  getRun(runId) {
    const fp = path.join(this.runsDir, `${path.basename(String(runId))}.json`);
    if (!fs.existsSync(fp)) return null;
    return JSON.parse(fs.readFileSync(fp, 'utf8'));
  }
}