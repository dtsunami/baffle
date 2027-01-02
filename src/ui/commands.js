/**
 * `baffle` Interactive Slash Command Dispatcher (`src/ui/commands.js`).
 *
 * Thin, zero-bloat router delegating across focused domain handlers:
 *   - `commands/vault_posture.js` : `/help`, `/exit`, `/clear`, `/doctor`, `/status`, `/audit`, `/vault`, `/obfuscate`, `/shard`, `/chaff`, `/sovereign`
 *   - `commands/model_forge.js`   : `/model`, `/forge` (unified `parseForgeTrainArgs`), `/modal`
 *   - `commands/voice_modem.js`   : `/sip`, `/rendezvous`, `/modem`
 *   - `channels/modem/coupler_workflow.js` : `/sync <pickup|dropoff|fountain|pocket|dsss-tx|css-tx|dsss-rx>`
 */
import { handleVaultAndPostureCommand } from './commands/vault_posture.js';
import { handleModelForgeModalCommand } from './commands/model_forge.js';
import { handleVoiceModemCommand } from './commands/voice_modem.js';
import { handleCanaryCommand } from './commands/canary_deception.js';
import { handleTwoFactorCommand } from './commands/two_factor.js';
import { handleWalkingJournalCommand } from './commands/walking_journal.js';
import { handleSyncSlashCommand } from '../channels/modem/coupler_workflow.js';

/**
 * Return true when a slash command carries (or prompts for) a passphrase, API key, PSK, or TOTP seed
 * that must NEVER enter persistent `history.jsonl`, composer up-arrow history, or unredacted Web/TUI logs.
 */
export function isSensitiveSlashCommand(rawLine) {
  const s = String(rawLine || '').trim();
  if (!s.startsWith('/')) return false;
  return /^\/(?:vault\s+(?:unlock|set)|modal\s+hf-token|keys?\s+|sip\s+setup\s+(?:api|manual)|(?:2fa|totp)\s+add|rendezvous\s+(?:init|join)\s+\S|sync\s+(?:pickup|dropoff|fountain|dsss-tx|css-tx|dsss-rx|css-rx|ingest)\s+\S)/i.test(
    s,
  );
}

/**
 * Redact secret/passphrase arguments from slash commands before echoing to Web/TUI scrollback or logs.
 */
export function redactSensitiveSlashCommand(rawLine) {
  const raw = String(rawLine ?? '');
  const trimmed = raw.trim();
  if (!trimmed.startsWith('/')) return raw;

  // `/vault unlock <passphrase>` (preserve bare `/vault unlock` and `/vault unlock phone`)
  const vaultUnlock = /^(\/vault\s+unlock)(?:\s+([\s\S]+))?$/i.exec(trimmed);
  if (vaultUnlock) {
    const arg = (vaultUnlock[2] || '').trim();
    if (!arg || arg.toLowerCase() === 'phone') return trimmed;
    return `${vaultUnlock[1]} [REDACTED]`;
  }

  // `/vault set <slug> <secret>`
  const vaultSet = /^(\/vault\s+set\s+\S+)\s+[\s\S]+$/i.exec(trimmed);
  if (vaultSet) return `${vaultSet[1]} [REDACTED]`;

  // `/modal hf-token <token>`
  const hfTok = /^(\/modal\s+hf-token)\s+[\s\S]+$/i.exec(trimmed);
  if (hfTok) return `${hfTok[1]} [REDACTED]`;

  // `/key <provider> <secret>` or `/keys [set] <provider> <secret>`
  const keySet = /^(\/keys?(?:\s+set)?\s+\S+)\s+[\s\S]+$/i.exec(trimmed);
  if (keySet) return `${keySet[1]} [REDACTED]`;

  // `/sip setup api <email> <api_password> [cell]` or `/sip setup manual <server> <user> <password>`
  const sipApi = /^(\/sip\s+setup\s+api\s+\S+)\s+\S+(\s+[\s\S]+)?$/i.exec(trimmed);
  if (sipApi) return `${sipApi[1]} [REDACTED]${sipApi[2] || ''}`;
  const sipManual = /^(\/sip\s+setup\s+manual\s+\S+\s+\S+)\s+[\s\S]+$/i.exec(trimmed);
  if (sipManual) return `${sipManual[1]} [REDACTED]`;

  // `/2fa add <label> <secret|otpauth>` or `/totp add <label> <secret|otpauth>`
  const totpAdd = /^(\/(?:2fa|totp)\s+add\s+\S+)\s+[\s\S]+$/i.exec(trimmed);
  if (totpAdd) return `${totpAdd[1]} [REDACTED]`;

  // `/sync ingest <target> <psk>`
  const syncIngest = /^(\/sync\s+(?:ingest|import)\s+\S+)\s+[\s\S]+$/i.exec(trimmed);
  if (syncIngest) return `${syncIngest[1]} [REDACTED]`;

  // `/rendezvous <init|join> <psk>` or `/sync <pickup|dropoff|fountain|dsss-tx|css-tx|dsss-rx|css-rx> [--keys] <psk>`
  const pskCmd =
    /^(\/(?:rendezvous\s+(?:init|join)|sync\s+(?:pickup|dropoff|fountain|dsss-tx|css-tx|dsss-rx|css-rx)(?:\s+--(?:keys|all))*))\s+(?!--)[\s\S]+$/i.exec(
      trimmed,
    );
  if (pskCmd) return `${pskCmd[1]} [REDACTED]`;

  return trimmed;
}

export const BAFFLE_HELP = `Baffle Slash Commands
  /vault unlock [phone]            unlock vault.enc via screen-redacted prompt (or 10s iPhone QR)
  /vault set <slug>                save secret as @vault:<slug> via screen-redacted prompt
  /vault bind <slug> <domain...>   pin @vault:<slug> browser fills to allowed domain(s)
  /vault list                      list stored @vault:<slug> handles & bound origins
  /2fa [setup|add|verify|sms]      offline iPhone Pocket TOTP + Acoustic 2FA chirp + voip.ms SMS OTPs!
  /obfuscate <off|pii|full-ast>    set sentinel redaction level (or /obfuscate term <word>)
  tx <code>                        run JS in the sentinel-safe CoW tx REPL (queues if busy; Ctrl+X toggles mode)
  /tx [on|off|state|--clear-state] toggle LLM Code Mode (\`tx\` op), open the tx REPL pane, or inspect/clear state
  /agentic [solo|boost|shard] [N]  switch agentic mode (B=1 solo, K*M KV-Forest boost, or parallel shard Map-Reduce)
  /shard <on|off>                  rotate turns across uncorrelated ZDR providers
  /sovereign <on|off>              block ALL 3rd-party cloud APIs (allow ONLY local / E2EE Modal!)
  /chaff <0..4>                    fire k synthetic decoy queries per real turn (+ Dragos honey-canary)
  /canary <status|personas|plant|test|tarpit|sessions|replay|cluster|unlock> Anti-ARTEX & crypto wallet traps!
  /model <id | pair <arch> <exec> | teardown> switch model, set handoff pair, or destroy Modal app instances
  /forge <profiles|dataset|cache|inspect|train|resume|merge|eval> multi-harness SFT/cDPO & LoRA
  /modal spawn [gpu] [mdl] [lora]  spawn E2EE Modal GPU (e.g. /modal spawn 1xb200 arex-2)
  /modal <hf-token <tok>|status|kill|teardown> save @vault:hf/token, inspect cluster, or destroy Modal apps
  /sip pane | /sip check           open interactive SIP Switchboard TUI or 6-step install wizard
  /sip setup api <email> <pass> [cell] 1-step voip.ms sub-account + fastest POP + cell failover!
  /sip setup asterisk [--out dir]  generate non-clobbering Asterisk 22 (orata) + cell-forward configs
  /sip forward <+1cell|call|off>   forward all screened calls & alerts to your cell phone
  /sip notify <ntfy <topic>|test>  mobile push notifications & live thread alert self-test
  /sip <threads|log <id>|attach <id>> view call/alert threads or attach Baffle Agent to a thread!
  /sip <book <block|allow|vip> <num>|screen <mode>|asterisk|listen|call <num>|takeover|hangup>
  /maneuver <list|run <id> <target> <proof>|runs> run Standing-Mandate anti-friction maneuvers
  /mail <status|dns <domain>|poll|complaint <tag>> catch-all statutory email & deadline tracker
  /rendezvous <init|join|verify-sas> [psk] speakerphone cell-call -> direct P2P SRTP link!
  /journal <status|distill|check|print|printers|pocket> Walking Journal -> Top-3 laser printer & iPhone Walk app
  /overwhelm [on|off|<text>]       shrink replies or transcripts down to 1-2 crisp sentences
  /sync <pickup|dropoff|fountain|ingest|pocket|dsss-tx|dsss-rx|css-rx> [--keys] air-gap Pocket sync
  /modem <devices|test|send <prof> <msg>> send encrypted AFSK/BPSK/QPSK/DSSS/CSS audio burst
  $ <cmd> | sh <cmd>               run shell command directly in sandbox (Ctrl+G toggles persistent $sh mode)
  /think <off|1k..32k|auto> · /act · /nudge live <think> budget (Alt+↑/↓), act-now cut (Alt+A) & nudge
  /image [path]                    attach an image file (or clipboard image when path omitted; also @path.png)
  /video <path>                    attach a local video file for Gemini or Muse Glimmer 1.5 (also @clip.mp4)
  /youtube <url> [minutes]         attach a YouTube video (Gemini fileUri or local E2EE MP4+captions for Glimmer 1.5)
  /artifacts · /copy [n] · /save   inspect, clipboard-copy or save fenced code blocks (Ctrl+A opens pane)
  /context · /compact · /tps       interactive context manager (Ctrl+K), compact & tok/s chart (Ctrl+T)
  /vllm · /modal spec|engine       live Modal vLLM monitor (Ctrl+V): tok/s, TTFT, spec acceptance, params & logs
  /name <session-name>             name session & terminal/browser tab as baffle-<session-name> (or /name clear)
  /web [status|copy|open|rotate]   start/inspect Agent Web GUI, copy ?key= URL, or rotate ephemeral key
  /sessions · /stream [n] · /yolo  recent sessions, Turn-N <think> stream reader & auto-approve toggle
  /breadcrumbs [n]                 flight-recorder phase, stall-heartbeat & event-loop-lag inspector
  /keys · /env · /config           interactive API key manager, .env profile switcher & posture inspector
  /audit · /doctor · /status       SHA-256 receipt verifier, health diagnostics & live posture
  /clear · /exit                   clear conversation messages or wipe RAM keys, kill GPU & exit`;

export async function handleSlashCommand(rawLine, deps) {
  const { push } = deps;
  const trimmed = rawLine.trim();
  if (!trimmed.startsWith('/')) return false;

  const [cmd, ...rest] = trimmed.split(/\s+/);
  const cmdLower = cmd.toLowerCase();
  const argStr = trimmed.slice(cmd.length).trim();
  const fullDeps = { ...deps, helpText: BAFFLE_HELP };

  try {
    if (await handleVaultAndPostureCommand(cmdLower, rest, argStr, fullDeps)) return true;
    if (await handleTwoFactorCommand(cmdLower, rest, argStr, fullDeps)) return true;
    if (await handleWalkingJournalCommand(cmdLower, rest, argStr, fullDeps)) return true;
    if (await handleModelForgeModalCommand(cmdLower, rest, fullDeps)) return true;
    if (await handleVoiceModemCommand(cmdLower, rest, argStr, fullDeps)) return true;
    if (await handleCanaryCommand(cmdLower, rest, argStr, fullDeps)) return true;
    if (cmdLower === '/sync') return await handleSyncSlashCommand(rest, fullDeps);

    push({ role: 'error', text: `Unknown command "${cmd}" — type /help for commands.` });
    return true;
  } catch (err) {
    push({ role: 'error', text: `${cmd} error: ${err.message}` });
    return true;
  }
}