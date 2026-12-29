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
import { handleSyncSlashCommand } from '../channels/modem/coupler_workflow.js';

export const BAFFLE_HELP = `Baffle Slash Commands
  /vault unlock <pass>             unlock (or initialize) Argon2id/XChaCha20 vault.enc in RAM
  /vault set <slug> <secret>       save secret as @vault:<slug> (scrubbed everywhere!)
  /vault list                      list stored @vault:<slug> handles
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
  /sync <pickup|dropoff|fountain|pocket|dsss-tx|dsss-rx> air-gap iPhone Pocket & Fountain-QR sync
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