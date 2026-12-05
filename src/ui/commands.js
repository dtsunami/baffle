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
import { handleSyncSlashCommand } from '../channels/modem/coupler_workflow.js';

export const BAFFLE_HELP = `Baffle Slash Commands
  /vault unlock <pass>             unlock (or initialize) Argon2id/XChaCha20 vault.enc in RAM
  /vault set <slug> <secret>       save secret as @vault:<slug> (scrubbed everywhere!)
  /vault list                      list stored @vault:<slug> handles
  /obfuscate <off|pii|full-ast>    set sentinel redaction level (or /obfuscate term <word>)
  tx <code>                        run JS in the sentinel-safe CoW tx REPL (queues if busy; Ctrl+X toggles mode)
  /tx [on|off|state|--clear-state] toggle LLM Code Mode (\`tx\` op), open the tx REPL pane, or inspect/clear state
  /shard <on|off>                  rotate turns across uncorrelated ZDR providers
  /sovereign <on|off>              block ALL 3rd-party cloud APIs (allow ONLY local / E2EE Modal!)
  /chaff <0..4>                    fire k synthetic decoy queries per real turn
  /model <id | pair <arch> <exec> | teardown> switch model, set handoff pair, or destroy Modal app instances
  /forge <profiles|dataset|cache|inspect|train|resume|merge|eval> multi-harness SFT/cDPO & LoRA
  /modal spawn [gpu] [mdl] [lora]  spawn E2EE Modal GPU (e.g. /modal spawn 1xb200 arex-2)
  /modal <hf-token <tok>|status|kill|teardown> save @vault:hf/token, inspect cluster, or destroy Modal apps
  /sip setup api <email> <apiPass> 1-step automated voip.ms sub-account + fastest POP setup!
  /sip setup direct <user> <pass>  configure existing SIP sub-account + fastest POP probe
  /sip <listen|call <num>|takeover|hangup|status> control ephemeral cross-platform SIP line
  /rendezvous <init|join> [psk]    speakerphone cell-call voiced-FSK -> direct P2P E2EE link!
  /sync pickup [psk]               beam 256-bit key to iPhone + stage all .davai/.davag/.blenderbot/.baffle sessions!
  /sync dropoff [psk]              receive encrypted fleet sessions + acoustic key from iPhone on Rig B!
  /sync fountain [psk]             animated TUI Luby-Transform Fountain-QR to iPhone camera!
  /sync <dsss-tx|dsss-rx> [psk]    stealth PSK spread-spectrum acoustic sync with iPhone Pocket
  /sync pocket                     show QR to install offline Baffle Pocket PWA onto iPhone!
  /modem <devices|send <prof> <msg>> send encrypted AFSK/BPSK/QPSK/DSSS/CSS audio burst
  /audit                           verify SHA-256 tamper-evident receipt hash chain
  /doctor                          same environment check as the baffle doctor CLI + live state
  /status                          show session sentinels, router, vault, SIP, Modal & P2P state
  /clear                           clear conversation messages
  /exit                            wipe RAM keys, unregister SIP, kill cloud GPU & exit`;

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
    if (await handleModelForgeModalCommand(cmdLower, rest, fullDeps)) return true;
    if (await handleVoiceModemCommand(cmdLower, rest, argStr, fullDeps)) return true;
    if (cmdLower === '/sync') return await handleSyncSlashCommand(rest, fullDeps);

    push({ role: 'error', text: `Unknown command "${cmd}" — type /help for commands.` });
    return true;
  } catch (err) {
    push({ role: 'error', text: `${cmd} error: ${err.message}` });
    return true;
  }
}