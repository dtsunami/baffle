# Davai REPL UX Parity

Tracking which `davai` REPL UX features have been ported to `baffle`, and what remains.

## Ported ✅

### Paste Handler (`src/context/pastes.js`)
- Numbered paste store: multi-line pastes captured as `[[paste#N: K lines]]` placeholders
- `looksLikePaste()` detects multi-line input including bare-CR Windows ConHost bursts
- `Pastes.capture()` / `Pastes.expand()` — placeholders expand inline on submit
- Single-line pastes insert literally (no store overhead)
- Unknown paste IDs left visible rather than silently dropped

### Prompt History (`src/session/history.js`)
- Persistent JSONL at `$BAFFLE_HOME/history.jsonl` (survives across sessions)
- Consecutive duplicate collapse
- Configurable limit (default 500 entries)
- `recent(n)` with 1-based indices, `at(n)` with negative indexing
- Multi-line prompts stored as JSON (not ambiguous plain-text lines)
- Only real prompts recorded (slash commands excluded)

### Shell-Grade Line Editor (`src/ui/editor.js`)
Full port of davai's `useLineEditor` hook + `tokenizeRawInput` + `applyEditorEvent`:
- **Bracketed paste** detection (`\x1b[200~` … `\x1b[201~`) + unbracketed burst coalescing (30ms settle)
- **History navigation**: ↑/↓ arrows with prefix-aware matching, PageUp/PageDown strict-prefix
- **Ctrl+R reverse incremental search** with live match display
- **Word navigation**: Alt+←/→, Ctrl+←/→, Alt+B/F — respects path `/`, flag `--`, extension `.` boundaries
- **Kill ring**: Ctrl+W (unix word), Ctrl+K (kill line), Ctrl+U (kill backward), Ctrl+Y (yank), Alt+D (word forward)
- **Undo**: Ctrl+_ / Ctrl+Z (64-level undo stack)
- **Multiline editing**: ↑/↓ navigate lines before history, preferred column preservation
- **UTF-16 surrogate pair** safe cursor movement
- **Terminal protocol**: VT/xterm CSI/SS3, rxvt, Kitty CSI-u, modifyOtherKeys, readline chords
- **Ctrl+A/E** line start/end (smart: toggles buffer start/end when already at line boundary)

### `/history` & `/replay` Commands
- `/history [n]` — recent prompts with indices, timestamps, previews (default 15)
- `/replay <n>` — re-submits a historical prompt through the normal path (respects busy/steer)

### Tab Completion for Slash Commands
- `completeSlashCommand()` in `App.js` — completes top-level commands and subcommands
- Single match: inserts with trailing space
- Multiple matches: cycle menu (Tab/Shift+Tab to navigate, Enter to select)
- Covers all 24 slash commands with subcommand maps for /vault, /modal, /voice, /sip, /p2p, /sync, /forge, /mandate, /chaff, /obfuscate

### Integration
- `session.pastes` and `session.history` created in `bootstrap.js`
- `App.js` composer replaced `ink-text-input` with `useLineEditor`
- Paste expansion + history recording in `submitLine`
- Ctrl+C / Ctrl+L global keys preserved; Escape handled by editor (cancel when busy)

## Tests

`test/ux-paste-history.test.js` — 20 tests covering:
- Paste detection, capture, expansion, unknown IDs
- History persistence, dedup, limits, indexing
- Tokenization (bracketed paste, arrows, ctrl chords, text runs)
- Event reducer (insert/undo, history nav, Ctrl+R search, kill ring, multiline, word nav, surrogate pairs, line bounds)

## Newly Ported (High & Medium Value Complete) ✅

| Feature | Baffle Implementation | Notes |
|---|---|---|
| `/context` breakdown | `src/session/perf_context.js` | Token usage by segment (`system`, `user`, `assistant`, `bf_results`, `operator_tx`) + `/context drop-pastes` |
| `/compact` command | `src/session/perf_context.js` | Immediate manual context compaction trigger (`/compact [targetTokens]`) |
| `/tps` throughput table | `src/session/perf_context.js` + `src/harness/loop.js` | Live per-turn TTFT + `tok/s` table & cross-session historical rollup |
| `/sessions` | `src/ui/commands/vault_posture.js` | Formatted recent sentinel-redacted sessions table |
| `/stream [n]` | `src/session/perf_context.js` + `src/harness/loop.js` | Persists & hydrates Turn-N `<think>` reasoning from `streams/turn-N.txt` |
| `/keys [provider] [key]` | `src/session/perf_context.js` | Presence-only listing & `0600` `~/.baffle/.env` credential writer |
| `/env [name]` | `src/session/perf_context.js` | Live `~/.baffle/.env.<profile>` provider/model profile switcher |
| `/config` | `src/ui/commands/vault_posture.js` | Sentinel-safe resolved configuration, mandate & SIP shield posture dump |
| `/yolo [on\|off]` | `src/ui/commands/vault_posture.js` | Audited runtime auto-approve toggle for irreversible ops |
| Code Mode `tx` REPL (`Ctrl+X` / `/tx`) | `src/ui/TxPane.js` + `src/harness/tx.js` | Sentinel-safe Copy-on-Write JS sandbox + interactive TUI REPL |
| Named Sessions (`--name`, `/name`, `session.name` op, Web tab pill) | `src/session/bootstrap.js` + `agent.html` (synced with `davai`) | Live `baffle-<name>` / `davai-<name>` OSC tab title, `--resume <name>`, TUI StatusBar, Web header editor & LLM op |
| `/web` sidecar lifecycle & `--open` / `--copy-url` / `--web-key` | `src/ui/commands/vault_posture.js` + `bin/baffle.js` (synced with `davai`) | Runtime `start` / `stop` / `copy` / `open` / `rotate` in both REPLs |
| `/artifacts`, `/copy [n]`, `/save [n] [path]` | `src/ui/ArtifactPane.js` + `src/context/artifacts.js` (synced with `davai`) | Interactive artifact browser (`Ctrl+A`) + 1-command clipboard copy & jailed file save |
| `/think`, `/budget`, `/act`, `/nudge` & `Alt+↑/↓` / `Alt+A` | `src/ui/budgets.js` + `src/harness/loop.js` (synced with `davai`) | Live `<think>` / output token ladders, KV-cached `actNow`, mid-turn & idle `/nudge`, opt-in SGR modifier+wheel |
| `/breadcrumbs` Flight Recorder | `src/session/flight.js` | Sentinel-scrubbed phase transitions, stall heartbeats & event-loop-lag breadcrumbs |
| `HighlightedInput`, `PerfHud`, `$sh` Shell Mode & `[a]` YOLO Approval | `src/ui/highlight.js`, `PerfHud.js`, `ApprovalPane.js` | Fish-style `$PATH` & sentinel highlighting, sparkline HUD, `$ <cmd>` / `Ctrl+G`, inline `[e]` edit & `[a]` YOLO |

## Remaining Intentional Divergences

| Feature | Source | Notes |
|---|---|---|
| `/image`, `/video`, `/youtube` | `davai/src/context/images.js`, `video.js` | Binary vision/video attachments stay in `davai`; `baffle` focuses on sentinel-redacted text, voice, modem & accessibility-tree web ops |
| `/prompts` fork provenance | `davai/src/agent/promptfork.js` | `davai` supports `.prompts/` override manifests; `baffle` synthesizes security mandates & `SOVEREIGN_CHATML_TEMPLATE` switches dynamically |
| `/vault`, `/2fa`, `/sip`, `/modem`, `/canary`, `/forge` | `baffle/src/` | Ephemeral Argon2id vault, SIP switchboard, spread-spectrum modem, Anti-ARTEX traps & Modal LoRA Forge live in `baffle` (with `baffle serve` bridging E2EE Modal GPUs directly into `davai`) |

## Design Notes

- Both `davai` and `baffle` share `HighlightedInput`, `useLineEditor` (including `key.meta` budget/actNow fallbacks and opt-in `DAVAI_MOUSE` / `BAFFLE_MOUSE` SGR wheel stepping), `TxPane` (`src/ui/TxPane.js`), `ArtifactPane`, `ThroughputPane`, `ContextPane`, named sessions (`davai-<name>` / `baffle-<name>`), and `/web` runtime controls.
- `baffle serve --name <name>` forwards session naming directly into the combined single-terminal `davai` Ink REPL alongside `bridgeLink` E2EE GPU telemetry.
- History records the original prompt text (with paste placeholders) in both tools.
