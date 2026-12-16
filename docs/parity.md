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

## Remaining Intentional Baffle Divergences

### Lower Value / Baffle-Specific Divergence
| Feature | Davai Source | Notes |
|---|---|---|
| `/image`, `/video`, `/youtube` | `src/context/images.js`, `video.js` | Media attachments — baffle is ops-focused, less relevant |
| `/artifacts` | `src/ui/commands.js` | Artifact pane — baffle has no artifact concept yet |
| `/breadcrumbs` | `src/ui/commands.js` | Flight-recorder — baffle has audit chain instead |
| `/events` | `src/ui/commands.js` | Harness event tracking |
| `/prompts` | `src/agent/promptfork.js` | Prompt layer fork/diff — baffle has no prompt fork system |
| Shell mode (Ctrl+S) | `src/ui/commands.js` | Direct shell execution — baffle routes shell strictly through the approval-gated `shell` op |
| `HighlightedInput` syntax highlighting | `src/ui/highlight.jsx` | Visual polish; current inverse-cursor render is functional |
| `PerfHud` component | `src/ui/PerfHud.jsx` | Dedicated throughput HUD |

## Design Notes

- Baffle's editor render uses a simple inverse-cursor `Text` rather than davai's syntax-highlighted `HighlightedInput`. Functionally equivalent for a single-line-focused ops REPL; highlighting can be added later if desired.
- Baffle ports Code Mode (`src/harness/tx.js` + `src/ui/TxPane.js` via `Ctrl+X` / `/tx` with sentinel-safe hydration), while intentionally NOT porting direct `Ctrl+S` shell mode so all shell execution stays routed through the approval-gated `shell` op.
- History records the original prompt text (with paste placeholders), matching davai. On replay across sessions, stale paste placeholders are left visible (known limitation, same as davai).
