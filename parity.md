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

## Not Yet Ported ❌

### High Value (natural next steps)
| Feature | Davai Source | Notes |
|---|---|---|
| `/context` breakdown pane | `src/context/manage.js` | Token usage by segment, droppable pastes |
| `/compact` command | `src/context/manage.js` | Manual compaction trigger (baffle auto-compacts but no manual command) |
| `/tps` throughput pane | `src/ui/theme.js` | Per-turn TTFT + tok/s (baffle shows it in status bar but no dedicated pane) |

### Medium Value
| Feature | Davai Source | Notes |
|---|---|---|
| `/sessions` | `src/session/log.js` | List recent sessions |
| `/stream [n]` | `src/session/stream.js` | Read back streamed reasoning from disk |
| `/keys [provider]` | `src/ui/commands.js` | Interactive API key entry |
| `/env [name]` | `src/ui/commands.js` | Provider env block switching |
| `/config` | `src/ui/commands.js` | Resolved configuration display |
| `/yolo [on|off]` | `src/ui/commands.js` | Auto-approve toggle |

### Lower Value / Baffle-Specific Divergence
| Feature | Davai Source | Notes |
|---|---|---|
| `/image`, `/video`, `/youtube` | `src/context/images.js`, `video.js` | Media attachments — baffle is ops-focused, less relevant |
| `/artifacts` | `src/ui/commands.js` | Artifact pane — baffle has no artifact concept yet |
| `/breadcrumbs` | `src/ui/commands.js` | Flight-recorder — baffle has audit chain instead |
| `/events` | `src/ui/commands.js` | Harness event tracking |
| `/prompts` | `src/agent/promptfork.js` | Prompt layer fork/diff — baffle has no prompt fork system |
| Shell mode (Ctrl+S) | `src/ui/commands.js` | Direct shell execution — baffle has `shell` op with approval gate |
| Code Mode tx REPL (Ctrl+X) | `src/ui/commands.js` | JS tx REPL — baffle has no equivalent concept |
| `HighlightedInput` syntax highlighting | `src/ui/highlight.jsx` | Visual polish; current inverse-cursor render is functional |
| `PerfHud` component | `src/ui/PerfHud.jsx` | Dedicated throughput HUD |

## Design Notes

- Baffle's editor render uses a simple inverse-cursor `Text` rather than davai's syntax-highlighted `HighlightedInput`. Functionally equivalent for a single-line-focused ops REPL; highlighting can be added later if desired.
- Baffle does NOT port davai's shell mode / Code Mode — baffle's security model routes shell through the approval-gated `shell` op instead.
- History records the original prompt text (with paste placeholders), matching davai. On replay across sessions, stale paste placeholders are left visible (known limitation, same as davai).
