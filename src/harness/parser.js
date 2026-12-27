/**
 * `bf_ops` Fenced-Block & Out-of-Band `--baffle:NAME--` Payload Parser (`src/harness/parser.js`).
 *
 * Adapted from `davai/src/agent/parser.js` with two critical `baffle` upgrades:
 *   1. Primary fence is `bf_ops` with `--baffle:NAME--` ... `--baffle:end--` payload blocks
 *      (also accepts `da_ops` / `--davai:NAME--` as a compatibility alias so models never stall).
 *   2. `@vault:<slug>` and `@sym:<TOKEN>` sentinel strings are NEVER treated as missing payload
 *      references — they pass straight through the parser untouched so `executor.js` can hydrate
 *      them in RAM *after* the policy gate!
 */

const FENCE = /^([ \t]*)(`{3,}|~{3,})[ \t]*([^\s`]*)[ \t]*$/;
const INLINE_BF_OPS_FENCE = /^(.*\S)[ \t]*(`{3,}|~{3,})[ \t]*(bf_ops|da_ops)[ \t]*$/i;
const XML_OPS_OPEN = /^[ \t]*<(bf_ops|da_ops)>[ \t]*\r?$/i;
const UNFENCED_BF_OPS_MARKER = /^(.*?)(?:^|(?<=[.!?:;\s]))(bf_ops|da_ops)[ \t]*$/i;
const PAYLOAD_OPEN = /^[ \t]*--(baffle|davai):([A-Za-z0-9_.-]+)--[ \t]*\r?$/;
const PAYLOAD_OPEN_RELAXED =
  /^[ \t]*-{2,3}[ \t]*(?:(baffle|davai|tx|code|payload|script|ops)[ \t]*:[ \t]*)?@?([A-Za-z0-9_.-]+)[ \t]*-{2,3}[ \t]*\r?$/i;
const PAYLOAD_CLOSE = /^[ \t]*--(?:baffle|davai|tx|code|payload|script|ops):end--[ \t]*\r?$/i;
const payloadCloseFor = (ns) =>
  ns
    ? new RegExp(`^[ \\t]*-{2,3}[ \\t]*(?:${ns}[ \\t]*:[ \\t]*)?end[ \\t]*-{2,3}[ \\t]*\\r?$`, 'i')
    : /^[ \t]*-{2,3}[ \t]*(?:[A-Za-z]+[ \t]*:[ \t]*)?end[ \t]*-{2,3}[ \t]*\r?$/i;

export class ParseError extends Error {
  constructor(message, detail) {
    super(message);
    this.name = 'ParseError';
    this.detail = detail;
  }
}

export function scanBlocks(text) {
  const lines = String(text || '').split('\n');
  const blocks = [];
  const prose = [];

  let i = 0;
  while (i < lines.length) {
    let m = lines[i].match(FENCE);
    let inlineFence = false;
    if (!m) {
      const inline = lines[i].match(INLINE_BF_OPS_FENCE);
      if (inline) {
        prose.push(inline[1]);
        m = [lines[i], '', inline[2], inline[3]];
        inlineFence = true;
      } else if (XML_OPS_OPEN.test(lines[i])) {
        // Recover XML-wrapped `<da_ops>...</da_ops>` / `<bf_ops>...</bf_ops>` emitted when native
        // XML tool tags are suppressed (e.g. DeepSeek-V4.1 on cloud endpoints without `bad_words`).
        const xmlTag = lines[i].match(XML_OPS_OPEN)[1].toLowerCase();
        const xmlClose = new RegExp(`^[ \\t]*<\\/${xmlTag}>[ \\t]*\\r?$`, 'i');
        const start = i;
        const body = [];
        i++;
        let closed = false;
        let activePayloadNs = null;
        while (i < lines.length) {
          const cur = lines[i];
          if (!activePayloadNs) {
            const om = cur.match(PAYLOAD_OPEN) || cur.match(PAYLOAD_OPEN_RELAXED);
            if (om && om[2].toLowerCase() !== 'end') activePayloadNs = om[1] || 'any';
          } else if (payloadCloseFor(activePayloadNs === 'any' ? '' : activePayloadNs).test(cur)) {
            activePayloadNs = null;
          }
          if (!activePayloadNs && xmlClose.test(cur)) {
            closed = true;
            i++;
            break;
          }
          body.push(cur);
          i++;
        }
        blocks.push({
          kind: 'bf_ops',
          lang: xmlTag,
          body: body.join('\n'),
          start,
          unterminated: !closed,
          xmlFence: true,
        });
        continue;
      } else {
        // Recover unfenced small-model emission like `I'll scan the project.bf_ops\n{"ops": [`
        const unfenced = lines[i].match(UNFENCED_BF_OPS_MARKER);
        const nextTrim = (lines[i + 1] || '').trim();
        if (unfenced && (nextTrim.startsWith('{"ops"') || nextTrim.startsWith('{'))) {
          if (unfenced[1].trim()) prose.push(unfenced[1].trim());
          const body = [];
          const start = i;
          i++;
          let braceDepth = 0;
          let sawOpenBrace = false;
          let inPayload = false;
          while (i < lines.length) {
            const cur = lines[i];
            if (!inPayload && PAYLOAD_OPEN.test(cur)) {
              inPayload = true;
              body.push(cur);
              i++;
              continue;
            }
            if (inPayload) {
              body.push(cur);
              if (PAYLOAD_CLOSE.test(cur)) inPayload = false;
              i++;
              continue;
            }
            if (!sawOpenBrace) {
              if (!cur.trim().startsWith('{') && !cur.trim().startsWith('[')) break;
              sawOpenBrace = true;
            }
            // If JSON envelope already closed (`braceDepth === 0`) and next line is neither a payload nor fence, stop!
            if (sawOpenBrace && braceDepth === 0 && body.length > 0) {
              if (/^[ \t]*`{3,}[ \t]*$/.test(cur)) {
                i++;
              }
              break;
            }
            body.push(cur);
            for (let ci = 0; ci < cur.length; ci++) {
              const ch = cur[ci];
              if (ch === '{' || ch === '[') braceDepth++;
              else if (ch === '}' || ch === ']') braceDepth = Math.max(0, braceDepth - 1);
            }
            i++;
          }
          if (body.length > 0) {
            blocks.push({
              kind: 'bf_ops',
              lang: unfenced[2].toLowerCase(),
              body: body.join('\n'),
              start,
              unterminated: false,
              unfenced: true,
            });
            continue;
          }
        }
        prose.push(lines[i]);
        i++;
        continue;
      }
    }
    const [, indent, fence, lang] = m;
    const closer = new RegExp(`^[ \\t]*${fence[0]}{${fence.length},}[ \\t]*$`);
    const inlineOpsCloser = new RegExp(`^[ \\t]*(${fence[0]}{${fence.length},})[ \\t]*(\\S.*)$`);
    const lowerLang = lang.toLowerCase();
    const isOps = lowerLang === 'bf_ops' || lowerLang === 'da_ops';
    const start = i;
    const body = [];
    i++;
    let closed = false;
    let inlineCloseFence = false;
    let activePayloadNs = null;

    while (i < lines.length) {
      const line = lines[i].startsWith(indent) ? lines[i].slice(indent.length) : lines[i];
      if (isOps) {
        if (!activePayloadNs) {
          const om = line.match(PAYLOAD_OPEN) || line.match(PAYLOAD_OPEN_RELAXED);
          if (om && om[2].toLowerCase() !== 'end') activePayloadNs = om[1] || 'any';
        } else if (payloadCloseFor(activePayloadNs === 'any' ? '' : activePayloadNs).test(line)) {
          activePayloadNs = null;
        }
      }
      if (closer.test(lines[i])) {
        // If `activePayloadNs` is still set ONLY because the model truncated `--baffle:end--` right at the
        // very end of the `bf_ops` block (`i === lines.length - 1`), treat this fence as closing `bf_ops`.
        if (!activePayloadNs || (isOps && i === lines.length - 1)) {
          closed = true;
          i++;
          break;
        }
      }
      if (isOps && !activePayloadNs && body.length > 0) {
        const inlineClose = lines[i].match(inlineOpsCloser);
        if (inlineClose) {
          const prevTrim = body[body.length - 1].trim();
          if (PAYLOAD_CLOSE.test(prevTrim) || prevTrim.endsWith('}') || prevTrim.endsWith(']')) {
            closed = true;
            inlineCloseFence = true;
            lines[i] = inlineClose[2];
            break;
          }
        }
      }
      body.push(line);
      i++;
    }

    blocks.push({
      kind: isOps ? 'bf_ops' : 'artifact',
      lang: lang || 'text',
      body: body.join('\n'),
      start,
      unterminated: !closed,
      ...(inlineFence ? { inlineFence: true } : {}),
      ...(inlineCloseFence ? { inlineCloseFence: true } : {}),
    });
  }

  return { blocks, prose: prose.join('\n').trim() };
}

function splitPayloads(body) {
  const lines = body.split('\n');
  const envelope = [];
  const payloads = new Map();
  let relaxedDelimiterUsed = false;
  let firstAutoClosed = null;

  let i = 0;
  while (i < lines.length) {
    let open = lines[i].match(PAYLOAD_OPEN);
    let isRelaxed = false;
    if (!open && envelope.length > 0 && /[}\]]\s*$/.test(envelope.join('\n').trim())) {
      const rOpen = lines[i].match(PAYLOAD_OPEN_RELAXED);
      if (rOpen && rOpen[2].toLowerCase() !== 'end') {
        open = rOpen;
        isRelaxed = true;
      }
    }
    if (!open || open[2].toLowerCase() === 'end') {
      envelope.push(lines[i]);
      i++;
      continue;
    }
    if (isRelaxed) relaxedDelimiterUsed = true;
    const ns = open[1] || '';
    const id = open[2];
    const closeRe = payloadCloseFor(ns);
    const content = [];
    i++;
    let closed = false;
    let nextPayloadBoundary = false;
    while (i < lines.length) {
      if (closeRe.test(lines[i])) {
        closed = true;
        i++;
        break;
      }
      const nextOpen = lines[i].match(PAYLOAD_OPEN);
      if (nextOpen && nextOpen[2].toLowerCase() !== 'end') {
        nextPayloadBoundary = true;
        break;
      }
      content.push(lines[i]);
      i++;
    }
    if (!closed) {
      // Auto-heal benign truncation when `--baffle:ID--` omits `--baffle:end--` before the next payload or fence close!
      if (content.length > 0 && (nextPayloadBoundary || i >= lines.length)) {
        payloads.set(id, content.join('\n'));
        if (!firstAutoClosed) firstAutoClosed = id;
        if (i >= lines.length) {
          return {
            envelope: envelope.join('\n').trim(),
            payloads,
            autoClosedPayload: firstAutoClosed,
            relaxedDelimiterUsed,
          };
        }
        continue;
      }
      const nsLabel = ns || 'baffle';
      throw new ParseError(`payload block --${nsLabel}:${id}-- is never closed with --${nsLabel}:end--`);
    }
    payloads.set(id, content.join('\n'));
  }

  return {
    envelope: envelope.join('\n').trim(),
    payloads,
    autoClosedPayload: firstAutoClosed,
    relaxedDelimiterUsed,
  };
}

function parseEnvelope(text, recoveryNotes = null) {
  try {
    return JSON.parse(text);
  } catch (first) {
    const relaxed = text
      .replace(/^[ \t]*<\/?[A-Za-z][A-Za-z0-9_.:-]*(?:[ \t][^\n<>]*)?\/?>[ \t]*$/gm, '')
      .replace(/^\s*```[a-z_]*\s*$/gim, '')
      .replace(/\/\/[^\n"]*$/gm, '')
      .replace(/,(\s*[}\]])/g, '$1');
    try {
      return JSON.parse(relaxed);
    } catch {
      // Recover two consecutive `{"ops":[...]}` or `{...}` JSON objects inside one fence (`}\n{`)
      if (/\}\s*\n\s*\{/.test(relaxed)) {
        try {
          const arr = JSON.parse(`[${relaxed.replace(/\}\s*\n\s*\{/g, '},\n{')}]`);
          if (Array.isArray(arr) && arr.length > 0) {
            const mergedOps = arr.flatMap((item) =>
              Array.isArray(item?.ops) ? item.ops : item?.op ? [item] : [],
            );
            if (mergedOps.length > 0) {
              if (Array.isArray(recoveryNotes)) recoveryNotes.push('merged consecutive JSON envelopes');
              return { ops: mergedOps };
            }
          }
        } catch {
          /* fall through */
        }
      }
      throw new ParseError(`bf_ops envelope is not valid JSON: ${first.message}`);
    }
  }
}

function resolveRefs(value, payloads, seen) {
  if (typeof value === 'string') {
    // Preserve `@vault:...` and `@sym:...` sentinels untouched for post-policy hydration!
    if (value.startsWith('@vault:') || value.startsWith('@sym:')) {
      return value;
    }
    const m = value.match(/^@([A-Za-z0-9_.-]+)$/);
    if (m) {
      const id = m[1];
      if (!payloads.has(id)) {
        if (!id.includes('.') || payloads.size > 0 || /^\d/.test(id)) {
          throw new ParseError(
            `op references payload "@${id}" but no --baffle:${id}-- block is present`,
          );
        }
        return value;
      }
      seen.add(id);
      return payloads.get(id);
    }
    return value;
  }
  if (Array.isArray(value)) return value.map((v) => resolveRefs(v, payloads, seen));
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value).map(([k, v]) => [k, resolveRefs(v, payloads, seen)]),
    );
  }
  return value;
}

export function parseBfOps(body, recoveryNotes = null) {
  const { envelope, payloads, autoClosedPayload, relaxedDelimiterUsed } = splitPayloads(body);
  if (autoClosedPayload && Array.isArray(recoveryNotes)) {
    recoveryNotes.push(`auto-closed --baffle:${autoClosedPayload}--`);
  }
  if (relaxedDelimiterUsed && Array.isArray(recoveryNotes)) {
    recoveryNotes.push('non-standard payload delimiter');
  }
  if (!envelope) throw new ParseError('bf_ops block is empty');

  const parsed = parseEnvelope(envelope);
  let rawOps;
  if (Array.isArray(parsed)) rawOps = parsed;
  else if (parsed && Array.isArray(parsed.ops)) rawOps = parsed.ops;
  else {
    throw new ParseError('bf_ops envelope must be {"ops": [...]} or a bare [...] array');
  }

  if (!rawOps.length) throw new ParseError('bf_ops contains no operations');

  // Deterministically lift inline multi-line JSON strings on op payload fields into synthetic `@NAME`
  // payload entries so execution & normalization treat inline `\n` identically to `--baffle:NAME--`!
  const MULTILINE_LIFT_KEYS = new Set(['text', 'old', 'new', 'code', 'cmd', 'payload']);
  let inlineLiftIdx = 1;
  let liftedInlineCount = 0;
  const liftInlineField = (val) => {
    if (typeof val !== 'string' || !val.includes('\n')) return val;
    if (val.startsWith('@vault:') || val.startsWith('@sym:')) return val;
    let id = `__inline_${inlineLiftIdx++}`;
    while (payloads.has(id)) id = `__inline_${inlineLiftIdx++}`;
    payloads.set(id, val);
    liftedInlineCount++;
    return `@${id}`;
  };
  const liftedRawOps = rawOps.map((opObj) => {
    if (!opObj || typeof opObj !== 'object' || Array.isArray(opObj)) return opObj;
    let mutated = false;
    const copy = { ...opObj };
    for (const k of MULTILINE_LIFT_KEYS) {
      if (typeof copy[k] === 'string' && copy[k].includes('\n')) {
        copy[k] = liftInlineField(copy[k]);
        mutated = true;
      }
    }
    if (Array.isArray(copy.edits)) {
      let editsMutated = false;
      const nextEdits = copy.edits.map((h) => {
        if (!h || typeof h !== 'object') return h;
        let hm = false;
        const hc = { ...h };
        if (typeof hc.old === 'string' && hc.old.includes('\n')) {
          hc.old = liftInlineField(hc.old);
          hm = true;
        }
        if (typeof hc.new === 'string' && hc.new.includes('\n')) {
          hc.new = liftInlineField(hc.new);
          hm = true;
        }
        if (hm) editsMutated = true;
        return hm ? hc : h;
      });
      if (editsMutated) {
        copy.edits = nextEdits;
        mutated = true;
      }
    }
    return mutated ? copy : opObj;
  });
  if (liftedInlineCount > 0 && Array.isArray(recoveryNotes)) {
    recoveryNotes.push('lifted inline multi-line JSON string to @NAME payload');
  }

  const seen = new Set();
  const resolved = liftedRawOps.map((o) => resolveRefs(o, payloads, seen));

  const unused = [...payloads.keys()].filter((k) => !seen.has(k));
  if (unused.length) {
    // Auto-drop completely empty template placeholder blocks (`--baffle:1--\n--baffle:end--`)
    // that small models occasionally copy from the system prompt example on non-multiline ops!
    const nonEmptyUnused = unused.filter((k) => (payloads.get(k) || '').trim().length > 0);
    if (nonEmptyUnused.length) {
      throw new ParseError(
        `payload block(s) --baffle:${nonEmptyUnused.join('--, --baffle:')}-- are never referenced. ` +
          `Reference one with "@${nonEmptyUnused[0]}" as a field value.`,
      );
    }
    if (Array.isArray(recoveryNotes)) {
      recoveryNotes.push(`dropped empty unused payload(s) --baffle:${unused.join(', ')}--`);
    }
  }

  // Deduplicate consecutive identical read-only ops inside the same block
  const IDEMPOTENT_READ_OPS = new Set(['read', 'list', 'grep', 'glob']);
  const dedupedResolved = [];
  let dedupedOpCount = 0;
  for (const opObj of resolved) {
    const prev = dedupedResolved[dedupedResolved.length - 1];
    if (
      prev &&
      opObj &&
      IDEMPOTENT_READ_OPS.has(opObj.op) &&
      JSON.stringify(prev) === JSON.stringify(opObj)
    ) {
      dedupedOpCount++;
      continue;
    }
    dedupedResolved.push(opObj);
  }
  if (dedupedOpCount > 0 && Array.isArray(recoveryNotes)) {
    recoveryNotes.push(`deduped ${dedupedOpCount} duplicate read-only op(s)`);
  }
  return dedupedResolved;
}

const ABORTED_REPEATED_OP_LINE_RE = /^[ \t]*\/\/ \[aborted: repeated op\][ \t]*\r?$/m;

export function extractBfOps(text) {
  const { blocks, prose } = scanBlocks(text);
  const allOpBlocks = blocks.filter((b) => b.kind === 'bf_ops');
  const abortedCount = allOpBlocks.filter((b) => ABORTED_REPEATED_OP_LINE_RE.test(b.body)).length;
  const opBlocks = allOpBlocks.filter((b) => !ABORTED_REPEATED_OP_LINE_RE.test(b.body));
  const artifacts = blocks.filter((b) => b.kind === 'artifact');

  if (!opBlocks.length) {
    // Graceful multi-dialect fallback: if no `bf_ops`/`da_ops` block was emitted, check whether an
    // un-adapted open-weight or cloud checkpoint emitted native `<｜DSML｜ calls>`, `<tool_call>`, or
    // Mistral `[TOOL_CALLS]` syntax and transpile it losslessly into canonical `bf_ops` + `--baffle:N--`!
    const nativeFallback = transpileNativeToolCallsToBfOps(text);
    if (nativeFallback.transpiled) {
      const reparsed = extractBfOps(nativeFallback.text);
      if (reparsed.ops) {
        return {
          ...reparsed,
          recovered: [reparsed.recovered, `native ${nativeFallback.sourceFormat} transpiled`].filter(Boolean).join(', '),
        };
      }
    }
    return {
      ops: null,
      parseError: null,
      artifacts,
      prose,
      recovered: abortedCount > 0 ? 'aborted repeated-op block' : null,
    };
  }

  const reasons = [];
  const validBlocks = [];
  let firstErr = null;
  for (const b of opBlocks) {
    try {
      const parsedOps = parseBfOps(b.body, reasons);
      validBlocks.push({ block: b, ops: parsedOps });
    } catch (err) {
      if (!firstErr) firstErr = err;
    }
  }

  if (!validBlocks.length) {
    const cut = opBlocks.some((b) => b.unterminated);
    return {
      ops: null,
      parseError: cut
        ? 'a bf_ops block was never closed — resend the complete block.'
        : firstErr?.message || 'invalid bf_ops block',
      artifacts,
      prose,
      recovered: null,
    };
  }
  if (firstErr && validBlocks.length > 0) {
    reasons.push('discarded malformed duplicate block');
  }

  // Deduplicate identical JSON op sequences emitted twice in the same turn
  const dedupedOps = [];
  let prevJson = '';
  let dedupedBlockCount = 0;
  for (const vb of validBlocks) {
    const curJson = JSON.stringify(vb.ops);
    if (curJson === prevJson) {
      dedupedBlockCount++;
      continue;
    }
    prevJson = curJson;
    dedupedOps.push(...vb.ops);
  }
  if (dedupedBlockCount > 0) {
    reasons.push(`deduped ${dedupedBlockCount} duplicate bf_ops block(s)`);
  }

  if (abortedCount > 0) reasons.push('restarted after aborted repeated-op block');
  if (opBlocks.some((b) => b.xmlFence)) reasons.push('xml ops wrapper');
  if (opBlocks.some((b) => b.unfenced)) reasons.push('unfenced bf_ops marker');
  if (opBlocks.some((b) => b.inlineFence)) reasons.push('inline opening fence');
  if (opBlocks.some((b) => b.inlineCloseFence)) reasons.push('inline closing fence');
  if (opBlocks.some((b) => b.unterminated)) reasons.push('no closing fence');

  return {
    ops: dedupedOps,
    parseError: null,
    artifacts,
    prose,
    recovered: reasons.length ? reasons.join(', ') : null,
  };
}

/**
 * Render a normalized `ops` array into a canonical single-fence `bf_ops` / `da_ops` block,
 * lifting all multi-line strings (`\n`) and `tx.code` payloads into `--baffle:p1-- ... --baffle:end--`
 * (or `--davai:p1-- ... --davai:end--`) blocks while preserving `@vault:*` and `@sym:*` sentinels verbatim.
 */
export function renderCanonicalBfOps(ops, { dialect = 'bf_ops', prose = '' } = {}) {
  const fenceTag = dialect === 'da_ops' ? 'da_ops' : 'bf_ops';
  const payNs = dialect === 'da_ops' ? 'davai' : 'baffle';
  const payloads = [];
  let pIdx = 1;
  const LIFT_KEYS = new Set(['text', 'old', 'new', 'code', 'cmd', 'payload']);

  const maybeLift = (key, val, opName) => {
    if (typeof val !== 'string') return val;
    if (val.startsWith('@vault:') || val.startsWith('@sym:')) return val;
    if (val.includes('\n') || (opName === 'tx' && key === 'code')) {
      const id = `p${pIdx++}`;
      payloads.push({ id, body: val });
      return `@${id}`;
    }
    return val;
  };

  const canonicalOps = (Array.isArray(ops) ? ops : []).map((opObj) => {
    if (!opObj || typeof opObj !== 'object') return opObj;
    const copy = { ...opObj };
    for (const k of LIFT_KEYS) {
      if (typeof copy[k] === 'string') {
        copy[k] = maybeLift(k, copy[k], copy.op);
      }
    }
    if (Array.isArray(copy.edits)) {
      copy.edits = copy.edits.map((h) => {
        if (!h || typeof h !== 'object') return h;
        const hc = { ...h };
        if (typeof hc.old === 'string') hc.old = maybeLift('old', hc.old, copy.op);
        if (typeof hc.new === 'string') hc.new = maybeLift('new', hc.new, copy.op);
        return hc;
      });
    }
    return copy;
  });

  const openFor = (id) => [`--${payNs}`, `:${id}--`].join('');
  const closeFor = [`--${payNs}`, ':end--'].join('');
  const lines = [
    `\`\`\`${fenceTag}`,
    JSON.stringify({ ops: canonicalOps }, null, 2),
    ...payloads.flatMap((p) => [openFor(p.id), p.body, closeFor]),
    '```',
  ];
  const cleanProse = String(prose || '').trim();
  return cleanProse ? `${cleanProse}\n\n${lines.join('\n')}` : lines.join('\n');
}

const DSML_CALLS_RE = /<[｜|]DSML[｜|]\s*calls>([\s\S]*?)<\/[｜|]DSML[｜|]\s*calls>/g;
const DSML_INVOKE_RE = /<[｜|]DSML[｜|]\s*invoke\s+name="([^"]+)">([\s\S]*?)<\/[｜|]DSML[｜|]\s*invoke>/g;
const DSML_PARAM_RE =
  /<[｜|]DSML[｜|]\s*parameter\s+name="([^"]+)"(?:\s+string="(true|false)")?>([\s\S]*?)<\/[｜|]DSML[｜|]\s*parameter>/g;

/**
 * Deterministically transpile DeepSeek-V4.1 `<｜DSML｜ calls>` blocks into a canonical
 * single-fence `bf_ops` / `da_ops` turn, lifting multi-line string arguments (`> 1` line
 * or `tx.code`) into verbatim `--baffle:N--` / `--davai:N--` payload blocks!
 *
 * Useful both as a cloud-endpoint fallback when `bad_words` cannot suppress `<｜DSML｜`
 * and for native-policy distillation experiments (`--allow-dsml`).
 *
 * @param {string} rawText
 * @param {{ dialect?: 'bf_ops'|'da_ops' }} [opts]
 * @returns {{ transpiled: boolean, text: string, opsCount: number }}
 */
export function transpileDsmlToBfOps(rawText, { dialect = 'bf_ops' } = {}) {
  const src = String(rawText || '');
  if (!src.includes('DSML')) return { transpiled: false, text: src, opsCount: 0 };

  const ns = dialect === 'da_ops' ? 'davai' : 'baffle';
  const ops = [];
  const payloads = [];
  let nextPayloadId = 1;

  const liftIfMultiline = (key, val, opName) => {
    if (typeof val !== 'string') return val;
    if (val.includes('\n') || (opName === 'tx' && key === 'code')) {
      const id = String(nextPayloadId++);
      payloads.push({ id, body: val });
      return `@${id}`;
    }
    return val;
  };

  let sawCalls = false;
  const proseWithoutCalls = src.replace(DSML_CALLS_RE, (_, callsBody) => {
    sawCalls = true;
    DSML_INVOKE_RE.lastIndex = 0;
    let im;
    while ((im = DSML_INVOKE_RE.exec(callsBody)) !== null) {
      const rawName = im[1].trim();
      const opName = rawName.includes('::') ? rawName.split('::').pop() : rawName;
      const invokeBody = im[2];
      const params = {};
      DSML_PARAM_RE.lastIndex = 0;
      let pm;
      while ((pm = DSML_PARAM_RE.exec(invokeBody)) !== null) {
        const pName = pm[1].trim();
        const isStr = pm[2] !== 'false';
        const rawVal = pm[3];
        if (isStr) {
          params[pName] = rawVal;
        } else {
          try {
            params[pName] = JSON.parse(rawVal.trim());
          } catch {
            params[pName] = rawVal;
          }
        }
      }
      // Support either direct op tools (`name="read"`) or meta-envelope tool (`name="bf_ops"` with `ops: [...]`)
      if ((opName === 'bf_ops' || opName === 'da_ops') && Array.isArray(params.ops)) {
        for (const subOp of params.ops) {
          if (subOp && typeof subOp === 'object') ops.push(subOp);
        }
      } else {
        ops.push({ op: opName, ...params });
      }
    }
    return '';
  });

  if (!sawCalls || ops.length === 0) {
    return { transpiled: false, text: src, opsCount: 0 };
  }

  const liftedOps = ops.map((opObj) => {
    const out = {};
    for (const [k, v] of Object.entries(opObj)) {
      if (k === 'edits' && Array.isArray(v)) {
        out.edits = v.map((h) =>
          h && typeof h === 'object'
            ? Object.fromEntries(Object.entries(h).map(([hk, hv]) => [hk, liftIfMultiline(hk, hv, opObj.op)]))
            : h,
        );
      } else {
        out[k] = liftIfMultiline(k, v, opObj.op);
      }
    }
    return out;
  });

  const blockLines = [`\`\`\`${dialect}`, JSON.stringify({ ops: liftedOps }, null, 2)];
  for (const p of payloads) {
    blockLines.push(`--${ns}:${p.id}--`, p.body.replace(/\r?\n$/, ''), `--${ns}:end--`);
  }
  blockLines.push('```');
  const trimmedProse = proseWithoutCalls.trim();
  const combined = trimmedProse ? `${trimmedProse}\n\n${blockLines.join('\n')}` : blockLines.join('\n');
  return { transpiled: true, text: combined, opsCount: liftedOps.length };
}

const GENERIC_TOOL_CALL_TAG_RE = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi;
// Mistral Tekken v11–v15 native tool calls:
//   - v13+/v15: `[TOOL_CALLS]fnName[CALL_ID]abc123456[ARGS]{"path":"..."}` or `[TOOL_CALLS]fnName[ARGS]{...}`
//   - pre-v11 / JSON list: `[TOOL_CALLS][{"name":"read","arguments":{"path":"..."}}]`
const MISTRAL_V15_CALL_RE =
  /\[TOOL_CALLS\]\s*([A-Za-z0-9_.:-]+)(?:\s*\[CALL_ID\]\s*[A-Za-z0-9_-]+)?\s*\[ARGS\]\s*(\{[\s\S]*?\})(?=\s*(?:\[TOOL_CALLS\]|$))/g;
const MISTRAL_JSON_CALLS_RE = /\[TOOL_CALLS\]\s*(\[\s*\{[\s\S]*?\}\s*\])/g;
// Meta Muse-Glimmer / Muse-Spark ATEM XML tool calls:
//   `<atem:function_calls>\n<atem:invoke name="fn">\n<atem:parameter name="k">v</atem:parameter>\n</atem:invoke>\n</atem:function_calls>`
const ATEM_CALLS_BLOCK_RE = /<atem:function_calls>\s*([\s\S]*?)\s*<\/atem:function_calls>/gi;
const ATEM_INVOKE_RE = /<atem:invoke\s+name="([^"]+)">([\s\S]*?)<\/atem:invoke>/gi;
const ATEM_PARAM_RE = /<atem:parameter\s+name="([^"]+)">([\s\S]*?)<\/atem:parameter>/gi;
// Amazon Ergo native `<ctrl3>{"name":"...","arguments":{...}}<ctrl4>` tool calls:
const ERGO_CTRL3_CALL_RE = /<ctrl3>\s*(\{[\s\S]*?\})\s*<ctrl4>/gi;

function normalizeForeignToolOp(rawName, rawArgs) {
  const cleanName = String(rawName || '')
    .trim()
    .replace(/^functions?\./i, '')
    .split('::')
    .pop();
  let argsObj = rawArgs;
  if (typeof argsObj === 'string') {
    try {
      argsObj = JSON.parse(argsObj);
    } catch {
      return null;
    }
  }
  if (!argsObj || typeof argsObj !== 'object' || Array.isArray(argsObj)) return null;

  // Map common foreign terminal-harness aliases (`bash`/`exec_command`, `read_file`, `write_file`, `edit_file`)
  // cleanly onto canonical `bf_ops` primitives so stock open-weight models never lose points on naming!
  const low = cleanName.toLowerCase();
  if ((low === 'bf_ops' || low === 'da_ops') && Array.isArray(argsObj.ops)) {
    return argsObj.ops.filter((o) => o && typeof o === 'object');
  }
  if (
    low === 'bash' ||
    low === 'sh' ||
    low === 'shell' ||
    low === 'terminal' ||
    low === 'execute_bash' ||
    low === 'run_command' ||
    low === 'exec_command'
  ) {
    return [{ op: 'shell', cmd: argsObj.cmd ?? argsObj.command ?? '', ...(argsObj.cwd ? { cwd: argsObj.cwd } : {}) }];
  }
  if (
    low === 'python' ||
    low === 'python3' ||
    low === 'code_execution' ||
    low === 'execute_code' ||
    low === 'execute_python' ||
    low === 'run_python'
  ) {
    const pyCode = argsObj.code ?? argsObj.script;
    if (typeof pyCode === 'string' && pyCode.trim()) {
      return [
        {
          op: 'shell',
          cmd: `python3 - <<'__BAFFLE_PY__'\n${pyCode.replace(/\r?\n$/, '')}\n__BAFFLE_PY__`,
          ...(argsObj.cwd ? { cwd: argsObj.cwd } : {}),
        },
      ];
    }
    if (typeof (argsObj.cmd ?? argsObj.command) === 'string') {
      return [{ op: 'shell', cmd: argsObj.cmd ?? argsObj.command, ...(argsObj.cwd ? { cwd: argsObj.cwd } : {}) }];
    }
  }
  if (low === 'read_file' || low === 'view_file') {
    return [{ op: 'read', path: argsObj.path ?? argsObj.file_path ?? '', ...(argsObj.lines ? { lines: argsObj.lines } : {}) }];
  }
  if (low === 'write_file' || low === 'create_file') {
    return [{ op: 'write', path: argsObj.path ?? argsObj.file_path ?? '', text: argsObj.text ?? argsObj.content ?? '', overwrite: true }];
  }
  if (low === 'edit_file' || low === 'str_replace' || low === 'replace_in_file') {
    return [
      {
        op: 'replace',
        path: argsObj.path ?? argsObj.file_path ?? '',
        old: argsObj.old ?? argsObj.old_str ?? argsObj.old_string ?? '',
        new: argsObj.new ?? argsObj.new_str ?? argsObj.new_string ?? '',
      },
    ];
  }
  if (low === 'list_dir' || low === 'list_directory' || low === 'ls') {
    return [{ op: 'list', path: argsObj.path ?? '.' }];
  }
  if (low === 'grep' || low === 'search_files' || low === 'ripgrep') {
    return [
      {
        op: 'grep',
        path: argsObj.path ?? '.',
        pattern: argsObj.pattern ?? argsObj.query ?? '',
        ...(argsObj.regex !== undefined ? { regex: Boolean(argsObj.regex) } : {}),
      },
    ];
  }
  if (low === 'glob' || low === 'find_files') {
    return [{ op: 'glob', path: argsObj.path ?? '.', pattern: argsObj.pattern ?? '**/*' }];
  }
  return [{ op: cleanName, ...argsObj }];
}

/**
 * Universal native tool-call -> `bf_ops` transpiler supporting:
 *   1. DeepSeek `<｜DSML｜ calls>`
 *   2. Qwen / Hermes / vLLM unified-parser `<tool_call>...</tool_call>` (object or array of calls)
 *   3. Mistral / NemoChonk Tekken `[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}` & `[TOOL_CALLS][{...}]`
 *
 * Automatically lifts multi-line string fields and `tx.code` into verbatim `--baffle:N--` payload blocks.
 *
 * @param {string} rawText
 * @param {{ dialect?: 'bf_ops'|'da_ops' }} [opts]
 * @returns {{ transpiled: boolean, sourceFormat: string|null, text: string, opsCount: number }}
 */
export function transpileNativeToolCallsToBfOps(rawText, { dialect = 'bf_ops' } = {}) {
  const src = String(rawText || '');
  if (!src) return { transpiled: false, sourceFormat: null, text: src, opsCount: 0 };

  if (src.includes('DSML')) {
    const dsml = transpileDsmlToBfOps(src, { dialect });
    if (dsml.transpiled) return { ...dsml, sourceFormat: 'dsml' };
  }

  const collectedOps = [];
  let sourceFormat = null;
  let remainingProse = src;

  if (/<tool_call>/i.test(remainingProse)) {
    const qwenXmlFnRe = /<function=([^>\r\n]+)>([\s\S]*?)<\/function>/gi;
    const qwenXmlParamRe = /<parameter=([^>\r\n]+)>\r?\n?([\s\S]*?)\r?\n?<\/parameter>/gi;
    remainingProse = remainingProse.replace(GENERIC_TOOL_CALL_TAG_RE, (full, inner) => {
      const trimmedInner = inner.trim();
      if (trimmedInner.includes('<function=')) {
        let matchedXml = false;
        qwenXmlFnRe.lastIndex = 0;
        let fm;
        while ((fm = qwenXmlFnRe.exec(trimmedInner)) !== null) {
          const fnName = fm[1].trim();
          const fnBody = fm[2];
          const params = {};
          qwenXmlParamRe.lastIndex = 0;
          let pm;
          while ((pm = qwenXmlParamRe.exec(fnBody)) !== null) {
            const pKey = pm[1].trim();
            const rawVal = pm[2];
            const tVal = rawVal.trim();
            if (tVal === 'true') params[pKey] = true;
            else if (tVal === 'false') params[pKey] = false;
            else if (tVal === 'null') params[pKey] = null;
            else if (/^-?\d+(?:\.\d+)?$/.test(tVal)) params[pKey] = Number(tVal);
            else if ((tVal.startsWith('[') && tVal.endsWith(']')) || (tVal.startsWith('{') && tVal.endsWith('}'))) {
              try {
                params[pKey] = JSON.parse(tVal);
              } catch {
                params[pKey] = rawVal;
              }
            } else {
              params[pKey] = rawVal;
            }
          }
          const mapped = normalizeForeignToolOp(fnName, params);
          if (mapped && mapped.length) {
            collectedOps.push(...mapped);
            matchedXml = true;
          }
        }
        if (matchedXml) {
          sourceFormat = 'qwen4_xml_tool_call';
          return '';
        }
      }
      try {
        const parsed = JSON.parse(trimmedInner);
        const items = Array.isArray(parsed) ? parsed : [parsed];
        let matchedAny = false;
        for (const it of items) {
          if (!it || typeof it !== 'object') continue;
          const fn = it.function && typeof it.function === 'object' ? it.function : it;
          const name = fn.name || it.op;
          const args = fn.arguments !== undefined ? fn.arguments : it.parameters !== undefined ? it.parameters : it;
          if (!name) continue;
          const mapped = normalizeForeignToolOp(name, args);
          if (mapped && mapped.length) {
            collectedOps.push(...mapped);
            matchedAny = true;
          }
        }
        if (matchedAny) {
          sourceFormat = 'tool_call';
          return '';
        }
      } catch {
        /* leave untouched if not valid JSON tool_call */
      }
      return full;
    });
  }

  if (remainingProse.includes('[TOOL_CALLS]')) {
    remainingProse = remainingProse.replace(MISTRAL_V15_CALL_RE, (full, fnName, jsonArgs) => {
      const mapped = normalizeForeignToolOp(fnName, jsonArgs);
      if (mapped && mapped.length) {
        collectedOps.push(...mapped);
        sourceFormat = 'mistral_tool_calls';
        return '';
      }
      return full;
    });
    if (!collectedOps.length) {
      remainingProse = remainingProse.replace(MISTRAL_JSON_CALLS_RE, (full, jsonArr) => {
        try {
          const arr = JSON.parse(jsonArr);
          if (Array.isArray(arr)) {
            let ok = false;
            for (const it of arr) {
              const fn = it?.function || it;
              const mapped = fn?.name ? normalizeForeignToolOp(fn.name, fn.arguments ?? {}) : null;
              if (mapped && mapped.length) {
                collectedOps.push(...mapped);
                ok = true;
              }
            }
            if (ok) {
              sourceFormat = 'mistral_tool_calls';
              return '';
            }
          }
        } catch {
          /* ignore */
        }
        return full;
      });
    }
  }

  if (/<atem:(?:function_calls|invoke)\b/i.test(remainingProse)) {
    const parseAtemInvokes = (blob) => {
      let matched = false;
      ATEM_INVOKE_RE.lastIndex = 0;
      let im;
      while ((im = ATEM_INVOKE_RE.exec(blob)) !== null) {
        const fnName = im[1].trim();
        const invokeBody = im[2];
        const params = {};
        ATEM_PARAM_RE.lastIndex = 0;
        let pm;
        while ((pm = ATEM_PARAM_RE.exec(invokeBody)) !== null) {
          const pName = pm[1].trim();
          const rawVal = pm[2];
          const trimmed = rawVal.trim();
          if (trimmed === 'true') params[pName] = true;
          else if (trimmed === 'false') params[pName] = false;
          else if (trimmed === 'null') params[pName] = null;
          else if (/^-?\d+(?:\.\d+)?$/.test(trimmed)) params[pName] = Number(trimmed);
          else if ((trimmed.startsWith('[') && trimmed.endsWith(']')) || (trimmed.startsWith('{') && trimmed.endsWith('}'))) {
            try {
              params[pName] = JSON.parse(trimmed);
            } catch {
              params[pName] = rawVal;
            }
          } else {
            params[pName] = rawVal;
          }
        }
        const mapped = normalizeForeignToolOp(fnName, params);
        if (mapped && mapped.length) {
          collectedOps.push(...mapped);
          matched = true;
        }
      }
      return matched;
    };

    if (/<atem:function_calls>/i.test(remainingProse)) {
      remainingProse = remainingProse.replace(ATEM_CALLS_BLOCK_RE, (full, inner) => {
        if (parseAtemInvokes(inner)) {
          sourceFormat = 'muse_atem';
          return '';
        }
        return full;
      });
    } else if (parseAtemInvokes(remainingProse)) {
      sourceFormat = 'muse_atem';
      remainingProse = remainingProse.replace(ATEM_INVOKE_RE, '');
    }
  }

  if (remainingProse.includes('<ctrl3>')) {
    remainingProse = remainingProse.replace(ERGO_CTRL3_CALL_RE, (full, jsonObj) => {
      try {
        const parsed = JSON.parse(jsonObj);
        const mapped = parsed?.name ? normalizeForeignToolOp(parsed.name, parsed.arguments ?? {}) : null;
        if (mapped && mapped.length) {
          collectedOps.push(...mapped);
          sourceFormat = 'ergo_ctrl3';
          return '';
        }
      } catch {
        /* ignore */
      }
      return full;
    });
  }

  if (!collectedOps.length) {
    return { transpiled: false, sourceFormat: null, text: src, opsCount: 0 };
  }

  const ns = dialect === 'da_ops' ? 'davai' : 'baffle';
  const payloads = [];
  let nextId = 1;
  const lift = (key, val, opName) => {
    if (typeof val !== 'string') return val;
    if (val.includes('\n') || (opName === 'tx' && key === 'code')) {
      const id = String(nextId++);
      payloads.push({ id, body: val });
      return `@${id}`;
    }
    return val;
  };

  const liftedOps = collectedOps.map((opObj) => {
    const out = {};
    for (const [k, v] of Object.entries(opObj)) {
      if (k === 'edits' && Array.isArray(v)) {
        out.edits = v.map((h) =>
          h && typeof h === 'object'
            ? Object.fromEntries(Object.entries(h).map(([hk, hv]) => [hk, lift(hk, hv, opObj.op)]))
            : h,
        );
      } else {
        out[k] = lift(k, v, opObj.op);
      }
    }
    return out;
  });

  const lines = [`\`\`\`${dialect}`, JSON.stringify({ ops: liftedOps }, null, 2)];
  for (const p of payloads) {
    // Preserve `p.body` verbatim (including any trailing `\n`!) so `content.join('\n')` in `parseBfOps`
    // round-trips `"return 0\n"` 100% byte-for-byte without dropping trailing newlines!
    lines.push(`--${ns}:${p.id}--`, p.body, `--${ns}:end--`);
  }
  lines.push('```');
  const prose = remainingProse.trim();
  return {
    transpiled: true,
    sourceFormat,
    text: prose ? `${prose}\n\n${lines.join('\n')}` : lines.join('\n'),
    opsCount: liftedOps.length,
  };
}

/**
 * Strip `bf_ops` / `da_ops` blocks and out-of-band `--baffle:ID-- ... --baffle:end--` payloads
 * for TUI `<Static>` scrollback and Web GUI display while preserving normal markdown prose and
 * non-ops fenced code artifacts (` ```js ... ``` `).
 *
 * Unlike a non-greedy `/```bf_ops[\s\S]*?```/` regex, this tracks active `--baffle:ID--` payload
 * state identically to `scanBlocks()`, so literal `` ``` `` fences inside test/template payloads
 * never terminate stripping early and dump raw 20 KB code payloads into terminal scrollback.
 *
 * @param {string} text
 * @returns {string}
 */
export function stripBfOpsForDisplay(text) {
  const lines = String(text || '').split('\n');
  const kept = [];
  let i = 0;

  while (i < lines.length) {
    let m = lines[i].match(FENCE);
    if (!m) {
      const inline = lines[i].match(INLINE_BF_OPS_FENCE);
      if (inline) {
        kept.push(inline[1]);
        m = [lines[i], '', inline[2], inline[3]];
      } else if (XML_OPS_OPEN.test(lines[i])) {
        const xmlTag = lines[i].match(XML_OPS_OPEN)[1].toLowerCase();
        const xmlClose = new RegExp(`^[ \\t]*<\\/${xmlTag}>[ \\t]*\\r?$`, 'i');
        i++;
        let activePayloadNs = null;
        while (i < lines.length) {
          const cur = lines[i];
          if (!activePayloadNs) {
            const om = cur.match(PAYLOAD_OPEN) || cur.match(PAYLOAD_OPEN_RELAXED);
            if (om && om[2].toLowerCase() !== 'end') activePayloadNs = om[1] || 'any';
          } else if (payloadCloseFor(activePayloadNs === 'any' ? '' : activePayloadNs).test(cur)) {
            activePayloadNs = null;
          }
          if (!activePayloadNs && xmlClose.test(cur)) {
            i++;
            break;
          }
          i++;
        }
        continue;
      } else if (PAYLOAD_OPEN.test(lines[i])) {
        const ns = lines[i].match(PAYLOAD_OPEN)[1];
        const closeRe = payloadCloseFor(ns);
        i++;
        while (i < lines.length) {
          if (closeRe.test(lines[i])) {
            i++;
            break;
          }
          i++;
        }
        continue;
      } else {
        kept.push(lines[i]);
        i++;
        continue;
      }
    }

    const [, indent, fence, lang] = m;
    const closer = new RegExp(`^[ \\t]*${fence[0]}{${fence.length},}[ \\t]*$`);
    const inlineOpsCloser = new RegExp(`^[ \\t]*(${fence[0]}{${fence.length},})[ \\t]*(\\S.*)$`);
    const lowerLang = lang.toLowerCase();
    const isOps = lowerLang === 'bf_ops' || lowerLang === 'da_ops';

    if (!isOps) {
      kept.push(lines[i]);
      i++;
      while (i < lines.length) {
        kept.push(lines[i]);
        if (closer.test(lines[i])) {
          i++;
          break;
        }
        i++;
      }
      continue;
    }

    i++;
    let activePayloadNs = null;
    const body = [];
    while (i < lines.length) {
      const line = lines[i].startsWith(indent) ? lines[i].slice(indent.length) : lines[i];
      if (!activePayloadNs) {
        const om = line.match(PAYLOAD_OPEN) || line.match(PAYLOAD_OPEN_RELAXED);
        if (om && om[2].toLowerCase() !== 'end') activePayloadNs = om[1] || 'any';
      } else if (payloadCloseFor(activePayloadNs === 'any' ? '' : activePayloadNs).test(line)) {
        activePayloadNs = null;
      }
      if (closer.test(lines[i])) {
        if (!activePayloadNs || i === lines.length - 1) {
          i++;
          break;
        }
      }
      if (!activePayloadNs && body.length > 0) {
        const inlineClose = lines[i].match(inlineOpsCloser);
        if (inlineClose) {
          const prevTrim = body[body.length - 1].trim();
          if (PAYLOAD_CLOSE.test(prevTrim) || prevTrim.endsWith('}') || prevTrim.endsWith(']')) {
            lines[i] = inlineClose[2];
            break;
          }
        }
      }
      body.push(line);
      i++;
    }
  }

  return kept.join('\n').trim();
}