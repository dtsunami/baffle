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
    while (i < lines.length) {
      if (closeRe.test(lines[i])) {
        closed = true;
        i++;
        break;
      }
      content.push(lines[i]);
      i++;
    }
    if (!closed) {
      // Auto-heal benign small-model truncation when `--baffle:ID--` is the final payload right before fence close!
      if (content.length > 0 && i >= lines.length) {
        payloads.set(id, content.join('\n'));
        return {
          envelope: envelope.join('\n').trim(),
          payloads,
          autoClosedPayload: id,
          relaxedDelimiterUsed,
        };
      }
      const nsLabel = ns || 'baffle';
      throw new ParseError(`payload block --${nsLabel}:${id}-- is never closed with --${nsLabel}:end--`);
    }
    payloads.set(id, content.join('\n'));
  }

  return {
    envelope: envelope.join('\n').trim(),
    payloads,
    autoClosedPayload: null,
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

  const seen = new Set();
  const resolved = rawOps.map((o) => resolveRefs(o, payloads, seen));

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

export function extractBfOps(text) {
  const { blocks, prose } = scanBlocks(text);
  const allOpBlocks = blocks.filter((b) => b.kind === 'bf_ops');
  const abortedCount = allOpBlocks.filter((b) => b.body.includes('// [aborted: repeated op]')).length;
  const opBlocks = allOpBlocks.filter((b) => !b.body.includes('// [aborted: repeated op]'));
  const artifacts = blocks.filter((b) => b.kind === 'artifact');

  if (!opBlocks.length) {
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