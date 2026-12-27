/**
 * `bf_ops` / payload-block parser unit suite (`src/harness/parser.js`).
 *
 * Note: sentinel literals are assembled at runtime (`SYM` / `VAULT`) so that this file can be
 * written by the harness without tripping post-policy sentinel hydration.
 */
import { describe, it, expect } from 'vitest';
import { scanBlocks, parseBfOps, extractBfOps, ParseError } from '../src/harness/parser.js';

const AT = '@';
const SYM = `${AT}sym:`;
const VAULT = `${AT}vault:`;
const TICK = '`'.repeat(3);

const fence = (lang, body) => [`${TICK}${lang}`, body, TICK].join('\n');
const payload = (id, body) => [`--baffle:${id}--`, body, '--baffle:end--'].join('\n');
const bodyOf = (fenced) => fenced.split('\n').slice(1, -1).join('\n');

describe('parser: fence scanning', () => {
  it('separates prose from a bf_ops block', () => {
    const { blocks, prose } = scanBlocks(`Reading files now.\n${fence('bf_ops', '{"ops":[]}')}\nDone.`);
    expect(blocks).toHaveLength(1);
    expect(blocks[0].kind).toBe('bf_ops');
    expect(prose).toContain('Reading files now.');
    expect(prose).toContain('Done.');
  });

  it('treats non-ops fences as artifacts', () => {
    const { blocks } = scanBlocks(fence('js', 'console.log(1)'));
    expect(blocks[0].kind).toBe('artifact');
    expect(blocks[0].body).toBe('console.log(1)');
  });

  it('accepts the da_ops compatibility alias', () => {
    const res = extractBfOps(fence('da_ops', '{"ops":[{"op":"list","path":"."}]}'));
    expect(res.parseError).toBeNull();
    expect(res.ops[0].op).toBe('list');
  });

  it('returns null ops when there is no block at all', () => {
    const res = extractBfOps('just prose, no ops');
    expect(res.ops).toBeNull();
    expect(res.parseError).toBeNull();
  });
});

describe('parser: out-of-band payloads', () => {
  it('resolves "@name" references to the payload body verbatim', () => {
    const body = [
      '{"ops":[{"op":"write","path":"a.txt","text":"@p1"}]}',
      payload('p1', 'line one\nline two'),
    ].join('\n');
    const ops = parseBfOps(bodyOf(fence('bf_ops', body)));
    expect(ops[0].text).toBe('line one\nline two');
  });

  it('rejects an op referencing a payload that is not present', () => {
    const res = extractBfOps(fence('bf_ops', '{"ops":[{"op":"write","path":"a.txt","text":"@missing"}]}'));
    expect(res.ops).toBeNull();
    expect(res.parseError).toMatch(/no --baffle:missing--/);
  });

  it('rejects unreferenced payload blocks', () => {
    const body = ['{"ops":[{"op":"read","path":"a.js"}]}', payload('p1', 'orphan')].join('\n');
    const res = extractBfOps(fence('bf_ops', body));
    expect(res.ops).toBeNull();
    expect(res.parseError).toMatch(/never referenced/);
  });

  it('never treats sentinels as payload references', () => {
    const text = `${VAULT}sip/password pass=${SYM}ACCT_01`;
    const res = extractBfOps(fence('bf_ops', `{"ops":[{"op":"write","path":"k.env","text":"${text}"}]}`));
    expect(res.parseError).toBeNull();
    expect(res.ops[0].text).toBe(text);
  });

  it('leaves sentinels inside payload bodies untouched', () => {
    const inside = `user=${SYM}PERSON_01`;
    const body = ['{"ops":[{"op":"write","path":"a.txt","text":"@p1"}]}', payload('p1', inside)].join('\n');
    const res = extractBfOps(fence('bf_ops', body));
    expect(res.ops[0].text).toBe(inside);
  });
});

describe('parser: malformed model output', () => {
  it('flags an invalid JSON envelope', () => {
    const res = extractBfOps(fence('bf_ops', 'this is not json'));
    expect(res.ops).toBeNull();
    expect(res.parseError).toMatch(/not valid JSON/);
  });

  it('rejects an envelope with no operations', () => {
    expect(() => parseBfOps('{"ops":[]}')).toThrow(ParseError);
  });

  it('auto-heals a payload truncated at the end of the block', () => {
    const body = ['{"ops":[{"op":"write","path":"a.txt","text":"@p1"}]}', '--baffle:p1--', 'half typed'].join('\n');
    const res = extractBfOps(fence('bf_ops', body));
    expect(res.parseError).toBeNull();
    expect(res.ops[0].text).toBe('half typed');
    expect(res.recovered).toMatch(/auto-closed/);
  });

  it('keeps parseable ops when the closing fence is missing', () => {
    const res = extractBfOps(`${TICK}bf_ops\n{"ops":[{"op":"read","path":"a.js"}]}`);
    expect(res.parseError).toBeNull();
    expect(res.ops).toHaveLength(1);
    expect(res.recovered).toMatch(/no closing fence/);
  });

  it('deduplicates an identical block emitted twice', () => {
    const block = fence('bf_ops', '{"ops":[{"op":"read","path":"a.js"}]}');
    const res = extractBfOps(`${block}\n${block}`);
    expect(res.ops).toHaveLength(1);
  });

  it('recovers unfenced Inkling-2-Mini bf_ops blocks and drops empty template payload blocks', () => {
    // Exact Turn-1 pattern from live Inkling-2-Mini transcript:
    //   prose ending in `.bf_ops` without ``` fences + empty `--baffle:1--\n--baffle:end--` + duplicate block
    const rawTurn1 = [
      "I'll scan the baffle project.bf_ops",
      '{"ops": [',
      '  {"op": "list", "path": "baffle", "max": 50}',
      ']}',
      '--baffle:1--',
      '--baffle:end--',
      '--baffle:2--',
      '--baffle:end--',
      "I'll keep it simple—list the directory.bf_ops",
      '{"ops": [',
      '  {"op": "list", "path": "baffle", "max": 50}',
      ']}',
    ].join('\n');

    const res = extractBfOps(rawTurn1);
    expect(res.parseError).toBeNull();
    expect(res.ops).toEqual([{ op: 'list', path: 'baffle', max: 50 }]);
    expect(res.recovered).toContain('unfenced bf_ops marker');
    expect(res.recovered).toContain('dropped empty unused payload');
  });

  it('recovers XML-wrapped <da_ops>...</da_ops> and <bf_ops>...</bf_ops> blocks without false-matching inline prose', () => {
    const xmlTurn = [
      'Checking callers of `<da_ops>` now.',
      '',
      '<da_ops>',
      '{"ops": [',
      '  {"op": "read", "path": "src/totp.js", "lines": [1, 9]},',
      '  {"op": "write", "path": "src/note.txt", "text": "@1"}',
      ']}',
      '--davai:1--',
      'line 1',
      '</da_ops> inside payload stays literal',
      '--davai:end--',
      '</da_ops>',
    ].join('\n');

    const res = extractBfOps(xmlTurn);
    expect(res.parseError).toBeNull();
    expect(res.recovered).toContain('xml ops wrapper');
    expect(res.ops).toEqual([
      { op: 'read', path: 'src/totp.js', lines: [1, 9] },
      { op: 'write', path: 'src/note.txt', text: 'line 1\n</da_ops> inside payload stays literal' },
    ]);
  });

  it('does not self-abort a valid bf_ops block whose payload quotes the repeated-op sentinel string', () => {
    const sentinel = '// [aborted:' + ' repeated op]';
    const turnWithQuotedSentinel = [
      fence(
        'bf_ops',
        [
          '{"ops":[{"op":"replace","path":"test/vllm-parity.test.js","old":"@1","new":"@2"}]}',
          payload('1', 'const has = src.exists();'),
          payload('2', `const has = src.includes('${sentinel}');`),
        ].join('\n'),
      ),
    ].join('\n');

    const parsed = extractBfOps(turnWithQuotedSentinel);
    expect(parsed.parseError).toBeNull();
    expect(parsed.recovered).toBeNull();
    expect(parsed.ops).toEqual([
      {
        op: 'replace',
        path: 'test/vllm-parity.test.js',
        old: 'const has = src.exists();',
        new: `const has = src.includes('${sentinel}');`,
      },
    ]);

    // A genuine standalone sentinel line still marks the broken block as aborted
    const genuineAbort = [
      `${TICK}bf_ops`,
      '{"ops":[{"op":"read","path":"a.js"},',
      sentinel,
      TICK,
      fence('bf_ops', '{"ops":[{"op":"read","path":"b.js"}]}'),
    ].join('\n');
    const rescued = extractBfOps(genuineAbort);
    expect(rescued.parseError).toBeNull();
    expect(rescued.ops).toEqual([{ op: 'read', path: 'b.js' }]);
    expect(rescued.recovered).toContain('restarted after aborted repeated-op block');
  });
});