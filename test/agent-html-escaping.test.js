import { describe, it } from 'vitest';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const HTML = fs.readFileSync(path.join(HERE, '..', 'agent.html'), 'utf8');

function extractScript(html) {
  const m = /<script>([\s\S]*?)<\/script>/.exec(html);
  assert.ok(m, 'agent.html must contain a <script> block');
  return m[1];
}

function extractConstArrow(src, name) {
  const line = src.split('\n').find((l) => l.trimStart().startsWith(`const ${name} =`));
  assert.ok(line, `${name} definition not found`);
  const expr = line.trim().replace(/^const \w+ = /, '').replace(/;$/, '');
  return new Function(`return (${expr});`)();
}

function extractFunction(src, name) {
  const start = src.indexOf(`function ${name}(`);
  assert.notEqual(start, -1, `${name} not found`);
  let depth = 0;
  let i = src.indexOf('{', start);
  for (; i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}') {
      depth--;
      if (depth === 0) { i++; break; }
    }
  }
  return src.slice(start, i);
}

const script = extractScript(HTML);
const escHtml = extractConstArrow(script, 'escHtml');
const { highlightSentinelsHtml, formatRichText } = new Function(
  'escHtml',
  `${extractFunction(script, 'highlightSentinelsHtml')}\n` +
    `${extractFunction(script, 'formatRichText')}\n` +
    'return { highlightSentinelsHtml, formatRichText };',
)(escHtml);

describe('agent.html escHtml hardening', () => {
  it('escapes all five HTML-significant characters', () => {
    assert.equal(escHtml(`&<>"'`), '&amp;&lt;&gt;&quot;&#39;');
  });

  it('escapes quotes so attribute breakout is impossible', () => {
    assert.equal(escHtml('x" onmouseover="alert(1)'), 'x&quot; onmouseover=&quot;alert(1)');
    assert.equal(escHtml(`' ); alert(1); //`), '&#39; ); alert(1); //');
  });

  it('is single-pass: pre-escaped entities are not double-decoded', () => {
    assert.equal(escHtml('&lt;'), '&amp;lt;');
  });

  it('coerces null/undefined/numbers', () => {
    assert.equal(escHtml(null), '');
    assert.equal(escHtml(undefined), '');
    assert.equal(escHtml(42), '42');
  });

  it('neutralizes script/img payloads in text context', () => {
    const out = escHtml('<script>alert(1)</script><img src=x onerror=alert(2)>');
    assert.ok(!out.includes('<script>'));
    assert.ok(!out.includes('<img'));
    assert.ok(out.includes('&lt;script&gt;'));
  });
});

describe('agent.html formatRichText', () => {
  it('escapes raw HTML before markdown transforms', () => {
    const out = formatRichText('<img src=x onerror=alert(1)>');
    assert.ok(!out.includes('<img'));
    assert.ok(out.includes('&lt;img'));
  });

  it('renders inline code and bold from escaped text', () => {
    assert.equal(formatRichText('use `bf_ops` and **bold**'), 'use <code>bf_ops</code> and <strong>bold</strong>');
  });

  it('escapes fenced code block contents', () => {
    const out = formatRichText('```js\nconst x = "<b>";\n```');
    assert.ok(out.includes('&lt;b&gt;'));
    assert.ok(!out.includes('<b>'));
  });

  it('strips bf_ops / da_ops fenced blocks', () => {
    assert.equal(formatRichText('```bf_ops\n{"ops":[]}\n```'), '');
    assert.equal(formatRichText('```da_ops\n{"ops":[]}\n```'), '');
  });

  it('highlights sentinels without unescaping', () => {
    const vault = '@' + 'vault:password';
    const sym = '@' + 'sym:PERSON_01';
    const out = formatRichText(`see ${vault} and ${sym}`);
    assert.ok(out.includes(`<span class="sentinel-vault">${vault}</span>`));
    assert.ok(out.includes(`<span class="sentinel-sym">${sym}</span>`));
  });

  it('converts newlines to <br/>', () => {
    assert.equal(formatRichText('a\nb'), 'a<br/>b');
  });
});

describe('agent.html inline-handler elimination', () => {
  it('has no template interpolation inside inline event-handler attributes', () => {
    const handlers = [...HTML.matchAll(/on\w+="([^"]*)"/g)].map((m) => m[1]);
    assert.ok(handlers.length > 0, 'expected at least the static __specPreset handlers');
    for (const h of handlers) {
      assert.ok(!h.includes('${'), `inline handler interpolates data: ${h}`);
    }
  });

  it('never passes escHtml output into a JS string literal in an inline handler', () => {
    assert.ok(!/onclick="[^"]*escHtml\(/.test(HTML));
  });

  it('renders approvals / ctx rows / artifacts via data-* attributes', () => {
    assert.ok(HTML.includes('data-approve="1"'));
    assert.ok(HTML.includes('data-ctx-act="pin"'));
    assert.ok(HTML.includes('data-art-act="save"'));
    assert.ok(HTML.includes('data-path="${escHtml(a.suggestedPath)}"'));
  });

  it('delegates clicks on the three server-rendered mounts', () => {
    assert.ok(HTML.includes(`$('approvals-mount')?.addEventListener('click'`));
    assert.ok(HTML.includes(`$('ctx-rows')?.addEventListener('click'`));
    assert.ok(HTML.includes(`$('artifacts-list')?.addEventListener('click'`));
  });
});