import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { after, describe, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { checkContents, checkFootnotes } from '../scripts/check-contents.mjs';

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

describe('repository contents', () => {
  test('all chapters pass the content checks', () => {
    const results = checkContents(repoRoot);
    assert.ok(results.length > 0, 'no chapters found under contents/');
    const problems = results.flatMap(({ file, problems }) => problems.map((p) => `${file}: ${p}`));
    assert.deepEqual(problems, []);
  });
});

describe('checker', () => {
  const dir = mkdtempSync(path.join(tmpdir(), 'ai-check-'));
  after(() => rmSync(dir, { recursive: true, force: true }));

  const setup = (files) => {
    rmSync(path.join(dir, 'contents'), { recursive: true, force: true });
    for (const [rel, text] of Object.entries(files)) {
      mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true });
      writeFileSync(path.join(dir, rel), text);
    }
    return checkContents(dir).flatMap(({ problems }) => problems);
  };

  test('matches footnote references with definitions', () => {
    assert.deepEqual(checkFootnotes('a[^x] b[^x]\n\n[^x]: Source.\n'), []);
    assert.deepEqual(checkFootnotes('a[^missing]\n'), [
      'footnote referenced but not defined: [^missing]',
    ]);
    assert.deepEqual(checkFootnotes('a\n\n[^unused]: Source.\n'), [
      'footnote defined but never referenced: [^unused]',
    ]);
    assert.deepEqual(checkFootnotes('a[^d]\n\n[^d]: One.\n[^d]: Two.\n'), [
      'footnote defined more than once: [^d]',
    ]);
  });

  test('accepts a well-formed chapter', () => {
    const problems = setup({
      'contents/ja/00-a.md': '# A\n\nSee [next](./01-b.md).[^doe2024]\n\n[^doe2024]: Doe, *Book* (2024).\n',
      'contents/ja/01-b.md': '# B\n\n```\n# not a heading [^in-code]\n```\n',
    });
    assert.deepEqual(problems, []);
  });

  test('reports naming, heading, link and citation problems', () => {
    const problems = setup({
      'contents/ja/Intro.md': 'no heading [x](./missing.md) [^nobody2024]\n',
    });
    assert.equal(problems.length, 4);
  });
});
