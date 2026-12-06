#!/usr/bin/env node
// 本文（contents/<lang>/*.md）の書式を検査する。依存パッケージなし（Node.js 22+）。
//
//   - ファイル名が「2 桁の数字-英小文字の slug.md」になっているか（例: 01-introduction.md）
//   - 本文に H1（# 見出し）がちょうど 1 つあるか（サイトの章タイトルになる）
//   - 相対リンク・画像の参照先が存在するか
//   - 脚注 [^key] の参照と定義が対応しているか（書式そのものは検査しない。docs/citations.md 参照）
//
// 使い方: node scripts/check-contents.mjs [repoRoot]
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const FILE_NAME = /^\d{2}-[a-z0-9]+(?:-[a-z0-9]+)*\.md$/;

/**
 * 脚注の参照と定義の対応を調べ、問題の一覧を返す。
 * 定義: 行頭の `[^key]:`。参照: それ以外の `[^key]`。
 */
export function checkFootnotes(markdown) {
  const problems = [];
  const defined = new Map();
  for (const [, key] of markdown.matchAll(/^ {0,3}\[\^([^\]\s]+)\]:/gm)) {
    defined.set(key, (defined.get(key) ?? 0) + 1);
  }
  const referenced = new Set();
  for (const [, key] of markdown.matchAll(/\[\^([^\]\s]+)\](?!:)/g)) referenced.add(key);

  for (const [key, count] of defined) {
    if (count > 1) problems.push(`footnote defined more than once: [^${key}]`);
    if (!referenced.has(key)) problems.push(`footnote defined but never referenced: [^${key}]`);
  }
  for (const key of referenced) {
    if (!defined.has(key)) problems.push(`footnote referenced but not defined: [^${key}]`);
  }
  return problems;
}

/** コードブロック・インラインコード・HTML コメントを除いた本文 */
function stripCode(markdown) {
  return markdown
    .replace(/^(```|~~~)[\s\S]*?^\1/gm, '')
    .replace(/`[^`\n]*`/g, '')
    .replace(/<!--[\s\S]*?-->/g, '');
}

/** 1 ファイル分の検査。問題の一覧（文字列）を返す */
export function checkFile(filePath) {
  const problems = [];
  const name = path.basename(filePath);
  const text = stripCode(readFileSync(filePath, 'utf8'));

  if (!FILE_NAME.test(name)) {
    problems.push(`file name should look like "01-introduction.md"`);
  }

  const h1 = text.match(/^#\s+\S.*$/gm) ?? [];
  if (h1.length !== 1) problems.push(`expected exactly one H1 heading, found ${h1.length}`);

  for (const [, url] of text.matchAll(/!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+"[^"]*")?\s*\)/g)) {
    if (/^[a-z][a-z0-9+.-]*:|^\/\/|^#/i.test(url)) continue;
    const target = path.resolve(path.dirname(filePath), decodeURI(url.split('#')[0]));
    if (!existsSync(target)) problems.push(`broken relative link: ${url}`);
  }

  problems.push(...checkFootnotes(text));
  return problems;
}

/** リポジトリ全体の検査。{ file, problems }[] を返す */
export function checkContents(repoRoot) {
  const contentsDir = path.join(repoRoot, 'contents');

  const results = [];
  for (const lang of readdirSync(contentsDir)) {
    const langDir = path.join(contentsDir, lang);
    if (!statSync(langDir).isDirectory()) continue;
    for (const name of readdirSync(langDir).filter((n) => n.endsWith('.md')).sort()) {
      const file = path.join(langDir, name);
      results.push({ file: path.relative(repoRoot, file), problems: checkFile(file) });
    }
  }
  return results;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  const root = path.resolve(process.argv[2] ?? path.join(path.dirname(fileURLToPath(import.meta.url)), '..'));
  const results = checkContents(root);
  let count = 0;
  for (const { file, problems } of results) {
    for (const problem of problems) {
      count++;
      console.error(`${file}: ${problem}`);
    }
  }
  if (count > 0) {
    console.error(`\n${count} problem(s) found.`);
    process.exit(1);
  }
  console.log(`✓ ${results.length} file(s) checked, no problems.`);
}
