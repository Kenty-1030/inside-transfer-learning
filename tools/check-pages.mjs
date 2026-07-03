// tools/check-pages.mjs — 全ページの静的健全性チェック。`node tools/check-pages.mjs` で実行（CIでも走る）。
//
// 対象: index.html / viz/*.html
//   ① リンク切れ — href / src が指すローカルファイルが実在するか
//   ② インライン <script> のJS構文 — node --check で構文エラーを検出
// 依存パッケージなし・Node標準のみ。
import { readFileSync, readdirSync, existsSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { join, dirname, resolve } from 'node:path';
import { tmpdir } from 'node:os';

const root = resolve(dirname(new URL(import.meta.url).pathname), '..');
const pages = [
  'index.html',
  ...readdirSync(join(root, 'viz')).filter(f => f.endsWith('.html')).map(f => 'viz/' + f),
];

let fails = 0;
const fail = msg => { console.log('  FAIL ' + msg); fails++; };

console.log('① リンク切れチェック（href / src のローカル参照）');
for (const page of pages) {
  const html = readFileSync(join(root, page), 'utf8');
  const dir = dirname(join(root, page));
  for (const m of html.matchAll(/(?:href|src)="([^"]+)"/g)) {
    const url = m[1];
    if (/^(https?:|#|data:|mailto:|javascript:)/.test(url)) continue;
    const clean = url.split(/[?#]/)[0];
    if (!existsSync(resolve(dir, clean))) fail(`${page} → ${url} が存在しない`);
  }
}

console.log('② インライン <script> のJS構文チェック（node --check）');
const tmp = mkdtempSync(join(tmpdir(), 'inside-cnn-'));
try {
  for (const page of pages) {
    const html = readFileSync(join(root, page), 'utf8');
    let i = 0;
    for (const m of html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g)) {
      const code = m[1].trim();
      if (!code) continue;
      const f = join(tmp, `s${i++}.mjs`);
      writeFileSync(f, code);
      const r = spawnSync(process.execPath, ['--check', f], { encoding: 'utf8' });
      if (r.status !== 0) fail(`${page} のインラインscript #${i}: ${r.stderr.split('\n')[0]}`);
    }
  }
} finally {
  rmSync(tmp, { recursive: true, force: true });
}

console.log(fails === 0
  ? `OK — 全 ${pages.length} ページ、リンク切れ・構文エラーなし`
  : `NG — ${fails} 件の問題`);
process.exit(fails === 0 ? 0 : 1);
