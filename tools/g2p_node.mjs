// Run the *same* G2pCore.ets the phone compiles (copied to G2pCore.ts) on Node,
// and compare it token-by-token with the Python reference implementation.
//
//   node g2p_node.mjs <corpus.json> <rawfile/g2p dir> <out.json>
import fs from 'node:fs';
import path from 'node:path';
import { buildTables, phonemesFor, idsFor, durVector } from './G2pCore.ts';

const corpusPath = process.argv[2];
const tableDir = process.argv[3];
const outPath = process.argv[4];
const rd = (n) => fs.readFileSync(path.join(tableDir, n), 'utf8');
const t0 = Date.now();
const tables = buildTables(
  rd('symbols.json'), rd('zh_char.json'), rd('zh_phrase.json'),
  rd('zh_jieba.json'), rd('ja_kana.json'), rd('dur_zh.json'), rd('dur_ja.json'));
const loadMs = Date.now() - t0;
const corpus = JSON.parse(fs.readFileSync(corpusPath, 'utf8'));

const out = { loadMs, lines: [], stats: {} };
const sums = {};
for (const c of corpus) {
  const ph = phonemesFor(c.text, c.lang, tables);
  const ids = idsFor(c.text, c.lang, tables);
  const dur = durVector(ids, c.lang === 'zh' ? tables.durZh : tables.durJa, tables, 1.0);
  let durSum = 0;
  for (let i = 0; i < Math.min(ids.length, dur.length); i++) durSum += dur[i];
  const same = ph === c.ref;
  const sameIds = JSON.stringify(ids) === JSON.stringify(c.ref_ids);
  let mis = 0;
  if (!same) {
    // character-level diff count (same definition as the Python report)
    const a = ph, b = c.ref;
    const n = Math.max(a.length, b.length);
    for (let i = 0; i < n; i++) if (a[i] !== b[i]) mis++;
  }
  out.lines.push({ line: c.line, lang: c.lang, text: c.text, phonemes: ph, ids: ids,
    ref: c.ref, refIds: c.ref_ids, same, sameIds, mis, durSum: Math.round(durSum * 10) / 10 });
  const k = c.lang;
  sums[k] = sums[k] || { total: 0, bad: 0, chars: 0, mis: 0, tokens: 0 };
  sums[k].total++;
  sums[k].tokens += ids.length;
  sums[k].chars += Math.max(ph.length, c.ref.length);
  sums[k].mis += mis;
  if (!same) sums[k].bad++;
}
out.stats = sums;
fs.writeFileSync(outPath, JSON.stringify(out, null, 1), 'utf8');
console.log(`core load ${loadMs} ms`);
for (const k of Object.keys(sums)) {
  const s = sums[k];
  console.log(`[${k}] ArkTS vs Python-ref: identical ${s.total - s.bad}/${s.total} sentences, ` +
    `char mismatch ${s.mis}/${s.chars} = ${(100 * s.mis / Math.max(1, s.chars)).toFixed(2)}%`);
}
