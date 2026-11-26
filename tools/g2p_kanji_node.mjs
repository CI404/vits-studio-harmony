// Run the *same* G2pCore.ets the phone compiles (copied to G2pCore.ts) on Node,
// with the Japanese kanji table attached, and dump phonemes/ids/kana for the
// acceptance corpus.  See HANDOFF §17.
//
//   node g2p_kanji_node.mjs <rawfile/g2p dir> <corpus.json> <out.json>
import fs from 'node:fs';
import path from 'node:path';
import {
  buildTables, applyJaKanji, phonemesFor, idsFor, jaKanjiToKana, soloKanjiReading,
} from './G2pCore.ts';

const tableDir = process.argv[2];
const corpusPath = process.argv[3];
const outPath = process.argv[4];
const rd = (n) => fs.readFileSync(path.join(tableDir, n), 'utf8');

const t0 = Date.now();
const tables = buildTables(
  rd('symbols.json'), rd('zh_char.json'), rd('zh_phrase.json'),
  rd('zh_jieba.json'), rd('ja_kana.json'), rd('dur_zh.json'), rd('dur_ja.json'));
const loadMs = Date.now() - t0;
const t1 = Date.now();
applyJaKanji(tables, rd('ja_kanji.json'), rd('ja_kanji_solo.json'));
const jaLoadMs = Date.now() - t1;

const kanaOf = (text) => {
  const solo = soloKanjiReading(text, tables);
  if (solo) return solo;
  return jaKanjiToKana(text, tables).split('\ue000').join('').split('\ue001').join('');
};

const corpus = JSON.parse(fs.readFileSync(corpusPath, 'utf8'));
const out = {
  loadMs, jaLoadMs,
  kanjiEntries: tables.jaKanjiCount,
  jaKanjiMax: tables.jaKanjiMax,
  lines: [],
  chars: [],
};
for (const c of corpus.corpus) {
  const ph = phonemesFor(c.text, 'ja', tables);
  const ids = idsFor(c.text, 'ja', tables);
  out.lines.push({
    line: c.id, text: c.text, phonemes: ph, ids, kana: kanaOf(c.text),
    same: ph === c.ref, sameIds: JSON.stringify(ids) === JSON.stringify(c.ref_ids),
  });
}
for (const c of corpus.chars) {
  const ph = phonemesFor(c.ch, 'ja', tables);
  out.chars.push({ line: c.ch, phonemes: ph, kana: kanaOf(c.ch) });
}
fs.writeFileSync(outPath, JSON.stringify(out, null, 1), 'utf8');
console.log(`base tables ${loadMs} ms, ja_kanji ${jaLoadMs} ms (${tables.jaKanjiCount} entries, maxlen ${tables.jaKanjiMax})`);
const same = out.lines.filter((l) => l.same).length;
const sameIds = out.lines.filter((l) => l.sameIds).length;
console.log(`sentences identical to python ref: ${same}/${out.lines.length}, ids: ${sameIds}/${out.lines.length}`);
