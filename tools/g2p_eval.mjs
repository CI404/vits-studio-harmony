// Run the *same* G2pCore.ets the phone compiles (copied to G2pCore.ts) on Node
// for every (model, cleaner, symbol table) combination.  Prints/records the
// phoneme string and the add_blank id sequence the device would feed to
// text2mel; the Python driver (tools/g2p_report2.py) compares them with the
// desktop cleaner and writes the report.
//
//   node tools/g2p_eval.mjs <rawfile/g2p dir> <corpus2.json> <symbols.json> <out.json>
//
// <symbols.json> : { "<model>": ["_", ",", ...], ... }   (the packs' model.json)
// corpus2.json   : tools/g2p_gen_corpus2.py output
import fs from 'node:fs';
import path from 'node:path';
import { buildTables, applyJaKanji, phonemesFor, idsFor, symTab } from './G2pCore.ts';

const tableDir = process.argv[2];
const corpusPath = process.argv[3];
const symMapPath = process.argv[4];
const outPath = process.argv[5];
const rd = (n) => fs.readFileSync(path.join(tableDir, n), 'utf8');

const t0 = Date.now();
const T = buildTables(rd('symbols.json'), rd('zh_char.json'), rd('zh_phrase.json'),
  rd('zh_jieba.json'), rd('ja_kana.json'), rd('dur_zh.json'), rd('dur_ja.json'));
applyJaKanji(T, rd('ja_kanji.json'), rd('ja_kanji_solo.json'));
const loadMs = Date.now() - t0;

const corpus = JSON.parse(fs.readFileSync(corpusPath, 'utf8'));
const symMap = JSON.parse(fs.readFileSync(symMapPath, 'utf8'));
const tabs = {};
for (const m of Object.keys(symMap)) tabs[m] = symTab(symMap[m]);

const lines = [];
for (const c of corpus) {
  const st = tabs[c.model];
  if (!st) throw new Error(`no symbols for ${c.model}`);
  const fe = c.cleaner === 'zh_ja_mixture_cleaners' ? 'romaji' : 'ipa';
  const ph = phonemesFor(c.text, c.lang, T, fe);
  const m = idsFor(c.text, c.lang, T, fe, st);
  lines.push({
    model: c.model, line: c.line, lang: c.lang, cleaner: c.cleaner,
    symbols: st.symbols.length, fe,
    text: c.text, desktop: c.desktop,
    phonemes: ph,
    deviceIds: m.ids, refIds: c.refIds, deviceTokens: m.ids.length,
    refTokens: c.refIds.length,
    kept: m.kept, dropped: m.dropped, lost: m.lost,
  });
}
fs.writeFileSync(outPath, JSON.stringify({ loadMs, lines }, null, 1), 'utf8');
console.log(`core load ${loadMs} ms (incl. ja kanji)`);
console.log(`cases ${lines.length} -> ${outPath}`);
