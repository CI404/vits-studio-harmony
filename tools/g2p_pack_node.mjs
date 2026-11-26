// Device-side G2P run (same G2pCore.ets) for a list of test sentences, against a
// *real model pack* (its `symbols`, `cleaner` and `g2p_dur_*.json`) — emits the
// phonemes, the add_blank ids and the dur sum the phone will produce.
//
//   node tools/g2p_pack_node.mjs <rawfile/g2p dir> <pack dir> <cases.json> <out.json>
//
// cases.json: [{"id":"zh1","lang":"zh","text":"..."}]   (kanji text, like a user types)
import fs from 'node:fs';
import path from 'node:path';
import {
  buildTables, applyJaKanji, symTab, durFromJson, phonemesFor, idsFor,
  tokenDurations, durVector, frontendFor, frontendFromSymbols,
} from './G2pCore.ts';

const tableDir = process.argv[2];
const packDir = process.argv[3];
const casesPath = process.argv[4];
const outPath = process.argv[5];
const rd = (n) => fs.readFileSync(path.join(tableDir, n), 'utf8');
const rdPack = (n) => {
  const p = path.join(packDir, n);
  return fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : '';
};

const t0 = Date.now();
const T = buildTables(rd('symbols.json'), rd('zh_char.json'), rd('zh_phrase.json'),
  rd('zh_jieba.json'), rd('ja_kana.json'), rd('dur_zh.json'), rd('dur_ja.json'));
applyJaKanji(T, rd('ja_kanji.json'), rd('ja_kanji_solo.json'));
const loadMs = Date.now() - t0;

const meta = JSON.parse(rdPack('model.json'));
const st = symTab(meta.symbols);
const cleaner = meta.cleaner || '';
const fe = cleaner ? frontendFor(cleaner) : frontendFromSymbols(meta.symbols);
const durZh = rdPack('g2p_dur_zh.json');
const durJa = rdPack('g2p_dur_ja.json');
const dt = {};
for (const lang of ['zh', 'ja']) {
  const raw = lang === 'zh' ? durZh : durJa;
  dt[lang] = raw ? durFromJson(raw, null) : (lang === 'zh' ? T.durZh : T.durJa);
}

const cases = JSON.parse(fs.readFileSync(casesPath, 'utf8'));
const out = { loadMs, model: { id: meta.id, cleaner, fe, symbols: meta.symbols.length,
  hasPackDur: { zh: durZh.length > 0, ja: durJa.length > 0 } }, cases: [] };
for (const c of cases) {
  const ph = phonemesFor(c.text, c.lang, T, fe);
  const m = idsFor(c.text, c.lang, T, fe, st);
  const dur = durVector(m.ids, dt[c.lang], st, 1.0);
  let sum = 0;
  for (let i = 0; i < m.ids.length; i++) sum += dur[i];
  out.cases.push({
    id: c.id, lang: c.lang, text: c.text, phonemes: ph,
    ids: m.ids, tokens: m.ids.length, durSum: sum,
    kept: m.kept, dropped: m.dropped, lost: m.lost,
    durTable: dt[c.lang].sym.size,
  });
}
fs.writeFileSync(outPath, JSON.stringify(out, null, 1), 'utf8');
console.log(`model ${meta.id} cleaner=${cleaner || '(none)'} fe=${fe} symbols=${meta.symbols.length} ` +
  `packDur zh=${out.model.hasPackDur.zh} ja=${out.model.hasPackDur.ja}; ${out.cases.length} cases -> ${outPath}`);
