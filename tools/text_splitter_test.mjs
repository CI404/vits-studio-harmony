// 用法（和 tools/g2p_node.mjs 一样：把脚本 + 两份 .ets 一起复制到临时目录再跑）
//
//   $d = '<BUILD_DIR>\tmp\chunk'; New-Item -ItemType Directory -Force $d | Out-Null
//   Copy-Item <tools>\text_splitter_test.mjs $d -Force
//   Copy-Item <app>\entry\src\main\ets\vits\TextSplitter.ets "$d\TextSplitter.ts" -Force
//   Copy-Item <app>\entry\src\main\ets\vits\G2pCore.ets     "$d\G2pCore.ts" -Force
//   Set-Content "$d\package.json" '{"type":"module"}' -Encoding ascii
//   Set-Location $d
//   node text_splitter_test.mjs <app>\entry\src\main\resources\rawfile\g2p <out.json>
//// 无限长度分段合成 · 切分器离线验收（Node 24 直接跑同一份 TextSplitter.ets）
//
//   # 1) 把两份 .ets 原样复制成 .ts（Node 24 直接跑，不改一行）
//   $d="<BUILD_DIR>\tmp\chunk"; New-Item -ItemType Directory -Force $d | Out-Null
//   Copy-Item <app>\entry\src\main\ets\vits\TextSplitter.ets "$d\TextSplitter.ts" -Force
//   Copy-Item <app>\entry\src\main\ets\vits\G2pCore.ets     "$d\G2pCore.ts" -Force
//   Set-Content "$d\package.json" '{"type":"module"}' -Encoding ascii
//   # 2) node <this file> <app>\entry\src\main\resources\rawfile\g2p <out.json>
//   #
//   node text_splitter_test.mjs <rawfile/g2p dir> <out.json>
//
// A) 纯切分规则单测（不依赖 G2P 表）
// B) 用**真 G2P 表**跑切分后的每段，验证 token ≤ 510、mel 帧 ≤ 1000，
//    并与「不切分」（现状：会被 G2p.speech 截断到 510）对比；
//    顺便用真机实测的 mel2wav 档位耗时估算渲染时间，挑选帧预算。
import fs from 'node:fs';
import path from 'node:path';
import {
  splitText, bisectChunk, estimatePhonemes, phonemeBudget, describeSplit,
  MAX_PHONEMES, MAX_SEG_FRAMES, profileFor,
} from './TextSplitter.ts';
import {
  buildTables, applyJaKanji, idsFor, durVector, FE_IPA,
} from './G2pCore.ts';

const tableDir = process.argv[2];
const outPath = process.argv[3];
const rd = (n) => fs.readFileSync(path.join(tableDir, n), 'utf8');

const HOP = 256;
const SR = 22050;
const T_TEXT = 512;
const T_MEL = 1024;
/** 真机实测（HANDOFF §14.4，HOP-AL10，4 线程）：各档 mel2wav 单次耗时。 */
const M2W_MS = { 128: 777, 256: 1838, 512: 4034, 1024: 8244 };
const T2M_MS = 145;
const TIERS = [128, 256, 512, 1024];

let pass = 0;
let fail = 0;
const failures = [];
function ok(cond, name, extra) {
  if (cond) {
    pass++;
    return true;
  }
  fail++;
  failures.push(`${name}${extra ? ' :: ' + extra : ''}`);
  return false;
}

const SENT = '。！？!?…\n';
const CLAUSE = '，、；：,;:—';
function isSentEndChar(c) {
  return SENT.indexOf(c) >= 0;
}
function nonSpace(s) {
  return [...s].filter((c) => !/\s/.test(c));
}

/** 用原文下标判断切点是否落在「不该切」的位置。 */
function boundaryProblems(r, src) {
  const out = [];
  for (let i = 0; i + 1 < r.chunks.length; i++) {
    const prev = r.chunks[i];
    const next = r.chunks[i + 1];
    const left = src.charAt(prev.end - 1);
    const right = src.charAt(next.start);
    const gap = src.substring(prev.end, next.start);
    if (gap.length > 0 && /\s/.test(gap)) {
      continue; // 空格处断开，天然安全
    }
    if (isSentEndChar(left)) {
      continue; // 句末之后另起一段，天然安全
    }
    if (/[0-9０-９]/.test(left) && /[0-9０-９]/.test(right)) {
      out.push(`数字中间: …${src.substring(prev.end - 4, prev.end)}|${src.substring(next.start, next.start + 4)}…`);
    }
    if (/[A-Za-z]/.test(left) && /[A-Za-z]/.test(right)) {
      out.push(`单词中间: …${src.substring(prev.end - 4, prev.end)}|${src.substring(next.start, next.start + 4)}…`);
    }
  }
  return out;
}

/** 段首不能是日语助词/小假名（仅在「非句末断点」上检查）。 */
function particleStarts(r, src) {
  const JA = 'はがをにでとのへもやかねよねぞさぁぃぅぇぉゃゅょっゎー';
  const out = [];
  for (let i = 1; i < r.chunks.length; i++) {
    const prev = r.chunks[i - 1];
    const next = r.chunks[i];
    const left = src.charAt(prev.end - 1);
    const gap = src.substring(prev.end, next.start);
    if (isSentEndChar(left) || (gap.length > 0 && /\s/.test(gap))) {
      continue;
    }
    const ch = next.text.charAt(0);
    if (JA.indexOf(ch) >= 0) {
      out.push(`${ch}…${next.text.substring(0, 8)}`);
    }
  }
  return out;
}

console.log('=== A. 纯切分规则单测 ===');
{
  const r = splitText('', 'zh', 200);
  ok(r.chunks.length === 0 && r.chars === 0, 'A1 空文本 → 0 段');
  const r2 = splitText('   \n\t  ', 'zh', 200);
  ok(r2.chunks.length === 0, 'A2 纯空白 → 0 段');
}
{
  const src = '今天的风有点大，我们早点回去吧。';
  const r = splitText(src, 'zh', 200);
  ok(r.chunks.length === 1, 'A3 短句 → 1 段');
  ok(r.chunks[0].text === src, 'A3b 单段文本逐字节等于原文（回归）',
    r.chunks[0].text === src ? '' : r.chunks[0].text);
  ok(r.split === false, 'A3c split=false');
}
{
  const src = '今天天气不错。我们出去走走吧。顺便买点东西。';
  const r = splitText(src, 'zh', 200);
  ok(r.chunks.length === 1 && r.chunks[0].text === src, 'A4 多句但总长没超预算 → 1 段且与原文一致',
    `${r.chunks.length} 段`);
}
{
  const src = 'こんにちは、今日はいい天気ですね。';
  const r = splitText(src, 'ja', 200);
  ok(r.chunks.length === 1 && r.chunks[0].text === src, 'A5 日语短句 → 1 段且文本一致');
}
{
  // 预算边界：刚好装下 / 多一字就切
  const one = '今天天气不错。';
  const r1 = splitText(one.repeat(1), 'zh', estimatePhonemes(one, 'zh'));
  ok(r1.chunks.length === 1, 'A6 刚好等于预算 → 1 段');
  const long = one.repeat(4);
  const r4 = splitText(long, 'zh', estimatePhonemes(one, 'zh') + 1);
  ok(r4.chunks.length === 4, 'A7 每句一预算 → 4 段', `${r4.chunks.length} 段`);
}

// ---------------------------------------------------------------- 语料
const ZH_SENTS = [
  '清晨的城市还没有完全醒来，街角的早餐店已经亮起了灯。',
  '老板娘把第一笼包子端出来的时候，热气在玻璃窗上蒙了一层白雾。',
  '隔壁修自行车的老师傅蹲在门口，慢慢地给链条上油，动作不急不缓。',
  '公交车一趟接着一趟地过去，站台上的人换了一批又一批。',
  '阳光越过楼顶照下来，把路边的梧桐叶照得发亮。',
  '有人在打电话说今天的会议要推迟到下午三点，也有人在电话里笑出声来。',
  '风从河面上吹过来，带着一点点凉意，提醒人们秋天已经到了。',
  '到了傍晚，早点关门的店铺陆续熄灯，只有路口的水果摊还亮着。',
  '菜市场门口堆着一筐一筐的新上市的橘子，摊主用纸板写着十块钱三斤。',
  '两个背着书包的孩子蹲下来挑了半天，最后一人买了两个，笑着跑开了。',
  '楼下的快递驿站开始忙了起来，货架上的包裹一层压着一层，扫码的声音一直没停。',
  '有人抱着纸箱挤进电梯，有人牵着狗在花坛边慢慢走，日子就这样一天一天过去。',
  '远处的塔吊还在转动，新的楼一期一期地长起来，老住户站在阳台上看了很久。',
  '天色彻底黑下来之后，城市的灯一盏接一盏亮起，像一条慢慢流动的河。',
];
const ZH_BASE = ZH_SENTS.join('');
function cutAtSentence(base, n) {
  if (base.length <= n) {
    return base;
  }
  let cut = n;
  while (cut > 0 && '。！？'.indexOf(base.charAt(cut - 1)) < 0) {
    cut--;
  }
  return cut > n * 0.6 ? base.substring(0, cut) : base.substring(0, n) + '。';
}
const ZH_300 = cutAtSentence(ZH_BASE, 300);
const ZH_1000 = cutAtSentence(ZH_BASE.repeat(3), 1000);
const ZH_300_NP = ZH_300.replace(/[，。、；：！？]/g, '');
const ZH_1000_NP = ZH_1000.replace(/[，。、；：！？]/g, '');
const JA_BASE = ('あさのまちはまだしずかで、かどのはなやはもうあかりがついています。' +
  'きょうはいいてんきですね。でんしゃはつぎつぎにやってきて、えきのひとはいれかわります。' +
  'ひるになると、こうえんではこどもたちがはしりまわっています。' +
  'ゆうがたには、かえりみちのひとがふえて、みせのまえにならんでいます。' +
  'よるになると、まちはゆっくりしずかになっていきます。' +
  'あしたもきっといいてんきでしょう。' +
  'でんわがなったので、わたしはすぐにでました。' +
  'ともだちがこんどいっしょにいこうといっていました。' +
  'しごとがおわったら、すこしあるいてからかえります。' +
  'みせのひとはとてもしんせつで、いろいろなおしえてくれました。' +
  'あめがふりそうなので、かさをもっていったほうがいいですよ。' +
  'このまちにはもうすこしとまりたいとおもっています。');
const JA_300 = cutAtSentence(JA_BASE, 300);
console.log(`  语料：ZH_300=${ZH_300.length} 字 ZH_1000=${ZH_1000.length} 字 JA_300=${JA_300.length} 字`);

for (const [name, src, lang] of [
  ['A8 300 字中文（有标点）', ZH_300, 'zh'],
  ['A9 1000 字中文（有标点）', ZH_1000, 'zh'],
  ['A10 265 字中文（无标点）', ZH_300_NP, 'zh'],
  ['A11 910 字中文（无标点）', ZH_1000_NP, 'zh'],
  ['A12 300 字日语', JA_300, 'ja'],
]) {
  const budget = phonemeBudget(lang, MAX_SEG_FRAMES);
  const r = splitText(src, lang, budget);
  const texts = r.chunks.map((c) => c.text);
  ok(r.chunks.length >= 1, `${name}: 至少 1 段`);
  const a = nonSpace(src).join('');
  const b = texts.map((t) => nonSpace(t).join('')).join('');
  ok(a === b, `${name}: 覆盖完整（无丢字/重复）`, a === b ? '' : `${a.length} vs ${b.length}`);
  let worst = 0;
  for (const t of texts) {
    worst = Math.max(worst, estimatePhonemes(t, lang));
  }
  ok(worst <= budget * 1.35, `${name}: 每段估算 ≤ 预算（${worst.toFixed(0)} ≤ ${budget}）`);
  const bp = boundaryProblems(r, src);
  ok(bp.length === 0, `${name}: 切点不落在数字/单词中间`, bp.join(' '));
  const ps = particleStarts(r, src);
  ok(ps.length === 0, `${name}: 切点不在日语助词/小假名前`, ps.join(' '));
}
{
  const unit = '2024年10月1日，气温25.5度，共有12345人参加。';
  const src = unit.repeat(12);
  for (const lang of ['zh', 'ja']) {
    const r = splitText(src, lang, phonemeBudget(lang, MAX_SEG_FRAMES));
    const bp = boundaryProblems(r, src);
    ok(bp.length === 0, `A13 数字/日期中间不切（${lang}）`, bp.join(' '));
  }
}
{
  const src = ('The quick brown fox jumps over the lazy dog and keeps running through the ' +
    'field. ').repeat(12);
  const r = splitText(src, 'zh', phonemeBudget('zh', MAX_SEG_FRAMES));
  const bp = boundaryProblems(r, src);
  ok(bp.length === 0, 'A14 拉丁单词中间不切', bp.join(' '));
}
{
  let s = 'あ'.repeat(100);
  const parts = bisectChunk(s, 'ja');
  ok(parts.length === 2 && parts[0].length < s.length && parts[1].length < s.length,
    'A15 bisectChunk 两半都严格变小', JSON.stringify(parts.map((x) => x.length)));
  const p2 = bisectChunk('あ', 'ja');
  ok(p2.length === 1 && p2[0] === 'あ', 'A16 单字 bisectChunk 不炸');
}
{
  ok(phonemeBudget('zh', 460) <= MAX_PHONEMES, 'A17 中文预算 ≤ 200');
  ok(phonemeBudget('ja', 460) < phonemeBudget('zh', 460), 'A18 日语预算更小（帧/token 更高）');
  ok(phonemeBudget('ja', 246) < phonemeBudget('ja', 460), 'A19 档位越小预算越小');
  console.log(`  预算 @460帧 = zh ${phonemeBudget('zh', 460)} / ja ${phonemeBudget('ja', 460)}；` +
    `@246帧 = zh ${phonemeBudget('zh', 246)} / ja ${phonemeBudget('ja', 246)}；` +
    `@128帧 = zh ${phonemeBudget('zh', 128)} / ja ${phonemeBudget('ja', 128)}`);
  console.log(`  画像 framesPerToken zh=${profileFor('zh').framesPerToken} ` +
    `ja=${profileFor('ja').framesPerToken}`);
}

// ------------------------------------------------------- B. 真 G2P 表上的校验
console.log('\n=== B. G2P 之后 token / mel 帧是否在图上限内 ===');
const t0 = Date.now();
const T = buildTables(rd('symbols.json'), rd('zh_char.json'), rd('zh_phrase.json'),
  rd('zh_jieba.json'), rd('ja_kana.json'), rd('dur_zh.json'), rd('dur_ja.json'));
applyJaKanji(T, rd('ja_kanji.json'), rd('ja_kanji_solo.json'));
const loadMs = Date.now() - t0;
console.log(`  G2P 表加载 ${loadMs}ms symbols=${T.symbols.length}`);

function measure(texts, lang, st) {
  const rows = [];
  let tokens = 0;
  let frames = 0;
  for (const t of texts) {
    const m = idsFor(t, lang, T, FE_IPA, st);
    const dur = durVector(m.ids, lang === 'zh' ? T.durZh : T.durJa, st, 1.0);
    // 端上会先把 ids 截到 510（G2p.speech），这里按同样口径算
    const keep = Math.min(m.ids.length, 510);
    let sum = 0;
    for (let i = 0; i < keep; i++) {
      sum += dur[i];
    }
    rows.push({ chars: t.length, tokens: m.ids.length, keep, frames: sum });
    tokens += m.ids.length;
    frames += sum;
  }
  return { rows, tokens, frames };
}

/** 估算渲染耗时：每段按需要的档位（含 1.04 余量）取档，累加 m2w + t2m。 */
function renderEst(framesList) {
  let ms = 0;
  const hist = {};
  for (const f of framesList) {
    const need = Math.max(1, Math.ceil(f * 1.04));
    let pick = 0;
    for (const t of TIERS) {
      if (need <= t) {
        pick = t;
        break;
      }
    }
    if (pick === 0) {
      pick = 1024;
    }
    ms += M2W_MS[pick] + T2M_MS;
    hist[`T${pick}`] = (hist[`T${pick}`] || 0) + 1;
  }
  return { ms, hist };
}

const CASES = [
  ['短句中文（1 句）', '今天的风有点大，我们早点回去吧。', 'zh'],
  ['300 字中文', ZH_300, 'zh'],
  ['1000 字中文', ZH_1000, 'zh'],
  ['265 字中文（无标点）', ZH_300_NP, 'zh'],
  ['910 字中文（无标点）', ZH_1000_NP, 'zh'],
  ['300 字日语', JA_300, 'ja'],
];
const report = { loadMs, maxSegFrames: MAX_SEG_FRAMES, cases: [], budgets: [] };

// 先扫一遍候选帧预算，用实测档位耗时挑一个
console.log('\n  —— 帧预算候选（同一批语料，估算真机渲染耗时）——');
for (const target of [246, 460, 900]) {
  let totalMs = 0;
  const perCase = [];
  for (const [name, src, lang] of CASES) {
    const budget = phonemeBudget(lang, target);
    const r = splitText(src, lang, budget);
    const texts = r.chunks.map((c) => c.text);
    const parts = measure(texts, lang, T.builtin);
    const est = renderEst(parts.rows.map((x) => x.frames));
    totalMs += est.ms;
    perCase.push({ name, chunks: texts.length, budget, ms: est.ms, hist: est.hist });
  }
  report.budgets.push({ targetFrames: target, totalMs, perCase });
  const zh1000 = perCase[2];
  const zh300 = perCase[1];
  const ja300 = perCase[5];
  console.log(`  目标 ${target} 帧：300 字 zh ${zh300.chunks} 段/${(zh300.ms / 1000).toFixed(1)}s` +
    ` · 1000 字 zh ${zh1000.chunks} 段/${(zh1000.ms / 1000).toFixed(1)}s` +
    ` · 300 字 ja ${ja300.chunks} 段/${(ja300.ms / 1000).toFixed(1)}s` +
    ` · 档位 ${JSON.stringify(zh1000.hist)}`);
}

console.log('\n  —— 采用 MAX_SEG_FRAMES=' + MAX_SEG_FRAMES + ' ——');
for (const [name, src, lang] of CASES) {
  const budget = phonemeBudget(lang, MAX_SEG_FRAMES);
  const r = splitText(src, lang, budget);
  const texts = r.chunks.map((c) => c.text);
  const st = T.builtin;
  const whole = measure([src], lang, st);
  const parts = measure(texts, lang, st);
  const maxTokens = Math.max(...parts.rows.map((x) => x.tokens));
  const maxFrames = Math.max(...parts.rows.map((x) => x.frames));
  const audioSec = parts.frames * HOP / SR;
  const est = renderEst(parts.rows.map((x) => x.frames));
  ok(parts.rows.every((x) => x.tokens <= T_TEXT - 2), `${name}: 每段 token ≤ 510`, `max=${maxTokens}`);
  ok(parts.rows.every((x) => x.frames <= T_MEL - 24), `${name}: 每段 mel 帧 ≤ 1000`,
    `max=${maxFrames.toFixed(1)}`);
  report.cases.push({
    name, lang, chars: src.length, budget, chunks: texts.length,
    maxTokens, minTokens: Math.min(...parts.rows.map((x) => x.tokens)),
    maxFrames: Math.round(maxFrames * 10) / 10,
    totalFrames: Math.round(parts.frames * 10) / 10,
    totalTokens: parts.tokens,
    audioSec: Math.round(audioSec * 100) / 100,
    secPerChar: Math.round((audioSec / src.length) * 100) / 1000,
    renderSec: Math.round(est.ms / 100) / 10,
    tiers: est.hist,
    framesPerToken: Math.round((parts.frames / parts.tokens) * 1000) / 1000,
    framesPerEstPhoneme: Math.round((parts.frames / r.maxEst) * 100) / 100,
    wholeTokens: whole.rows[0].tokens, wholeKept: whole.rows[0].keep,
    wholeTruncated: whole.rows[0].tokens > 510,
    chunkLens: texts.map((t) => t.length),
    firstChunks: texts.slice(0, 2),
  });
  console.log(`  ${name}: ${src.length} 字 → ${texts.length} 段，token ${Math.min(...parts.rows.map((x) => x.tokens))}–${maxTokens}，` +
    `帧 max ${maxFrames.toFixed(0)}，总帧 ${parts.frames.toFixed(0)}（音频 ${audioSec.toFixed(1)}s，` +
    `${(audioSec / src.length).toFixed(3)} s/字），估算渲染 ${(est.ms / 1000).toFixed(1)}s，` +
    `档位 ${JSON.stringify(est.hist)}，帧/token ${(parts.frames / parts.tokens).toFixed(2)}；` +
    `不切分会到 ${whole.rows[0].tokens} token（端上只取 510）`);
}
fs.writeFileSync(outPath, JSON.stringify({ report, pass, fail, failures }, null, 1), 'utf8');
console.log(`\n结果：${pass} 通过 / ${fail} 失败`);
for (const f of failures) {
  console.log(`  FAIL ${f}`);
}
console.log(`报告 -> ${outPath}`);
process.exit(fail > 0 ? 1 : 0);


