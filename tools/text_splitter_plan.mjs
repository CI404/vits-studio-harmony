// 用法（和 tools/g2p_node.mjs 一样：把脚本 + 两份 .ets 一起复制到临时目录再跑）
//
//   $d = '<BUILD_DIR>\tmp\chunk'; New-Item -ItemType Directory -Force $d | Out-Null
//   Copy-Item <tools>\text_splitter_plan.mjs $d -Force
//   Copy-Item <app>\entry\src\main\ets\vits\TextSplitter.ets "$d\TextSplitter.ts" -Force
//   Copy-Item <app>\entry\src\main\ets\vits\G2pCore.ets     "$d\G2pCore.ts" -Force
//   Set-Content "$d\package.json" '{"type":"module"}' -Encoding ascii
//   Set-Location $d
//   node text_splitter_plan.mjs <app>\entry\src\main\resources\rawfile\g2p <out.json>
//// 真机验收预期（同一份 TextSplitter.ets + 真 G2P 表）：每段 token / mel 帧 / 音频秒
//
import fs from 'node:fs';
import path from 'node:path';
import { splitText, phonemeBudget, describeSplit, MAX_SEG_FRAMES } from './TextSplitter.ts';
import { buildTables, applyJaKanji, idsFor, durVector, FE_IPA } from './G2pCore.ts';

const tableDir = process.argv[2];
const outPath = process.argv[3];
const rd = (n) => fs.readFileSync(path.join(tableDir, n), 'utf8');
const HOP = 256;
const SR = 22050;

const t0 = Date.now();
const T = buildTables(rd('symbols.json'), rd('zh_char.json'), rd('zh_phrase.json'),
  rd('zh_jieba.json'), rd('ja_kana.json'), rd('dur_zh.json'), rd('dur_ja.json'));
applyJaKanji(T, rd('ja_kanji.json'), rd('ja_kanji_solo.json'));
const loadMs = Date.now() - t0;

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

const CASES = [
  { id: 'short_zh', name: '短文本（1 句，回归）', lang: 'zh', text: '今天的风有点大，我们早点回去吧。' },
  { id: 'long_zh_300', name: '长文本 300 字中文', lang: 'zh', text: cutAtSentence(ZH_BASE, 300) },
  { id: 'long_zh_1000', name: '长文本 1000 字中文', lang: 'zh', text: cutAtSentence(ZH_BASE.repeat(3), 1000) },
  { id: 'long_ja_300', name: '长文本 300 字日语', lang: 'ja', text: cutAtSentence(JA_BASE, 300) },
  { id: 'cancel_zh_1000', name: '取消用例（1000 字中文）', lang: 'zh', text: cutAtSentence(ZH_BASE.repeat(3), 1000) },
];

const plan = { loadMs, maxSegFrames: MAX_SEG_FRAMES, cases: [] };
for (const c of CASES) {
  const budget = phonemeBudget(c.lang, MAX_SEG_FRAMES);
  const r = splitText(c.text, c.lang, budget);
  const texts = r.chunks.map((x) => x.text);
  const segs = [];
  let totalFrames = 0;
  let totalTokens = 0;
  for (const t of texts) {
    const m = idsFor(t, c.lang, T, FE_IPA, T.builtin);
    const dur = durVector(m.ids, c.lang === 'zh' ? T.durZh : T.durJa, T.builtin, 1.0);
    let sum = 0;
    for (let i = 0; i < m.ids.length; i++) {
      sum += dur[i];
    }
    totalFrames += sum;
    totalTokens += m.ids.length;
    segs.push({
      chars: t.length, tokens: m.ids.length, frames: Math.round(sum * 10) / 10,
      audioSec: Math.round((sum * HOP / SR) * 100) / 100, text: t,
    });
  }
  const silence = Math.max(0, texts.length - 1) * 3308;
  const totalSec = (totalFrames * HOP + silence) / SR;
  plan.cases.push({
    id: c.id, name: c.name, lang: c.lang, chars: c.text.length, budget,
    chunks: texts.length, totalTokens, totalFrames: Math.round(totalFrames * 10) / 10,
    speechSec: Math.round((totalFrames * HOP / SR) * 100) / 100,
    wavSec: Math.round(totalSec * 100) / 100,
    wavBytes: 44 + Math.round(totalFrames * HOP + silence) * 2,
    segs,
    split: describeSplit(r, c.lang),
  });
  console.log(`${c.id}: ${c.text.length} 字 → ${texts.length} 段 · token ${totalTokens} · ` +
    `帧 ${Math.round(totalFrames)} · 语音 ${(totalFrames * HOP / SR).toFixed(1)}s · WAV ${totalSec.toFixed(1)}s`);
}
fs.writeFileSync(outPath, JSON.stringify(plan, null, 1), 'utf8');
console.log(`plan -> ${outPath}`);

