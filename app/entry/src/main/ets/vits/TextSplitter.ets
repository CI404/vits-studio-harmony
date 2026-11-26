/**
 * 无限长度合成 · 文本切分器（纯函数，无 @ohos 依赖）
 *
 * text2mel 是静态 shape：`x[1,512]` → **最多 511 个 token**（`add_blank` 后
 * token ≈ 2×音素+1，所以音素上限 ≈ 255）；输出 mel 轴固定 `T_MEL=1024`，
 * mel2wav 最大档也是 T1024。超长文本必须先切段，否则
 *   ① `ids > 511` 被截断（后半句直接不念）；
 *   ② 总帧数 > 1024 时对齐矩阵被裁掉（音频被截断）。
 *
 * 本文件只做「文本 → 若干段文本」，不碰 G2P、不碰模型；这样它是纯函数，
 * 可以在 Node 上直接跑单测（`tools/text_splitter_test.mjs`），
 * 也方便和 Python 参考实现逐条对照。
 *
 * 切分优先级（与产品要求一致）：
 *   1. 句末 `。！？!?…`（含换行）   —— 最自然，优先在这些地方断；
 *   2. 次级 `，、；：,;:` 与空格     —— 句子太长时在分句处断；
 *   3. 长度硬切                     —— 以上都没有时按预算硬切，但避开
 *      「数字中间」「日语助词前」「小假名/长音符前」「拉丁单词中间」。
 *
 * 预算（见 `phonemeBudget()`）：
 *   - 音素硬上限 **200**（对应 401 token，给 512 留余量，产品要求）；
 *   - 同时受 mel 帧预算约束（`maxFrames`，默认 460 ≈ T512 留 6% 余量），
 *     因为日语每 token 约 2.6 帧、中文约 1.26 帧，200 音素对日语会到 1000+ 帧。
 */

/** 产品要求的单段音素上限（≈401 token，给 T_TEXT=512 留余量）。 */
export const MAX_PHONEMES: number = 200;
/** 单段帧预算上限（mel2wav 档位 ≤ T512 时用 460，给 tierFor 的 1.04 留量）。 */
export const MAX_SEG_FRAMES: number = 460;
/** add_blank 之后 token ≈ 2×音素 + 1。 */
export const TOKENS_PER_PHONEME: number = 2;
/** 切分器版本（日志/证据里带上，便于回查）。 */
export const SPLITTER_VERSION: string = 'split-1';

const SENT_END: string = '。！？!?…\n\r';
/** 紧跟在句末后、应与前句留在同一段的收尾符号。 */
const CLOSERS: string = '」』）)】》”’"\'';
const CLAUSE_END: string = '，、；：,;:—';
/** 空格类（含全角空格）也当次级断点。 */
const SPACES: string = ' \t\u3000';

/** 日语「不能作为段首」的字符：助词、小假名、长音符、促音。 */
const JA_NO_START: string = 'はがをにでとのへもやかねよねぞさ' +
  'ぁぃぅぇぉゃゅょっゎーァィゥェォャュョッヮ' +
  '，、。！？!?…；：';
/** 中文「不宜作为段首」的字符：闭合/后置标点。 */
const ZH_NO_START: string = '，、。！？!?…；：）」』】》”’';
/** 拉丁 / 数字字符判定用的码位区间。 */
const CJK_RANGES: number[][] = [[0x4e00, 0x9fff], [0x3400, 0x4dbf], [0xf900, 0xfaff],
  [0x3005, 0x3007]];

/**
 * 语言画像：只用于**估算**（真实 token/帧数由 G2P 出来的 ids/dur 精确判定，
 * 见 `Index.prepareChunkedSpeech()` 的二次校验）。
 * `framesPerToken` 来自真机实测：中文 1.26（200 帧 / 159 token）、
 * 日语 2.6（148–188 帧 / 53–73 token）。
 */
export interface LangProfile {
  lang: string;
  /** 每个汉字的音素数（中文 5：声母+ˉ/⁼/介音+韵母+声调箭头） */
  cjk: number;
  /** 每个假名的音素数 */
  kana: number;
  /** 每个拉丁字母/数字的音素数 */
  latin: number;
  /** 每个数字字符的音素数（中文按位读「二零二四」） */
  digit: number;
  /** 标点/符号的音素数 */
  punct: number;
  /** 每个 token 的 mel 帧数（含 add_blank 的 0 token） */
  framesPerToken: number;
}

function profileOf(lang: string): LangProfile {
  if (lang === 'ja') {
    return {
      lang: 'ja', cjk: 3.0, kana: 2.0, latin: 3.0, digit: 5.0, punct: 1.0, framesPerToken: 2.6
    };
  }
  if (lang === 'zh') {
    return {
      lang: 'zh', cjk: 5.0, kana: 2.0, latin: 3.0, digit: 5.0, punct: 1.0, framesPerToken: 1.26
    };
  }
  return {
    lang: lang, cjk: 5.0, kana: 2.0, latin: 3.0, digit: 5.0, punct: 1.0, framesPerToken: 1.5
  };
}

export function profileFor(lang: string): LangProfile {
  return profileOf(lang);
}

function inRange(cp: number, lo: number, hi: number): boolean {
  return cp >= lo && cp <= hi;
}

/** CJK 汉字（含扩展 A、兼容区、々〆〇）。 */
export function isCjkChar(ch: string): boolean {
  if (ch.length === 0) {
    return false;
  }
  const cp = ch.charCodeAt(0);
  for (let i = 0; i < CJK_RANGES.length; i++) {
    if (inRange(cp, CJK_RANGES[i][0], CJK_RANGES[i][1])) {
      return true;
    }
  }
  return false;
}

/** 平假名 U+3041–U+309F / 片假名 U+30A0–U+30FF / 半角片假名 U+FF66–U+FF9D。 */
export function isKanaChar(ch: string): boolean {
  if (ch.length === 0) {
    return false;
  }
  const cp = ch.charCodeAt(0);
  return inRange(cp, 0x3041, 0x309f) || inRange(cp, 0x30a0, 0x30ff) ||
    inRange(cp, 0xff66, 0xff9d);
}

/** 小假名 / 促音 / 长音符：不能作为段首。 */
export function isSmallKana(ch: string): boolean {
  if (ch.length === 0) {
    return false;
  }
  const c = ch.charAt(0);
  return 'ぁぃぅぇぉゃゅょっゎァィゥェォャュョッヮー'.indexOf(c) >= 0;
}

function isAsciiDigit(ch: string): boolean {
  if (ch.length === 0) {
    return false;
  }
  const cp = ch.charCodeAt(0);
  return inRange(cp, 0x30, 0x39) || inRange(cp, 0xff10, 0xff19);
}

function isAsciiAlpha(ch: string): boolean {
  if (ch.length === 0) {
    return false;
  }
  const cp = ch.charCodeAt(0);
  return inRange(cp, 0x41, 0x5a) || inRange(cp, 0x61, 0x7a) ||
    inRange(cp, 0xff21, 0xff3a) || inRange(cp, 0xff41, 0xff5a);
}

/** 数字/小数点/千分位/百分号：这些字符之间不允许断开。 */
function isNumberChar(ch: string): boolean {
  if (isAsciiDigit(ch)) {
    return true;
  }
  const c = ch.charAt(0);
  return c === '.' || c === '．' || c === ',' || c === '，' || c === '%' || c === '％' ||
    c === '-' || c === '+' || c === ':' || c === '：' || c === '/' || c === '年' || c === '月' ||
    c === '日' || c === '点' || c === '时' || c === '分' || c === '秒';
}

function isSpace(ch: string): boolean {
  return ch.length > 0 && SPACES.indexOf(ch.charAt(0)) >= 0;
}

function isPunctChar(ch: string): boolean {
  if (ch.length === 0) {
    return false;
  }
  return SENT_END.indexOf(ch.charAt(0)) >= 0 || CLAUSE_END.indexOf(ch.charAt(0)) >= 0 ||
    CLOSERS.indexOf(ch.charAt(0)) >= 0;
}

/**
 * 估算一段文本的音素数（保守上界：宁可多切一段，也不要超过 511 token）。
 * 数字按「逐位读中文」重估（`2024` → `二零二四` = 4 个音节）。
 */
export function estimatePhonemes(text: string, lang: string): number {
  const p = profileOf(lang);
  let sum = 0.0;
  let i = 0;
  while (i < text.length) {
    const ch = text.charAt(i);
    if (isSpace(ch)) {
      i++;
      continue;
    }
    const cp = ch.charCodeAt(0);
    if (isAsciiDigit(ch)) {
      // 连续数字：按位计（4 位 → 4 个音节）
      let run = 0;
      while (i + run < text.length && isAsciiDigit(text.charAt(i + run))) {
        run++;
      }
      sum += run * p.digit;
      i += run;
      continue;
    }
    if (isAsciiAlpha(ch)) {
      let run = 0;
      while (i + run < text.length && isAsciiAlpha(text.charAt(i + run))) {
        run++;
      }
      sum += run * p.latin;
      i += run;
      continue;
    }
    if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < text.length) {
      // 代理对（emoji / 扩展 B 汉字）：一个「字」
      sum += p.cjk;
      i += 2;
      continue;
    }
    if (isCjkChar(ch)) {
      sum += p.cjk;
    } else if (isKanaChar(ch)) {
      sum += isSmallKana(ch) ? 0.5 : p.kana;
    } else if (isPunctChar(ch)) {
      sum += p.punct;
    } else {
      // 其它符号（emoji/方括号/希腊字母…）：按标点计
      sum += p.punct;
    }
    i++;
  }
  return sum;
}

/**
 * 单段音素预算：`min(MAX_PHONEMES, floor(maxFrames / (2 × framesPerToken)))`。
 * `maxFrames` 由模型实际带的 mel2wav 档位决定（见 `Index.segFrameCap()`）：
 * 四档模型 → 460（T512）；只有 128/256 的模型 → 246（T256）。
 */
export function phonemeBudget(lang: string, maxFrames: number): number {
  const p = profileOf(lang);
  const perPhoneme = TOKENS_PER_PHONEME * p.framesPerToken;
  let byFrames = Math.floor(maxFrames / perPhoneme);
  if (!Number.isFinite(byFrames) || byFrames < 8) {
    byFrames = 8;
  }
  const budget = Math.min(MAX_PHONEMES, byFrames);
  return Math.max(8, budget);
}

/** 一段切好的文本（`start/end` 是原文下标，调试/证据用）。 */
export interface TextChunk {
  text: string;
  start: number;
  end: number;
  /** 估算音素数（G2P 之后以实际 token 为准） */
  estPhonemes: number;
  /** 1 = 整句未切；2 = 分句切；3 = 长度硬切 */
  level: number;
}

export interface SplitResult {
  chunks: TextChunk[];
  /** 原始（trim 后）字符数 */
  chars: number;
  /** 预算（音素） */
  budgetPhonemes: number;
  /** 全部文本的估算音素数 */
  estPhonemes: number;
  /** 是否发生了切分（false = 单段，走原单段路径） */
  split: boolean;
  /** 最长一段的估算音素 */
  maxEst: number;
}

interface Span {
  start: number;
  end: number;
  level: number;
}

function isSentenceEndAt(src: string, i: number): boolean {
  const c = src.charAt(i);
  if (c === '\n' || c === '\r') {
    return true;
  }
  if (SENT_END.indexOf(c) < 0) {
    return false;
  }
  if (c === '.') {
    // 数字里的小数点 / 英文缩写不当句末
    if (isAsciiDigit(src.charAt(i - 1)) || isAsciiDigit(src.charAt(i + 1))) {
      return false;
    }
    if (isAsciiAlpha(src.charAt(i - 1)) && isAsciiAlpha(src.charAt(i + 1))) {
      return false;
    }
  }
  return true;
}

function isClauseEndAt(src: string, i: number): boolean {
  const c = src.charAt(i);
  if (SPACES.indexOf(c) >= 0) {
    return true;
  }
  if (CLAUSE_END.indexOf(c) < 0) {
    return false;
  }
  if (c === ':' || c === '：') {
    // 「12:30」不当断点
    if (isAsciiDigit(src.charAt(i - 1)) && isAsciiDigit(src.charAt(i + 1))) {
      return false;
    }
  }
  return true;
}

/** 按句末符号切（返回原文下标区间，含句末符号与收尾引号）。 */
function sentenceSpans(src: string): Span[] {
  const out: Span[] = [];
  let start = 0;
  let i = 0;
  while (i < src.length) {
    if (isSentenceEndAt(src, i)) {
      i++;
      while (i < src.length) {
        const d = src.charAt(i);
        if (SENT_END.indexOf(d) >= 0 || CLOSERS.indexOf(d) >= 0) {
          i++;
        } else {
          break;
        }
      }
      out.push({ start: start, end: i, level: 1 });
      start = i;
      continue;
    }
    i++;
  }
  if (start < src.length) {
    out.push({ start: start, end: src.length, level: 1 });
  }
  return out;
}

/** 把 [start,end) 按分句符号再切（只在句子本身超预算时用）。 */
function clauseSpans(src: string, span: Span): Span[] {
  const out: Span[] = [];
  let start = span.start;
  let i = span.start;
  while (i < span.end) {
    if (isClauseEndAt(src, i)) {
      i++;
      while (i < span.end) {
        const d = src.charAt(i);
        if (CLAUSE_END.indexOf(d) >= 0 || CLOSERS.indexOf(d) >= 0) {
          i++;
        } else {
          break;
        }
      }
      out.push({ start: start, end: i, level: 2 });
      start = i;
      continue;
    }
    i++;
  }
  if (start < span.end) {
    out.push({ start: start, end: span.end, level: 2 });
  }
  return out;
}

/** 该字符能否作为段首（不能则切点要往前挪）。 */
function canStartWith(ch: string, lang: string): boolean {
  if (ch.length === 0) {
    return true;
  }
  if (lang === 'ja') {
    return JA_NO_START.indexOf(ch.charAt(0)) < 0;
  }
  if (lang === 'zh') {
    return ZH_NO_START.indexOf(ch.charAt(0)) < 0 && !isSmallKana(ch);
  }
  return CLAUSE_END.indexOf(ch.charAt(0)) < 0 && SENT_END.indexOf(ch.charAt(0)) < 0;
}

/**
 * 在 [start,end) 里挑一个「尽量不破坏语义」的切点。
 * 返回绝对下标（保证 > start 且 < end，保证递归收敛）。
 */
function chooseCut(src: string, start: number, end: number, lang: string, budget: number): number {
  let used = 0.0;
  let i = start;
  let hit = -1;
  let natural = -1;
  while (i < end) {
    const c = estimatePhonemes(src.charAt(i), lang);
    if (used + c > budget && i > start) {
      break;
    }
    used += c;
    i++;
    hit = i;
    // 记录最后一个「自然断点」（分句符/空格之后）
    if (isSpace(src.charAt(i - 1)) || isClauseEndAt(src, i - 1)) {
      natural = i;
    }
  }
  if (hit <= start) {
    hit = start + 1;
  }
  if (hit >= end) {
    return end;
  }
  let cut = hit;
  // ① 优先自然断点：窗口取预算的 25%，避免切出过短的段
  const minAccept = start + Math.max(1, Math.floor((hit - start) * 0.75));
  if (natural > start && natural >= minAccept) {
    cut = natural;
  }
  // ② 数字中间不许切：退回数字串起点
  if (cut < end && cut > start && isNumberChar(src.charAt(cut - 1)) && isNumberChar(src.charAt(cut))) {
    let back = cut;
    while (back > start && isNumberChar(src.charAt(back - 1))) {
      back--;
    }
    if (back > start) {
      cut = back;
    } else {
      let fwd = cut;
      while (fwd < end && isNumberChar(src.charAt(fwd))) {
        fwd++;
      }
      cut = fwd < end ? fwd : end;
    }
  }
  // ③ 拉丁单词中间不许切
  if (cut < end && cut > start && isAsciiAlpha(src.charAt(cut - 1)) && isAsciiAlpha(src.charAt(cut))) {
    let back = cut;
    while (back > start && isAsciiAlpha(src.charAt(back - 1))) {
      back--;
    }
    if (back > start) {
      cut = back;
    } else {
      let fwd = cut;
      while (fwd < end && isAsciiAlpha(src.charAt(fwd))) {
        fwd++;
      }
      cut = fwd < end ? fwd : end;
    }
  }
  // ④ 段首不能是助词/小假名/后置标点：往前挪（最多挪到预算的 50%）
  const floorCut = start + Math.max(1, Math.floor((cut - start) * 0.5));
  let guard = 0;
  while (cut < end && cut > floorCut && !canStartWith(src.charAt(cut), lang) && guard < 40) {
    cut--;
    guard++;
  }
  if (cut <= start) {
    cut = start + 1;
  }
  if (cut >= end) {
    return end;
  }
  // ⑤ 掐掉落在切点两侧的空白（段的边界不用留空格）
  while (cut > start && isSpace(src.charAt(cut - 1))) {
    cut--;
  }
  while (cut < end && isSpace(src.charAt(cut))) {
    cut++;
  }
  if (cut <= start) {
    cut = start + 1;
  }
  if (cut >= end) {
    return end;
  }
  return cut;
}

/** 把一段超预算的文本按长度硬切（仍躲数字/助词/单词边界）。 */
function hardSpans(src: string, span: Span, lang: string, budget: number): Span[] {
  const out: Span[] = [];
  let start = span.start;
  let guard = 0;
  while (start < span.end && guard < 10000) {
    guard++;
    const cut = chooseCut(src, start, span.end, lang, budget);
    if (cut <= start) {
      start = start + 1;
      continue;
    }
    out.push({ start: start, end: cut, level: 3 });
    start = cut;
  }
  return out;
}

function chunkOf(src: string, span: Span, lang: string): TextChunk {
  let s = span.start;
  let e = span.end;
  while (s < e && isSpace(src.charAt(s))) {
    s++;
  }
  while (e > s && isSpace(src.charAt(e - 1))) {
    e--;
  }
  const text = src.substring(s, e);
  return {
    text: text,
    start: s,
    end: e,
    estPhonemes: Math.ceil(estimatePhonemes(text, lang)),
    level: span.level
  };
}

/**
 * 主入口：把任意长度文本切成预算内的段。
 *
 * - `text` 先 trim；空文本返回 0 段；
 * - 能整段装下的文本返回**恰好 1 段且 text 与原文逐字节相同**（单段回归不破）；
 * - 保证 `chunks` 覆盖原文所有非空白字符（顺序不变、无重复）。
 */
export function splitText(text: string, lang: string, maxPhonemes: number): SplitResult {
  let budget = Math.floor(maxPhonemes);
  if (!Number.isFinite(budget) || budget < 8) {
    budget = 8;
  }
  if (budget > MAX_PHONEMES) {
    budget = MAX_PHONEMES;
  }
  const src = text.trim();
  const res: SplitResult = {
    chunks: [], chars: src.length, budgetPhonemes: budget,
    estPhonemes: src.length > 0 ? Math.ceil(estimatePhonemes(src, lang)) : 0,
    split: false, maxEst: 0
  };
  if (src.length === 0) {
    return res;
  }
  // 1) 句末 → 原子段；超预算的句子再按分句切；仍超的按长度硬切
  const sent = sentenceSpans(src);
  const atoms: Span[] = [];
  for (let i = 0; i < sent.length; i++) {
    const t = src.substring(sent[i].start, sent[i].end);
    if (estimatePhonemes(t, lang) <= budget) {
      atoms.push(sent[i]);
      continue;
    }
    const cls = clauseSpans(src, sent[i]);
    for (let k = 0; k < cls.length; k++) {
      const t2 = src.substring(cls[k].start, cls[k].end);
      if (estimatePhonemes(t2, lang) <= budget) {
        atoms.push(cls[k]);
        continue;
      }
      const hs = hardSpans(src, cls[k], lang, budget);
      for (let h = 0; h < hs.length; h++) {
        atoms.push(hs[h]);
      }
    }
  }
  // 2) 贪心装段（同一段内的原子保持原文衔接，空格原样保留）
  let cur: Span | null = null;
  for (let i = 0; i < atoms.length; i++) {
    const a = atoms[i];
    if (src.substring(a.start, a.end).trim().length === 0) {
      continue;
    }
    if (cur === null) {
      cur = { start: a.start, end: a.end, level: a.level };
      continue;
    }
    const joined = src.substring(cur.start, a.end);
    if (estimatePhonemes(joined, lang) <= budget) {
      cur.end = a.end;
      if (a.level > cur.level) {
        cur.level = a.level;
      }
    } else {
      const c0 = chunkOf(src, cur, lang);
      if (c0.text.length > 0) {
        res.chunks.push(c0);
      }
      cur = { start: a.start, end: a.end, level: a.level };
    }
  }
  if (cur !== null) {
    const c1 = chunkOf(src, cur, lang);
    if (c1.text.length > 0) {
      res.chunks.push(c1);
    }
  }
  res.split = res.chunks.length > 1;
  for (let i = 0; i < res.chunks.length; i++) {
    if (res.chunks[i].estPhonemes > res.maxEst) {
      res.maxEst = res.chunks[i].estPhonemes;
    }
  }
  return res;
}

/**
 * 二次切分：某段 G2P 之后 token 仍超 510 / 帧超上限时，把它对半再切。
 * 保证「结果严格小于输入」（防止递归不收敛）：返回 1 或 2 段文本。
 */
export function bisectChunk(text: string, lang: string): string[] {
  const t = text.trim();
  if (t.length < 2) {
    return [t];
  }
  const mid = Math.floor(t.length / 2);
  // 先在中间附近找自然断点（分句/空格/句末），窗口 ±25%
  let cut = -1;
  const win = Math.max(1, Math.floor(t.length * 0.25));
  for (let d = 0; d <= win; d++) {
    const a = mid - d;
    if (a > 0 && a < t.length && (isClauseEndAt(t, a - 1) || isSentenceEndAt(t, a - 1) ||
      isSpace(t.charAt(a - 1)))) {
      cut = a;
      break;
    }
    const b = mid + d;
    if (b > 0 && b < t.length && (isClauseEndAt(t, b - 1) || isSentenceEndAt(t, b - 1) ||
      isSpace(t.charAt(b - 1)))) {
      cut = b;
      break;
    }
  }
  if (cut <= 0 || cut >= t.length) {
    cut = mid;
  }
  // 躲开数字/拉丁单词/助词边界
  let guard = 0;
  while (cut > 1 && cut < t.length && !canStartWith(t.charAt(cut), lang) && guard < 20) {
    cut--;
    guard++;
  }
  if (cut > 0 && cut < t.length && isNumberChar(t.charAt(cut - 1)) && isNumberChar(t.charAt(cut))) {
    let back = cut;
    while (back > 0 && isNumberChar(t.charAt(back - 1))) {
      back--;
    }
    if (back > 0) {
      cut = back;
    }
  }
  if (cut <= 0) {
    cut = 1;
  }
  if (cut >= t.length) {
    cut = t.length - 1;
  }
  const a = t.substring(0, cut).trim();
  const b = t.substring(cut).trim();
  const out: string[] = [];
  if (a.length > 0) {
    out.push(a);
  }
  if (b.length > 0) {
    out.push(b);
  }
  return out.length > 0 ? out : [t];
}

/** 一行摘要，给 hilog/详情面板用。 */
export function describeSplit(r: SplitResult, lang: string): string {
  let tail = '';
  for (let i = 0; i < r.chunks.length && i < 6; i++) {
    tail += `${i === 0 ? '' : '|'}${r.chunks[i].estPhonemes}`;
  }
  if (r.chunks.length > 6) {
    tail += '|…';
  }
  return `[split] ${SPLITTER_VERSION} lang=${lang} chars=${r.chars} chunks=${r.chunks.length} ` +
    `budget=${r.budgetPhonemes} maxEst=${r.maxEst} estTotal=${r.estPhonemes} split=${r.split} ` +
    `chunkEst=${tail}`;
}
