/**
 * On-device G2P core (pure ArkTS, no @ohos imports) — the phone loads the JSON
 * tables from rawfile and calls into this file.  `tools/g2p_ref.py` mirrors the
 * IPA frontend line by line; `tools/g2p_node.mjs` runs this very file on Node to
 * compare it with the desktop cleaners (text/cleaners.py, the only authority).
 *
 * **Phonemes are frontend business, ids are the model's business.**  The two
 * frontends only produce a phoneme string; `mapPhonemes()` then projects it on
 * the *target model's own* `symbols` (from `model.json`), so a package with any
 * classic-VITS inventory works.  Phonemes the model does not own are dropped and
 * counted (never fatal, never out of range) — see `G2p.speech()`.
 *
 *   ipa    = `cjke_cleaners2`          (Tong, 68 symbols)
 *       Chinese : jieba DAG+DP -> pypinyin bopomofo -> bopomofo_to_ipa ->
 *                 the four regex passes of text/mandarin.py
 *       Japanese: kana table -> romaji phones -> sokuon/hatsuon -> _romaji_to_ipa2
 *   romaji = `zh_ja_mixture_cleaners`   (xya / HK416, 52 symbols)
 *       Chinese : same bopomofo source -> bopomofo_to_romaji -> i→y / u→w
 *       Japanese: same kana source -> romaji *kept as-is* (Q / N stay literal),
 *                 then `ts→ʦ`, `u→ɯ` like cleaners.py does
 *
 * Both then run the cleaner's tail (strip trailing spaces, ensure a final
 * punctuation mark).
 *
 * add_blank = true in finetune_speaker.json, so ids are `0 id 0 id ... 0`.
 */

export interface RegJson {
  keys: string[];
  weights: number[];
}

/** Old rawfile format: per-token means keyed by `cjke_cleaners2` symbol id. */
interface DurRawIds {
  lang: string;
  fallback: number;
  ids: Record<string, number>;
  blank: Record<string, number>;
  reg: RegJson;
}

/** Current format: per-token means keyed by the symbol itself. */
interface DurRawSym {
  lang: string;
  fallback: number;
  sym: Record<string, number>;
  blank: Record<string, number>;
  reg: RegJson;
}

/**
 * Duration model in **symbol space**: `sym` maps a phoneme symbol to its mean
 * frame count, `blank` maps `b0..b3` (blank tokens by punctuation context), and
 * `reg` predicts the sentence total from token counts (`@b<k>` = blank class,
 * anything else = a symbol).  Because keys are symbols, one table fitted on any
 * model can drive any inventory; unknown symbols fall back to `fallback`.
 */
export interface DurTable {
  lang: string;
  fallback: number;
  sym: Map<string, number>;
  blank: Map<string, number>;
  keys: string[];
  weights: number[];
}

interface SymbolsMeta {
  symbols: string[];
  add_blank: boolean;
  jieba_total: number;
}

/** Frontend families.  `cjke_cleaners2` speaks IPA, `zh_ja_mixture_cleaners` romaji. */
export const FE_IPA: string = 'ipa';
export const FE_ROMAJI: string = 'romaji';

/** config `text_cleaners[0]` -> frontend family.  '' = unsupported on device. */
export function frontendFor(cleaner: string): string {
  if (cleaner === 'cjke_cleaners2') {
    return FE_IPA;
  }
  if (cleaner === 'zh_ja_mixture_cleaners') {
    return FE_ROMAJI;
  }
  return '';
}

/**
 * Fallback when `model.json` has no `cleaner` (old packages): infer from the
 * inventory size.  68 = Tong/cjke_cleaners2 (IPA), 52 = the classic zh/ja
 * romaji packages (xya / HK416).  Anything else: >= 60 symbols reads as IPA,
 * fewer as romaji — the caller logs that it was a guess.
 */
export function frontendFromSymbols(symbols: string[]): string {
  if (symbols.length === 0) {
    return '';
  }
  if (symbols.length === 68) {
    return FE_IPA;
  }
  if (symbols.length === 52) {
    return FE_ROMAJI;
  }
  return symbols.length >= 60 ? FE_IPA : FE_ROMAJI;
}

/** A model's own phoneme table (`model.json: symbols`), id order preserved. */
export interface SymTab {
  symbols: string[];
  index: Map<string, number>;
  /** longest symbol length in UTF-16 units (greedy match). */
  maxLen: number;
}

export function symTab(symbols: string[]): SymTab {
  const index: Map<string, number> = new Map<string, number>();
  let maxLen = 1;
  for (let i = 0; i < symbols.length; i++) {
    const s = symbols[i];
    if (s.length === 0) {
      continue;
    }
    index.set(s, i);
    if (s.length > maxLen) {
      maxLen = s.length;
    }
  }
  return { symbols: symbols, index: index, maxLen: maxLen };
}

/** Result of phonemes -> model ids (before add_blank). */
export interface MapOut {
  ids: number[];
  /** phonemes that found a symbol */
  kept: number;
  /** phonemes dropped because the model has no such symbol */
  dropped: number;
  /** distinct dropped phonemes, first-seen order (for one log line) */
  lost: string[];
}

/** `_punctuation` of text/symbols.py — the only symbols the duration model tags. */
export const PUNCT_CHARS: string = ',.!?-\u2026~';

export function symbolOf(tid: number, st: SymTab): string {
  if (tid < 0 || tid >= st.symbols.length) {
    return '';
  }
  return st.symbols[tid];
}

/** `, . ! ? - ~ …` are the only symbols the blank-duration classes care about. */
export function isPunctSym(sym: string): boolean {
  return sym.length === 1 && PUNCT_CHARS.indexOf(sym) >= 0;
}

/**
 * Phoneme string -> the target model's ids.  Greedy longest match on the
 * target table (handles both single-char and multi-char inventories); every
 * phoneme the model does not own is dropped and reported in `lost`.
 */
export function mapPhonemes(ph: string, st: SymTab): MapOut {
  const ids: number[] = [];
  const lost: string[] = [];
  let kept = 0;
  let dropped = 0;
  let i = 0;
  const n = ph.length;
  while (i < n) {
    const maxL = Math.min(st.maxLen, n - i);
    let hit = 0;
    let id = 0;
    for (let L = maxL; L >= 1; L--) {
      const v = st.index.get(ph.substring(i, i + L));
      if (v !== undefined) {
        hit = L;
        id = v;
        break;
      }
    }
    if (hit === 0) {
      const ch = ph.charAt(i);
      if (lost.indexOf(ch) < 0) {
        lost.push(ch);
      }
      dropped += 1;
      i += 1;
      continue;
    }
    ids.push(id);
    kept += 1;
    i += hit;
  }
  return { ids: ids, kept: kept, dropped: dropped, lost: lost };
}

export interface G2pTables {
  symbols: string[];
  /** the table this G2P was distilled for (Tong / cjke_cleaners2, 68 symbols) */
  builtin: SymTab;
  zhChar: Record<string, string>;
  zhPhrase: Record<string, string>;
  zhJieba: Record<string, number>;
  jiebaTotal: number;
  jaKana: Record<string, string>;
  /** kanji/word -> hiragana reading (tools/g2p_kanji_build.py); empty until loaded. */
  jaKanji: Record<string, string>;
  /** single kanji -> reading used when the whole input is that one kanji. */
  jaKanjiSolo: Record<string, string>;
  /** longest surface in `jaKanji` (0 = table not loaded). */
  jaKanjiMax: number;
  /** number of entries in `jaKanji` (0 = table not loaded). */
  jaKanjiCount: number;
  phraseMax: number;
  phraseKeys: Map<string, boolean>;
  /** duration model keyed by *symbol* (works for any model inventory). */
  durZh: DurTable;
  durJa: DurTable;
}

/** Number of tokens the text2mel graph accepts (fixed profile). */
export const T_TEXT: number = 512;

/** text/mandarin.py `_bopomofo_to_ipa`, order matters. */
const BOPOMOFO_TO_IPA: string[][] = [
  ['ㄅㄛ', 'p⁼wo'], ['ㄆㄛ', 'pʰwo'], ['ㄇㄛ', 'mwo'], ['ㄈㄛ', 'fwo'],
  ['ㄅ', 'p⁼'], ['ㄆ', 'pʰ'], ['ㄇ', 'm'], ['ㄈ', 'f'], ['ㄉ', 't⁼'], ['ㄊ', 'tʰ'],
  ['ㄋ', 'n'], ['ㄌ', 'l'], ['ㄍ', 'k⁼'], ['ㄎ', 'kʰ'], ['ㄏ', 'x'], ['ㄐ', 'tʃ⁼'],
  ['ㄑ', 'tʃʰ'], ['ㄒ', 'ʃ'], ['ㄓ', 'ts`⁼'], ['ㄔ', 'ts`ʰ'], ['ㄕ', 's`'],
  ['ㄖ', 'ɹ`'], ['ㄗ', 'ts⁼'], ['ㄘ', 'tsʰ'], ['ㄙ', 's'], ['ㄚ', 'a'], ['ㄛ', 'o'],
  ['ㄜ', 'ə'], ['ㄝ', 'ɛ'], ['ㄞ', 'aɪ'], ['ㄟ', 'eɪ'], ['ㄠ', 'ɑʊ'], ['ㄡ', 'oʊ'],
  ['ㄧㄢ', 'jɛn'], ['ㄩㄢ', 'ɥæn'], ['ㄢ', 'an'], ['ㄧㄣ', 'in'], ['ㄩㄣ', 'ɥn'],
  ['ㄣ', 'ən'], ['ㄤ', 'ɑŋ'], ['ㄧㄥ', 'iŋ'], ['ㄨㄥ', 'ʊŋ'], ['ㄩㄥ', 'jʊŋ'],
  ['ㄥ', 'əŋ'], ['ㄦ', 'əɻ'], ['ㄧ', 'i'], ['ㄨ', 'u'], ['ㄩ', 'ɥ'],
  ['ˉ', '→'], ['ˊ', '↑'], ['ˇ', '↓↑'], ['ˋ', '↓'], ['˙', ''],
  ['，', ','], ['。', '.'], ['！', '!'], ['？', '?'], ['—', '-']
];

/**
 * text/mandarin.py `_bopomofo_to_romaji` — the `zh_ja_mixture_cleaners` branch.
 * Differences from `_bopomofo_to_ipa` are exactly upstream's: ㄏ h (not x),
 * ㄐ/ㄑ/ㄓ/ㄔ/ㄗ/ㄘ use ʧ/ʦ (not tʃ/ts), ㄝ e (not ɛ), the diphthongs are
 * spelled ai/ei/au/ou, and the nasals are NN/Ng placeholders, resolved by the
 * `i→y`/`u→w` passes plus (for 52-symbol models) left as letters.  ㄩㄢ/ㄩㄣ
 * are absent on purpose: upstream has no entry, so ㄩ then ㄢ/ㄣ fire.
 */
const BOPOMOFO_TO_ROMAJI: string[][] = [
  ['ㄅㄛ', 'p⁼wo'], ['ㄆㄛ', 'pʰwo'], ['ㄇㄛ', 'mwo'], ['ㄈㄛ', 'fwo'],
  ['ㄅ', 'p⁼'], ['ㄆ', 'pʰ'], ['ㄇ', 'm'], ['ㄈ', 'f'], ['ㄉ', 't⁼'], ['ㄊ', 'tʰ'],
  ['ㄋ', 'n'], ['ㄌ', 'l'], ['ㄍ', 'k⁼'], ['ㄎ', 'kʰ'], ['ㄏ', 'h'], ['ㄐ', 'ʧ⁼'],
  ['ㄑ', 'ʧʰ'], ['ㄒ', 'ʃ'], ['ㄓ', 'ʦ`⁼'], ['ㄔ', 'ʦ`ʰ'], ['ㄕ', 's`'],
  ['ㄖ', 'ɹ`'], ['ㄗ', 'ʦ⁼'], ['ㄘ', 'ʦʰ'], ['ㄙ', 's'], ['ㄚ', 'a'], ['ㄛ', 'o'],
  ['ㄜ', 'ə'], ['ㄝ', 'e'], ['ㄞ', 'ai'], ['ㄟ', 'ei'], ['ㄠ', 'au'], ['ㄡ', 'ou'],
  ['ㄧㄢ', 'yeNN'], ['ㄢ', 'aNN'], ['ㄧㄣ', 'iNN'], ['ㄣ', 'əNN'], ['ㄤ', 'aNg'],
  ['ㄧㄥ', 'iNg'], ['ㄨㄥ', 'uNg'], ['ㄩㄥ', 'yuNg'], ['ㄥ', 'əNg'], ['ㄦ', 'əɻ'],
  ['ㄧ', 'i'], ['ㄨ', 'u'], ['ㄩ', 'ɥ'],
  ['ˉ', '→'], ['ˊ', '↑'], ['ˇ', '↓↑'], ['ˋ', '↓'], ['˙', ''],
  ['，', ','], ['。', '.'], ['！', '!'], ['？', '?'], ['—', '-']
];

/** text/mandarin.py `_latin_to_bopomofo`, case-insensitive single letters. */
const LATIN_TO_BOPOMOFO: string[][] = [
  ['a', 'ㄟˉ'], ['b', 'ㄅㄧˋ'], ['c', 'ㄙㄧˉ'], ['d', 'ㄉㄧˋ'], ['e', 'ㄧˋ'],
  ['f', 'ㄝˊㄈㄨˋ'], ['g', 'ㄐㄧˋ'], ['h', 'ㄝˇㄑㄩˋ'], ['i', 'ㄞˋ'], ['j', 'ㄐㄟˋ'],
  ['k', 'ㄎㄟˋ'], ['l', 'ㄝˊㄛˋ'], ['m', 'ㄝˊㄇㄨˋ'], ['n', 'ㄣˉ'], ['o', 'ㄡˉ'],
  ['p', 'ㄆㄧˉ'], ['q', 'ㄎㄧㄡˉ'], ['r', 'ㄚˋ'], ['s', 'ㄝˊㄙˋ'], ['t', 'ㄊㄧˋ'],
  ['u', 'ㄧㄡˉ'], ['v', 'ㄨㄧˉ'], ['w', 'ㄉㄚˋㄅㄨˋㄌㄧㄡˋ'], ['x', 'ㄝˉㄎㄨˋㄙˋ'],
  ['y', 'ㄨㄞˋ'], ['z', 'ㄗㄟˋ']
];

/** text/japanese.py `_romaji_to_ipa2`, order matters. */
const ROMAJI_TO_IPA2: string[][] = [
  ['u', 'ɯ'], ['ʧ', 'tʃ'], ['j', 'dʑ'], ['y', 'j'], ['ni', 'n^i'], ['nj', 'n^'],
  ['hi', 'çi'], ['hj', 'ç'], ['f', 'ɸ'], ['I', 'i*'], ['U', 'ɯ*'], ['r', 'ɾ']
];

const CN_DIGITS: string = '零一二三四五六七八九';
const CN_UNITS: string[] = ['', '十', '百', '千', '万', '十', '百', '千', '亿', '十', '百', '千',
  '万', '十', '百', '千'];

/** Japanese marks -> ASCII, mirroring unidecode() in japanese_to_romaji_with_accent. */
const JA_PUNCT: string[][] = [
  ['、', ','], ['。', '.'], ['，', ','], ['．', '.'], ['！', '!'], ['？', '?'],
  ['!', '!'], ['?', '?'], [',', ','], ['.', '.'], ['～', '~'], ['〜', '~'],
  ['：', ','], ['；', ','], ['…', '\u2026'], ['「', ''], ['」', '']
];
const VOWELS: string = 'aiueo';

function repl(s: string, old: string, rep: string): string {
  if (s.indexOf(old) < 0) {
    return s;
  }
  return s.split(old).join(rep);
}

function isHan(ch: string): boolean {
  const c = ch.charCodeAt(0);
  return c >= 0x4e00 && c <= 0x9fff;
}

/** jieba's re_han_default character class (note: \u9FD5, not \u9FFF). */
function isJiebaBlockChar(ch: string): boolean {
  const c = ch.charCodeAt(0);
  if (c >= 0x4e00 && c <= 0x9fd5) {
    return true;
  }
  const code = ch.charCodeAt(0);
  const asciiAlnum = (code >= 0x30 && code <= 0x39) || (code >= 0x41 && code <= 0x5a) ||
    (code >= 0x61 && code <= 0x7a);
  return asciiAlnum || ch === '+' || ch === '#' || ch === '&' || ch === '.' || ch === '_' ||
    ch === '%' || ch === '-';
}

function isWhitespace(ch: string): boolean {
  return ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n';
}

/** ArkTS-friendly zero-filled number array. */
function zeros(n: number): number[] {
  const a: number[] = [];
  for (let i = 0; i < n; i++) {
    a.push(0);
  }
  return a;
}

// ------------------------------------------------------------------ numbers
export function integerAn2cn(input: string): string {
  let s = input;
  let p = 0;
  while (p < s.length - 1 && s.charAt(p) === '0') {
    p++;
  }
  s = p > 0 ? s.substring(p) : s;
  const n = s.length;
  if (n === 0) {
    return '零';
  }
  if (n > CN_UNITS.length) {
    return input;
  }
  let out = '';
  for (let i = 0; i < n; i++) {
    const v = s.charCodeAt(i) - 48;
    const unit = n - i - 1;
    if (v > 0) {
      out += CN_DIGITS.charAt(v) + CN_UNITS[unit];
    } else {
      if (unit % 4 === 0) {
        out += CN_DIGITS.charAt(0) + CN_UNITS[unit];
      }
      if (i > 0 && out.length > 0 && out.charAt(out.length - 1) !== '零') {
        out += CN_DIGITS.charAt(0);
      }
    }
  }
  out = repl(out, '零零', '零');
  out = repl(out, '零万', '万');
  out = repl(out, '零亿', '亿');
  out = repl(out, '亿万', '亿');
  while (out.length > 0 && out.charAt(0) === '零') {
    out = out.substring(1);
  }
  while (out.length > 0 && out.charAt(out.length - 1) === '零') {
    out = out.substring(0, out.length - 1);
  }
  if (out.length >= 2 && out.substring(0, 2) === '一十') {
    out = out.substring(1);
  }
  return out.length > 0 ? out : '零';
}

export function an2cn(num: string): string {
  const neg = num.charAt(0) === '-';
  let s = neg ? num.substring(1) : num;
  const dot = s.indexOf('.');
  let out: string;
  if (dot >= 0) {
    const ip = s.substring(0, dot);
    let dp = s.substring(dot + 1);
    if (dp.length > 16) {
      dp = dp.substring(0, 16);
    }
    out = integerAn2cn(ip);
    if (dp.length > 0) {
      out += '点';
      for (let i = 0; i < dp.length; i++) {
        out += CN_DIGITS.charAt(dp.charCodeAt(i) - 48);
      }
    }
  } else {
    out = integerAn2cn(s);
  }
  return (neg ? '负' : '') + out;
}

interface NumSpan {
  start: number;
  end: number;
  text: string;
}

/** re.findall(r'\d+(?:\.?\d+)?', text) */
function findNumbers(text: string): NumSpan[] {
  const out: NumSpan[] = [];
  let i = 0;
  const n = text.length;
  while (i < n) {
    const c = text.charCodeAt(i);
    if (c < 0x30 || c > 0x39) {
      i++;
      continue;
    }
    let j = i;
    while (j < n) {
      const d = text.charCodeAt(j);
      if (d >= 0x30 && d <= 0x39) {
        j++;
      } else {
        break;
      }
    }
    if (j < n - 1 && text.charAt(j) === '.') {
      let k = j + 1;
      while (k < n) {
        const d = text.charCodeAt(k);
        if (d >= 0x30 && d <= 0x39) {
          k++;
        } else {
          break;
        }
      }
      if (k > j + 1) {
        j = k;
      }
    }
    out.push({ start: i, end: j, text: text.substring(i, j) });
    i = j;
  }
  return out;
}

/** text/mandarin.number_to_chinese */
export function numberToChinese(text: string): string {
  const spans = findNumbers(text);
  let s = text;
  for (let i = 0; i < spans.length; i++) {
    const num = spans[i].text;
    const at = s.indexOf(num);
    if (at < 0) {
      continue;
    }
    s = s.substring(0, at) + an2cn(num) + s.substring(at + num.length);
  }
  return s;
}

// ------------------------------------------------------------------- jieba
function dagCut(s: string, freq: Record<string, number>, logtotal: number): string[] {
  const n = s.length;
  const ends: number[][] = [];
  for (let k = 0; k < n; k++) {
    const list: number[] = [];
    const maxLen = Math.min(16, n - k);
    for (let L = 1; L <= maxLen; L++) {
      const sub = s.substring(k, k + L);
      const f = freq[sub];
      if (f !== undefined && f > 0) {
        list.push(k + L - 1);
      }
    }
    if (list.length === 0) {
      list.push(k);
    }
    ends.push(list);
  }
  const score: number[] = zeros(n + 1);
  const next: number[] = zeros(n + 1);
  for (let idx = n - 1; idx >= 0; idx--) {
    let bestScore = -1e30;
    let bestX = 0;
    const list = ends[idx];
    for (let m = 0; m < list.length; m++) {
      const x = list[m];
      const sub = s.substring(idx, x + 1);
      const f = freq[sub];
      const w = f !== undefined && f > 0 ? f : 1;
      const cand = Math.log(w) - logtotal + score[x + 1];
      if (cand > bestScore || (cand === bestScore && x > bestX)) {
        bestScore = cand;
        bestX = x;
      }
    }
    score[idx] = bestScore;
    next[idx] = bestX;
  }
  const out: string[] = [];
  let x = 0;
  let buf = '';
  while (x < n) {
    const y = next[x] + 1;
    if (y - x === 1) {
      buf += s.charAt(x);
    } else {
      if (buf.length > 0) {
        for (let i = 0; i < buf.length; i++) {
          out.push(buf.charAt(i));
        }
        buf = '';
      }
      out.push(s.substring(x, y));
    }
    x = y;
  }
  if (buf.length > 0) {
    for (let i = 0; i < buf.length; i++) {
      out.push(buf.charAt(i));
    }
  }
  return out;
}

/** jieba.lcut(cut_all=False) without the finalseg HMM post-pass. */
export function jiebaLcut(text: string, freq: Record<string, number>, total: number): string[] {
  const logtotal = Math.log(total);
  const out: string[] = [];
  let block = '';
  const flush = (blk: string): void => {
    if (blk.length === 0) {
      return;
    }
    if (isJiebaBlockChar(blk.charAt(0))) {
      const words = dagCut(blk, freq, logtotal);
      for (let i = 0; i < words.length; i++) {
        out.push(words[i]);
      }
    } else {
      let j = 0;
      const nb = blk.length;
      while (j < nb) {
        const ws = isWhitespace(blk.charAt(j));
        let k = j;
        while (k < nb && isWhitespace(blk.charAt(k)) === ws) {
          k++;
        }
        out.push(blk.substring(j, k));
        j = k;
      }
    }
  };
  for (let i = 0; i < text.length; i++) {
    const ch = text.charAt(i);
    if (isJiebaBlockChar(ch)) {
      block += ch;
    } else {
      flush(block);
      block = '';
      flush(ch);
    }
  }
  flush(block);
  return out;
}

// ------------------------------------------------------------------ mandarin
function wordToBopomofo(word: string, t: G2pTables): string {
  let out = '';
  let i = 0;
  const n = word.length;
  while (i < n) {
    let hitLen = 0;
    let hitVal = '';
    const maxL = Math.min(t.phraseMax, n - i);
    for (let L = maxL; L >= 2; L--) {
      const cand = word.substring(i, i + L);
      if (t.phraseKeys.get(cand) === true) {
        hitLen = L;
        hitVal = t.zhPhrase[cand];
        break;
      }
    }
    if (hitLen > 0) {
      out += hitVal;
      i += hitLen;
      continue;
    }
    const ch = word.charAt(i);
    const v = t.zhChar[ch];
    out += v !== undefined ? v : ch;
    i++;
  }
  return out;
}

function toneRunLen(s: string, i: number): number {
  let j = i;
  while (j < s.length) {
    const c = s.charAt(j);
    if (c === '→' || c === '↓' || c === '↑' || c === ' ') {
      j++;
    } else {
      break;
    }
  }
  return j - i;
}

/** `re.sub('i([aoe])', glide+'\\1')` — IPA uses j, the romaji branch uses y. */
function ruleI(s: string, glide: string): string {
  let out = '';
  let i = 0;
  while (i < s.length) {
    if (s.charAt(i) === 'i' && i + 1 < s.length) {
      const nx = s.charAt(i + 1);
      if (nx === 'a' || nx === 'o' || nx === 'e') {
        out += glide + nx;
        i += 2;
        continue;
      }
    }
    out += s.charAt(i);
    i++;
  }
  return out;
}

function ruleU(s: string): string {
  let out = '';
  let i = 0;
  while (i < s.length) {
    if (s.charAt(i) === 'u' && i + 1 < s.length) {
      const nx = s.charAt(i + 1);
      if (nx === 'a' || nx === 'o' || nx === 'ə' || nx === 'e') {
        out += 'w' + nx;
        i += 2;
        continue;
      }
    }
    out += s.charAt(i);
    i++;
  }
  return out;
}

/** `([leads]`[⁼ʰ]?)([→↓↑ ]+|$)` -> `\1ɹ`\2`, then ɻ -> ɹ` (mandarin.py). */
function ruleRetroflex1(s: string, leads: string): string {
  let out = '';
  let i = 0;
  const n = s.length;
  while (i < n) {
    const c = s.charAt(i);
    if (leads.indexOf(c) >= 0 && i + 1 < n && s.charAt(i + 1) === '`') {
      let j = i + 2;
      if (j < n) {
        const t = s.charAt(j);
        if (t === '⁼' || t === 'ʰ') {
          j++;
        }
      }
      const run = toneRunLen(s, j);
      if (j >= n || run > 0) {
        out += s.substring(i, j) + 'ɹ`' + s.substring(j, j + run);
        i = j + run;
        continue;
      }
    }
    out += c;
    i++;
  }
  return repl(out, 'ɻ', 'ɹ`');
}

/** `([leads][⁼ʰ]?)([→↓↑ ]+|$)` -> `\1ɹ\2` (mandarin.py). */
function ruleRetroflex2(s: string, leads: string): string {
  let out = '';
  let i = 0;
  const n = s.length;
  while (i < n) {
    if (leads.indexOf(s.charAt(i)) >= 0) {
      let j = i + 1;
      if (j < n) {
        const t = s.charAt(j);
        if (t === '⁼' || t === 'ʰ') {
          j++;
        }
      }
      const run = toneRunLen(s, j);
      if (j >= n || run > 0) {
        out += s.substring(i, j) + 'ɹ' + s.substring(j, j + run);
        i = j + run;
        continue;
      }
    }
    out += s.charAt(i);
    i++;
  }
  return out;
}

/**
 * Shared Chinese source pipeline (both frontends): cn2an numbers, jieba
 * segmentation, pypinyin word/char bopomofo, word spaces, and the 26 Latin
 * letter readings — everything up to (not including) bopomofo -> phonemes.
 */
function zhBopomofo(text: string, t: G2pTables): string {
  let s = numberToChinese(text);
  s = repl(s, '、', '，');
  s = repl(s, '；', '，');
  s = repl(s, '：', '，');
  const words = jiebaLcut(s, t.zhJieba, t.jiebaTotal);
  let out = '';
  for (let w = 0; w < words.length; w++) {
    const word = words[w];
    const bpmf = wordToBopomofo(word, t);
    let hasHan = false;
    for (let i = 0; i < word.length; i++) {
      if (isHan(word.charAt(i))) {
        hasHan = true;
        break;
      }
    }
    if (!hasHan) {
      out += word;
      continue;
    }
    if (out !== '') {
      out += ' ';
    }
    out += bpmf;
  }
  for (let i = 0; i < LATIN_TO_BOPOMOFO.length; i++) {
    const a = LATIN_TO_BOPOMOFO[i][0];
    const b = LATIN_TO_BOPOMOFO[i][1];
    out = repl(out, a, b);
    out = repl(out, a.toUpperCase(), b);
  }
  return out;
}

/** Tail shared by `cjke_cleaners2` / `zh_ja_mixture_cleaners`. */
export function cleanerTail(s: string): string {
  let out = s;
  while (out.length > 0 && isWhitespace(out.charAt(out.length - 1))) {
    out = out.substring(0, out.length - 1);
  }
  if (out.length > 0 && PUNCT_CHARS.indexOf(out.charAt(out.length - 1)) < 0) {
    out += '.';
  }
  return out;
}

/** Chinese, `cjke_cleaners2` branch (`chinese_to_ipa`). */
export function zhPhonemes(text: string, t: G2pTables): string {
  let out = zhBopomofo(text, t);
  for (let i = 0; i < BOPOMOFO_TO_IPA.length; i++) {
    out = repl(out, BOPOMOFO_TO_IPA[i][0], BOPOMOFO_TO_IPA[i][1]);
  }
  out = ruleI(out, 'j');
  out = ruleU(out);
  out = ruleRetroflex1(out, 'sɹ');
  out = ruleRetroflex2(out, 's');
  return cleanerTail(out);
}

/** Chinese, `zh_ja_mixture_cleaners` branch (`chinese_to_romaji`). */
export function zhRomajiPhonemes(text: string, t: G2pTables): string {
  let out = zhBopomofo(text, t);
  for (let i = 0; i < BOPOMOFO_TO_ROMAJI.length; i++) {
    out = repl(out, BOPOMOFO_TO_ROMAJI[i][0], BOPOMOFO_TO_ROMAJI[i][1]);
  }
  out = ruleI(out, 'y');
  out = ruleU(out);
  out = ruleRetroflex1(out, 'ʦsɹ');
  out = ruleRetroflex2(out, 'ʦs');
  return cleanerTail(out);
}

// ------------------------------------------------------------------ japanese
/**
 * Markers around a kana string that came from the kanji dictionary.  Inside
 * them は/へ are literal (`花` = はな), not topic particles, and they are never
 * part of the output phoneme string.
 */
const READ_START: string = '\ue000';
const READ_END: string = '\ue001';

/** Characters that can be ignored when deciding "the input is a single kanji". */
const JA_IGNORABLE: string = ' \t\r\n\u3000、。，．！？!?,.;:：；～〜…「」『』（）()[]【】';

export function isKanjiChar(ch: string): boolean {
  const o = ch.charCodeAt(0);
  return (o >= 0x4e00 && o <= 0x9fff) || o === 0x3005 || (o >= 0x3400 && o <= 0x4dbf);
}

interface JaMatch {
  len: number;
  reading: string;
}

function noMatch(): JaMatch {
  return { len: 0, reading: '' };
}

/** Longest dictionary match starting at `i` (word first, single char last). */
function longestJaMatch(text: string, i: number, t: G2pTables): JaMatch {
  const n = text.length;
  const top = Math.min(t.jaKanjiMax, n - i);
  for (let len = top; len >= 2; len--) {
    const v = t.jaKanji[text.substring(i, i + len)];
    if (v !== undefined) {
      return { len: len, reading: v };
    }
  }
  const one = t.jaKanji[text.charAt(i)];
  if (one !== undefined) {
    return { len: 1, reading: one };
  }
  return noMatch();
}

/**
 * Kanji/word -> hiragana with longest-match segmentation.
 *
 * A match that *starts* with kana (お金, お茶, お願い) is dropped when a
 * kanji-anchored match found a bit further on reaches at least as far — that
 * guards against dictionary entries that only exist because two words were
 * glued together (「さい」+「少」-> さい少, 「な」+「種」-> な種), which are very
 * common in ja dictionaries and would otherwise beat the real segmentation.
 */
export function jaKanjiToKana(text: string, t: G2pTables): string {
  if (t.jaKanjiMax <= 0) {
    return text;
  }
  let out = '';
  let i = 0;
  const n = text.length;
  while (i < n) {
    const hit = longestJaMatch(text, i, t);
    if (hit.len === 0) {
      out += text.charAt(i);
      i++;
      continue;
    }
    if (!isKanjiChar(text.charAt(i))) {
      const end = i + hit.len;
      let k = -1;
      for (let j = i + 1; j < end; j++) {
        if (isKanjiChar(text.charAt(j))) {
          k = j;
          break;
        }
      }
      if (k >= 0) {
        const alt = longestJaMatch(text, k, t);
        if (alt.len > 0 && k + alt.len > end) {
          out += text.charAt(i);
          i++;
          continue;
        }
      }
    }
    out += READ_START + hit.reading + READ_END;
    i += hit.len;
  }
  return out;
}

/** If the whole text is exactly one kanji (punctuation ignored), its solo reading. */
export function soloKanjiReading(text: string, t: G2pTables): string {
  if (t.jaKanjiMax <= 0) {
    return '';
  }
  let found = '';
  let count = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text.charAt(i);
    if (JA_IGNORABLE.indexOf(ch) >= 0) {
      continue;
    }
    if (!isKanjiChar(ch) || count > 0) {
      return '';
    }
    found = ch;
    count = 1;
  }
  if (count !== 1) {
    return '';
  }
  const v = t.jaKanjiSolo[found];
  return v === undefined ? '' : v;
}

export function katakanaToHiragana(s: string): string {
  let out = '';
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    out += (c >= 0x30a1 && c <= 0x30f6) ? String.fromCharCode(c - 0x60) : s.charAt(i);
  }
  return out;
}

function jaPunct(ch: string): string {
  for (let i = 0; i < JA_PUNCT.length; i++) {
    if (JA_PUNCT[i][0] === ch) {
      return JA_PUNCT[i][1];
    }
  }
  return '\u0000';
}

/**
 * katakana -> hiragana, remembering which ハ/ヘ were written in katakana: a
 * katakana ハ is never the topic particle (it is read `ha`), while hiragana は/へ
 * in mid-phrase are usually particles (`wa`/`e`).  pyopenjtalk decides this from
 * its dictionary; this flag recovers the part of it that spelling carries.
 */
interface JaNorm {
  text: string;
  kata: boolean[];
}

function jaNormalize(s: string): JaNorm {
  let text = '';
  const kata: boolean[] = [];
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c === 0x30cf || c === 0x30d8) {
      text += String.fromCharCode(c - 0x60);
      kata.push(true);
    } else if (c >= 0x30a1 && c <= 0x30f6) {
      text += String.fromCharCode(c - 0x60);
      kata.push(false);
    } else {
      text += s.charAt(i);
      kata.push(false);
    }
  }
  return { text: text, kata: kata };
}

function jaRomaji(kana: string, table: Record<string, string>, kata: boolean[] | null): string {
  const toks: string[] = [];
  let i = 0;
  const n = kana.length;
  let phraseStart = true;
  let prevParticle = false;
  let inReading = false;
  while (i < n) {
    const ch = kana.charAt(i);
    if (ch === READ_START) {
      inReading = true;
      i++;
      continue;
    }
    if (ch === READ_END) {
      inReading = false;
      phraseStart = false;
      prevParticle = false;
      i++;
      continue;
    }
    if (ch === 'っ') {
      toks.push('Q');
      phraseStart = false;
      prevParticle = false;
      i++;
      continue;
    }
    if (ch === 'ー') {
      let v = '';
      for (let k = toks.length - 1; k >= 0; k--) {
        if (VOWELS.indexOf(toks[k]) >= 0) {
          v = toks[k];
          break;
        }
      }
      toks.push(v !== '' ? v : 'o');
      phraseStart = false;
      prevParticle = false;
      i++;
      continue;
    }
    const rep = jaPunct(ch);
    if (rep !== '\u0000') {
      if (rep !== '') {
        toks.push(rep);
      }
      phraseStart = true;
      prevParticle = false;
      i++;
      continue;
    }
    if (ch === ' ' || ch === '\u3000') {
      phraseStart = true;
      prevParticle = false;
      i++;
      continue;
    }
    if (ch === 'は') {
      const literal = inReading || phraseStart || prevParticle ||
        (kata !== null && kata[i] === true);
      if (literal) {
        toks.push('h');
        toks.push('a');
        prevParticle = false;
      } else {
        toks.push('w');
        toks.push('a');
        prevParticle = true;
      }
      phraseStart = false;
      i++;
      continue;
    }
    if (ch === 'へ') {
      const literal = inReading || phraseStart || prevParticle ||
        (kata !== null && kata[i] === true);
      if (literal) {
        toks.push('h');
        toks.push('e');
        prevParticle = false;
      } else {
        toks.push('e');
        prevParticle = true;
      }
      phraseStart = false;
      i++;
      continue;
    }
    if (ch === 'を') {
      toks.push('o');
      phraseStart = false;
      prevParticle = true;
      i++;
      continue;
    }
    let hitLen = 0;
    let hitVal = '';
    for (let L = 2; L >= 1; L--) {
      const cand = kana.substring(i, i + L);
      const v = table[cand];
      if (v !== undefined) {
        hitLen = L;
        hitVal = v;
        break;
      }
    }
    if (hitLen === 0) {
      i++;
      continue;
    }
    const parts = hitVal.split(' ');
    for (let k = 0; k < parts.length; k++) {
      toks.push(parts[k]);
    }
    phraseStart = false;
    prevParticle = false;
    i += hitLen;
  }
  let out = '';
  for (let k = 0; k < toks.length; k++) {
    out += toks[k];
  }
  return out;
}

function jaSokuon(s: string): string {
  let out = '';
  let i = 0;
  while (i < s.length) {
    const c = s.charAt(i);
    if (c === 'Q' && i + 1 < s.length) {
      const nx = s.charAt(i + 1);
      if (nx === 'k' || nx === 'g') {
        out += 'k#' + nx;
        i += 2;
        continue;
      }
      if (nx === 't' || nx === 'd' || nx === 'j' || nx === 'ʧ') {
        out += 't#' + nx;
        i += 2;
        continue;
      }
      if (nx === 's' || nx === 'ʃ') {
        out += 's' + nx;
        i += 2;
        continue;
      }
      if (nx === 'p' || nx === 'b') {
        out += 'p#' + nx;
        i += 2;
        continue;
      }
    }
    out += c;
    i++;
  }
  return out;
}

function jaHatsuon(s: string): string {
  let out = '';
  let i = 0;
  while (i < s.length) {
    const c = s.charAt(i);
    if (c === 'N' && i + 1 < s.length) {
      const nx = s.charAt(i + 1);
      if (nx === 'p' || nx === 'b' || nx === 'm') {
        out += 'm' + nx;
        i += 2;
        continue;
      }
      if (nx === 't' || nx === 'd' || nx === 'n') {
        out += 'n' + nx;
        i += 2;
        continue;
      }
      if (nx === 'ʧ' || nx === 'ʥ' || nx === 'j') {
        out += 'n^' + nx;
        i += 2;
        continue;
      }
      if (nx === 'k' || nx === 'g') {
        out += 'ŋ' + nx;
        i += 2;
        continue;
      }
    }
    out += c;
    i++;
  }
  return out;
}

/** Voiceless obstruents: an i/u right after one of these can be devoiced. */
const JA_VOICELESS_PREV: string = 'ksthpʃʧʦf';
/** ...and one right before one of these (`Q` = っ / `cl`, also a voiceless stop). */
const JA_VOICELESS_NEXT: string = 'ksthpʃʧʦfQ';

function isAsciiLetter(ch: string): boolean {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
}

/**
 * Japanese devoicing, the way pyopenjtalk labels it: an `i`/`u` between two
 * voiceless consonants — or right after one at the end of the phrase — comes
 * out as `I`/`U`.  `text/japanese.py` then writes them `i*`/`ɯ*` (IPA) or keeps
 * the capitals (`zh_ja_mixture_cleaners` romaji).  Matching this matters for
 * both frontends: `I`/`U` are separate symbols of the 68- and 52-symbol tables.
 *
 * The real rule also depends on mecab word/accent boundaries, which the device
 * has no dictionary for; "between voiceless consonants, or before a pause" gets
 * 6/1093 characters wrong on the §19 corpus instead of 47.
 */
function jaDevoice(s: string): string {
  let out = '';
  const n = s.length;
  for (let i = 0; i < n; i++) {
    const c = s.charAt(i);
    if (c === 'i' || c === 'u') {
      const prev = i > 0 ? s.charAt(i - 1) : '';
      const nx = i + 1 < n ? s.charAt(i + 1) : '';
      const nextVoiceless = nx === '' || JA_VOICELESS_NEXT.indexOf(nx) >= 0 ||
        !isAsciiLetter(nx);
      if (prev.length === 1 && JA_VOICELESS_PREV.indexOf(prev) >= 0 && nextVoiceless) {
        out += c === 'i' ? 'I' : 'U';
        continue;
      }
    }
    out += c;
  }
  return out;
}

export function jaPhonemes(text: string, t: G2pTables): string {
  const solo = soloKanjiReading(text, t);
  let marked: string;
  if (solo !== '') {
    marked = READ_START + solo + READ_END;
  } else {
    marked = jaKanjiToKana(text, t);
  }
  const norm = jaNormalize(marked);
  let s = jaRomaji(norm.text, t.jaKana, norm.kata);
  s = jaDevoice(s);
  s = jaSokuon(s);
  s = jaHatsuon(s);
  for (let i = 0; i < ROMAJI_TO_IPA2.length; i++) {
    s = repl(s, ROMAJI_TO_IPA2[i][0], ROMAJI_TO_IPA2[i][1]);
  }
  s = repl(s, '...', '\u2026');
  return cleanerTail(s);
}

/**
 * Japanese, `zh_ja_mixture_cleaners` branch.  cleaners.py only does
 * `japanese_to_romaji_with_accent(...).replace('ts','ʦ').replace('u','ɯ')`:
 * **no** sokuon/hatsuon rewrite and **no** `_romaji_to_ipa2`, so `Q` (っ) and
 * `N` (ん) stay literal — both are real symbols of the 52-symbol inventory.
 */
export function jaRomajiPhonemes(text: string, t: G2pTables): string {
  const solo = soloKanjiReading(text, t);
  let marked: string;
  if (solo !== '') {
    marked = READ_START + solo + READ_END;
  } else {
    marked = jaKanjiToKana(text, t);
  }
  const norm = jaNormalize(marked);
  let s = jaRomaji(norm.text, t.jaKana, norm.kata);
  s = jaDevoice(s);
  s = repl(s, 'ts', 'ʦ');
  s = repl(s, 'u', 'ɯ');
  s = repl(s, '...', '\u2026');
  return cleanerTail(s);
}

// --------------------------------------------------------------- ids / dur
/** Compatibility wrapper: map onto the built-in (Tong) table. */
export function phonemesToIds(ph: string, t: G2pTables): number[] {
  return mapPhonemes(ph, t.builtin).ids;
}

/** add_blank: 音素 0 音素 0 ... 0 (N phonemes -> 2N+1 tokens) */
export function intersperse(ids: number[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < ids.length; i++) {
    out.push(0);
    out.push(ids[i]);
  }
  out.push(0);
  return out;
}

/**
 * Blank context class of a blank token: 3 = punctuation both sides, 2 = after
 * punctuation, 1 = before punctuation, 0 = between two real phonemes.
 * Symbol-based (not id-based), so it works for any model inventory.
 */
export function blankClass(ids: number[], k: number, st: SymTab): number {
  const prev = k > 0 ? symbolOf(ids[k - 1], st) : '';
  const next = k + 1 < ids.length ? symbolOf(ids[k + 1], st) : '';
  const prevP = prev === '' || isPunctSym(prev);
  const nextP = next === '' || isPunctSym(next);
  if (prevP && nextP) {
    return 3;
  }
  if (prevP) {
    return 2;
  }
  if (nextP) {
    return 1;
  }
  return 0;
}

function bump(cnt: Map<string, number>, key: string): void {
  const c = cnt.get(key);
  cnt.set(key, c === undefined ? 1 : c + 1);
}

function baseDur(ids: number[], k: number, d: DurTable, st: SymTab): number {
  let v: number | undefined;
  if (ids[k] === 0) {
    v = d.blank.get('b' + blankClass(ids, k, st).toString());
  } else {
    v = d.sym.get(symbolOf(ids[k], st));
  }
  if (v === undefined) {
    return d.fallback;
  }
  return v;
}

/**
 * Per-token durations: per-symbol LUT for the shape, scaled so the total
 * matches the sentence-level ridge model (counts per symbol / blank class).
 * A symbol the table does not know falls back to the global mean, so an
 * inventory the LUT was not fitted on still produces sensible pacing.
 */
export function tokenDurations(ids: number[], d: DurTable, st: SymTab): number[] {
  const base: number[] = zeros(ids.length);
  let baseSum = 0;
  const cnt: Map<string, number> = new Map<string, number>();
  for (let k = 0; k < ids.length; k++) {
    const b = baseDur(ids, k, d, st);
    base[k] = b;
    baseSum += b;
    bump(cnt, symbolOf(ids[k], st));
    if (ids[k] === 0) {
      bump(cnt, '@b' + blankClass(ids, k, st).toString());
    }
  }
  // Sentence-level derived features (fitted in symbol space by
  // tools/make_ondevice_model.py; the pack's reg.keys picks whichever it wants):
  // length / log-length / 1-length describe the "fixed overhead vs per-mora
  // rate" effect, and the first/last blank carry the phrase-final lengthening.
  const n = ids.length;
  cnt.set('@n', n);
  cnt.set('@logn', Math.log(Math.max(n, 1)));
  cnt.set('@invn', 1.0 / Math.max(n, 1));
  cnt.set('@n2', n * n);
  cnt.set('@bfirst', 1.0);
  cnt.set('@blast', 1.0);
  if (ids.length > 0 && ids[0] === 0) {
    cnt.set('@b_first', 1.0);
  }
  if (ids.length > 0 && ids[ids.length - 1] === 0) {
    cnt.set('@b_last', 1.0);
  }
  const keys = d.keys;
  const w = d.weights;
  let pred = w.length > keys.length ? w[keys.length] : baseSum;
  for (let i = 0; i < keys.length; i++) {
    const c = cnt.get(keys[i]);
    if (c !== undefined) {
      pred += c * w[i];
    }
  }
  let factor = baseSum > 1e-6 ? pred / baseSum : 1.0;
  if (factor < 0.4) {
    factor = 0.4;
  } else if (factor > 3.0) {
    factor = 3.0;
  }
  const out: number[] = zeros(ids.length);
  for (let k = 0; k < ids.length; k++) {
    out[k] = base[k] * factor;
  }
  return out;
}

/** Padded `dur` tensor (T_TEXT), scaled by length_scale = 1/speed. */
export function durVector(ids: number[], d: DurTable, st: SymTab, lengthScale: number): Float32Array {
  const dur = tokenDurations(ids, d, st);
  const out = new Float32Array(T_TEXT);
  const n = Math.min(dur.length, T_TEXT);
  for (let i = 0; i < n; i++) {
    out[i] = dur[i] * lengthScale;
  }
  return out;
}

/** `i<id>` (old format) / `b<k>` -> symbol-space reg key ('' = unusable). */
function oldRegKey(key: string, st: SymTab | null): string {
  if (key.length < 2) {
    return '';
  }
  const head = key.charAt(0);
  const n = Number.parseInt(key.substring(1), 10);
  if (!Number.isFinite(n) || n < 0) {
    return '';
  }
  if (head === 'b') {
    return n <= 3 ? '@b' + n.toString() : '';
  }
  if (head === 'i') {
    if (st === null) {
      return '';
    }
    return symbolOf(n, st);
  }
  return '';
}

function putNum(dst: Map<string, number>, src: Record<string, number>): void {
  const ks = Object.keys(src);
  for (let i = 0; i < ks.length; i++) {
    const v = src[ks[i]];
    if (typeof v === 'number' && Number.isFinite(v)) {
      dst.set(ks[i], v);
    }
  }
}

/**
 * Parse a duration table.  Accepts both the legacy id-keyed rawfile format
 * (`ids: {<id>: mean}`, `reg.keys: ["i12","b0"]`, converted through `st`, the
 * table it was fitted on) and the symbol-keyed format shipped inside model
 * packs (`sym: {"a": 4.1}`, `reg.keys: ["a","@b0"]`, `st` unused).
 */
export function durFromJson(raw: string, st: SymTab | null): DurTable {
  const probe = JSON.parse(raw) as Record<string, Object>;
  const symField = probe['sym'];
  const lang = probe['lang'];
  const fb = probe['fallback'];
  const out: DurTable = {
    lang: lang === undefined || lang === null ? '' : `${lang}`,
    fallback: typeof fb === 'number' ? fb as number : 3.0,
    sym: new Map<string, number>(),
    blank: new Map<string, number>(),
    keys: [],
    weights: []
  };
  if (typeof out.fallback !== 'number' || !Number.isFinite(out.fallback)) {
    out.fallback = 3.0;
  }
  if (symField !== undefined && symField !== null) {
    const r = JSON.parse(raw) as DurRawSym;
    putNum(out.sym, r.sym);
    putNum(out.blank, r.blank);
    for (let i = 0; i < r.reg.keys.length; i++) {
      out.keys.push(r.reg.keys[i]);
    }
    for (let i = 0; i < r.reg.weights.length; i++) {
      out.weights.push(r.reg.weights[i]);
    }
    return out;
  }
  const r = JSON.parse(raw) as DurRawIds;
  putNum(out.blank, r.blank);
  const idKeys = Object.keys(r.ids);
  for (let i = 0; i < idKeys.length; i++) {
    const id = Number.parseInt(idKeys[i], 10);
    if (!Number.isFinite(id) || id <= 0 || st === null) {
      continue;
    }
    const sym = symbolOf(id, st);
    const v = r.ids[idKeys[i]];
    if (sym !== '' && typeof v === 'number' && Number.isFinite(v)) {
      out.sym.set(sym, v);
    }
  }
  for (let i = 0; i < r.reg.keys.length; i++) {
    const k = oldRegKey(r.reg.keys[i], st);
    if (k !== '') {
      out.keys.push(k);
      out.weights.push(r.reg.weights[i]);
    }
  }
  // the intercept is the last weight, after all features
  if (r.reg.weights.length > 0) {
    out.weights.push(r.reg.weights[r.reg.weights.length - 1]);
  }
  return out;
}

// ------------------------------------------------------------------ loading
export function buildTables(symJson: string, zhCharJson: string, zhPhraseJson: string,
  zhJiebaJson: string, jaKanaJson: string, durZhJson: string, durJaJson: string): G2pTables {
  const meta = JSON.parse(symJson) as SymbolsMeta;
  const zhChar = JSON.parse(zhCharJson) as Record<string, string>;
  const zhPhrase = JSON.parse(zhPhraseJson) as Record<string, string>;
  const zhJieba = JSON.parse(zhJiebaJson) as Record<string, number>;
  const jaKana = JSON.parse(jaKanaJson) as Record<string, string>;
  const builtin: SymTab = symTab(meta.symbols);
  // duration tables may be id-keyed (rawfile) or symbol-keyed (model packs)
  const durZh = durFromJson(durZhJson, builtin);
  const durJa = durFromJson(durJaJson, builtin);
  const phraseKeys: Map<string, boolean> = new Map<string, boolean>();
  let phraseMax = 2;
  // Object.keys is O(n) once; the phrase dict is ~45k entries
  const pkeys = Object.keys(zhPhrase);
  for (let i = 0; i < pkeys.length; i++) {
    phraseKeys.set(pkeys[i], true);
    if (pkeys[i].length > phraseMax) {
      phraseMax = pkeys[i].length;
    }
  }
  return {
    symbols: meta.symbols,
    builtin: builtin,
    zhChar: zhChar,
    zhPhrase: zhPhrase,
    zhJieba: zhJieba,
    jiebaTotal: meta.jieba_total,
    jaKana: jaKana,
    jaKanji: {},
    jaKanjiSolo: {},
    jaKanjiMax: 0,
    jaKanjiCount: 0,
    phraseMax: phraseMax,
    phraseKeys: phraseKeys,
    durZh: durZh,
    durJa: durJa
  };
}

/**
 * Attach the Japanese kanji dictionary (rawfile `ja_kanji.json` + `ja_kanji_solo.json`).
 * Kept out of `buildTables` so the kanji table (~12 MB of JSON) can be loaded
 * lazily on the first Japanese request and the existing kana/Chinese path keeps
 * its old load time.
 */
export function applyJaKanji(t: G2pTables, kanjiJson: string, soloJson: string): void {
  const kanji = JSON.parse(kanjiJson) as Record<string, string>;
  t.jaKanji = kanji;
  t.jaKanjiSolo = JSON.parse(soloJson) as Record<string, string>;
  let maxLen = 2;
  const keys = Object.keys(kanji);
  for (let i = 0; i < keys.length; i++) {
    if (keys[i].length > maxLen) {
      maxLen = keys[i].length;
    }
  }
  t.jaKanjiMax = keys.length > 0 ? maxLen : 0;
  t.jaKanjiCount = keys.length;
}

/** Phoneme string for one language through the requested frontend family. */
export function phonemesFor(text: string, lang: string, t: G2pTables, fe: string): string {
  if (lang !== 'zh') {
    return fe === FE_ROMAJI ? jaRomajiPhonemes(text, t) : jaPhonemes(text, t);
  }
  return fe === FE_ROMAJI ? zhRomajiPhonemes(text, t) : zhPhonemes(text, t);
}

/** Phonemes -> `st` ids -> add_blank, plus the drop accounting. */
export function idsFor(text: string, lang: string, t: G2pTables, fe: string, st: SymTab): MapOut {
  const m = mapPhonemes(phonemesFor(text, lang, t, fe), st);
  const out: MapOut = { ids: intersperse(m.ids), kept: m.kept, dropped: m.dropped, lost: m.lost };
  return out;
}

export function durFor(text: string, lang: string, t: G2pTables, fe: string, st: SymTab,
  speed: number): Float32Array {
  const ids = idsFor(text, lang, t, fe, st).ids;
  const d = lang === 'zh' ? t.durZh : t.durJa;
  return durVector(ids, d, st, 1.0 / speed);
}
