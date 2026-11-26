import { common } from '@kit.AbilityKit';
import { util } from '@kit.ArkTS';
import { hilog } from '@kit.PerformanceAnalysisKit';
import {
  G2pTables, SymTab, DurTable, MapOut, buildTables, applyJaKanji, symTab, durFromJson,
  phonemesFor, idsFor, durVector, tokenDurations, FE_IPA
} from './G2pCore';

const TAG: string = 'VitsOnDevice';
/** rawfile directory with the JSON tables (tools/g2p_export.py, tools/g2p_kanji_build.py). */
const RAW_DIR: string = 'g2p';
/** Always loaded (Chinese jieba/pypinyin + kana + symbols + durations). */
const FILES: string[] = ['symbols.json', 'zh_char.json', 'zh_phrase.json', 'zh_jieba.json',
  'ja_kana.json', 'dur_zh.json', 'dur_ja.json'];
/** Japanese kanji dictionary: loaded lazily on the first `lang == 'ja'` request. */
const JA_FILES: string[] = ['ja_kanji.json', 'ja_kanji_solo.json'];

function logI(msg: string): void {
  hilog.info(0x0000, TAG, '%{public}s', msg);
}

function errText(e: Object): string {
  try {
    const be = e as Error;
    if (be !== undefined && be !== null && be.message !== undefined) {
      return be.message;
    }
  } catch (ignored) {
  }
  return `${e}`;
}

/**
 * What a model wants from the G2P (`model.json` + the pack's own duration
 * table).  `symbols` empty means "the built-in Tong inventory"; `durZh/durJa`
 * empty means "use the built-in duration model", which is what old packages
 * that were built before §19 have.
 */
export interface G2pTarget {
  id: string;
  symbols: string[];
  /** FE_IPA (`cjke_cleaners2`) or FE_ROMAJI (`zh_ja_mixture_cleaners`). */
  frontend: string;
  durZh: string;
  durJa: string;
}

/** The built-in Tong model: 68-symbol `cjke_cleaners2`, ids == G2P's own table. */
export function builtinTarget(): G2pTarget {
  return { id: 'Tong', symbols: [], frontend: FE_IPA, durZh: '', durJa: '' };
}

/**
 * Device-side G2P: loads the rawfile tables once (lazy), then maps arbitrary
 * text -> phonemes -> **the target model's** symbol ids (add_blank) -> per-token
 * durations.
 *
 * Japanese accepts both kana and kanji: the kanji table (word -> hiragana,
 * longest match + single-char fallback) is attached on first Japanese use so
 * the Chinese/kana path keeps its original load time.
 */
export interface G2pSpeech {
  phonemes: string;
  ids: number[];
  dur: Float32Array;
  /** tokens actually fed to text2mel (may be truncated to the graph axis). */
  tokens: number;
  truncated: boolean;
  /** phonemes that found a symbol in the target table */
  kept: number;
  /** phonemes dropped because the target model has no such symbol */
  dropped: number;
  /** distinct dropped phonemes, first-seen order */
  lost: string;
}

export class G2p {
  private tables: G2pTables | null = null;
  private loadMs: number = 0;
  private ctx: common.UIAbilityContext | null = null;
  private jaTried: boolean = false;
  private jaReady: boolean = false;
  private jaLoadMs: number = 0;
  /** `<modelId>:<lang>` -> duration table (pack-provided or the built-in one). */
  private durCache: Map<string, DurTable> = new Map<string, DurTable>();
  /** modelId -> parsed symbol table */
  private symCache: Map<string, SymTab> = new Map<string, SymTab>();
  /** `<modelId>:<lang>` keys whose drop line has already been logged. */
  private dropLogged: Map<string, boolean> = new Map<string, boolean>();

  isReady(): boolean {
    return this.tables !== null;
  }

  private readRaw(ctx: common.UIAbilityContext, name: string): string {
    const bytes: Uint8Array = ctx.resourceManager.getRawFileContentSync(`${RAW_DIR}/${name}`);
    const decoder = util.TextDecoder.create('utf-8');
    return decoder.decodeToString(bytes);
  }

  /** Idempotent; loads ~10 MB of JSON (jieba dict dominates) on first use. */
  load(ctx: common.UIAbilityContext): boolean {
    if (this.tables !== null) {
      return true;
    }
    this.ctx = ctx;
    const t0 = Date.now();
    try {
      const texts: string[] = [];
      for (let i = 0; i < FILES.length; i++) {
        texts.push(this.readRaw(ctx, FILES[i]));
      }
      const tables = buildTables(texts[0], texts[1], texts[2], texts[3], texts[4], texts[5], texts[6]);
      this.tables = tables;
      this.loadMs = Date.now() - t0;
      logI(`[g2p] tables loaded in ${this.loadMs}ms: symbols=${tables.symbols.length} ` +
        `char=${Object.keys(tables.zhChar).length} ` +
        `phrase=${tables.phraseKeys.size} jieba=${tables.jiebaTotal} ` +
        `kana=${Object.keys(tables.jaKana).length}`);
      return true;
    } catch (e) {
      logI(`[g2p] load failed: ${errText(e)}`);
      this.tables = null;
      return false;
    }
  }

  /**
   * Attach `ja_kanji.json` + `ja_kanji_solo.json` on first Japanese request.
   * Failure is non-fatal: kana still works, unknown kanji are skipped instead
   * of throwing (the UI decides whether that is an error).
   */
  private ensureJa(): void {
    const tables = this.tables;
    if (tables === null || this.jaTried) {
      return;
    }
    this.jaTried = true;
    const ctx = this.ctx;
    if (ctx === null) {
      return;
    }
    const t0 = Date.now();
    try {
      const kanji = this.readRaw(ctx, JA_FILES[0]);
      const solo = this.readRaw(ctx, JA_FILES[1]);
      applyJaKanji(tables, kanji, solo);
      this.jaReady = true;
      this.jaLoadMs = Date.now() - t0;
      logI(`[g2p] ja_kanji loaded in ${this.jaLoadMs}ms: words=${tables.jaKanjiCount} ` +
        `solo=${Object.keys(tables.jaKanjiSolo).length} maxlen=${tables.jaKanjiMax}`);
    } catch (e) {
      logI(`[g2p] ja_kanji load failed (kana only): ${errText(e)}`);
      this.jaReady = false;
    }
  }

  getLoadMs(): number {
    return this.loadMs;
  }

  /** Milliseconds spent on the lazy Japanese kanji table (0 if not needed yet). */
  getJaLoadMs(): number {
    return this.jaLoadMs;
  }

  hasKanjiTable(): boolean {
    return this.jaReady;
  }

  private require(): G2pTables {
    if (this.tables === null) {
      throw new Error('G2P tables not loaded');
    }
    return this.tables;
  }

  private tablesFor(lang: string): G2pTables {
    if (lang === 'ja') {
      this.ensureJa();
    }
    return this.require();
  }

  /** The phoneme table this G2P was distilled for (Tong / `cjke_cleaners2`, 68). */
  symbols(): string[] {
    return this.require().symbols;
  }

  /**
   * The ids a model package can consume: its own `symbols` when it has some,
   * otherwise the built-in Tong table.
   */
  targetTable(target: G2pTarget | null): SymTab {
    const t = this.require();
    if (target === null || target.symbols.length === 0) {
      return t.builtin;
    }
    const hit = this.symCache.get(target.id);
    if (hit !== undefined) {
      return hit;
    }
    const st = symTab(target.symbols);
    this.symCache.set(target.id, st);
    return st;
  }

  /**
   * Duration table for the target: the symbol-keyed table the packer fitted on
   * that very model (`g2p_dur_<lang>.json`), else the built-in Tong one.  The
   * keys are symbols, so the built-in table still paces a foreign inventory —
   * symbols it never saw use its global mean.
   */
  durTableFor(target: G2pTarget | null, lang: string): DurTable {
    const tables = this.require();
    if (target === null) {
      return lang === 'zh' ? tables.durZh : tables.durJa;
    }
    const key = `${target.id}:${lang}`;
    const hit = this.durCache.get(key);
    if (hit !== undefined) {
      return hit;
    }
    const raw = lang === 'zh' ? target.durZh : target.durJa;
    let table: DurTable = lang === 'zh' ? tables.durZh : tables.durJa;
    if (raw.length > 0) {
      try {
        table = durFromJson(raw, null);
        logI(`[g2p] ${target.id} dur_${lang}: ${table.sym.size} symbols, ` +
          `${table.keys.length} reg keys, fallback ${table.fallback.toFixed(2)}`);
      } catch (e) {
        logI(`[g2p] ${target.id} dur_${lang} 解析失败，用内置时长：${errText(e)}`);
      }
    }
    this.durCache.set(key, table);
    return table;
  }

  /** Log a model's unmappable phonemes once (per model + language). */
  private noteDrops(target: G2pTarget | null, lang: string, kept: number, dropped: number,
    lost: string[]): void {
    if (target === null || dropped <= 0) {
      return;
    }
    const key = `${target.id}:${lang}`;
    if (this.dropLogged.get(key) === true) {
      return;
    }
    this.dropLogged.set(key, true);
    const total = kept + dropped;
    const pct = total > 0 ? (100.0 * dropped / total).toFixed(1) : '0.0';
    logI(`[g2p] 降级：${target.id} 的 ${target.symbols.length} 符号表里没有 ` +
      `${lost.join(' ')} —— 丢弃 ${dropped}/${total} 个音素（${pct}%），其余照常合成`);
  }

  /** Phoneme string for the target's frontend (already has the cleaner's tail). */
  phonemes(text: string, lang: string, target: G2pTarget | null): string {
    const fe = target === null ? FE_IPA : target.frontend;
    return phonemesFor(text, lang, this.tablesFor(lang), fe);
  }

  /** add_blank id sequence (0 id 0 id ... 0) in the target's own table. */
  ids(text: string, lang: string, target: G2pTarget | null): number[] {
    const m: MapOut = idsFor(text, lang, this.tablesFor(lang), this.frontendOf(target),
      this.targetTable(target));
    return m.ids;
  }

  /**
   * Cheap inventory probe for the UI guard: how many phonemes of `text` the
   * target table can take.  Uses the already-loaded tables only (no Japanese
   * kanji dictionary), so callers should pass kana for `lang == 'ja'`.
   */
  mapStats(text: string, lang: string, target: G2pTarget | null): MapOut {
    return idsFor(text, lang, this.require(), this.frontendOf(target), this.targetTable(target));
  }

  private frontendOf(target: G2pTarget | null): string {
    if (target === null) {
      return FE_IPA;
    }
    return target.frontend.length > 0 ? target.frontend : FE_IPA;
  }

  /** Raw (unpadded) durations, for logging / mel-frame estimates. */
  durationRaw(text: string, lang: string, target: G2pTarget | null): number[] {
    const t = this.tablesFor(lang);
    const st = this.targetTable(target);
    const m = idsFor(text, lang, t, this.frontendOf(target), st);
    return tokenDurations(m.ids, this.durTableFor(target, lang), st);
  }

  /**
   * One-shot: phonemes + ids + dur tensor, truncated to the 512-token axis
   * (keep an even length so the sequence still ends on an add_blank 0).
   * Phonemes missing from the target table are dropped (and logged once).
   */
  speech(text: string, lang: string, speed: number, target: G2pTarget | null): G2pSpeech {
    const t = this.tablesFor(lang);
    const st = this.targetTable(target);
    const fe = this.frontendOf(target);
    const ph = phonemesFor(text, lang, t, fe);
    const m = idsFor(text, lang, t, fe, st);
    let ids = m.ids;
    let truncated = false;
    if (ids.length > 511) {
      ids = ids.slice(0, 510);
      truncated = true;
    }
    this.noteDrops(target, lang, m.kept, m.dropped, m.lost);
    // NOTE: the text2mel graph itself multiplies `dur` by `length_scale`, so the
    // vector handed over must be UNSCALED (speed is applied exactly once, there).
    const dur = durVector(ids, this.durTableFor(target, lang), st, 1.0);
    const out: G2pSpeech = {
      phonemes: ph,
      ids: ids,
      dur: dur,
      tokens: ids.length,
      truncated: truncated,
      kept: m.kept,
      dropped: m.dropped,
      lost: m.lost.join('')
    };
    return out;
  }
}
