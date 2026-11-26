import { common } from '@kit.AbilityKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { media } from '@kit.MediaKit';
import { picker } from '@kit.CoreFileKit';
import {
  NativeVits, NativeTestResult, TierBenchRow, NativeModelSpec, BUILTIN_SPEC,
  NATIVE_THREADS, NATIVE_AFFINITY, LongTask, LongProgress, LongResult, SpeechSegment, TIER_MARGIN
} from '../vits/NativeVits';
import {
  splitText, bisectChunk, phonemeBudget, describeSplit, SplitResult, MAX_SEG_FRAMES
} from '../vits/TextSplitter';
import {
  VitsModelInfo, VitsPrompt, ImportResult, ImportTask, ImportProgress, IMPORT_CANCELLED,
  builtinModel, scanImported, importModelZip, deleteModel, promptFor, packDur, formatBytes
} from '../vits/OnDeviceModel';
import { G2p, G2pTarget, builtinTarget } from '../vits/G2p';
import { frontendFor, frontendFromSymbols, FE_IPA } from '../vits/G2pCore';

const TAG: string = 'VitsOnDevice';

/** What the composer hands to the native pipeline (G2P or packaged demo). */
interface Speech {
  ids: number[];
  dur: Float32Array;
  text: string;
  g2p: boolean;
  tokens: number;
}

/**
 * Verdict of the §19 gate: can the on-device G2P feed *this* model/cleaner?
 * `ok` = a known cleaner **and** the phonemes map onto the model's own symbols.
 */
interface G2pGuard {
  ok: boolean;
  /** FE_IPA / FE_ROMAJI ('' when unsupported) */
  frontend: string;
  /** model.json cleaner, or the inferred one */
  cleaner: string;
  /** target symbol-table size */
  symbols: number;
  /** distinct phonemes the model dropped in the probe ('' = none) */
  lost: string;
  /** human-readable reason when `ok` is false */
  reason: string;
}

/** One row of the "最近生成" list (click = refill the composer). */
interface HistoryItem {
  key: string;
  modelId: string;
  modelName: string;
  text: string;
  lang: string;
  speed: number;
  time: string;
  audioSec: number;
  /** true = the packaged demo sentence was spoken instead of the typed text. */
  packaged: boolean;
}

// ---- design tokens (mirrors app/web/style.css) ----
const BG: string = '#0b0d12';
const PANEL: string = '#141821';
const PANEL2: string = '#1a1f2b';
const LINE: string = '#252c3b';
const TAG_BG: string = '#10151f';
const TEXT: string = '#e8ecf4';
const MUTED: string = '#8b95a8';
const DIM: string = '#4a5162';
const ACCENT_A: string = '#6c8cff';
const ACCENT_B: string = '#a06bff';
const OK: string = '#3ddc97';
const DANGER: string = '#ff6b7a';
const WARN: string = '#ffb020';
const CHIP_ON: string = '#232f56';

/** 单次输入的字符上限：分段合成后不再受 512 token 限制，放开到 5000 字。 */
const MAX_CHARS: number = 5000;
const HISTORY_MAX: number = 8;
/**
 * §19: a model whose symbol table cannot take more than this share of the
 * frontend's phonemes is treated as "not ready for arbitrary text" and falls
 * back to the packaged demo sentence (below it, the missing symbols are simply
 * dropped — that is normal for e.g. accent marks / ⁼ on a smaller inventory).
 */
const G2P_DROP_MAX: number = 0.30;

const LANGS: string[][] = [['ja', '日语'], ['zh', '中文'], ['en', '英语']];
/** Import dialog phase labels: 读取 -> 解压 -> 校验. */
const IMPORT_STAGES: string[] = ['读取', '解压', '校验'];

function langName(l: string): string {
  if (l === 'zh') {
    return '中文';
  }
  if (l === 'ja') {
    return '日语';
  }
  if (l === 'en') {
    return '英语';
  }
  return l;
}

function pad2(n: number): string {
  return n < 10 ? `0${n}` : `${n}`;
}

/** Desktop history time: today -> HH:mm, otherwise MM-DD HH:mm. */
function formatTime(ts: number): string {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) {
    return '';
  }
  const now = new Date();
  const hm = `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  const sameDay = d.getFullYear() === now.getFullYear() &&
    d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
  return sameDay ? hm : `${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${hm}`;
}

function clip(s: string, n: number): string {
  if (s.length <= n) {
    return s;
  }
  return s.substring(0, n) + '…';
}

@Entry
@Component
struct Index {
  private native: NativeVits = new NativeVits();
  private g2p: G2p = new G2p();
  private player: media.AVPlayer | null = null;
  private playerFd: number = -1;
  private importTask: ImportTask | null = null;
  private toastSeq: number = 0;
  /** 0 = unknown, 1 = the G2P can read kanji, -1 = kana only (see jaKanjiReady). */
  private jaKanjiProbe: number = 0;
  /** `<model>:<symbols>:<cleaner>:<lang>` -> verdict (see g2pGuard). */
  private guardCache: Map<string, G2pGuard> = new Map<string, G2pGuard>();
  /** 分段合成的取消令牌（长文合成时非 null） */
  private longTask: LongTask | null = null;

  @State models: VitsModelInfo[] = [];
  @State modelIdx: number = 0;
  @State lang: string = 'ja';
  @State speed: number = 1.0;
  @State text: string = '';
  @State textFocus: boolean = false;
  @State busy: boolean = false;
  @State importing: boolean = false;
  @State detail: string = '';
  @State detailOpen: boolean = false;
  @State history: HistoryItem[] = [];
  @State scanned: number = 0;

  // ---- player card ----
  @State lastWav: string = '';
  @State renderSec: number = -1;
  @State audioSec: number = -1;
  /** idle | playing | paused | completed */
  @State playState: string = 'idle';

  // ---- toasts / dialogs ----
  @State toastOn: boolean = false;
  @State toastMsg: string = '';
  @State toastErr: boolean = false;
  @State infoOn: boolean = false;
  @State infoTitle: string = '';
  @State infoMsg: string = '';
  @State delOn: boolean = false;
  @State delId: string = '';
  @State delName: string = '';
  @State delSize: string = '';
  @State delBusy: boolean = false;
  @State importOn: boolean = false;
  @State importStage: number = 0;
  @State importText: string = '';
  @State importPercent: number = 0;
  @State importFile: string = '';
  @State g2pSymbols: number = 68; // Tong / cjke_cleaners2 table, refreshed after load

  // ---- 分段合成（无限长度）：第 i/N 段 + 进度 + 取消 ----
  @State chunkTotal: number = 0;
  @State chunkIndex: number = 0;
  @State chunkDone: number = 0;
  @State chunkStage: string = '';
  @State chunkPct: number = 0;
  @State chunkSecs: number = 0;
  @State chunkCancel: boolean = false;

  // ---- debug tools (collapsed under 详情) ----
  @State napiBusy: boolean = false;
  @State benchBusy: boolean = false;
  @State benchText: string = '';

  private ctx(): common.UIAbilityContext {
    return getContext(this) as common.UIAbilityContext;
  }

  // ------------------------------------------------------------- messaging

  /** One toast path for every message (desktop `.toast` equivalent). */
  private toast(msg: string, isErr: boolean = false): void {
    this.toastSeq += 1;
    const seq = this.toastSeq;
    this.toastMsg = clip(msg, 120);
    this.toastErr = isErr;
    this.toastOn = true;
    hilog.info(0x0000, TAG, '%{public}s', `${isErr ? '[toast:err]' : '[toast]'} ${msg}`);
    setTimeout(() => {
      if (seq === this.toastSeq) {
        this.toastOn = false;
      }
    }, 2600);
  }

  /** Blocking message dialog (model not ready / import or delete failure). */
  private info(title: string, msg: string): void {
    this.infoTitle = title;
    this.infoMsg = msg;
    this.infoOn = true;
  }

  private dlog(m: string): void {
    hilog.info(0x0000, TAG, '%{public}s', m);
    this.detail = `${m}\n` + this.detail;
    if (this.detail.length > 24000) {
      this.detail = this.detail.substring(0, 24000);
    }
  }

  private errTxt(e: Object): string {
    try {
      const be = e as Error;
      if (be !== undefined && be !== null && be.message !== undefined) {
        return be.message;
      }
    } catch (ignored) {
    }
    return `${e}`;
  }

  // ------------------------------------------------------------- lifecycle

  aboutToAppear(): void {
    this.reloadModels();
    this.boot();
  }

  aboutToDisappear(): void {
    if (this.longTask !== null) {
      this.longTask.cancel();
    }
    this.closeFd();
    if (this.player !== null) {
      try {
        this.player.release();
      } catch (ignored) {
      }
      this.player = null;
    }
  }

  // ------------------------------------------------------------- model state

  private active(): VitsModelInfo {
    if (this.models.length === 0) {
      return builtinModel();
    }
    const i = Math.max(0, Math.min(this.modelIdx, this.models.length - 1));
    return this.models[i];
  }

  private specOf(m: VitsModelInfo): NativeModelSpec {
    const s: NativeModelSpec = {
      id: m.id,
      builtin: m.builtin,
      dir: m.dir,
      tiers: m.tiers,
      sid: m.sid
    };
    return s;
  }

  /** Phoneme-table size shown on the card (`68` for the built-in Tong). */
  private symCount(m: VitsModelInfo): number {
    if (m.builtin) {
      return this.g2pSymbols;
    }
    return m.symbols.length;
  }

  /** The on-device G2P only covers Chinese and Japanese. */
  private g2pLang(): string {
    if (this.lang === 'zh') {
      return 'zh';
    }
    if (this.lang === 'ja') {
      return 'ja';
    }
    return '';
  }

  /**
   * §19 gate: can the on-device G2P read arbitrary text for this model?
   *
   * Two independent conditions, both required:
   *   1. the model's `cleaner` maps to a frontend we implement (`cjke_cleaners2`
   *      -> IPA, `zh_ja_mixture_cleaners` -> romaji); when `model.json` has no
   *      cleaner (packages built before §19) it is inferred from the symbol count
   *      and a hint is logged;
   *   2. the frontend's phonemes actually land on the model's own `symbols`
   *      (probe sentence): at least one phoneme must map, and the dropped share
   *      must stay under `G2P_DROP_MAX` — otherwise the audio would be garbage.
   *
   * Cached per (model, symbols, cleaner, lang); the probe never loads the
   * Japanese kanji dictionary (kana is enough for an inventory question).
   */
  private g2pGuard(m: VitsModelInfo, lang: string): G2pGuard {
    const key = `${m.id}:${m.symbols.length}:${m.cleaner}:${lang}`;
    const hit = this.guardCache.get(key);
    if (hit !== undefined) {
      return hit;
    }
    const g: G2pGuard = {
      ok: false, frontend: '', cleaner: m.cleaner, symbols: 0, lost: '', reason: ''
    };
    if (lang !== 'zh' && lang !== 'ja') {
      g.reason = '端上 G2P 只支持中文/日语';
    } else if (!this.g2p.isReady()) {
      g.reason = 'G2P 词表未就绪';
    } else {
      const symbols: string[] = m.builtin ? this.g2p.symbols() : m.symbols;
      g.symbols = symbols.length;
      if (symbols.length === 0) {
        g.reason = '模型没有 symbols（model.json 缺字段）';
      } else {
        let fe = '';
        if (m.cleaner.length > 0) {
          fe = frontendFor(m.cleaner);
          if (fe === '') {
            g.reason = `该模型 cleaner=${m.cleaner} 暂不支持`;
          }
        } else {
          fe = frontendFromSymbols(symbols);
          g.cleaner = `${fe}（按 ${symbols.length} 符号推断）`;
          let note = `[g2p] ${m.display} 的 model.json 没有 cleaner，按 ${symbols.length} 符号` +
            `推断为 ${fe} 前端`;
          hilog.info(0x0000, TAG, '%{public}s', note);
          this.dlog(note);
        }
        if (fe !== '') {
          g.frontend = fe;
          // kana only on purpose: no kanji dictionary load, we only ask "does the
          // inventory take these phonemes?"
          const probe = lang === 'zh' ? '今天天气不错。' : 'きょうはいいてんきですね。';
          const target = this.targetOf(m, fe);
          let kept = 0;
          let dropped = 0;
          let lost = '';
          try {
            const st = this.g2p.mapStats(probe, lang, target);
            kept = st.kept;
            dropped = st.dropped;
            lost = st.lost.join('');
          } catch (e) {
            dropped = 0;
            kept = 0;
          }
          const total = kept + dropped;
          const ratio = total > 0 ? (dropped / total) : 0;
          if (kept === 0) {
            g.reason = `音素表对不上（0/${total} 可映射）`;
          } else if (ratio > G2P_DROP_MAX) {
            g.reason = `符号缺失后仍占比过高（${Math.round(ratio * 100)}% 音素被丢弃）`;
          } else {
            g.ok = true;
            g.lost = lost;
          }
        }
      }
    }
    this.guardCache.set(key, g);
    return g;
  }

  /** G2P target descriptor for one model + frontend (§19). */
  private targetOf(m: VitsModelInfo, fe: string): G2pTarget {
    const t: G2pTarget = {
      id: m.id,
      symbols: m.builtin ? [] : m.symbols,
      frontend: fe,
      durZh: m.g2pDurZh,
      durJa: m.g2pDurJa
    };
    return t;
  }

  private hasHan(s: string): boolean {
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i);
      if (c >= 0x4e00 && c <= 0x9fff) {
        return true;
      }
    }
    return false;
  }

  /**
   * Probe whether the Japanese pipeline can read kanji (kana -> phones only
   * produces punctuation for `漢字`).  Probed once after the tables load, so the
   * composer gives a friendly error before kanji support lands and stops
   * complaining automatically once it does.
   */
  private jaKanjiReady(): boolean {
    if (this.jaKanjiProbe !== 0) {
      return this.jaKanjiProbe > 0;
    }
    try {
      const ph = this.g2p.phonemes('漢字', 'ja', builtinTarget());
      let clean = '';
      for (let i = 0; i < ph.length; i++) {
        const c = ph.charAt(i);
        if (c !== '.' && c !== ',' && c !== ' ' && c !== '!' && c !== '?') {
          clean += c;
        }
      }
      this.jaKanjiProbe = clean.length >= 2 ? 1 : -1;
    } catch (e) {
      this.jaKanjiProbe = -1;
    }
    this.dlog(`[g2p] 日语汉字支持：${this.jaKanjiProbe > 0 ? '可用' : '不可用（需写成假名）'}`);
    return this.jaKanjiProbe > 0;
  }

  private kanjiHint(): string {
    return '日语模式暂时读不了汉字：请写成假名（如 今日→きょう）';
  }

  /**
   * Arbitrary text -> (add_blank ids, per-token dur) through the on-device G2P,
   * mapped onto **this model's own symbol table** (§19).  Falls back to the
   * packaged demo utterance only when the guard says the model cannot be fed
   * (unknown cleaner, inventory mismatch, or tables that failed to load) — and
   * says exactly why in the log, the toast and the detail panel.
   */
  private prepareSpeech(ctx: common.UIAbilityContext, m: VitsModelInfo, speed: number): Speech | null {
    const text = this.text.trim();
    const lang = this.g2pLang();
    if (lang.length > 0 && text.length > 0) {
      if (!this.g2p.load(ctx)) {
        throw new Error('G2P 词表加载失败');
      }
      const guard = this.g2pGuard(m, lang);
      if (!guard.ok) {
        const p: VitsPrompt | null = promptFor(m, this.lang);
        const note = `[g2p] 跳过：${m.display} · ${guard.reason}（该模型用包内示范句）`;
        hilog.info(0x0000, TAG, '%{public}s', note);
        this.dlog(note);
        if (p === null) {
          throw new Error(`「${m.display}」暂时读不了任意文本：${guard.reason}，` +
            `包里也没有${langName(this.lang)}示范句`);
        }
        this.toast(`该模型暂时读不了任意文本（${guard.reason}），改用包内示范句`);
        return { ids: p.ids, dur: packDur(p), text: p.text, g2p: false, tokens: p.ids.length };
      }
      if (lang === 'ja' && this.hasHan(text) && !this.jaKanjiReady()) {
        throw new Error(this.kanjiHint());
      }
      const target = this.targetOf(m, guard.frontend);
      const s = this.g2p.speech(text, lang, speed, target);
      if (s.ids.length < 3) {
        if (lang === 'ja' && this.hasHan(text)) {
          throw new Error(this.kanjiHint());
        }
        throw new Error('文本里没有可合成的音素');
      }
      const total = s.kept + s.dropped;
      hilog.info(0x0000, TAG, '%{public}s',
        `G2P cleaner=${guard.cleaner} fe=${guard.frontend} symbols=${guard.symbols} ` +
        `lang=${lang} chars=${text.length} tokens=${s.ids.length} trunc=${s.truncated} ` +
        `mapped=${s.kept}/${total}${s.dropped > 0 ? ' dropped=' + s.lost : ''} ` +
        `phonemes=${s.phonemes}`);
      this.dlog(`[g2p] ${guard.frontend}/${guard.symbols} 符号 · ${lang} ${text.length} 字 → ` +
        `${s.tokens} token（音素 ${s.phonemes.length}` +
        `${s.dropped > 0 ? `，丢弃 ${s.dropped} 个「${s.lost}」` : ''}）`);
      return { ids: s.ids, dur: s.dur, text: text, g2p: true, tokens: s.tokens };
    }
    const p: VitsPrompt | null = promptFor(m, this.lang);
    if (p === null) {
      return null;
    }
    return { ids: p.ids, dur: packDur(p), text: p.text, g2p: false, tokens: p.ids.length };
  }

  /** Builtin Tong + every imported `<filesDir>/models/<id>/`. */
  private reloadModels(): void {
    const keepId = this.models.length > 0 ? this.active().id : '';
    const list: VitsModelInfo[] = [builtinModel()];
    try {
      const imported = scanImported(this.ctx());
      for (let i = 0; i < imported.length; i++) {
        list.push(imported[i]);
      }
      this.scanned = imported.length;
    } catch (e) {
      this.dlog(`扫描模型失败: ${this.errTxt(e)}`);
    }
    this.models = list;
    let idx = 0;
    for (let i = 0; i < list.length; i++) {
      if (keepId.length > 0 && list[i].id === keepId) {
        idx = i;
      }
    }
    this.modelIdx = idx;
  }

  // ------------------------------------------------------------- persisted UI state

  private statePath(): string {
    return `${this.ctx().filesDir}/ui_state.json`;
  }

  private saveUiState(): void {
    try {
      const o: Record<string, Object> = { 'modelId': this.active().id };
      const f = fs.openSync(this.statePath(),
        fs.OpenMode.READ_WRITE | fs.OpenMode.CREATE | fs.OpenMode.TRUNC);
      fs.writeSync(f.fd, JSON.stringify(o));
      fs.closeSync(f);
    } catch (e) {
      this.dlog(`保存界面状态失败: ${this.errTxt(e)}`);
    }
  }

  private savedModelId(): string {
    try {
      const p = this.statePath();
      if (!fs.accessSync(p)) {
        return '';
      }
      const r = JSON.parse(fs.readTextSync(p)) as Record<string, Object>;
      const v = r['modelId'];
      return v === undefined || v === null ? '' : `${v}`;
    } catch (e) {
      return '';
    }
  }

  /** Launch sequence: restore the last selection, then load its text2mel. */
  private async boot(): Promise<void> {
    try {
      if (!this.native.init(this.ctx(), NATIVE_THREADS, NATIVE_AFFINITY)) {
        throw new Error('NAPI init 失败');
      }
      const saved = this.savedModelId();
      let idx = 0;
      for (let i = 0; i < this.models.length; i++) {
        // never restore a package that is missing files / demo prompts
        if (saved.length > 0 && this.models[i].id === saved && this.models[i].ok) {
          idx = i;
        }
      }
      this.modelIdx = idx;
      const m = this.models.length > 0 ? this.models[idx] : builtinModel();
      if (m.ok) {
        this.native.activate(this.ctx(), this.specOf(m));
        await this.native.loadText2Mel(this.ctx());
        this.dlog(`推理栈就绪 · ${m.display}`);
      }
      // Preload the G2P tables off the critical path (first generate stays fast).
      setTimeout(() => {
        const t0 = Date.now();
        const ok = this.g2p.load(this.ctx());
        if (ok) {
          this.g2pSymbols = this.g2p.symbols().length;
          this.dlog(`G2P 词表就绪 ${Date.now() - t0}ms · ${this.g2pSymbols} 符号`);
        } else {
          this.dlog('G2P 词表加载失败');
        }
      }, 200);
    } catch (e) {
      this.dlog(`预热失败: ${this.errTxt(e)}`);
      this.toast('推理栈初始化失败', true);
    }
  }

  // ------------------------------------------------------------- selection

  private ensureLang(m: VitsModelInfo): void {
    if (m.languages.length > 0 && m.languages.indexOf(this.lang) < 0) {
      this.lang = m.languages[0];
    }
  }

  private defaultText(m: VitsModelInfo, code: string): string {
    const p = promptFor(m, code);
    if (p !== null) {
      return p.text;
    }
    if (code === 'zh') {
      return '指挥官，今天的天气真不错。';
    }
    if (code === 'ja') {
      return 'こんにちは、今日はいい天気ですね。';
    }
    return '';
  }

  /** Can the active model speak this language (packaged prompt or a working G2P)? */
  private langEnabled(code: string): boolean {
    const m = this.active();
    if (m.languages.indexOf(code) >= 0) {
      return true;
    }
    if ((code === 'zh' || code === 'ja') && this.g2pGuard(m, code).ok) {
      return true;
    }
    return false;
  }

  private onCardClick(i: number): void {
    if (i < 0 || i >= this.models.length) {
      return;
    }
    const m = this.models[i];
    if (!m.ok) {
      const miss = m.missing.length > 0 ? m.missing.join('、') : 'prompts（示范句）';
      this.info('模型不可用', `「${m.display}」缺少：${miss}\n\n` +
        (m.builtin ? '' : '请重新导入完整的模型包，或用卡片上的「删除」把它移除。'));
      return;
    }
    this.selectModel(i);
  }

  /**
   * Switch the selected card.  The text box follows the desktop rule: only a
   * packaged demo sentence the user has not edited is replaced, never real input.
   */
  private selectModel(i: number): void {
    if (i < 0 || i >= this.models.length) {
      return;
    }
    const m: VitsModelInfo = this.models[i];
    const prev = this.active();
    const prevPrompt = promptFor(prev, this.lang);
    const untouched = this.text.length === 0 ||
      (prevPrompt !== null && prevPrompt.text === this.text);
    this.modelIdx = i;
    this.dlog(`选择模型 ${m.display}（${m.source}${m.builtin ? '' : ' ' + m.dir}）`);
    this.ensureLang(m);
    if (untouched) {
      const p = promptFor(m, this.lang);
      if (p !== null) {
        this.text = p.text;
      }
    }
    this.saveUiState();
  }

  private onLangChip(code: string): void {
    const label = langName(code);
    if (!this.langEnabled(code)) {
      this.toast(`「${this.active().display}」没有${label}音色`, true);
      return;
    }
    const m = this.active();
    const prevPrompt = promptFor(m, this.lang);
    const untouched = this.text.length === 0 ||
      (prevPrompt !== null && prevPrompt.text === this.text);
    this.lang = code;
    if (untouched) {
      const t = this.defaultText(m, code);
      if (t.length > 0) {
        this.text = t;
      }
    }
  }

  /** Fill the packaged demo sentence of the active model + language. */
  private fillPrompt(): void {
    const m = this.active();
    let code = this.lang;
    if (m.languages.length > 0 && m.languages.indexOf(code) < 0) {
      code = m.languages[0];
    }
    const t = this.defaultText(m, code);
    if (t.length === 0) {
      this.toast(`「${m.display}」没有${langName(code)}示范句`, true);
      return;
    }
    this.lang = code;
    this.text = t;
  }

  // ------------------------------------------------------------- generate

  private playerMeta(): string {
    if (this.lastWav.length === 0) {
      return '还没有生成音频';
    }
    const r = this.renderSec < 0 ? 0 : this.renderSec;
    const a = this.audioSec < 0 ? 0 : this.audioSec;
    return `渲染 ${r.toFixed(2)}s · 音频 ${a.toFixed(2)}s · 22050 Hz`;
  }

  private playerStatus(): string {
    if (this.busy) {
      return '生成中…';
    }
    if (this.playState === 'playing') {
      return '播放中…';
    }
    if (this.playState === 'paused') {
      return '已暂停';
    }
    if (this.playState === 'completed') {
      return '播放完成';
    }
    if (this.lastWav.length === 0) {
      return '就绪';
    }
    return '点击播放';
  }

  async doGenerate(): Promise<void> {
    if (this.busy) {
      return;
    }
    if (this.importing) {
      this.toast('正在导入模型，请稍候再生成', true);
      return;
    }
    if (this.text.length > MAX_CHARS) {
      this.toast(`文本超过 ${MAX_CHARS} 字上限，请删减后再生成`, true);
      return;
    }
    const m = this.active();
    if (!m.ok) {
      const miss = m.missing.length > 0 ? m.missing.join('、') : 'prompts';
      this.info('模型不可用', `「${m.display}」缺少：${miss}`);
      return;
    }
    if (this.text.trim().length === 0) {
      this.toast('请先输入要合成的文本', true);
      return;
    }
    this.busy = true;
    this.resetChunkState();
    try {
      const ctx = this.ctx();
      // 长文自动分段（短文本仍返回 1 段 → 走与原实现完全相同的单段路径）
      const segs: Speech[] = this.prepareChunkedSpeech(ctx, m, this.speed);
      if (segs.length === 0) {
        const avail = m.languages.length > 0 ? m.languages.join('/') : '无';
        throw new Error(`该模型没有「${langName(this.lang)}」示范句（可用：${avail}）`);
      }
      this.native.activate(ctx, this.specOf(m));
      if (segs.length === 1) {
        const r: NativeTestResult = await this.native.synthesize(ctx, segs[0].ids, segs[0].dur,
          this.speed, this.lang);
        this.renderSec = (r.t2mMs + r.m2wMs) / 1000;
        this.audioSec = r.seconds;
        this.lastWav = r.wavPath;
        this.playState = 'idle';
        this.pushHistory(m, segs[0]);
        // engineering numbers only in 详情
        this.dlog(`text2mel ${r.t2mMs}ms mel2wav ${r.m2wMs}ms mel=${r.melFrames} ` +
          `tier=T${r.tierFrames} samples=${r.audioSamples} peak=${r.peak.toFixed(4)} ` +
          `rtf=${r.rtf.toFixed(3)}`);
        this.toast(`合成完成：${m.display}`);
        await this.playWav(r.wavPath);
        return;
      }
      await this.runLongGenerate(ctx, m, segs, segs[0].g2p);
    } catch (e) {
      const msg = this.errTxt(e);
      this.dlog(`合成失败: ${msg}`);
      this.toast(`生成失败：${msg}`, true);
    } finally {
      this.longTask = null;
      this.chunkCancel = false;
      this.busy = false;
    }
  }

  // ------------------------------------------------------------- 分段合成

  private resetChunkState(): void {
    this.chunkTotal = 0;
    this.chunkIndex = 0;
    this.chunkDone = 0;
    this.chunkStage = '';
    this.chunkPct = 0;
    this.chunkSecs = 0;
    this.chunkCancel = false;
  }

  /** 单段 mel 帧上限：min(460, 该模型最大档 / 1.04)，保证一段不会落到 T1024。 */
  private segFrameCap(m: VitsModelInfo): number {
    let maxTier = 0;
    for (let i = 0; i < m.tiers.length; i++) {
      if (m.tiers[i] > maxTier) {
        maxTier = m.tiers[i];
      }
    }
    if (maxTier <= 0) {
      maxTier = 256;
    }
    const cap = Math.min(MAX_SEG_FRAMES, Math.floor(maxTier / TIER_MARGIN));
    return Math.max(64, cap);
  }

  /**
   * 任意长文本 → 分段 + 每段 G2P（add_blank ids + 逐 token dur）。
   *
   * - 只有 1 段时**直接复用 prepareSpeech()**，保证短文本与改动前完全一致；
   * - 多段时按 TextSplitter 的预算切，再逐段做精确校验（token 未截断、
   *   预测 mel 帧 ≤ 本模型可用档位），超了就二分重算 —— 绝不静默截断。
   */
  private prepareChunkedSpeech(ctx: common.UIAbilityContext, m: VitsModelInfo,
    speed: number): Speech[] {
    const text = this.text.trim();
    const lang = this.g2pLang();
    const single = (): Speech[] => {
      const sp = this.prepareSpeech(ctx, m, speed);
      return sp === null ? [] : [sp];
    };
    if (lang.length === 0 || text.length === 0) {
      return single();
    }
    if (!this.g2p.load(ctx)) {
      throw new Error('G2P 词表加载失败');
    }
    const guard = this.g2pGuard(m, lang);
    if (!guard.ok) {
      // 音素表对不上：与单段一样回退包内示范句（prepareSpeech 里会 toast/hilog 原因）
      return single();
    }
    if (lang === 'ja' && this.hasHan(text) && !this.jaKanjiReady()) {
      throw new Error(this.kanjiHint());
    }
    const cap = this.segFrameCap(m);
    // 语速 < 1 时每音素的帧数按 1/speed 放大，预算要同步缩小，否则每段都会触发二分
    const budget = phonemeBudget(lang, Math.max(64, Math.floor(cap * speed)));
    const split: SplitResult = splitText(text, lang, budget);
    hilog.info(0x0000, TAG, '%{public}s', describeSplit(split, lang));
    this.dlog(describeSplit(split, lang));
    if (split.chunks.length <= 1) {
      return single();
    }
    const target = this.targetOf(m, guard.frontend);
    const out: Speech[] = [];
    let covered = 0;
    let maxTokens = 0;
    for (let i = 0; i < split.chunks.length; i++) {
      this.addChunkSpeech(out, split.chunks[i].text, lang, speed, target, cap, 0);
    }
    for (let i = 0; i < out.length; i++) {
      covered += out[i].text.length;
      if (out[i].tokens > maxTokens) {
        maxTokens = out[i].tokens;
      }
    }
    if (out.length === 0) {
      throw new Error('文本里没有可合成的音素');
    }
    const note = `[chunk] ${split.chunks.length} 段 → ${out.length} 段（预算 ${budget} 音素 / ` +
      `${cap} 帧，最大 ${maxTokens} token，覆盖 ${covered}/${split.chars} 字）`;
    hilog.info(0x0000, TAG, '%{public}s',
      `CHUNK lang=${lang} chars=${split.chars} planned=${split.chunks.length} ` +
      `chunks=${out.length} budget=${budget} frameCap=${cap} maxTokens=${maxTokens}`);
    this.dlog(note);
    return out;
  }

  /** 一段文本 → G2P → 精确校验；超 token/帧上限时二分后递归（最多 4 层）。 */
  private addChunkSpeech(out: Speech[], text: string, lang: string, speed: number,
    target: G2pTarget, frameCap: number, depth: number): void {
    const s = this.g2p.speech(text, lang, speed, target);
    // 图里 w = dur × x_mask × length_scale 直接进 cumsum（**没有逐 token 取整**），
    // 所以总帧数 ≈ ceil(Σdur / speed)；+1 是 cumsum 末端的取整余量。
    // 注意别在这里加 token 数或逐 token ceil：dur 是回归出来的均值（≈1.1），
    // 逐 token ceil 会高估近一倍，把每段都误判成超限、白切一刀。
    let frames = 0.0;
    for (let k = 0; k < s.tokens; k++) {
      frames += s.dur[k];
    }
    const predFrames = Math.ceil(frames / speed) + 1;
    const overTokens = s.truncated;
    const overFrames = predFrames > frameCap;
    const push = (): void => {
      if (s.ids.length >= 3) {
        const sp: Speech = {
          ids: s.ids, dur: s.dur, text: text, g2p: true, tokens: s.tokens
        };
        out.push(sp);
      }
    };
    if (!overTokens && !overFrames) {
      push();
      return;
    }
    if (depth >= 4 || text.length <= 1) {
      push();
      this.dlog(`[chunk] 无法再切（${text.length} 字，token=${s.ids.length}，预估帧=${predFrames}）`);
      return;
    }
    const halves: string[] = bisectChunk(text, lang);
    if (halves.length <= 1) {
      push();
      return;
    }
    this.dlog(`[chunk] 超限：${text.length} 字 token=${s.ids.length} 预估帧=${predFrames}` +
      `（上限 token 510 / 帧 ${frameCap}），二分重算`);
    for (let i = 0; i < halves.length; i++) {
      this.addChunkSpeech(out, halves[i], lang, speed, target, frameCap, depth + 1);
    }
  }

  /** 逐段合成 + 进度 + 取消 + 失败降级（拼接已完成部分）。 */
  private async runLongGenerate(ctx: common.UIAbilityContext, m: VitsModelInfo, segs: Speech[],
    g2p: boolean): Promise<void> {
    const segData: SpeechSegment[] = [];
    for (let i = 0; i < segs.length; i++) {
      const s: SpeechSegment = { ids: segs[i].ids, dur: segs[i].dur, text: segs[i].text };
      segData.push(s);
    }
    const task = new LongTask();
    this.longTask = task;
    this.chunkTotal = segData.length;
    this.chunkIndex = 1;
    this.chunkDone = 0;
    this.chunkStage = '准备';
    this.chunkPct = 0;
    this.chunkSecs = 0;
    this.chunkCancel = false;
    task.onProgress = (p: LongProgress) => {
      this.chunkTotal = p.total;
      this.chunkIndex = p.index;
      this.chunkDone = p.done;
      this.chunkSecs = p.seconds;
      this.chunkPct = Math.max(1, Math.min(99, Math.round(100 * p.done / p.total)));
      if (p.stage === 'text2mel') {
        this.chunkStage = '编码';
      } else if (p.stage === 'mel2wav') {
        this.chunkStage = p.tierFrames > 0 ? `声码器 T${p.tierFrames}` : '声码器';
      } else {
        this.chunkStage = '拼接';
      }
    };
    this.dlog(`[long] 开始：${segData.length} 段 · 段间静音 150 ms`);
    const r: LongResult = await this.native.synthesizeLong(ctx, segData, this.speed, this.lang,
      task);
    this.longTask = null;
    if (r.cancelled) {
      this.lastWav = '';
      this.renderSec = -1;
      this.audioSec = -1;
      this.playState = 'idle';
      this.dlog(`已取消：完成 ${r.doneChunks}/${r.totalChunks} 段，已算音频已释放`);
      this.toast('已取消生成（已完成的音频已释放）');
      return;
    }
    this.chunkPct = 100;
    this.chunkSecs = r.seconds;
    this.renderSec = r.renderMs / 1000;
    this.audioSec = r.seconds;
    this.dlog(r.detail);
    if (!r.ok) {
      if (r.doneChunks > 0) {
        this.lastWav = r.wavPath;
        this.playState = 'idle';
        this.pushHistoryLong(m, this.text.trim(), g2p);
        this.info('部分合成完成',
          `第 ${r.failedAt} 段合成失败（已重试 1 次），已拼接前 ${r.doneChunks}/${r.totalChunks} 段` +
          `（${r.seconds.toFixed(1)} s 音频，含段间静音）。\n\n失败原因：${r.failedMsg}`);
      } else {
        this.lastWav = '';
        this.audioSec = -1;
        this.info('合成失败', `第 ${r.failedAt} 段合成失败：${r.failedMsg}`);
      }
      return;
    }
    this.lastWav = r.wavPath;
    this.playState = 'idle';
    this.pushHistoryLong(m, this.text.trim(), g2p);
    this.toast(`合成完成 ${r.totalChunks} 段 · ${r.seconds.toFixed(1)} s`);
    await this.playWav(r.wavPath);
  }

  /** 取消长文合成：当前段算完后停止，已算音频释放（不保留半成品）。 */
  private cancelLong(): void {
    const t = this.longTask;
    if (t === null) {
      return;
    }
    t.cancel();
    this.chunkCancel = true;
    this.chunkStage = '正在取消…';
    this.dlog('[long] 用户点了取消');
  }

  private pushHistoryLong(m: VitsModelInfo, text: string, g2p: boolean): void {
    const now = Date.now();
    const item: HistoryItem = {
      key: `${now}`,
      modelId: m.id,
      modelName: m.display,
      // 存完整文本：历史点击回填要复原原文（列表展示时才 clip 到 40 字）
      text: text,
      lang: this.lang,
      speed: Math.round(this.speed * 100) / 100,
      time: formatTime(now),
      audioSec: this.audioSec,
      packaged: !g2p
    };
    this.history = [item].concat(this.history);
    if (this.history.length > HISTORY_MAX) {
      this.history = this.history.slice(0, HISTORY_MAX);
    }
  }

  private pushHistory(m: VitsModelInfo, sp: Speech): void {
    const now = Date.now();
    const item: HistoryItem = {
      key: `${now}`,
      modelId: m.id,
      modelName: m.display,
      text: sp.text,
      lang: this.lang,
      speed: Math.round(this.speed * 100) / 100,
      time: formatTime(now),
      audioSec: this.audioSec,
      packaged: !sp.g2p
    };
    this.history = [item].concat(this.history);
    if (this.history.length > HISTORY_MAX) {
      this.history = this.history.slice(0, HISTORY_MAX);
    }
  }

  private fillHistory(i: number): void {
    if (i < 0 || i >= this.history.length) {
      return;
    }
    const h = this.history[i];
    let idx = -1;
    for (let k = 0; k < this.models.length; k++) {
      if (this.models[k].id === h.modelId) {
        idx = k;
      }
    }
    if (idx >= 0) {
      this.modelIdx = idx;
      this.ensureLang(this.models[idx]);
    } else {
      this.toast(`历史中的模型「${h.modelName}」已不在列表中`, true);
    }
    this.text = h.text;
    if (h.lang.length > 0) {
      this.lang = h.lang;
    }
    this.speed = h.speed;
    this.toast('已回填到输入框');
  }

  // ------------------------------------------------------------- audio

  private async playWav(path: string): Promise<void> {
    try {
      if (this.player !== null) {
        this.player.release();
        this.player = null;
      }
      this.closeFd();
      const size = fs.statSync(path).size;
      const f = fs.openSync(path, fs.OpenMode.READ_ONLY);
      this.playerFd = f.fd;
      const p = await media.createAVPlayer();
      this.player = p;
      p.on('stateChange', (state: media.AVPlayerState) => {
        if (state === 'initialized') {
          p.prepare();
        } else if (state === 'prepared') {
          p.play();
        } else if (state === 'playing') {
          this.playState = 'playing';
        } else if (state === 'paused') {
          this.playState = 'paused';
        } else if (state === 'completed') {
          this.playState = 'completed';
          this.closeFd();
        }
      });
      p.on('error', (err: Error) => {
        this.dlog(`播放器错误 ${err.message}`);
        this.playState = 'idle';
        this.closeFd();
      });
      p.fdSrc = { fd: f.fd, offset: 0, length: size };
      this.dlog(`播放 ${size} 字节`);
    } catch (e) {
      this.closeFd();
      this.playState = 'idle';
      this.dlog(`播放失败: ${this.errTxt(e)}`);
      this.toast('播放失败', true);
    }
  }

  private togglePlay(): void {
    if (this.lastWav.length === 0) {
      this.toast('还没有生成音频', true);
      return;
    }
    if (this.playState === 'playing') {
      if (this.player !== null) {
        this.player.pause();
      }
      this.playState = 'paused';
      return;
    }
    if (this.playState === 'paused' && this.player !== null) {
      this.player.play();
      this.playState = 'playing';
      return;
    }
    this.playWav(this.lastWav);
  }

  /** AVPlayer only needs the fd while playing; closing it avoids fd growth over runs. */
  private closeFd(): void {
    if (this.playerFd >= 0) {
      try {
        fs.closeSync(this.playerFd);
      } catch (ignored) {
      }
      this.playerFd = -1;
    }
  }

  private stamp(): string {
    const d = new Date();
    return `${d.getFullYear()}${pad2(d.getMonth() + 1)}${pad2(d.getDate())}_` +
      `${pad2(d.getHours())}${pad2(d.getMinutes())}${pad2(d.getSeconds())}`;
  }

  /** Save the generated WAV through the system save picker (desktop "下载 WAV"). */
  async saveWav(): Promise<void> {
    if (this.lastWav.length === 0) {
      this.toast('还没有生成音频', true);
      return;
    }
    try {
      const opts = new picker.DocumentSaveOptions();
      opts.newFileNames = [`vits_${this.stamp()}.wav`];
      opts.fileSuffixChoices = ['音频 (.wav)|.wav'];
      const doc = new picker.DocumentViewPicker(this.ctx());
      const uris = await doc.save(opts);
      if (uris === undefined || uris.length === 0) {
        this.toast('已取消保存');
        return;
      }
      this.copyFile(this.lastWav, uris[0]);
      this.toast('WAV 已保存');
      this.dlog(`保存 WAV -> ${uris[0]}`);
    } catch (e) {
      const msg = this.errTxt(e);
      this.dlog(`保存失败: ${msg}`);
      this.toast(`保存失败：${msg}`, true);
    }
  }

  private copyFile(src: string, dst: string): void {
    const out: fs.File = fs.openSync(dst, fs.OpenMode.READ_WRITE | fs.OpenMode.TRUNC);
    const input: fs.File = fs.openSync(src, fs.OpenMode.READ_ONLY);
    try {
      const CHUNK = 1024 * 1024;
      const buf = new ArrayBuffer(CHUNK);
      let pos = 0;
      for (; ;) {
        const n = fs.readSync(input.fd, buf, { offset: pos, length: CHUNK });
        if (n <= 0) {
          break;
        }
        fs.writeSync(out.fd, buf, { offset: pos, length: n });
        pos += n;
      }
    } finally {
      fs.closeSync(input);
      fs.closeSync(out);
    }
  }

  // ------------------------------------------------------------- import

  /** File picker -> unzip (with progress + cancel) -> `filesDir/models/<id>/`. */
  async doImport(): Promise<void> {
    if (this.importing || this.busy) {
      return;
    }
    try {
      const opts = new picker.DocumentSelectOptions();
      opts.maxSelectNumber = 1;
      opts.fileSuffixFilters = ['.zip'];
      const doc = new picker.DocumentViewPicker(this.ctx());
      const uris = await doc.select(opts);
      if (uris === undefined || uris.length === 0) {
        this.dlog('导入：用户取消了选择');
        return;
      }
      await this.runImport(uris[0]);
    } catch (e) {
      const msg = this.errTxt(e);
      this.dlog(`打开文件选择器失败: ${msg}`);
      this.toast(`导入失败：${msg}`, true);
    }
  }

  private async runImport(uri: string): Promise<void> {
    const name = uri.substring(uri.lastIndexOf('/') + 1);
    this.importing = true;
    this.importOn = true;
    this.importStage = 0;
    this.importPercent = 1;
    this.importText = '读取 准备中…';
    this.importFile = name.length > 0 ? name : 'model.zip';
    const task = new ImportTask();
    this.importTask = task;
    task.onProgress = (p: ImportProgress) => {
      this.importStage = p.stage;
      this.importPercent = p.percent;
      this.importText = p.text;
    };
    try {
      const r: ImportResult = await importModelZip(this.ctx(), uri, task);
      this.dlog(`导入成功 ${r.display}（${r.id}）${r.files} 个文件 ${formatBytes(r.bytes)}` +
        `${r.overlapped ? '，覆盖同名模型' : ''}`);
      this.reloadModels();
      let idx = -1;
      for (let i = 0; i < this.models.length; i++) {
        if (this.models[i].id === r.id) {
          idx = i;
        }
      }
      const nm: VitsModelInfo | null = idx >= 0 ? this.models[idx] : null;
      if (nm !== null && nm.ok) {
        // auto-select the freshly imported model
        this.modelIdx = idx;
        this.selectModel(idx);
        this.toast(`已导入 ${r.display}`);
      } else {
        // imported but unusable: keep the previous selection and say why
        const why = nm === null ? '没有出现在模型列表里' :
          (nm.missing.length > 0 ? `缺少 ${nm.missing.join('、')}` : '包里没有示范句（prompts）');
        this.toast(`已导入 ${r.display}，但${why}，暂不可用`, true);
      }
    } catch (e) {
      const msg = this.errTxt(e);
      if (msg.indexOf(IMPORT_CANCELLED) >= 0) {
        this.dlog('导入已取消');
        this.toast('已取消导入');
      } else {
        this.dlog(`导入失败: ${msg}`);
        this.info('导入失败', msg);
      }
    } finally {
      this.importTask = null;
      this.importOn = false;
      this.importing = false;
    }
  }

  private cancelImport(): void {
    const t = this.importTask;
    if (t === null) {
      return;
    }
    t.cancel();
    this.importText = '正在取消，请稍候…';
  }

  // ------------------------------------------------------------- delete

  private askDelete(id: string): void {
    let m: VitsModelInfo | null = null;
    for (let i = 0; i < this.models.length; i++) {
      if (this.models[i].id === id) {
        m = this.models[i];
      }
    }
    if (m === null) {
      return;
    }
    if (m.builtin) {
      this.toast('内置模型不能删除', true);
      return;
    }
    this.delId = m.id;
    this.delName = m.display;
    this.delSize = formatBytes(m.bytes);
    this.delOn = true;
  }

  private async doDelete(): Promise<void> {
    if (this.delBusy) {
      return;
    }
    const id = this.delId;
    const wasActive = this.active().id === id;
    let target: VitsModelInfo | null = null;
    for (let i = 0; i < this.models.length; i++) {
      if (this.models[i].id === id) {
        target = this.models[i];
      }
    }
    if (target === null) {
      this.delOn = false;
      return;
    }
    this.delBusy = true;
    try {
      const ctx = this.ctx();
      // Drop every MindSpore Lite graph first: the `.ms` files must not be
      // mapped while the directory is unlinked.
      this.native.activate(ctx, BUILTIN_SPEC);
      const r = deleteModel(ctx, target);
      this.dlog(`已删除 ${r.id}（${r.files} 个文件，${formatBytes(r.bytes)}）`);
      this.reloadModels();
      if (wasActive) {
        this.modelIdx = 0;
        this.ensureLang(this.active());
        this.playState = 'idle';
        this.toast(`已删除「${this.delName}」，已切回内置模型`);
      } else {
        this.toast(`已删除「${this.delName}」`);
      }
      this.saveUiState();
    } catch (e) {
      const msg = this.errTxt(e);
      this.dlog(`删除失败: ${msg}`);
      this.info('删除失败', msg);
    } finally {
      this.delBusy = false;
      this.delOn = false;
    }
  }

  async doRefresh(): Promise<void> {
    try {
      this.reloadModels();
      this.toast(this.scanned > 0 ? `发现 ${this.scanned} 个导入模型` : '没有导入模型，使用内置模型');
    } catch (e) {
      this.toast('扫描失败', true);
      this.dlog(`扫描失败: ${this.errTxt(e)}`);
    }
  }

  // ------------------------------------------------------------- debug tools

  /** Acceptance run: text2mel + mel2wav through the MindSpore Lite NDK. */
  async doNativeSelfTest(): Promise<void> {
    if (this.napiBusy) {
      return;
    }
    const m = this.active();
    if (!m.ok) {
      this.toast('当前模型不可用', true);
      return;
    }
    this.napiBusy = true;
    try {
      const ctx = this.ctx();
      if (!this.native.init(ctx, NATIVE_THREADS, NATIVE_AFFINITY)) {
        throw new Error('NAPI init 失败');
      }
      this.native.activate(ctx, this.specOf(m));
      const sp = this.prepareSpeech(ctx, m, 1.0);
      if (sp === null) {
        throw new Error('当前文本没有可用的音素序列');
      }
      const r: NativeTestResult = await this.native.synthesize(ctx, sp.ids, sp.dur, 1.0, this.lang);
      const head = `【原生推理 text2mel+mel2wav】${m.display}\nABI ${r.abi} · ` +
        `加载 t2m ${r.t2mLoadMs}ms / m2w ${r.m2wLoadMs}ms\n` +
        `t2m 输入 ${r.t2mInputs}\n` +
        `m2w 输入 ${r.m2wInputs}\n` +
        `${r.t2mMs}ms + ${r.m2wMs}ms · 线程 ${r.threadPid}\n` +
        `${r.summary}\nWAV ${r.wavPath}`;
      this.detail = head + '\n' + this.detail;
      this.detailOpen = true;
      this.lastWav = r.wavPath;
      this.renderSec = (r.t2mMs + r.m2wMs) / 1000;
      this.audioSec = r.seconds;
      this.playState = 'idle';
      this.toast('原生推理成功');
    } catch (e) {
      hilog.error(0x0000, TAG, '%{public}s', `SELFTEST FAIL ${this.errTxt(e)}`);
      this.detail = `【原生推理失败】${this.errTxt(e)}\n` + this.detail;
      this.detailOpen = true;
      this.toast('原生推理失败', true);
    } finally {
      this.napiBusy = false;
    }
  }

  /** Benchmark every mel2wav tier the active model ships on the same prior. */
  async doBench(): Promise<void> {
    if (this.benchBusy || this.busy) {
      return;
    }
    const m = this.active();
    if (!m.ok) {
      this.toast('当前模型不可用', true);
      return;
    }
    this.benchBusy = true;
    try {
      const ctx = this.ctx();
      this.native.activate(ctx, this.specOf(m));
      const sp = this.prepareSpeech(ctx, m, this.speed);
      if (sp === null) {
        throw new Error('当前文本没有可用的音素序列');
      }
      const rows: TierBenchRow[] = await this.native.benchTiers(ctx, sp.ids, sp.dur, this.speed,
        this.lang);
      let txt = '档位  加载    推理     ms/帧   与下一档一致\n';
      for (let i = 0; i < rows.length; i++) {
        const r = rows[i];
        txt += `T${r.frames}  ${r.loadMs}ms  ${r.runMs}ms  ${r.msPerFrame.toFixed(2)}  ` +
          `${r.agreeDb > 0 ? r.agreeDb.toFixed(1) + 'dB' : '—'}${r.ok ? '' : '  失败:' + r.note}\n`;
      }
      this.benchText = txt;
      this.detailOpen = true;
      this.dlog('分档基准\n' + txt);
    } catch (e) {
      this.dlog(`分档基准失败: ${this.errTxt(e)}`);
      this.toast('基准失败', true);
    } finally {
      this.benchBusy = false;
    }
  }

  /** Text-only G2P self check (no inference), for diffing against the corpus. */
  doG2pSelfTest(): void {
    try {
      const ctx = this.ctx();
      if (!this.g2p.load(ctx)) {
        this.toast('G2P 词表加载失败', true);
        return;
      }
      const m = this.active();
      this.g2pSymbols = this.g2p.symbols().length;
      const cases: string[][] = [
        ['zh', '今天的风有点大，我们早点回去吧。'],
        ['zh', '系统已经启动，请稍等片刻。'],
        ['zh', '2024年10月1日，气温25.5度。'],
        ['ja', 'きょうはあめがふっていますね。'],
        ['ja', 'ちょっとまってください。'],
        ['ja', 'おかえりなさい、こまんだー。']
      ];
      const gz = this.g2pGuard(m, 'zh');
      const gj = this.g2pGuard(m, 'ja');
      let text = `G2P 自检 · 加载 ${this.g2p.getLoadMs()}ms · 内置 ${this.g2pSymbols} 符号\n` +
        `模型 ${m.display} · cleaner=${m.cleaner.length > 0 ? m.cleaner : '(未标注)'} · ` +
        `${m.builtin ? this.g2pSymbols : m.symbols.length} 符号\n` +
        `zh: ${gz.ok ? 'G2P ' + gz.frontend : '回退（' + gz.reason + '）'} · ` +
        `ja: ${gj.ok ? 'G2P ' + gj.frontend : '回退（' + gj.reason + '）'}\n`;
      for (let i = 0; i < cases.length; i++) {
        const lang = cases[i][0];
        const src = cases[i][1];
        const guard = lang === 'zh' ? gz : gj;
        const target = this.targetOf(m, guard.frontend.length > 0 ? guard.frontend : FE_IPA);
        const s = this.g2p.speech(src, lang, 1.0, target);
        let frames = 0.0;
        for (let k = 0; k < s.tokens; k++) {
          frames += s.dur[k];
        }
        const line = `G2PST model=${m.id} fe=${target.frontend} lang=${lang} ` +
          `tokens=${s.tokens} frames=${frames.toFixed(1)} mapped=${s.kept}/${s.kept + s.dropped} ` +
          `phonemes=${s.phonemes}`;
        hilog.info(0x0000, TAG, '%{public}s', line);
        hilog.info(0x0000, TAG, '%{public}s', `G2PST text=${src}`);
        text += `[${lang}] ${src}\n${s.phonemes}\n${s.tokens} token · ${frames.toFixed(1)} 帧` +
          `${s.dropped > 0 ? ` · 丢弃「${s.lost}」` : ''}\n`;
      }
      this.detail = text + '\n' + this.detail;
      this.detailOpen = true;
      this.toast('G2P 自检完成（详情）');
    } catch (e) {
      this.toast(`G2P 自检失败：${this.errTxt(e)}`, true);
      this.dlog(`G2P 自检失败: ${this.errTxt(e)}`);
    }
  }

  // ------------------------------------------------------------- builders

  @Builder
  tagBox(text: string, color: string) {
    Text(text)
      .fontSize(9.5)
      .fontColor(color)
      .maxLines(1)
      .padding({ left: 6, right: 6, top: 2, bottom: 2 })
      .borderRadius(6)
      .backgroundColor(TAG_BG)
      .border({ width: 1, color: LINE })
  }

  @Builder
  brandRow() {
    Row({ space: 10 }) {
      Text('V')
        .fontSize(19).fontWeight(FontWeight.Bold).fontColor(Color.White)
        .width(36).height(36).textAlign(TextAlign.Center).borderRadius(11)
        .linearGradient({ angle: 135, colors: [[ACCENT_A, 0.0], [ACCENT_B, 1.0]] })
        .shadow({ radius: 14, color: '#556c8cff', offsetX: 0, offsetY: 2 })
      Column({ space: 2 }) {
        Text('VITS Studio').fontSize(18).fontWeight(FontWeight.Bold).fontColor(TEXT)
        Text('经典 VITS · 端上离线推理').fontSize(10.5).fontColor(MUTED)
      }
      .alignItems(HorizontalAlign.Start)
      .layoutWeight(1)
      Row({ space: 6 }) {
        Text('●')
          .fontSize(9)
          .fontColor(this.busy || this.importing || this.napiBusy ? WARN : OK)
          .shadow({
            radius: 8,
            color: this.busy || this.importing || this.napiBusy ? '#88ffb020' : '#883ddc97',
            offsetX: 0,
            offsetY: 0
          })
        Text(this.busy ? '生成中' : (this.importing ? '导入中' : (this.napiBusy ? '自检中' :
          (this.benchBusy ? '基准中' : (this.playState === 'playing' ? '播放中' : '就绪')))))
          .fontSize(10.5).fontColor(MUTED)
      }
      .padding({ left: 8, right: 8, top: 4, bottom: 4 })
      .borderRadius(10)
      .backgroundColor(PANEL2)
      .border({ width: 1, color: LINE })
    }
    .width('100%')
    .alignItems(VerticalAlign.Center)
  }

  @Builder
  modelCard(m: VitsModelInfo, i: number) {
    Column({ space: 8 }) {
      Row({ space: 8 }) {
        Text(m.display.substring(0, 1).toUpperCase())
          .fontSize(14).fontWeight(FontWeight.Bold).fontColor(Color.White)
          .width(30).height(30).textAlign(TextAlign.Center).borderRadius(9)
          .linearGradient({ angle: 135, colors: [[ACCENT_A, 0.0], [ACCENT_B, 1.0]] })
        Column({ space: 3 }) {
          Row({ space: 4 }) {
            Text(m.display)
              .fontSize(13).fontWeight(FontWeight.Medium).fontColor(TEXT)
              .layoutWeight(1).maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
            if (!m.builtin) {
              Text('删除')
                .fontSize(10).fontColor(DANGER)
                .padding({ left: 6, right: 6, top: 2, bottom: 2 })
                .borderRadius(6).backgroundColor('#2a1620')
                .onClick(() => {
                  this.askDelete(m.id);
                })
            }
          }
          .width('100%')

          Text(`${m.languages.length > 0 ? m.languages.join('/') : '无示范句'} · T${m.tiers.length} 档`)
            .fontSize(10).fontColor(MUTED)
            .maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
        }
        .layoutWeight(1)
        .alignItems(HorizontalAlign.Start)
      }
      .width('100%')

      Row({ space: 5 }) {
        this.tagBox(m.source, m.builtin ? OK : ACCENT_A)
        this.tagBox(this.symCount(m) > 0 ? `${this.symCount(m)} 符号` : '— 符号', MUTED)
        this.tagBox(m.ok ? '就绪' : (m.missing.length > 0 ? '缺文件' : '未就绪'),
          m.ok ? OK : DANGER)
      }
      .width('100%')
    }
    .width(200)
    .padding(10)
    .borderRadius(14)
    .backgroundColor(this.modelIdx === i ? PANEL2 : PANEL)
    .border({ width: 1, color: this.modelIdx === i ? (m.ok ? ACCENT_A : DANGER) : LINE })
    .shadow(this.modelIdx === i
      ? { radius: 16, color: '#446c8cff', offsetX: 0, offsetY: 0 }
      : { radius: 0, color: '#00000000', offsetX: 0, offsetY: 0 })
    .opacity(m.ok ? 1 : 0.55)
    .onClick(() => {
      this.onCardClick(i);
    })
  }

  @Builder
  chip(code: string, label: string) {
    Text(label)
      .fontSize(12)
      .fontColor(this.lang === code ? Color.White : (this.langEnabled(code) ? MUTED : DIM))
      .padding({ left: 12, right: 12, top: 5, bottom: 5 })
      .borderRadius(999)
      .backgroundColor(this.lang === code ? CHIP_ON : PANEL2)
      .border({ width: 1, color: this.lang === code ? ACCENT_A : LINE })
      .onClick(() => {
        this.onLangChip(code);
      })
  }

  @Builder
  composer() {
    Column({ space: 10 }) {
      TextArea({ text: this.text, placeholder: '输入要合成的文本…' })
        .placeholderColor('#5b6478')
        .fontColor(TEXT)
        .fontSize(14)
        .backgroundColor(PANEL2)
        .borderRadius(12)
        .border({ width: 1, color: this.textFocus ? ACCENT_A : LINE })
        .height(100)
        .maxLength(MAX_CHARS + 200)
        .padding(12)
        .onFocus(() => {
          this.textFocus = true;
        })
        .onBlur(() => {
          this.textFocus = false;
        })
        .onChange((v: string) => {
          this.text = v;
        })

      Row({ space: 6 }) {
        ForEach(LANGS, (l: string[]) => {
          this.chip(l[0], l[1])
        }, (l: string[]) => l[0])
        Blank()
        Text('示范句')
          .fontSize(11).fontColor(MUTED)
          .padding({ left: 6, right: 6, top: 4, bottom: 4 })
          .onClick(() => {
            this.fillPrompt();
          })
        Text('清空')
          .fontSize(11).fontColor(MUTED)
          .padding({ left: 6, right: 6, top: 4, bottom: 4 })
          .onClick(() => {
            this.text = '';
          })
        Text(`${this.text.length}/${MAX_CHARS}`)
          .fontSize(11)
          .fontWeight(this.text.length > MAX_CHARS ? FontWeight.Bold : FontWeight.Normal)
          .fontColor(this.text.length > MAX_CHARS ? DANGER : MUTED)
      }
      .width('100%')

      Row({ space: 8 }) {
        Text('语速').fontSize(12).fontColor(MUTED)
        Slider({ value: this.speed, min: 0.6, max: 1.6, step: 0.05 })
          .layoutWeight(1)
          .selectedColor(ACCENT_A)
          .trackColor(LINE)
          .blockColor(ACCENT_A)
          .onChange((v: number) => {
            this.speed = Math.round(v * 100) / 100;
          })
        Text(this.speed.toFixed(2)).fontSize(12).fontColor(TEXT).width(38).textAlign(TextAlign.End)
      }
      .width('100%')

      this.longProgress()

      Button(this.busy ? (this.chunkTotal > 1 ? `生成中 ${this.chunkIndex}/${this.chunkTotal}`
        : '生成中…') : '生成语音')
        .fontSize(15).fontWeight(FontWeight.Medium).fontColor(Color.White)
        .width('100%').height(46).borderRadius(12)
        .enabled(!this.busy && !this.importing && this.text.length <= MAX_CHARS)
        .opacity(!this.busy && !this.importing && this.text.length <= MAX_CHARS ? 1 : 0.55)
        .linearGradient({ angle: 135, colors: [[ACCENT_A, 0.0], [ACCENT_B, 1.0]] })
        .shadow({ radius: 18, color: '#556c8cff', offsetX: 0, offsetY: 6 })
        .onClick(() => {
          this.doGenerate();
        })
    }
    .width('100%')
    .padding(12)
    .borderRadius(14)
    .backgroundColor(PANEL)
    .border({ width: 1, color: LINE })
  }

  /** 长文合成进度（第 i/N 段 + 进度条 + 取消），只在多段且忙碌时出现。 */
  @Builder
  longProgress() {
    if (this.busy && this.chunkTotal > 1) {
      Column({ space: 6 }) {
        Row({ space: 8 }) {
          Text(`第 ${this.chunkIndex}/${this.chunkTotal} 段`)
            .fontSize(12).fontColor(TEXT)
          Text(this.chunkStage.length > 0 ? `· ${this.chunkStage}` : '')
            .fontSize(11).fontColor(MUTED)
          Blank()
          Text(`已完成 ${this.chunkDone} 段 · ${this.chunkSecs.toFixed(1)} s`)
            .fontSize(10.5).fontColor(MUTED)
        }
        .width('100%')

        Row() {
          Row()
            .height(5)
            .width(`${Math.max(2, this.chunkPct)}%`)
            .borderRadius(3)
            .linearGradient({ angle: 90, colors: [[ACCENT_A, 0.0], [ACCENT_B, 1.0]] })
        }
        .width('100%')
        .height(5)
        .borderRadius(3)
        .backgroundColor(LINE)
        .alignItems(VerticalAlign.Center)

        Row({ space: 8 }) {
          Text(`共 ${this.chunkTotal} 段 · 段间静音 150 ms`)
            .fontSize(10).fontColor(DIM).layoutWeight(1)
          Text(this.chunkCancel ? '正在取消…' : '取消生成')
            .fontSize(11).fontColor(this.chunkCancel ? MUTED : DANGER)
            .padding({ left: 8, right: 8, top: 3, bottom: 3 })
            .borderRadius(8).backgroundColor('#2a1620')
            .onClick(() => {
              this.cancelLong();
            })
        }
        .width('100%')
      }
      .width('100%')
      .padding(10)
      .borderRadius(10)
      .backgroundColor(PANEL2)
      .border({ width: 1, color: LINE })
    }
  }

  @Builder
  playerCard() {
    Row({ space: 12 }) {
      Text(this.playState === 'playing' ? '⏸' : '▶')
        .fontSize(14).fontColor(Color.White)
        .width(38).height(38).textAlign(TextAlign.Center).borderRadius(19)
        .opacity(this.lastWav.length > 0 ? 1 : 0.4)
        .linearGradient({ angle: 135, colors: [[ACCENT_A, 0.0], [ACCENT_B, 1.0]] })
        .onClick(() => {
          this.togglePlay();
        })
      Column({ space: 3 }) {
        Text(this.playerStatus()).fontSize(13).fontColor(TEXT)
        Text(this.playerMeta())
          .fontSize(11).fontColor(MUTED)
          .maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
      }
      .alignItems(HorizontalAlign.Start)
      .layoutWeight(1)
      Button('保存 WAV')
        .fontSize(11).fontColor(this.lastWav.length > 0 ? TEXT : MUTED)
        .height(30).borderRadius(9)
        .backgroundColor(PANEL2)
        .border({ width: 1, color: LINE })
        .enabled(this.lastWav.length > 0)
        .onClick(() => {
          this.saveWav();
        })
    }
    .width('100%')
    .padding(12)
    .borderRadius(14)
    .backgroundColor(PANEL)
    .border({ width: 1, color: LINE })
  }

  @Builder
  historyRow(h: HistoryItem, i: number) {
    Column({ space: 3 }) {
      Text(h.text.length > 0 ? clip(h.text, 40) : '（空文本）')
        .fontSize(12).fontColor(TEXT)
        .width('100%').maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
      Row({ space: 6 }) {
        Text(h.modelName)
          .fontSize(10).fontColor(MUTED)
          .maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
          .layoutWeight(1)
        if (h.packaged) {
          Text('包内句').fontSize(9).fontColor(ACCENT_A)
        }
        Text(`${langName(h.lang)} · ${h.speed.toFixed(2)}× · ${h.time}`)
          .fontSize(10).fontColor(DIM)
      }
      .width('100%')
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
    .padding({ left: 10, right: 10, top: 8, bottom: 8 })
    .borderRadius(10)
    .backgroundColor(PANEL2)
    .border({ width: 1, color: LINE })
    .onClick(() => {
      this.fillHistory(i);
    })
  }

  @Builder
  historyPanel() {
    Column({ space: 8 }) {
      Row({ space: 8 }) {
        Text('最近生成').fontSize(11).fontColor(MUTED).letterSpacing(1.2)
        Text(`${this.history.length}/${HISTORY_MAX}`)
          .fontSize(10).fontColor(MUTED)
          .padding({ left: 7, right: 7, top: 1, bottom: 1 })
          .borderRadius(9).backgroundColor(PANEL2).border({ width: 1, color: LINE })
        Blank()
        Text(this.detailOpen ? '收起详情 ▲' : '详情 ▼')
          .fontSize(11).fontColor(MUTED)
          .onClick(() => {
            this.detailOpen = !this.detailOpen;
          })
      }
      .width('100%')

      if (this.history.length === 0) {
        Text('还没有生成记录 · 生成一次后可以在这里点击回填')
          .fontSize(11).fontColor(MUTED).width('100%')
          .padding({ top: 6, bottom: 6 })
      } else {
        ForEach(this.history, (h: HistoryItem, i: number) => {
          this.historyRow(h, i)
        }, (h: HistoryItem) => h.key)
      }
    }
    .width('100%')
    .padding(12)
    .borderRadius(14)
    .backgroundColor(PANEL)
    .border({ width: 1, color: LINE })
  }

  @Builder
  detailPanel() {
    if (this.detailOpen) {
      Column({ space: 8 }) {
        Row({ space: 8 }) {
          Text(this.napiBusy ? '原生自检…' : '原生自检')
            .fontSize(11).fontColor(this.napiBusy ? MUTED : OK)
            .padding({ left: 8, right: 8, top: 4, bottom: 4 })
            .borderRadius(8).backgroundColor(PANEL2)
            .onClick(() => {
              this.doNativeSelfTest();
            })
          Text(this.benchBusy ? '基准中…' : '分档基准')
            .fontSize(11).fontColor(this.benchBusy ? MUTED : ACCENT_A)
            .padding({ left: 8, right: 8, top: 4, bottom: 4 })
            .borderRadius(8).backgroundColor(PANEL2)
            .onClick(() => {
              this.doBench();
            })
          Text('G2P 自检')
            .fontSize(11).fontColor(OK)
            .padding({ left: 8, right: 8, top: 4, bottom: 4 })
            .borderRadius(8).backgroundColor(PANEL2)
            .onClick(() => {
              this.doG2pSelfTest();
            })
          Blank()
          Text('清空日志')
            .fontSize(11).fontColor(MUTED)
            .onClick(() => {
              this.detail = '';
              this.benchText = '';
            })
        }
        .width('100%')

        Scroll() {
          Text(this.detail.length > 0 ? this.detail : '暂无')
            .fontSize(9.5).fontColor(MUTED).width('100%')
            .lineHeight(14)
        }
        .height(170)
        .width('100%')
        .scrollBar(BarState.Off)
        .padding(8)
        .borderRadius(10)
        .backgroundColor(PANEL2)

        if (this.benchText.length > 0) {
          Text(this.benchText)
            .fontSize(9.5).fontColor(TEXT).width('100%')
            .padding(8).borderRadius(10).backgroundColor(PANEL2)
        }
      }
      .width('100%')
      .padding(12)
      .borderRadius(14)
      .backgroundColor(PANEL)
      .border({ width: 1, color: LINE })
    }
  }

  @Builder
  deleteDialog() {
    if (this.delOn) {
      Column() {
        Column({ space: 14 }) {
          Text('删除模型')
            .fontSize(17).fontWeight(FontWeight.Bold).fontColor(TEXT)
          Column({ space: 6 }) {
            Text(this.delName)
              .fontSize(14).fontColor(TEXT)
              .maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
            Row({ space: 8 }) {
              this.tagBox('导入', ACCENT_A)
              this.tagBox(`占用空间 ${this.delSize}`, MUTED)
            }
          }
          .alignItems(HorizontalAlign.Start)
          .width('100%')
          .padding(12)
          .borderRadius(12)
          .backgroundColor(PANEL2)
          .border({ width: 1, color: LINE })
          Text('删除后无法恢复，需要重新导入模型包才能再次使用。')
            .fontSize(12).fontColor(MUTED).width('100%')
          Row({ space: 10 }) {
            Button('取消')
              .fontSize(14).fontColor(TEXT).height(40).layoutWeight(1).borderRadius(11)
              .backgroundColor(PANEL2)
              .border({ width: 1, color: LINE })
              .enabled(!this.delBusy)
              .onClick(() => {
                this.delOn = false;
              })
            Button(this.delBusy ? '删除中…' : '删除')
              .fontSize(14).fontColor(Color.White).height(40).layoutWeight(1).borderRadius(11)
              .backgroundColor(DANGER)
              .enabled(!this.delBusy)
              .onClick(() => {
                this.doDelete();
              })
          }
          .width('100%')
        }
        .padding(18)
        .width('86%')
        .borderRadius(16)
        .backgroundColor(PANEL)
        .border({ width: 1, color: LINE })
        .shadow({ radius: 30, color: '#99000000', offsetX: 0, offsetY: 10 })
      }
      .width('100%')
      .height('100%')
      .justifyContent(FlexAlign.Center)
      .backgroundColor('#b305070c')
    }
  }

  @Builder
  importDialog() {
    if (this.importOn) {
      Column() {
        Column({ space: 14 }) {
          Text('导入模型')
            .fontSize(17).fontWeight(FontWeight.Bold).fontColor(TEXT)
          Text(this.importFile)
            .fontSize(12).fontColor(MUTED).width('100%')
            .maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
          Row({ space: 6 }) {
            ForEach(IMPORT_STAGES, (s: string, i: number) => {
              Text(s)
                .fontSize(11)
                .fontColor(i === this.importStage ? Color.White : (i < this.importStage ? OK : DIM))
                .padding({ left: 8, right: 8, top: 3, bottom: 3 })
                .borderRadius(8)
                .backgroundColor(i === this.importStage ? CHIP_ON : PANEL2)
                .border({ width: 1, color: i === this.importStage ? ACCENT_A : LINE })
            }, (s: string) => s)
          }
          .width('100%')

          Row() {
            Row()
              .height(6)
              .width(`${Math.max(2, this.importPercent)}%`)
              .borderRadius(3)
              .linearGradient({ angle: 90, colors: [[ACCENT_A, 0.0], [ACCENT_B, 1.0]] })
          }
          .width('100%')
          .height(6)
          .borderRadius(3)
          .backgroundColor(PANEL2)
          .alignItems(VerticalAlign.Center)

          Row({ space: 8 }) {
            Text(this.importText)
              .fontSize(12).fontColor(MUTED).layoutWeight(1)
              .maxLines(2).textOverflow({ overflow: TextOverflow.Ellipsis })
            Text(`${Math.round(this.importPercent)}%`).fontSize(12).fontColor(TEXT)
          }
          .width('100%')

          Text('导入过程中请勿退出应用；大模型包（约 200 MB）需要几秒。')
            .fontSize(11).fontColor(DIM).width('100%')

          Button('取消导入')
            .fontSize(14).fontColor(TEXT).height(40).width('100%').borderRadius(11)
            .backgroundColor(PANEL2)
            .border({ width: 1, color: LINE })
            .onClick(() => {
              this.cancelImport();
            })
        }
        .padding(18)
        .width('86%')
        .borderRadius(16)
        .backgroundColor(PANEL)
        .border({ width: 1, color: LINE })
        .shadow({ radius: 30, color: '#99000000', offsetX: 0, offsetY: 10 })
      }
      .width('100%')
      .height('100%')
      .justifyContent(FlexAlign.Center)
      .backgroundColor('#b305070c')
    }
  }

  @Builder
  infoDialog() {
    if (this.infoOn) {
      Column() {
        Column({ space: 14 }) {
          Text(this.infoTitle)
            .fontSize(17).fontWeight(FontWeight.Bold).fontColor(TEXT)
          Text(this.infoMsg)
            .fontSize(13).fontColor('#c9d2e3').width('100%').lineHeight(20)
          Button('知道了')
            .fontSize(14).fontColor(Color.White).height(40).width('100%').borderRadius(11)
            .linearGradient({ angle: 135, colors: [[ACCENT_A, 0.0], [ACCENT_B, 1.0]] })
            .onClick(() => {
              this.infoOn = false;
            })
        }
        .padding(18)
        .width('86%')
        .borderRadius(16)
        .backgroundColor(PANEL)
        .border({ width: 1, color: LINE })
        .shadow({ radius: 30, color: '#99000000', offsetX: 0, offsetY: 10 })
      }
      .width('100%')
      .height('100%')
      .justifyContent(FlexAlign.Center)
      .backgroundColor('#b305070c')
    }
  }

  @Builder
  toastBar() {
    if (this.toastOn) {
      Column() {
        Text(this.toastMsg)
          .fontSize(12.5)
          .fontColor(this.toastErr ? '#ffd7db' : TEXT)
          .textAlign(TextAlign.Center)
          .padding({ left: 14, right: 14, top: 9, bottom: 9 })
          .borderRadius(12)
          .backgroundColor(this.toastErr ? '#2a1620' : PANEL2)
          .border({ width: 1, color: this.toastErr ? DANGER : LINE })
          .constraintSize({ maxWidth: '86%' })
          .shadow({ radius: 18, color: '#99000000', offsetX: 0, offsetY: 6 })
      }
      .width('100%')
      .height('100%')
      .justifyContent(FlexAlign.End)
      .padding({ bottom: 56 })
      .hitTestBehavior(HitTestMode.None)
    }
  }

  @Builder
  activeModelBar() {
    Column({ space: 3 }) {
      Text(this.active().display)
        .fontSize(18).fontWeight(FontWeight.Bold).fontColor(TEXT)
        .width('100%').maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
      Text(this.activeMeta())
        .fontSize(11).fontColor(MUTED)
        .width('100%').maxLines(1).textOverflow({ overflow: TextOverflow.Ellipsis })
    }
    .width('100%')
    .alignItems(HorizontalAlign.Start)
  }

  private activeMeta(): string {
    const m = this.active();
    const parts: string[] = [];
    parts.push(`来源 ${m.source}`);
    parts.push(m.languages.length > 0 ? m.languages.join('/') : '无示范句');
    if (m.builtin) {
      parts.push(`G2P ${this.g2pSymbols} 符号`);
    } else {
      parts.push(`${m.symbols.length} 符号`);
      parts.push(m.bytes > 0 ? formatBytes(m.bytes) : '—');
    }
    parts.push(`mel2wav ${m.tiers.length} 档`);
    if (!m.ok) {
      parts.push(m.missing.length > 0 ? `缺 ${m.missing.join('、')}` : '未就绪');
    }
    return parts.join(' · ');
  }

  build() {
    Stack() {
      // radial-ish dark backdrop (desktop body background)
      Column()
        .width('100%')
        .height('100%')
        .linearGradient({
          angle: 160,
          colors: [['#1b2340', 0.0], [BG, 0.62], [BG, 1.0]]
        })

      Scroll() {
        Column({ space: 12 }) {
          this.brandRow()

          // ---- models ----
          Row({ space: 8 }) {
            Text('模型').fontSize(11).fontColor(MUTED).letterSpacing(1.2)
            Text(`${this.models.length}`)
              .fontSize(10).fontColor(MUTED)
              .padding({ left: 7, right: 7, top: 1, bottom: 1 })
              .borderRadius(9).backgroundColor(PANEL2).border({ width: 1, color: LINE })
            Blank()
            Text(this.importing ? '导入中…' : '导入模型')
              .fontSize(11)
              .fontColor(this.importing ? MUTED : ACCENT_A)
              .padding({ left: 9, right: 9, top: 4, bottom: 4 })
              .borderRadius(8)
              .backgroundColor(PANEL2)
              .border({ width: 1, color: LINE })
              .onClick(() => {
                this.doImport();
              })
            Text('刷新')
              .fontSize(11).fontColor(MUTED)
              .padding({ left: 8, right: 8, top: 4, bottom: 4 })
              .onClick(() => {
                this.doRefresh();
              })
          }
          .width('100%')

          List({ space: 10 }) {
            ForEach(this.models, (m: VitsModelInfo, i: number) => {
              ListItem() {
                this.modelCard(m, i)
              }
            }, (m: VitsModelInfo) => m.id)
          }
          .listDirection(Axis.Horizontal)
          .height(84)
          .scrollBar(BarState.Off)
          .edgeEffect(EdgeEffect.Spring)
          .width('100%')

          this.activeModelBar()
          this.composer()

          // ---- player ----
          this.playerCard()

          // ---- history ----
          this.historyPanel()

          // ---- detail (debug info folded away) ----
          this.detailPanel()

          Text('VITS Studio · 端上离线推理')
            .fontSize(10).fontColor(DIM).width('100%').textAlign(TextAlign.Center)
            .padding({ top: 2, bottom: 6 })
        }
        .width('100%')
        .constraintSize({ maxWidth: 680 })
        .padding({ left: 14, right: 14, top: 14, bottom: 24 })
        .alignItems(HorizontalAlign.Start)
      }
      .scrollBar(BarState.Off)
      .edgeEffect(EdgeEffect.Spring)
      .align(Alignment.Top)
      .width('100%')
      .height('100%')

      this.deleteDialog()
      this.importDialog()
      this.infoDialog()
      this.toastBar()
    }
    .alignContent(Alignment.TopStart)
    .width('100%')
    .height('100%')
    .backgroundColor(BG)
  }
}
