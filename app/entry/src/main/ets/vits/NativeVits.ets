import vitsms from 'libvitsms.so';
import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import type { FeedItem, LoadResult, OutStat, RunResult, TensorInfo } from 'libvitsms.so';
import { OrtEngine } from './OrtEngine';
import type { OrtSynthResult } from './OrtEngine';

const TAG: string = 'VitsOnDevice';
const SAMPLE_RATE: number = 22050;
const HOP: number = 256;
const NOISE: number = 0.667;
/** text2mel static profile (must match the ONNX/`.ms` export). */
const T_TEXT: number = 512;
/** text2mel output frame axis; also the source stride of `packZ`. */
const T_MEL_SRC: number = 1024;

/**
 * mel2wav profiles.  All four share the same weights; only the static T_mel axis
 * differs, so the runtime cost is ~linear in T_mel.  The ArkTS side picks the
 * smallest profile that fits the sentence (with a margin) instead of always
 * computing the 1024-frame one (~94% was empty compute for a 59-frame line).
 *
 * An imported model may ship only a subset (see `NativeModelSpec.tiers`).
 */
const MEL_TIERS: number[] = [128, 256, 512, 1024];
/** Leave 4% head room; measured T128-vs-T256 agreement at 122 frames is 61.6 dB. */
export const TIER_MARGIN: number = 1.04;
/** MindSpore Lite CPU threads. Measured against 8 threads on HOP-AL10. */
export const NATIVE_THREADS: number = 4;
/** 1 = bind the conv kernels to the big core cluster (best measured on HOP-AL10). */
export const NATIVE_AFFINITY: number = 0;
/** rawfile name for each tier of the *built-in* model (t1024 kept the legacy name). */
const TIER_RAW: string[] = [
  'models/Tong.mel2wav.t128.ms',
  'models/Tong.mel2wav.t256.ms',
  'models/Tong.mel2wav.t512.ms',
  'models/Tong.mel2wav.ms',
];
const TIER_FILE: string[] = [
  'Tong.mel2wav.t128.ms',
  'Tong.mel2wav.t256.ms',
  'Tong.mel2wav.t512.ms',
  'Tong.mel2wav.ms',
];
/** Keep at most this many mel2wav models resident (~45 MB each). */
const TIER_CACHE_MAX: number = 2;

/**
 * Teacher durations for the two built-in phoneme sequences (81 / 137 tokens).
 * Produced offline by the real duration predictor `dp(..., noise_scale=0)`:
 * the device reproduces the model's pacing without running the spline ops that
 * MindSpore Lite cannot execute.  Imported models ship their own `dur` in
 * `model.json` (`prompts`), so this table is only used for the built-in Tong.
 */
export const DUR_JA: number[] = [16, 5, 1, 1, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 3, 2, 3, 1, 2, 2,
  2, 2, 3, 2, 3, 3, 5, 1, 48, 1, 2, 2, 3, 2, 3, 2, 4, 2, 2, 1,
  2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 3, 2, 1, 2, 2, 3, 2, 2,
  2, 3, 2, 2, 2, 2, 3, 2, 2, 3, 3, 2, 2, 2, 2, 1, 2, 1, 2, 1,
  1];
export const DUR_ZH: number[] = [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1,
  1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 1,
  4, 1, 3, 1, 2, 1, 2, 2, 4, 2, 6, 2, 4, 2, 2, 3, 1, 2, 2, 2,
  2, 1, 2, 1, 2, 1, 1, 1, 2, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
  2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 2, 1,
  1, 1, 2, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];

function logI(msg: string): void {
  hilog.info(0x0000, TAG, '%{public}s', msg);
}

function logE(msg: string): void {
  hilog.error(0x0000, TAG, '%{public}s', msg);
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
 * Everything the native loader needs to know about the selected model.
 * `builtin` models live in the HAP rawfile; imported ones are directories under
 * `<filesDir>/models/<id>/` that the user picked through the file picker.
 */
export interface NativeModelSpec {
  id: string;
  builtin: boolean;
  dir: string;
  tiers: number[];
  sid: number;
}

export const BUILTIN_SPEC: NativeModelSpec = {
  id: 'Tong',
  builtin: true,
  dir: '',
  tiers: [128, 256, 512, 1024],
  sid: 0
};

/** 段间静音（产品要求 150 ms）。 */
export const SEG_SILENCE_MS: number = 150;
/** 段间静音样本数（22050 × 0.15 = 3307.5 → 3308）。 */
export const SEG_SILENCE_SAMPLES: number = Math.round(SAMPLE_RATE * SEG_SILENCE_MS / 1000);

/** 一段待合成内容（G2P 产出，或模型包里的示范句）。 */
export interface SpeechSegment {
  ids: number[];
  dur: Float32Array;
  text: string;
}

/** 分段合成进度（UI 用 index/total/done/stage）。 */
export interface LongProgress {
  /** 1-based，正在算第几段 */
  index: number;
  total: number;
  /** 已成功拼接的段数 */
  done: number;
  /** 'text2mel' | 'mel2wav' | 'silence' */
  stage: string;
  /** 已写入的音频秒数（含段间静音） */
  seconds: number;
  /** 当前段已知的 mel 帧数（未算完为 0） */
  frames: number;
  /** 当前段使用的 mel2wav 档位帧数（0 = 未知） */
  tierFrames: number;
}

/**
 * 取消令牌（与 `ImportTask` 同一种写法，UI 直接调 `cancel()`）。
 * 单次 `vitsms.run()` 在原生线程里跑、**无法中断**，所以取消在
 * 「上一段算完、下一段开始前」生效，最长等一段（T512 实测 ≈ 4 s）。
 */
export class LongTask {
  cancelled: boolean = false;
  /** 当前正在算的段（0-based，-1 = 还没开始） */
  current: number = -1;
  onProgress: ((p: LongProgress) => void) | null = null;

  cancel(): void {
    if (!this.cancelled) {
      this.cancelled = true;
      logI('[long] 收到取消请求（当前段算完后停止）');
    }
  }
}

/** 分段合成结果（UI 用它填播放卡/详情/失败提示）。 */
export interface LongResult {
  ok: boolean;
  cancelled: boolean;
  wavPath: string;
  /** 计划段数 */
  totalChunks: number;
  /** 成功拼接的段数 */
  doneChunks: number;
  /** 失败段（1-based，0 = 没有失败） */
  failedAt: number;
  failedMsg: string;
  /** 最终 WAV 秒数（含段间静音） */
  seconds: number;
  /** 纯语音秒数（不含静音） */
  audioSeconds: number;
  samples: number;
  silenceSamples: number;
  renderMs: number;
  peak: number;
  /** 各段累计耗时 */
  t2mMs: number;
  m2wMs: number;
  /** 档位直方图，如 `T512×10` */
  tiers: string;
  /** 多行明细（详情面板 / hilog） */
  detail: string;
}

/** 一段的中间结果；出了 runSegment 就只留 audio，其余张量随作用域释放。 */
interface SegOut {
  audio: Float32Array;
  frames: number;
  tier: number;
  t2mMs: number;
  m2wMs: number;
  peak: number;
}

export interface TierBenchRow {
  frames: number;
  loadMs: number;
  runMs: number;
  msPerFrame: number;
  ok: boolean;
  note: string;
  /** agreement with the next larger tier on the overlapping audio (dB), 0 if n/a. */
  agreeDb: number;
}

export interface NativeTestResult {
  ok: boolean;
  abi: string;
  modelId: string;
  t2mLoadMs: number;
  m2wLoadMs: number;
  t2mMs: number;
  m2wMs: number;
  threadPid: string;
  t2mInputs: string;
  m2wInputs: string;
  melFrames: number;
  tier: number;
  tierFrames: number;
  summary: string;
  audioSamples: number;
  seconds: number;
  peak: number;
  wavPath: string;
  rtf: number;
}

/**
 * Native (NAPI) inference path: MindSpore Lite C API on a dedicated pthread.
 * Used to bypass the ArkTS MindSpore Lite Kit `predict()` deadlock.
 *
 * Pipeline (all native):
 *   ids -> text2mel.ms  -> m_p, logs_p, y_mask, y_lengths
 *       -> z = m_p + exp(logs_p)*eps*0.667            (JS, cheap)
 *       -> mel2wav.<tier>.ms (smallest that fits)     -> audio float32
 *       -> 22.05 kHz PCM16 WAV in the app sandbox
 *
 * The selected model is a `NativeModelSpec`; switching models destroys the
 * previous graphs (30 MB + N x 47 MB) so memory stays flat.
 */
export class NativeVits {
  private ready: boolean = false;
  private abi: string = '?';
  private spec: NativeModelSpec = BUILTIN_SPEC;
  /**
   * §20 ONNX Runtime engine.  Only touched when the selected model directory
   * ships ONNX graphs (`OrtEngine.hasOnnx`); the `.ms` path never uses it.
   */
  private ort: OrtEngine = new OrtEngine();
  private t2mId: number = -1;
  private t2mLoadMs: number = 0;
  private t2mIns: TensorInfo[] = [];
  private m2wIds: number[] = [-1, -1, -1, -1];
  private m2wLoadMsArr: number[] = [0, 0, 0, 0];
  private m2wInsArr: TensorInfo[][] = [[], [], [], []];
  /** tier indices, oldest first (LRU eviction). */
  private m2wLru: number[] = [];
  /**
   * On-device duration model (`dur.ms`): ids int32[1,512] -> logw f32[1,512].
   * It is the deterministic half of the model's own `dp` (conv stack + spline
   * flows evaluated at noise 0), so the phone reproduces the teacher pacing
   * instead of the linear LUT.  Packs built before §22 have no `dur.ms` and
   * fall back to the G2P duration table (`dur` argument from Index.ets).
   */
  private durId: number = -1;
  private durLoadMs: number = 0;
  private durIns: TensorInfo[] = [];
  /** `dur.ms` presence is probed once per model switch. */
  private durTried: boolean = false;
  /** running total of the last dur-model run (frames), for the SYNTH log. */
  private durFrames: number = 0;
  private durMs: number = 0;

  /** Binary copy of a rawfile into the app sandbox (the NDK API loads by path). */
  async stageModel(ctx: common.UIAbilityContext, rawName: string, fileName: string): Promise<string> {
    const dst = `${ctx.filesDir}/${fileName}`;
    const rd = await ctx.resourceManager.getRawFd(rawName);
    let needCopy = true;
    try {
      const st = fs.statSync(dst);
      if (st.size === rd.length) {
        needCopy = false;
      }
    } catch (e) {
      needCopy = true;
    }
    if (!needCopy) {
      logI(`[napi] ${fileName} already staged (${rd.length} bytes)`);
      return dst;
    }
    logI(`[napi] copying ${rawName} (${rd.length} bytes) -> ${dst}`);
    const out = fs.openSync(dst, fs.OpenMode.READ_WRITE | fs.OpenMode.CREATE | fs.OpenMode.TRUNC);
    const CHUNK = 4 * 1024 * 1024;
    const buf = new ArrayBuffer(CHUNK);
    let pos = 0;
    while (pos < rd.length) {
      const want = Math.min(CHUNK, rd.length - pos);
      const n = fs.readSync(rd.fd, buf, { offset: rd.offset + pos, length: want });
      if (n <= 0) {
        break;
      }
      fs.writeSync(out.fd, buf, { length: n });
      pos += n;
    }
    fs.closeSync(out);
    if (pos !== rd.length) {
      throw new Error(`rawfile copy incomplete: ${pos}/${rd.length}`);
    }
    return dst;
  }

  init(ctx: common.UIAbilityContext, threadNum: number, affinity: number = NATIVE_AFFINITY): boolean {
    const r = vitsms.init(ctx, threadNum, affinity);
    this.abi = r.abi;
    this.ready = r.ok;
    logI(`[napi] init ok=${r.ok} abi=${r.abi} threadNum=${r.threadNum} affinity=${r.affinityMode} ` +
      `lib=${r.lib} version=${vitsms.version()}`);
    // §20: ORT is optional — a failed init must never affect the `.ms` path.
    this.ort.init(ctx, threadNum);
    return r.ok;
  }

  isReady(): boolean {
    return this.ready;
  }

  activeModelId(): string {
    return this.spec.id;
  }

  private describe(list: TensorInfo[]): string {
    const parts: string[] = [];
    for (let i = 0; i < list.length; i++) {
      parts.push(`${list[i].name}${list[i].dtype}${list[i].shapeText}`);
    }
    return parts.join(' | ');
  }

  /** Drop every loaded graph (used when the selected model changes). */
  private unloadAll(): void {
    if (this.t2mId > 0) {
      vitsms.destroy(this.t2mId);
      this.t2mId = -1;
    }
    if (this.durId > 0) {
      vitsms.destroy(this.durId);
      this.durId = -1;
    }
    for (let t = 0; t < this.m2wIds.length; t++) {
      if (this.m2wIds[t] > 0) {
        vitsms.destroy(this.m2wIds[t]);
        this.m2wIds[t] = -1;
      }
    }
    this.m2wLru = [];
    this.t2mIns = [];
    this.m2wInsArr = [[], [], [], []];
    this.durIns = [];
    this.durTried = false;
    this.durFrames = 0;
    this.durMs = 0;
    // §20: release the ORT sessions too (an imported ONNX pack may be the one
    // being replaced / deleted; its `.onnx` files must not stay mapped).
    this.ort.destroyAll();
  }

  /** Select the model to synthesise with; unloads the previous one if it differs. */
  activate(ctx: common.UIAbilityContext, spec: NativeModelSpec): void {
    if (this.spec.id === spec.id && this.spec.dir === spec.dir && this.spec.builtin === spec.builtin) {
      return;
    }
    logI(`[napi] switch model ${this.spec.id} -> ${spec.id} (${spec.builtin ? '内置' : '导入'} ${spec.dir})`);
    this.unloadAll();
    this.ort.destroyAll();
    this.spec = spec;
  }

  private t2mPath(ctx: common.UIAbilityContext): Promise<string> {
    if (this.spec.builtin) {
      return this.stageModel(ctx, 'models/Tong.text2mel.ms', 'Tong.text2mel.ms');
    }
    return Promise.resolve(`${this.spec.dir}/text2mel.ms`);
  }

  private tierPath(ctx: common.UIAbilityContext, tier: number): Promise<string> {
    const frames = MEL_TIERS[tier];
    if (this.spec.builtin) {
      return this.stageModel(ctx, TIER_RAW[tier], TIER_FILE[tier]);
    }
    return Promise.resolve(`${this.spec.dir}/mel2wav.t${frames}.ms`);
  }

  /** Load text2mel for the active model (idempotent). */
  async loadText2Mel(ctx: common.UIAbilityContext): Promise<void> {
    if (!this.ready) {
      this.init(ctx, NATIVE_THREADS);
    }
    if (this.t2mId > 0) {
      return;
    }
    const p1 = await this.t2mPath(ctx);
    const l1: LoadResult = vitsms.loadModel(p1);
    if (!l1.ok) {
      throw new Error(`text2mel load failed (${this.spec.id}): ${l1.msg ?? 'unknown'}`);
    }
    this.t2mId = l1.modelId ?? -1;
    this.t2mLoadMs = l1.loadMs;
    this.t2mIns = l1.inputs ?? [];
    logI(`[napi] text2mel id=${this.t2mId} model=${this.spec.id} path=${p1} load=${l1.loadMs}ms ` +
      `in=${this.describe(this.t2mIns)} out=${this.describe(l1.outputs ?? [])}`);
  }

  /** Path of this pack's `dur.ms`, or null when the pack does not ship one. */
  private async durPath(ctx: common.UIAbilityContext): Promise<string | null> {
    if (this.spec.builtin) {
      try {
        return await this.stageModel(ctx, 'models/Tong.dur.ms', 'Tong.dur.ms');
      } catch (e) {
        return null;
      }
    }
    const p = `${this.spec.dir}/dur.ms`;
    try {
      // fileIo.accessSync returns a boolean (it does not throw on ENOENT)
      if (!fs.accessSync(p)) {
        return null;
      }
      return p;
    } catch (e) {
      return null;
    }
  }

  /** Load `dur.ms` once per selected model (silent no-op when absent). */
  private async loadDurModel(ctx: common.UIAbilityContext): Promise<void> {
    if (this.durTried) {
      return;
    }
    this.durTried = true;
    let path: string | null = null;
    try {
      path = await this.durPath(ctx);
    } catch (e) {
      path = null;
    }
    if (path === null) {
      logI(`[dur] 包内没有 dur.ms（model=${this.spec.id}）→ 时长回退 G2P/LUT`);
      return;
    }
    const l: LoadResult = vitsms.loadModel(path);
    if (!l.ok) {
      logE(`[dur] 加载失败 model=${this.spec.id} path=${path} msg=${l.msg ?? 'unknown'} → 回退 G2P/LUT`);
      return;
    }
    this.durId = l.modelId ?? -1;
    this.durLoadMs = l.loadMs;
    this.durIns = l.inputs ?? [];
    logI(`[dur] loaded id=${this.durId} model=${this.spec.id} path=${path} load=${l.loadMs}ms ` +
      `in=${this.describe(this.durIns)} out=${this.describe(l.outputs ?? [])}`);
  }

  /** ids -> per-token frames `ceil(exp(logw))`; null when the pack has no dur model. */
  private async runDurModel(ctx: common.UIAbilityContext, ids: number[]): Promise<Float32Array | null> {
    await this.loadDurModel(ctx);
    if (this.durId <= 0) {
      return null;
    }
    const n = Math.min(ids.length, T_TEXT);
    const x = new Int32Array(T_TEXT);
    for (let i = 0; i < n; i++) {
      x[i] = ids[i];
    }
    const feed: FeedItem[] = [
      { name: 'x', dtype: 'int32', data: x },
      { name: 'x_lengths', dtype: 'int32', data: new Int32Array([n]) }
    ];
    const r: RunResult = await vitsms.run(this.durId, feed, true);
    const out0: OutStat | undefined = r.outputs.length > 0 ? r.outputs[0] : undefined;
    const logw: Float32Array | undefined = out0 !== undefined ? out0.data : undefined;
    if (logw === undefined) {
      logE(`[dur] 没有 float32 输出（model=${this.spec.id}）→ 回退 G2P/LUT`);
      return null;
    }
    const dur = new Float32Array(T_TEXT);
    let total = 0;
    for (let i = 0; i < n; i++) {
      const v = Math.ceil(Math.exp(logw[i]));
      dur[i] = v;
      total += v;
    }
    this.durFrames = total;
    this.durMs = r.predictMs;
    logI(`[dur] model=${this.spec.id} tokens=${n} frames=${total}` +
      ` (=${(total * HOP / SAMPLE_RATE).toFixed(3)}s) run=${r.predictMs}ms load=${this.durLoadMs}ms` +
      ` out=${out0 !== undefined ? out0.shapeText : '?'}`);
    this.logChunks('dur', dur, n);
    return dur;
  }

  /** hilog per-token frames in <=96-value chunks (host/device equivalence evidence). */
  private logChunks(tag: string, arr: Float32Array, n: number): void {
    const PER = 96;
    let line = '';
    let off = 0;
    for (let i = 0; i < n; i++) {
      line += (i === off ? '' : ',') + arr[i];
      if (i - off + 1 >= PER) {
        logI(`[${tag}] frames ${off}..${i}=${line}`);
        off = i + 1;
        line = '';
      }
    }
    if (line.length > 0) {
      logI(`[${tag}] frames ${off}..${n - 1}=${line}`);
    }
  }

  /**
   * Duration actually fed to text2mel: the pack's dur model when it has one,
   * else whatever the G2P produced (LUT fallback — old packs keep working).
   */
  private async effectiveDur(ctx: common.UIAbilityContext, ids: number[],
    fallback: Float32Array): Promise<Float32Array> {
    const d = await this.runDurModel(ctx, ids);
    return d === null ? fallback : d;
  }

  /** Load one mel2wav tier, evicting the least recently used one if the cache is full. */
  async ensureTier(ctx: common.UIAbilityContext, tier: number): Promise<void> {
    if (tier < 0 || tier >= MEL_TIERS.length) {
      throw new Error(`bad mel tier ${tier}`);
    }
    if (this.m2wIds[tier] > 0) {
      this.m2wLru = this.m2wLru.filter((t: number) => t !== tier);
      this.m2wLru.push(tier);
      return;
    }
    if (this.m2wLru.length >= TIER_CACHE_MAX) {
      const evict = this.m2wLru.shift();
      if (evict !== undefined && this.m2wIds[evict] > 0) {
        vitsms.destroy(this.m2wIds[evict]);
        logI(`[napi] mel2wav t${MEL_TIERS[evict]} evicted (model=${this.m2wIds[evict]})`);
        this.m2wIds[evict] = -1;
      }
    }
    const path = await this.tierPath(ctx, tier);
    const l: LoadResult = vitsms.loadModel(path);
    if (!l.ok) {
      throw new Error(`mel2wav t${MEL_TIERS[tier]} load failed: ${l.msg ?? 'unknown'}`);
    }
    this.m2wIds[tier] = l.modelId ?? -1;
    this.m2wLoadMsArr[tier] = l.loadMs;
    this.m2wInsArr[tier] = l.inputs ?? [];
    this.m2wLru.push(tier);
    logI(`[napi] mel2wav t${MEL_TIERS[tier]} id=${this.m2wIds[tier]} path=${path} ` +
      `load=${l.loadMs}ms in=${this.describe(this.m2wInsArr[tier])}`);
  }

  /**
   * Smallest available tier that fits `melFrames` with a margin.
   * Imported models may ship a subset of the four profiles.
   */
  tierFor(melFrames: number): number {
    const need = Math.max(1, Math.ceil(melFrames * TIER_MARGIN));
    let best = -1;
    let maxFrames = 0;
    for (let t = 0; t < MEL_TIERS.length; t++) {
      if (this.spec.tiers.indexOf(MEL_TIERS[t]) < 0) {
        continue;
      }
      if (MEL_TIERS[t] > maxFrames) {
        maxFrames = MEL_TIERS[t];
      }
      if (need <= MEL_TIERS[t] && best < 0) {
        best = t;
      }
    }
    if (best >= 0) {
      return best;
    }
    throw new Error(`该模型最大只有 mel2wav T${maxFrames}（可用档位 ${JSON.stringify(this.spec.tiers)}），` +
      `这句需要 T${need}；请换更短的句子或重新打包更大的档位`);
  }

  /**
   * z_p is [1,192,T_MEL_SRC] channel-major (index = c*1024 + t); a smaller tier
   * wants [1,192,tSize]. Copy frame-by-frame, never a flat prefix.
   */
  private packZ(z: Float32Array, melFrames: number, dst: Float32Array, tSize: number): void {
    const frames = Math.min(melFrames, tSize);
    const chans = 192;
    for (let c = 0; c < chans; c++) {
      const src = c * T_MEL_SRC;
      const org = c * tSize;
      for (let t = 0; t < frames; t++) {
        dst[org + t] = z[src + t];
      }
    }
  }

  private randn(n: number): Float32Array {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i += 2) {
      const u1 = Math.max(1e-7, Math.random());
      const u2 = Math.random();
      const r = Math.sqrt(-2 * Math.log(u1));
      const th = 2 * Math.PI * u2;
      out[i] = r * Math.cos(th);
      if (i + 1 < n) {
        out[i + 1] = r * Math.sin(th);
      }
    }
    return out;
  }

  private pick(outs: OutStat[], name: string, fallback: number): OutStat {
    for (let i = 0; i < outs.length; i++) {
      if (outs[i].name === name) {
        return outs[i];
      }
    }
    return outs[fallback];
  }

  private shapeOf(list: TensorInfo[], name: string): number[] {
    for (let i = 0; i < list.length; i++) {
      if (list[i].name === name) {
        return list[i].shape;
      }
    }
    return [];
  }

  /** ids -> text2mel outputs (m_p / logs_p / y_mask / melFrames). */
  private async runText2Mel(ctx: common.UIAbilityContext, ids: number[], dur: Float32Array,
    speed: number, lang: string): Promise<MelResult> {
    const n = Math.min(ids.length, T_TEXT);
    // §22: the pack's own `dur.ms` wins; `dur` (G2P LUT) is the fallback.
    const d = await this.effectiveDur(ctx, ids, dur);
    const x = new Int32Array(T_TEXT);
    for (let i = 0; i < n; i++) {
      x[i] = ids[i];
    }
    const feed: FeedItem[] = [
      { name: 'x', dtype: 'int32', data: x },
      { name: 'x_lengths', dtype: 'int32', data: new Int32Array([n]) },
      { name: 'length_scale', dtype: 'float32', data: new Float32Array([1.0 / speed]) }
    ];
    if (this.shapeOf(this.t2mIns, 'sid').length > 0) {
      feed.push({ name: 'sid', dtype: 'int32', data: new Int32Array([this.spec.sid]) });
    }
    if (this.shapeOf(this.t2mIns, 'dur').length > 0) {
      feed.push({ name: 'dur', dtype: 'float32', data: d });
    }
    logI(`[napi] text2mel model=${this.spec.id} tokens=${n} length_scale=${(1.0 / speed).toFixed(3)} ` +
      `speed=${speed.toFixed(2)} lang=${lang} dur=${this.durId > 0 ? `model(${this.durMs}ms)` : 'lut'}`);
    const r: RunResult = await vitsms.run(this.t2mId, feed, true);
    const mpT = this.pick(r.outputs, 'm_p', 0);
    const lpT = this.pick(r.outputs, 'logs_p', 1);
    const maskT = this.pick(r.outputs, 'y_mask', 2);
    const lenT = this.pick(r.outputs, 'y_lengths', 3);
    const mp = mpT.data;
    const lp = lpT.data;
    const mask = maskT.data;
    if (mp === undefined || lp === undefined || mask === undefined) {
      throw new Error('text2mel did not return float32 payloads');
    }
    const melFrames = Math.min(Math.max(1, Math.round(lenT.first[0])), mask.length);
    logI(`[napi] text2mel mel_frames=${melFrames} (y_lengths=${lenT.first[0]}) in ${r.predictMs}ms`);
    return {
      mp: mp, lp: lp, mask: mask, melFrames: melFrames, predictMs: r.predictMs, threadPid: r.threadPid,
      stats: this.statLines('t2m', r.outputs)
    };
  }

  private statLines(prefix: string, outs: OutStat[]): string {
    let s = '';
    for (let i = 0; i < outs.length; i++) {
      const o = outs[i];
      const line = `${prefix} ${o.name}${o.shapeText} min=${o.min.toFixed(4)} max=${o.max.toFixed(4)} ` +
        `mean=${o.mean.toFixed(6)}`;
      logI(`[napi] ${line}`);
      s += line + '\n';
    }
    return s;
  }

  /** Run one mel2wav tier on the padded prior. Returns audio + timing. */
  private async runMel2Wav(tier: number, z: Float32Array, mask: Float32Array,
    melFrames: number): Promise<MelOut> {
    const tSize = MEL_TIERS[tier];
    const ins = this.m2wInsArr[tier];
    if (ins.length === 0) {
      throw new Error(`mel2wav tier ${tSize} not loaded`);
    }
    const zPad = new Float32Array(tSize * 192);
    this.packZ(z, melFrames, zPad, tSize);
    const maskPad = new Float32Array(tSize);
    maskPad.set(mask.length <= tSize ? mask : mask.subarray(0, tSize));
    const feed: FeedItem[] = [
      { name: 'z_p', dtype: 'float32', data: zPad },
      { name: 'y_mask', dtype: 'float32', data: maskPad },
      { name: 'sid', dtype: 'int32', data: new Int32Array([this.spec.sid]) }
    ];
    const r: RunResult = await vitsms.run(this.m2wIds[tier], feed, true);
    const audioT = r.outputs[0];
    if (audioT.data === undefined) {
      throw new Error('mel2wav did not return float32 audio');
    }
    const stats = this.statLines('m2w', r.outputs);
    const want = Math.min(audioT.data.length, melFrames * HOP);
    const audio = audioT.data.subarray(0, want);
    let peak = 0.0;
    for (let i = 0; i < audio.length; i++) {
      const v = Math.abs(audio[i]);
      if (v > peak) {
        peak = v;
      }
    }
    return {
      audio: audio, peak: peak, predictMs: r.predictMs, stats: stats, threadPid: r.threadPid,
      tierFrames: tSize
    };
  }

  /** ids -> WAV, fully on device. `speed` = 1 / length_scale. */
  async synthesize(ctx: common.UIAbilityContext, ids: number[], dur: Float32Array, speed: number,
    lang: string): Promise<NativeTestResult> {
    // §20 dual engine: a model directory that ships ONNX graphs goes to ORT,
    // every other model keeps the exact `.ms` path below (untouched).
    if (OrtEngine.hasOnnx(this.spec.dir)) {
      const r: OrtSynthResult = await this.ort.synthesize(ctx, this.spec.id, this.spec.dir,
        this.spec.sid, ids, dur, speed, lang);
      const ort: NativeTestResult = {
        ok: r.ok, abi: r.abi, modelId: r.modelId, t2mLoadMs: r.t2mLoadMs, m2wLoadMs: r.m2wLoadMs,
        t2mMs: r.t2mMs, m2wMs: r.m2wMs, threadPid: r.threadPid, t2mInputs: r.t2mInputs,
        m2wInputs: r.m2wInputs, melFrames: r.melFrames, tier: r.tier, tierFrames: r.tierFrames,
        summary: r.summary, audioSamples: r.audioSamples, seconds: r.seconds, peak: r.peak,
        wavPath: r.wavPath, rtf: r.rtf
      };
      return ort;
    }
    await this.loadText2Mel(ctx);
    const t0 = Date.now();
    const mel = await this.runText2Mel(ctx, ids, dur, speed, lang);
    const tier = this.tierFor(mel.melFrames);
    await this.ensureTier(ctx, tier);
    logI(`[napi] mel2wav tier=t${MEL_TIERS[tier]} melFrames=${mel.melFrames} ` +
      `need=${Math.ceil(mel.melFrames * TIER_MARGIN)} margin=${(TIER_MARGIN * 100 - 100).toFixed(0)}%`);

    // ---- prior sampling z = m_p + exp(logs_p)*eps*noise ----
    const count = mel.mp.length;
    const eps = this.randn(count);
    const z = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      z[i] = mel.mp[i] + Math.exp(mel.lp[i]) * eps[i] * NOISE;
    }

    const out = await this.runMel2Wav(tier, z, mel.mask, mel.melFrames);
    const seconds = out.audio.length / SAMPLE_RATE;
    const totalMs = mel.predictMs + out.predictMs;
    const rtf = seconds > 0 ? totalMs / 1000.0 / seconds : 0.0;
    const wavPath = `${ctx.filesDir}/vits_native.wav`;
    this.writeWav(wavPath, out.audio);
    const summary = mel.stats + out.stats +
      `model=${this.spec.id} thread=${mel.threadPid} t2m=${mel.predictMs}ms m2w=${out.predictMs}ms ` +
      `tier=T${MEL_TIERS[tier]} mel=${mel.melFrames} sec=${seconds.toFixed(3)}s peak=${out.peak.toFixed(3)} ` +
      `RTF=${rtf.toFixed(2)}`;
    logI(`[napi] SYNTH OK model=${this.spec.id} tokens=${ids.length} mel=${mel.melFrames} ` +
      `tier=T${MEL_TIERS[tier]} samples=${out.audio.length} sec=${seconds.toFixed(3)} ` +
      `peak=${out.peak.toFixed(4)} t2m=${mel.predictMs}ms m2w=${out.predictMs}ms RTF=${rtf.toFixed(3)} ` +
      `dur=${this.durId > 0 ? `model:${this.durFrames}f/${this.durMs}ms` : 'lut'} ` +
      `wav=${wavPath} total=${Date.now() - t0}ms`);
    return {
      ok: true,
      abi: this.abi,
      modelId: this.spec.id,
      t2mLoadMs: this.t2mLoadMs,
      m2wLoadMs: this.m2wLoadMsArr[tier],
      t2mMs: mel.predictMs,
      m2wMs: out.predictMs,
      threadPid: mel.threadPid,
      t2mInputs: this.describe(this.t2mIns),
      m2wInputs: this.describe(this.m2wInsArr[tier]),
      melFrames: mel.melFrames,
      tier: tier,
      tierFrames: MEL_TIERS[tier],
      summary: summary,
      audioSamples: out.audio.length,
      seconds: seconds,
      peak: out.peak,
      wavPath: wavPath,
      rtf: rtf
    };
  }

  /**
   * Benchmark every mel2wav tier the active model ships on the *same* prior
   * (one text2mel run).  Loads one tier at a time and destroys it afterwards, so
   * peak memory stays at one extra model (~47 MB).
   */
  async benchTiers(ctx: common.UIAbilityContext, ids: number[], dur: Float32Array, speed: number,
    lang: string): Promise<TierBenchRow[]> {
    await this.loadText2Mel(ctx);
    const mel = await this.runText2Mel(ctx, ids, dur, speed, lang);
    const count = mel.mp.length;
    const eps = this.randn(count);
    const z = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      z[i] = mel.mp[i] + Math.exp(mel.lp[i]) * eps[i] * NOISE;
    }
    const rows: TierBenchRow[] = [];
    const audios: Float32Array[] = [];
    logI(`[bench] model=${this.spec.id} melFrames=${mel.melFrames} t2m=${mel.predictMs}ms ` +
      `tiers=${JSON.stringify(this.spec.tiers)}`);
    for (let t = 0; t < MEL_TIERS.length; t++) {
      if (this.spec.tiers.indexOf(MEL_TIERS[t]) < 0) {
        continue;
      }
      let loadMs = 0;
      let runMs = 0;
      let ok = false;
      let note = '';
      let audio = new Float32Array(0);
      try {
        const path = await this.tierPath(ctx, t);
        const l: LoadResult = vitsms.loadModel(path);
        if (!l.ok) {
          throw new Error(l.msg ?? 'load failed');
        }
        loadMs = l.loadMs;
        const id = l.modelId ?? -1;
        const ins = l.inputs ?? [];
        // feed the same z / mask for every tier
        const tSize = MEL_TIERS[t];
        const zPad = new Float32Array(tSize * 192);
        this.packZ(z, mel.melFrames, zPad, tSize);
        const maskPad = new Float32Array(tSize);
        maskPad.set(mel.mask.length <= tSize ? mel.mask : mel.mask.subarray(0, tSize));
        const feed: FeedItem[] = [
          { name: 'z_p', dtype: 'float32', data: zPad },
          { name: 'y_mask', dtype: 'float32', data: maskPad },
          { name: 'sid', dtype: 'int32', data: new Int32Array([this.spec.sid]) }
        ];
        const r: RunResult = await vitsms.run(id, feed, true);
        ok = r.ok;
        runMs = r.predictMs;
        note = ok ? `${ins.length} in / ${r.outputs.length} out` : r.msg;
        const d = r.outputs.length > 0 ? r.outputs[0].data : undefined;
        if (d !== undefined) {
          audio = d.slice(0, Math.min(d.length, mel.melFrames * HOP));
        }
        vitsms.destroy(id);
      } catch (e) {
        note = errText(e);
      }
      audios.push(audio);
      const row: TierBenchRow = {
        frames: MEL_TIERS[t], loadMs: loadMs, runMs: runMs,
        msPerFrame: runMs / MEL_TIERS[t], ok: ok, note: note, agreeDb: 0
      };
      rows.push(row);
      logI(`[bench] tier=T${MEL_TIERS[t]} load=${loadMs}ms run=${runMs}ms ` +
        `perFrame=${(runMs / MEL_TIERS[t]).toFixed(3)}ms ok=${ok} ${note}`);
    }
    // agreement of each tier with the next one: the proof that the padding margin
    // is enough (higher dB = the small tier's audio is the same as the big one's).
    for (let t = 0; t + 1 < rows.length; t++) {
      const a = audios[t];
      const b = audios[t + 1];
      if (a.length === 0 || b.length === 0) {
        continue;
      }
      const n = Math.min(a.length, b.length);
      let sig = 0;
      let err = 0;
      for (let i = 0; i < n; i++) {
        sig += a[i] * a[i];
        const d = a[i] - b[i];
        err += d * d;
      }
      const db = err > 1e-12 ? 10 * Math.log10(sig / err) : 99;
      rows[t].agreeDb = db;
      logI(`[bench] agree T${rows[t].frames} vs T${rows[t + 1].frames}: ` +
        `${db.toFixed(1)}dB over ${n} samples`);
    }
    return rows;
  }

  /**
   * 分段合成：模型只加载一次，逐段 t2m+m2w，段间插 150 ms 静音，
   * **流式**写同一个 WAV（先占位 44 字节头，逐段 append PCM16，最后回填长度）。
   * 峰值内存 ≈ 一段的中间张量（几 MB），不随总时长增长。
   */
  async synthesizeLong(ctx: common.UIAbilityContext, segs: SpeechSegment[], speed: number,
    lang: string, task: LongTask | null): Promise<LongResult> {
    const t0 = Date.now();
    const total = segs.length;
    if (total <= 0) {
      throw new Error('没有可合成的分段');
    }
    await this.loadText2Mel(ctx);
    const wavPath = `${ctx.filesDir}/vits_native.wav`;
    const file = fs.openSync(wavPath, 
      fs.OpenMode.READ_WRITE | fs.OpenMode.CREATE | fs.OpenMode.TRUNC);
    const fd = file.fd;
    let pos = 44;
    const silence = new ArrayBuffer(SEG_SILENCE_SAMPLES * 2);
    let done = 0;
    let samples = 0;
    let silenceSamples = 0;
    let peak = 0.0;
    let t2mMs = 0;
    let m2wMs = 0;
    let audioSamples = 0;
    let cancelled = false;
    let failedAt = 0;
    let failedMsg = '';
    let cancelLatencyMs = 0;
    const tierCount: number[] = [0, 0, 0, 0];
    const lines: string[] = [];
    let writeErr = '';
    logI(`[long] start model=${this.spec.id} segments=${total} speed=${speed.toFixed(2)} ` +
      `lang=${lang} silence=${SEG_SILENCE_MS}ms wav=${wavPath}`);
    try {
      // 占位头，长度最后回填
      this.poke(fd, this.wavHeader(0), 0);
      for (let i = 0; i < total; i++) {
        if (task !== null && task.cancelled) {
          cancelled = true;
          break;
        }
        if (task !== null) {
          task.current = i;
        }
        this.emitProgress(task, i + 1, total, done, 'text2mel', samples, 0, 0);
        let out: SegOut | null = null;
        let msg = '';
        const segT0 = Date.now();
        for (let attempt = 0; attempt < 2 && out === null; attempt++) {
          if (attempt > 0) {
            logI(`[long] 第 ${i + 1}/${total} 段重试（上一轮失败：${msg}）`);
          }
          try {
            out = await this.runSegment(ctx, segs[i], speed, lang, task, i + 1, total, done, samples);
          } catch (e) {
            msg = errText(e);
            logE(`[long] 第 ${i + 1}/${total} 段失败（第 ${attempt + 1} 次）：${msg}`);
          }
        }
        if (task !== null && task.cancelled) {
          // 当前段已经算完了，但用户点了取消：结果丢掉，文件随后整份删除
          cancelled = true;
          cancelLatencyMs = Date.now() - segT0;
          break;
        }
        if (out === null) {
          failedAt = i + 1;
          failedMsg = msg;
          break;
        }
        try {
          if (samples > 0) {
            this.poke(fd, silence, pos);
            pos += silence.byteLength;
            silenceSamples += SEG_SILENCE_SAMPLES;
            samples += SEG_SILENCE_SAMPLES;
          }
          const pcm = this.pcm16(out.audio);
          this.poke(fd, pcm, pos);
          pos += pcm.byteLength;
          samples += out.audio.length;
        } catch (e) {
          writeErr = errText(e);
          break;
        }
        audioSamples += out.audio.length;
        done++;
        t2mMs += out.t2mMs;
        m2wMs += out.m2wMs;
        if (out.peak > peak) {
          peak = out.peak;
        }
        if (out.tier >= 0 && out.tier < tierCount.length) {
          tierCount[out.tier] = tierCount[out.tier] + 1;
        }
        const sec = out.audio.length / SAMPLE_RATE;
        lines.push(`段 ${i + 1}/${total} ${segs[i].text.length} 字 token=${segs[i].ids.length} ` +
          `mel=${out.frames} T${MEL_TIERS[out.tier]} ${sec.toFixed(2)}s t2m=${out.t2mMs}ms ` +
          `m2w=${out.m2wMs}ms`);
        logI(`[long] seg ${i + 1}/${total} chars=${segs[i].text.length} tokens=${segs[i].ids.length} ` +
          `mel=${out.frames} tier=T${MEL_TIERS[out.tier]} audio=${sec.toFixed(3)}s ` +
          `peak=${out.peak.toFixed(3)} t2m=${out.t2mMs}ms m2w=${out.m2wMs}ms seg=${Date.now() - segT0}ms`);
        this.emitProgress(task, i + 1, total, done, 'silence', samples, out.frames,
          MEL_TIERS[out.tier]);
      }
    } finally {
      // 回填长度：取消也会先写一遍（随后整份删掉），失败则留下半成品
      try {
        this.poke(fd, this.wavHeader(samples * 2), 0);
      } catch (e) {
        logE(`[long] 回填 WAV 头失败：${errText(e)}`);
      }
      fs.closeSync(file);
    }
    const renderMs = Date.now() - t0;
    if (cancelled) {
      try {
        fs.unlinkSync(wavPath);
      } catch (ignored) {
      }
      logI(`[long] CANCELLED model=${this.spec.id} after=${done}/${total} 段 ` +
        `partialDeleted=true cancelLatency=${cancelLatencyMs}ms total=${renderMs}ms`);
      const c: LongResult = {
        ok: false, cancelled: true, wavPath: '', totalChunks: total, doneChunks: done,
        failedAt: 0, failedMsg: '', seconds: 0, audioSeconds: 0, samples: 0, silenceSamples: 0,
        renderMs: renderMs, peak: peak, t2mMs: t2mMs, m2wMs: m2wMs, tiers: this.tierHist(tierCount),
        detail: `取消：已完成 ${done}/${total} 段，已算音频已释放（不保留半成品）`
      };
      return c;
    }
    const seconds = samples / SAMPLE_RATE;
    const audioSeconds = audioSamples / SAMPLE_RATE;
    if (writeErr.length > 0) {
      failedAt = failedAt > 0 ? failedAt : done + 1;
      failedMsg = `写 WAV 失败：${writeErr}`;
    }
    let sizeOk = true;
    try {
      const st = fs.statSync(wavPath);
      sizeOk = st.size === 44 + samples * 2;
      if (!sizeOk) {
        logE(`[long] WAV 长度异常 size=${st.size} expect=${44 + samples * 2}`);
      }
    } catch (e) {
      sizeOk = false;
    }
    const ok = failedAt === 0 && sizeOk;
    const failPart = failedAt > 0 ? ` failedAt=${failedAt}` : '';
    const head = `model=${this.spec.id} segments=${total} done=${done}` + failPart +
      ` audio=${audioSeconds.toFixed(2)}s total=${seconds.toFixed(2)}s t2m=${t2mMs}ms ` +
      `m2w=${m2wMs}ms tiers=${this.tierHist(tierCount)} peak=${peak.toFixed(3)} ` +
      `render=${(renderMs / 1000).toFixed(2)}s`;
    if (ok) {
      logI(`[long] LONG OK ${head}`);
    } else {
      logE(`[long] LONG PARTIAL ${head} reason=${failedMsg}`);
    }
    const r: LongResult = {
      ok: ok,
      cancelled: false,
      wavPath: wavPath,
      totalChunks: total,
      doneChunks: done,
      failedAt: failedAt,
      failedMsg: failedMsg,
      seconds: seconds,
      audioSeconds: audioSeconds,
      samples: samples,
      silenceSamples: silenceSamples,
      renderMs: renderMs,
      peak: peak,
      t2mMs: t2mMs,
      m2wMs: m2wMs,
      tiers: this.tierHist(tierCount),
      detail: `${head}\n` + lines.slice(0, 40).join('\n')
    };
    return r;
  }

  /** 一段：t2m → 采样 z → 最小可用档 m2w；中间张量出了这个函数就没人引用。 */
  private async runSegment(ctx: common.UIAbilityContext, seg: SpeechSegment, speed: number,
    lang: string, task: LongTask | null, index: number, total: number, done: number,
    samples: number): Promise<SegOut> {
    const mel = await this.runText2Mel(ctx, seg.ids, seg.dur, speed, lang);
    let frames = mel.melFrames;
    if (frames > T_MEL_SRC) {
      logE(`[long] 段 ${index}/${total} 的 mel=${frames} 超过图上限 ${T_MEL_SRC}，截断（切分器应当更早切）`);
      frames = T_MEL_SRC;
    }
    const tier = this.tierFor(frames);
    this.emitProgress(task, index, total, done, 'mel2wav', samples, frames, MEL_TIERS[tier]);
    await this.ensureTier(ctx, tier);
    const count = mel.mp.length;
    const eps = this.randn(count);
    const z = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      z[i] = mel.mp[i] + Math.exp(mel.lp[i]) * eps[i] * NOISE;
    }
    const out = await this.runMel2Wav(tier, z, mel.mask, frames);
    const o: SegOut = {
      audio: out.audio,
      frames: frames,
      tier: tier,
      t2mMs: mel.predictMs,
      m2wMs: out.predictMs,
      peak: out.peak
    };
    return o;
  }

  private emitProgress(task: LongTask | null, index: number, total: number, done: number,
    stage: string, samples: number, frames: number, tierFrames: number): void {
    if (task === null) {
      return;
    }
    const cb = task.onProgress;
    if (cb === null) {
      return;
    }
    const p: LongProgress = {
      index: index, total: total, done: done, stage: stage,
      seconds: samples / SAMPLE_RATE, frames: frames, tierFrames: tierFrames
    };
    cb(p);
  }

  private tierHist(counts: number[]): string {
    const parts: string[] = [];
    for (let t = 0; t < counts.length; t++) {
      if (counts[t] > 0) {
        parts.push(`T${MEL_TIERS[t]}×${counts[t]}`);
      }
    }
    return parts.length > 0 ? parts.join(' ') : '—';
  }

  /** 44 字节 WAV 头（单声道 / 16 bit / 22050 Hz）。 */
  private wavHeader(dataBytes: number): ArrayBuffer {
    const buf = new ArrayBuffer(44);
    const dv = new DataView(buf);
    const putStr = (off: number, s: string): void => {
      for (let i = 0; i < s.length; i++) {
        dv.setUint8(off + i, s.charCodeAt(i));
      }
    };
    putStr(0, 'RIFF');
    dv.setUint32(4, 36 + dataBytes, true);
    putStr(8, 'WAVE');
    putStr(12, 'fmt ');
    dv.setUint32(16, 16, true);
    dv.setUint16(20, 1, true);
    dv.setUint16(22, 1, true);
    dv.setUint32(24, SAMPLE_RATE, true);
    dv.setUint32(28, SAMPLE_RATE * 2, true);
    dv.setUint16(32, 2, true);
    dv.setUint16(34, 16, true);
    putStr(36, 'data');
    dv.setUint32(40, dataBytes, true);
    return buf;
  }

  /** float32 → PCM16（与旧 writeWav 完全相同的量化：负 ×0x8000，正 ×0x7fff）。 */
  private pcm16(samples: Float32Array): ArrayBuffer {
    const buf = new ArrayBuffer(samples.length * 2);
    const out = new Int16Array(buf);
    for (let i = 0; i < samples.length; i++) {
      let s = samples[i];
      if (s > 1) {
        s = 1;
      } else if (s < -1) {
        s = -1;
      }
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return buf;
  }

  /** 定位写（pwrite）；写不进就抛，交给上层记「写 WAV 失败」。 */
  private poke(fd: number, buf: ArrayBuffer, off: number): void {
    const n = fs.writeSync(fd, buf, { offset: off, length: buf.byteLength });
    if (n !== buf.byteLength) {
      throw new Error(`WAV 写入不完整 ${n}/${buf.byteLength} @${off}`);
    }
  }

  /** 整段 WAV（单段路径/自检用；与分段路径共用同一套 WAV 头与 PCM 量化）。 */
  private writeWav(path: string, samples: Float32Array): void {
    const head = this.wavHeader(samples.length * 2);
    const pcm = this.pcm16(samples);
    const f = fs.openSync(path, fs.OpenMode.READ_WRITE | fs.OpenMode.CREATE | fs.OpenMode.TRUNC);
    try {
      this.poke(f.fd, head, 0);
      this.poke(f.fd, pcm, 44);
    } finally {
      fs.closeSync(f);
    }
  }
}

interface MelResult {
  mp: Float32Array;
  lp: Float32Array;
  mask: Float32Array;
  melFrames: number;
  predictMs: number;
  threadPid: string;
  stats: string;
}

interface MelOut {
  audio: Float32Array;
  peak: number;
  predictMs: number;
  stats: string;
  threadPid: string;
  tierFrames: number;
}
