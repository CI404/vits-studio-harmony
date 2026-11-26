import ortms from 'libortms.so';
import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import type { OrtFeedItem, OrtLoadResult, OrtOutStat, OrtRunResult, OrtTensorInfo } from 'libortms.so';

const TAG: string = 'VitsOnDevice';
const SAMPLE_RATE: number = 22050;
const HOP: number = 256;
const NOISE: number = 0.667;
/** text2mel static token axis (must match the exported ONNX). */
const T_TEXT: number = 512;
/** text2mel output frame axis: the source stride of z / y_mask. */
const T_MEL_SRC: number = 1024;
const TIER_MARGIN: number = 1.04;
const TIERS: number[] = [128, 256, 512, 1024];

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
 * Same fields as `NativeTestResult` in NativeVits.ets, plus `engine`/`durationMs`,
 * so a dual-engine switch is a 1:1 field map.
 */
export interface OrtSynthResult {
  ok: boolean;
  engine: string;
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
  durationMs: number;
}

interface MelOut {
  mp: Float32Array;
  lp: Float32Array;
  mask: Float32Array;
  melFrames: number;
  predictMs: number;
  threadPid: string;
  stats: string;
}

interface AudioOut {
  audio: Float32Array;
  peak: number;
  predictMs: number;
  threadPid: string;
  stats: string;
}

/**
 * ONNX Runtime engine (libortms.so + ONNX Runtime 1.16.3 for OHOS).
 *
 * Unlike the MindSpore Lite path there is no converter and no mandatory static
 * tier set: `text2mel.onnx` takes `x/x_lengths/length_scale/dur` and
 * `mel2wav.onnx` has a dynamic `T_mel` axis, so a sentence never needs padding
 * or a re-export.  Static `mel2wav.t<N>.onnx` tiers are accepted too.
 *
 * Every run happens on a dedicated pthread inside libortms.so (the ArkTS Kit
 * `predict()` deadlock, HANDOFF §10); this class only awaits Promises.
 */
export class OrtEngine {
  private ready: boolean = false;
  private abi: string = '?';
  private ortVersion: string = '?';
  private t2mId: number = -1;
  private m2wId: number = -1;
  private t2mLoadMs: number = 0;
  private m2wLoadMs: number = 0;
  private t2mIns: OrtTensorInfo[] = [];
  private m2wIns: OrtTensorInfo[] = [];
  private loadedDir: string = '';
  private loadedMelPath: string = '';

  init(ctx: common.UIAbilityContext, threadNum: number): boolean {
    const r = ortms.init(ctx, threadNum);
    this.abi = r.abi;
    this.ortVersion = r.version;
    this.ready = r.ok;
    logI(`[ort] init ok=${r.ok} abi=${r.abi} threadNum=${r.threadNum} lib=${r.lib} ` +
      `version=${r.version} ${r.msg ?? ''}`);
    return r.ok;
  }

  isReady(): boolean {
    return this.ready;
  }

  version(): string {
    return this.ortVersion;
  }

  /** Does this model directory ship ONNX graphs (an `--onnx-pack` package)? */
  static hasOnnx(dir: string): boolean {
    if (dir.length === 0) {
      return false;
    }
    try {
      if (!fs.accessSync(`${dir}/text2mel.onnx`)) {
        return false;
      }
      if (fs.accessSync(`${dir}/mel2wav.onnx`)) {
        return true;
      }
      const names = fs.listFileSync(dir);
      for (let i = 0; i < names.length; i++) {
        if (names[i].startsWith('mel2wav.t') && names[i].endsWith('.onnx')) {
          return true;
        }
      }
    } catch (e) {
      logE(`[ort] hasOnnx(${dir}) failed: ${errText(e)}`);
    }
    return false;
  }

  /** Mel graphs present in `dir`: 0 means a dynamic `mel2wav.onnx`. */
  static tiersIn(dir: string): number[] {
    const out: number[] = [];
    try {
      if (fs.accessSync(`${dir}/mel2wav.onnx`)) {
        out.push(0);
        return out;
      }
      const names = fs.listFileSync(dir);
      for (let i = 0; i < names.length; i++) {
        const n = names[i];
        if (!n.startsWith('mel2wav.t') || !n.endsWith('.onnx')) {
          continue;
        }
        const t = Number.parseInt(n.substring('mel2wav.t'.length, n.length - '.onnx'.length), 10);
        if (Number.isFinite(t) && t > 0) {
          out.push(t);
        }
      }
    } catch (e) {
      logE(`[ort] tiersIn(${dir}) failed: ${errText(e)}`);
    }
    out.sort((a: number, b: number) => a - b);
    return out;
  }

  /** The mel2wav graph to use for `melFrames`: dynamic wins, else smallest static tier. */
  private melPath(dir: string, melFrames: number): string {
    const dyn = `${dir}/mel2wav.onnx`;
    try {
      if (fs.accessSync(dyn)) {
        return dyn;
      }
    } catch (e) {
    }
    const tiers = OrtEngine.tiersIn(dir).filter((t: number) => t > 0);
    if (tiers.length === 0) {
      throw new Error(`模型目录里没有 mel2wav.onnx / mel2wav.t*.onnx：${dir}`);
    }
    const need = Math.ceil(melFrames * TIER_MARGIN);
    for (let i = 0; i < tiers.length; i++) {
      if (need <= tiers[i]) {
        return `${dir}/mel2wav.t${tiers[i]}.onnx`;
      }
    }
    const maxT = tiers[tiers.length - 1];
    logI(`[ort] mel2wav 最大只有 T${maxT}（这句需要 T${need}），用最大档，末尾会补零`);
    return `${dir}/mel2wav.t${maxT}.onnx`;
  }

  private tierOfPath(path: string): number {
    const m = /mel2wav\.t(\d+)\.onnx$/.exec(path);
    if (m !== null && m.length > 1) {
      const n = Number.parseInt(m[1], 10);
      return Number.isFinite(n) ? n : 0;
    }
    return 0;
  }

  destroyAll(): void {
    if (this.t2mId > 0) {
      ortms.destroy(this.t2mId);
      this.t2mId = -1;
    }
    if (this.m2wId > 0) {
      ortms.destroy(this.m2wId);
      this.m2wId = -1;
    }
    this.t2mIns = [];
    this.m2wIns = [];
    this.loadedDir = '';
    this.loadedMelPath = '';
  }

  private describe(list: OrtTensorInfo[]): string {
    const parts: string[] = [];
    for (let i = 0; i < list.length; i++) {
      parts.push(`${list[i].name}${list[i].dtype}${list[i].shapeText}`);
    }
    return parts.join(' | ');
  }

  private statLines(prefix: string, outs: OrtOutStat[]): string {
    let s = '';
    for (let i = 0; i < outs.length; i++) {
      const o = outs[i];
      const line = `${prefix} ${o.name}${o.shapeText} min=${o.min.toFixed(4)} max=${o.max.toFixed(4)} ` +
        `mean=${o.mean.toFixed(6)}`;
      logI(`[ort] ${line}`);
      s += line + '\n';
    }
    return s;
  }

  private pick(outs: OrtOutStat[], name: string, fallback: number): OrtOutStat {
    for (let i = 0; i < outs.length; i++) {
      if (outs[i].name === name) {
        return outs[i];
      }
    }
    return outs[fallback];
  }

  private shapeOf(list: OrtTensorInfo[], name: string): number[] {
    for (let i = 0; i < list.length; i++) {
      if (list[i].name === name) {
        return list[i].shape;
      }
    }
    return [];
  }

  private loadModel(path: string, what: string): OrtLoadResult {
    logI(`[ort] load ${what} ${path}`);
    const l: OrtLoadResult = ortms.loadModel(path);
    if (!l.ok) {
      throw new Error(`${what} load failed: ${l.msg ?? 'unknown'}`);
    }
    logI(`[ort] ${what} id=${l.modelId} load=${l.loadMs}ms in=${this.describe(l.inputs ?? [])} ` +
      `out=${this.describe(l.outputs ?? [])}`);
    return l;
  }

  /**
   * ids + dur -> m_p/logs_p/y_mask/melFrames.  Same contract as
   * NativeVits.runText2Mel; `x`/`x_lengths` are int64 in the graph and the
   * bridge converts from the int32 feed.
   */
  private async runText2Mel(ids: number[], dur: Float32Array, speed: number,
    lang: string): Promise<MelOut> {
    const n = Math.min(ids.length, T_TEXT);
    const x = new Int32Array(T_TEXT);
    for (let i = 0; i < n; i++) {
      x[i] = ids[i];
    }
    const feed: OrtFeedItem[] = [
      { name: 'x', dtype: 'int32', data: x },
      { name: 'x_lengths', dtype: 'int32', data: new Int32Array([n]) },
      { name: 'length_scale', dtype: 'float32', data: new Float32Array([1.0 / speed]) },
      { name: 'dur', dtype: 'float32', data: dur }
    ];
    if (this.shapeOf(this.t2mIns, 'sid').length > 0) {
      feed.push({ name: 'sid', dtype: 'int32', data: new Int32Array([0]) });
    }
    logI(`[ort] text2mel tokens=${n} length_scale=${(1.0 / speed).toFixed(3)} speed=${speed.toFixed(2)} ` +
      `lang=${lang}`);
    const r: OrtRunResult = await ortms.run(this.t2mId, feed, true);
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
    logI(`[ort] text2mel mel_frames=${melFrames} (y_lengths=${lenT.first[0]}) in ${r.predictMs}ms`);
    return {
      mp: mp, lp: lp, mask: mask, melFrames: melFrames, predictMs: r.predictMs,
      threadPid: r.threadPid, stats: this.statLines('t2m', r.outputs)
    };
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

  /**
   * z is [1,192,T_MEL_SRC] channel-major (index = c*1024 + t); the mel graph
   * wants [1,192,tSize].  Copy column by column, never a flat prefix.
   */
  private packZ(z: Float32Array, melFrames: number, tSize: number): Float32Array {
    const frames = Math.min(melFrames, tSize);
    const chans = 192;
    const out = new Float32Array(chans * tSize);
    for (let c = 0; c < chans; c++) {
      const src = c * T_MEL_SRC;
      const org = c * tSize;
      for (let t = 0; t < frames; t++) {
        out[org + t] = z[src + t];
      }
    }
    return out;
  }

  private async runMel2Wav(dir: string, path: string, sid: number, z: Float32Array,
    mask: Float32Array, melFrames: number): Promise<AudioOut> {
    if (this.m2wId <= 0 || this.loadedMelPath !== path || this.loadedDir !== dir) {
      if (this.m2wId > 0) {
        ortms.destroy(this.m2wId);
        this.m2wId = -1;
      }
      const l = this.loadModel(path, 'mel2wav');
      this.m2wId = l.modelId ?? -1;
      this.m2wLoadMs = l.loadMs;
      this.m2wIns = l.inputs ?? [];
      this.loadedMelPath = path;
    }
    const tier = this.tierOfPath(path);
    const tSize = tier > 0 ? tier : melFrames;
    const zData = this.packZ(z, melFrames, tSize);
    const maskData = new Float32Array(tSize);
    maskData.set(mask.length <= tSize ? mask : mask.subarray(0, tSize));
    const feed: OrtFeedItem[] = [
      { name: 'z_p', dtype: 'float32', shape: [1, 192, tSize], data: zData },
      { name: 'y_mask', dtype: 'float32', shape: [1, 1, tSize], data: maskData },
      { name: 'sid', dtype: 'int32', data: new Int32Array([sid]) }
    ];
    const r: OrtRunResult = await ortms.run(this.m2wId, feed, true);
    const audioT = r.outputs[0];
    if (audioT.data === undefined) {
      throw new Error('mel2wav did not return float32 audio');
    }
    const want = Math.min(audioT.data.length, melFrames * HOP);
    const audio = audioT.data.subarray(0, want);
    let peak = 0.0;
    for (let i = 0; i < audio.length; i++) {
      const v = Math.abs(audio[i]);
      if (v > peak) {
        peak = v;
      }
    }
    logI(`[ort] mel2wav T=${tSize} (${tier > 0 ? 'static' : 'dynamic'}) predict=${r.predictMs}ms ` +
      `audio=${audio.length}`);
    return {
      audio: audio, peak: peak, predictMs: r.predictMs, threadPid: r.threadPid,
      stats: this.statLines('m2w', r.outputs)
    };
  }

  /**
   * Full pipeline on ONNX: ids -> text2mel.onnx -> z -> mel2wav(.onnx) -> WAV.
   * `dir` holds `text2mel.onnx` + `mel2wav.onnx` (or `mel2wav.t*.onnx`);
   * `speed` = 1 / length_scale, exactly like NativeVits.synthesize.
   */
  async synthesize(ctx: common.UIAbilityContext, modelId: string, dir: string, sid: number,
    ids: number[], dur: Float32Array, speed: number, lang: string): Promise<OrtSynthResult> {
    if (!this.ready) {
      this.init(ctx, 4);
    }
    if (this.loadedDir !== dir) {
      this.destroyAll();
      this.loadedDir = dir;
    }
    const t0 = Date.now();
    if (this.t2mId <= 0) {
      const l = this.loadModel(`${dir}/text2mel.onnx`, 'text2mel');
      this.t2mId = l.modelId ?? -1;
      this.t2mLoadMs = l.loadMs;
      this.t2mIns = l.inputs ?? [];
    }
    const mel = await this.runText2Mel(ids, dur, speed, lang);
    const m2wPath = this.melPath(dir, mel.melFrames);
    const count = mel.mp.length;
    const eps = this.randn(count);
    const z = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      z[i] = mel.mp[i] + Math.exp(mel.lp[i]) * eps[i] * NOISE;
    }
    const out = await this.runMel2Wav(dir, m2wPath, sid, z, mel.mask, mel.melFrames);
    const seconds = out.audio.length / SAMPLE_RATE;
    const totalMs = mel.predictMs + out.predictMs;
    const rtf = seconds > 0 ? totalMs / 1000.0 / seconds : 0.0;
    const wavPath = `${ctx.filesDir}/<BUILD_DIR>.wav`;
    this.writeWav(wavPath, out.audio);
    const tier = this.tierOfPath(m2wPath);
    const summary = mel.stats + out.stats +
      `model=${modelId} engine=ort thread=${mel.threadPid} t2m=${mel.predictMs}ms m2w=${out.predictMs}ms ` +
      `tier=${tier > 0 ? 'T' + tier : 'dyn'} mel=${mel.melFrames} sec=${seconds.toFixed(3)}s ` +
      `peak=${out.peak.toFixed(3)} RTF=${rtf.toFixed(2)}`;
    logI(`[ort] SYNTH OK model=${modelId} tokens=${ids.length} mel=${mel.melFrames} ` +
      `tier=${tier > 0 ? 'T' + tier : 'dyn'} samples=${out.audio.length} sec=${seconds.toFixed(3)} ` +
      `peak=${out.peak.toFixed(4)} t2m=${mel.predictMs}ms m2w=${out.predictMs}ms RTF=${rtf.toFixed(3)} ` +
      `wav=${wavPath} total=${Date.now() - t0}ms`);
    return {
      ok: true,
      engine: 'ort',
      abi: this.abi,
      modelId: modelId,
      t2mLoadMs: this.t2mLoadMs,
      m2wLoadMs: this.m2wLoadMs,
      t2mMs: mel.predictMs,
      m2wMs: out.predictMs,
      threadPid: mel.threadPid,
      t2mInputs: this.describe(this.t2mIns),
      m2wInputs: this.describe(this.m2wIns),
      melFrames: mel.melFrames,
      tier: tier,
      tierFrames: tier,
      summary: summary,
      audioSamples: out.audio.length,
      seconds: seconds,
      peak: out.peak,
      wavPath: wavPath,
      rtf: rtf,
      durationMs: Date.now() - t0
    };
  }

  private writeWav(path: string, samples: Float32Array): void {
    const dataBytes = samples.length * 2;
    const buf = new ArrayBuffer(44 + dataBytes);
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
    let off = 44;
    for (let i = 0; i < samples.length; i++) {
      let s = samples[i];
      if (s > 1) {
        s = 1;
      } else if (s < -1) {
        s = -1;
      }
      dv.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    }
    const f = fs.openSync(path, fs.OpenMode.READ_WRITE | fs.OpenMode.CREATE | fs.OpenMode.TRUNC);
    fs.writeSync(f.fd, buf);
    fs.closeSync(f);
  }
}
