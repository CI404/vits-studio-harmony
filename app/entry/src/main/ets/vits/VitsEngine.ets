import { mindSporeLite } from '@kit.MindSporeLiteKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { common } from '@kit.AbilityKit';
import { hilog } from '@kit.PerformanceAnalysisKit';

const TAG: string = 'VitsOnDevice';
const SAMPLE_RATE: number = 22050;
const NOISE_SCALE: number = 0.667; // prior noise, must match training
const NOISE_SCALE_W: number = 0.8; // duration noise

export interface SynthResult {
  loadMs: number;
  text2melMs: number;
  mel2wavMs: number;
  melFrames: number;
  audioSamples: number;
  seconds: number;
  peak: number;
  rtf: number;
  wavPath: string;
  sampleRate: number;
}

export interface TensorDesc {
  name: string;
  shape: string;
  dtype: number;
}

function logI(msg: string): void {
  hilog.info(0x0000, TAG, '%{public}s', msg);
}

function logE(msg: string): void {
  hilog.error(0x0000, TAG, '%{public}s', msg);
}

function errText(e: Object): string {
  try {
    const be = e as BusinessError;
    if (be !== undefined && be !== null && be.message !== undefined) {
      return `code=${be.code} msg=${be.message}`;
    }
  } catch (ignored) {
  }
  return `${e}`;
}

interface BusinessError {
  code: number;
  message: string;
}

/**
 * VITS native inference on MindSpore Lite Kit.
 * text2mel -> sampling z -> mel2wav -> PCM16 WAV. No WebView involved.
 */
export class VitsEngine {
  private mText2Mel: mindSporeLite.Model | null = null;
  private mMel2Wav: mindSporeLite.Model | null = null;
  private modeName: string = '';
  private loadMs: number = 0;
  private inited: boolean = false;

  isReady(): boolean {
    return this.inited;
  }

  getLoadMs(): number {
    return this.loadMs;
  }

  /** int64 little-endian buffer without needing BigInt (values fit in int32). */
  private i64(values: number[]): ArrayBuffer {
    const buf = new ArrayBuffer(values.length * 8);
    const dv = new DataView(buf);
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      dv.setInt32(i * 8, v, true);
      dv.setInt32(i * 8 + 4, v < 0 ? -1 : 0, true);
    }
    return buf;
  }

  private f32(values: number[]): ArrayBuffer {
    const buf = new ArrayBuffer(values.length * 4);
    const dv = new DataView(buf);
    for (let i = 0; i < values.length; i++) {
      dv.setFloat32(i * 4, values[i], true);
    }
    return buf;
  }

  private i32(values: number[]): ArrayBuffer {
    const buf = new ArrayBuffer(values.length * 4);
    const dv = new DataView(buf);
    for (let i = 0; i < values.length; i++) {
      dv.setInt32(i * 4, values[i], true);
    }
    return buf;
  }

  /** Integer tensors come back as int32 or int64 depending on the converted graph. */
  private setInt(t: mindSporeLite.MSTensor, values: number[]): void {
    if (t.dtype === mindSporeLite.DataType.NUMBER_TYPE_INT32) {
      t.setData(this.i32(values));
    } else {
      t.setData(this.i64(values));
    }
  }

  describe(ts: mindSporeLite.MSTensor[]): TensorDesc[] {
    const out: TensorDesc[] = [];
    for (let i = 0; i < ts.length; i++) {
      out.push({ name: ts[i].name, shape: JSON.stringify(ts[i].shape), dtype: ts[i].dtype });
    }
    return out;
  }

  private dump(tag: string, ts: mindSporeLite.MSTensor[] | undefined): void {
    if (ts === undefined || ts === null) {
      logE(`${tag}: getInputs() returned ${ts}`);
      return;
    }
    logI(`${tag}: count=${ts.length}`);
    for (let i = 0; i < ts.length; i++) {
      const t = ts[i];
      if (t === undefined || t === null) {
        logE(`${tag}[${i}] is ${t}`);
        continue;
      }
      logI(`${tag}[${i}] name=${t.name} shape=${JSON.stringify(t.shape)} ` +
        `dtype=${t.dtype} elem=${t.elementNum} bytes=${t.dataSize}`);
    }
  }

  private byName(ts: mindSporeLite.MSTensor[], name: string, fallback: number): mindSporeLite.MSTensor {
    for (let i = 0; i < ts.length; i++) {
      if (ts[i].name === name) {
        return ts[i];
      }
    }
    return ts[fallback];
  }

  /** Copy a rawfile model into the app sandbox (MindSpore loads by path). */
  private async ensureModel(ctx: common.UIAbilityContext, rawName: string, fileName: string): Promise<string> {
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
      logI(`model ${fileName} already staged (${rd.length} bytes)`);
      return dst;
    }
    logI(`copying rawfile ${rawName} (${rd.length} bytes) -> ${dst}`);
    const t0 = Date.now();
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
    logI(`copied ${pos}/${rd.length} bytes in ${Date.now() - t0} ms`);
    if (pos !== rd.length) {
      throw new Error(`rawfile copy incomplete: ${pos}/${rd.length}`);
    }
    return dst;
  }

  /**
   * Diagnostic only: load each extra variant shipped under rawfile/probe and report
   * whether getInputs() enumerates. Used to find a text2mel layout this runtime accepts.
   */
  private async probeModels(ctx: common.UIAbilityContext, mctx: mindSporeLite.Context): Promise<void> {
    const names: string[] = [];
    for (let i = 0; i < names.length; i++) {
      const raw = names[i];
      const tag = raw.substring(raw.lastIndexOf('/') + 1);
      try {
        const p = await this.ensureModel(ctx, raw, `probe_${tag}`);
        const m = await mindSporeLite.loadModelFromFile(p, mctx);
        const ins = m.getInputs();
        if (ins === undefined || ins === null) {
          logE(`PROBE ${tag}: getInputs() undefined`);
          continue;
        }
        logI(`PROBE ${tag}: inputs=${ins.length}`);
        for (let k = 0; k < ins.length; k++) {
          logI(`PROBE ${tag}[${k}] ${ins[k].name} shape=${JSON.stringify(ins[k].shape)} ` +
            `dtype=${ins[k].dtype} elem=${ins[k].elementNum} bytes=${ins[k].dataSize}`);
        }
      } catch (e) {
        logE(`PROBE ${tag} failed: ${errText(e)}`);
      }
    }
  }

  /**
   * Runtime model discovery. Scans <filesDir>/models for *.ms and reads an optional
   * sidecar <same-name>.json describing the speaker / language / sample rate / profile,
   * so a newly trained model can be pushed into the sandbox and picked up without a rebuild.
   */
  async listModels(ctx: common.UIAbilityContext): Promise<string[]> {
    const dir = `${ctx.filesDir}/models`;
    try {
      fs.mkdirSync(dir);
      logI(`created ${dir}`);
    } catch (e) {
      // already exists
    }
    // Import staging: hdc cannot write into the app sandbox, but it can write to
    // /data/local/tmp, so anything dropped there is copied into models/ first.
    const stage = '/data/local/tmp/vits_models';
    try {
      const staged = fs.listFileSync(stage);
      for (let i = 0; i < staged.length; i++) {
        const s = staged[i];
        if (!s.endsWith('.ms') && !s.endsWith('.json')) {
          continue;
        }
        try {
          fs.copyFileSync(`${stage}/${s}`, `${dir}/${s}`);
          logI(`imported ${s} from ${stage}`);
        } catch (e2) {
          logE(`import ${s} failed: ${errText(e2)}`);
        }
      }
    } catch (e) {
      logI(`no staging dir ${stage}`);
    }

    let names: string[] = [];
    try {
      names = fs.listFileSync(dir);
    } catch (e) {
      logE(`list ${dir} failed: ${errText(e)}`);
      return [];
    }
    const out: string[] = [];
    for (let i = 0; i < names.length; i++) {
      const n = names[i];
      if (!n.endsWith('.ms')) {
        continue;
      }
      let info = '{"speaker":"?","language":"?","output_sr":22050,"profile":"?"}';
      const meta = `${dir}/${n.substring(0, n.length - 3)}.json`;
      try {
        info = fs.readTextSync(meta);
      } catch (e) {
        info = '{"speaker":"(no json)","language":"-","output_sr":22050,"profile":"-"}';
      }
      logI(`MODEL ${n} :: ${info.replace(/\s+/g, ' ')}`);
      out.push(`${n}  ${info.replace(/\s+/g, ' ')}`);
    }
    logI(`MODELS dir=${dir} count=${out.length}`);
    return out;
  }
  /** Load both graphs. Returns total load ms. */
  async init(ctx: common.UIAbilityContext): Promise<number> {
    const t0 = Date.now();
    const p1 = await this.ensureModel(ctx, 'models/Tong.text2mel.ms', 'Tong.text2mel.ms');
    const p2 = await this.ensureModel(ctx, 'models/Tong.mel2wav.ms', 'Tong.mel2wav.ms');
    const copyDone = Date.now();

    const mctx: mindSporeLite.Context = {
      target: ['cpu'],
      cpu: { threadNum: 1 }
    };

    await this.probeModels(ctx, mctx);

    logI('loading text2mel ...');
    const m1: mindSporeLite.Model = await mindSporeLite.loadModelFromFile(p1, mctx);
    logI(`text2mel handle=${m1 === undefined ? 'undefined' : (m1 === null ? 'null' : 'ok')} at ${Date.now() - t0}ms`);
    this.mText2Mel = m1;

    logI('loading mel2wav ...');
    const m2: mindSporeLite.Model = await mindSporeLite.loadModelFromFile(p2, mctx);
    logI(`mel2wav handle=${m2 === undefined ? 'undefined' : (m2 === null ? 'null' : 'ok')} at ${Date.now() - t0}ms`);
    this.mMel2Wav = m2;

    // note: this SDK has no getOutputs(); output tensors come back from predict()
    try {
      logI('querying t2m inputs ...');
      const i1 = m1.getInputs();
      logI(`t2m getInputs type=${i1 === undefined ? 'undefined' : 'defined'}`);
      this.dump('t2m.input', i1);
    } catch (e) {
      logE(`t2m getInputs threw: ${errText(e)}`);
    }
    try {
      logI('querying m2w inputs ...');
      const i2 = m2.getInputs();
      logI(`m2w getInputs type=${i2 === undefined ? 'undefined' : 'defined'}`);
      this.dump('m2w.input', i2);
    } catch (e) {
      logE(`m2w getInputs threw: ${errText(e)}`);
    }

    this.loadMs = Date.now() - t0;
    this.inited = true;
    this.modeName = 'Tong';
    logI(`LOAD OK copy=${copyDone - t0}ms total=${this.loadMs}ms`);
    return this.loadMs;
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

  /** ids -> audio. speed scales duration via length_scale = 1/speed. */
  async synthesize(ctx: common.UIAbilityContext, ids: number[], speed: number): Promise<SynthResult> {
    if (this.mText2Mel === null || this.mMel2Wav === null) {
      throw new Error('models not loaded');
    }
    const t2m = this.mText2Mel;
    const m2w = this.mMel2Wav;
    const n = ids.length;
    const lengthScale = 1.0 / speed;

    // ---- text2mel ----
    let in1 = t2m.getInputs();
    const dims1: number[][] = [];
    for (let i = 0; i < in1.length; i++) {
      const nm = in1[i].name;
      if (nm === 'x') {
        dims1.push([1, n]);
      } else if (nm === 'x_lengths' || nm === 'sid') {
        dims1.push([1]);
      } else if (nm === 'noise_scale_w' || nm === 'length_scale') {
        // may be 0-dim (original ONNX) or [1] (rewritten ONNX) - keep whatever it is
        dims1.push(in1[i].shape);
      } else {
        dims1.push(in1[i].shape);
      }
    }
    try {
      const ok = t2m.resize(in1, dims1);
      logI(`text2mel resize(${JSON.stringify(dims1)}) => ${ok}`);
    } catch (e) {
      logE(`text2mel resize failed: ${errText(e)}`);
    }
    in1 = t2m.getInputs();
    if (in1 === undefined || in1 === null) {
      throw new Error('text2mel getInputs() undefined');
    }
    for (let i = 0; i < in1.length; i++) {
      const t = in1[i];
      const nm = t.name;
      if (nm === 'x') {
        this.setInt(t, ids);
      } else if (nm === 'x_lengths') {
        this.setInt(t, [n]);
      } else if (nm === 'sid') {
        this.setInt(t, [0]);
      } else if (nm === 'noise_scale_w') {
        t.setData(this.f32([NOISE_SCALE_W]));
      } else if (nm === 'length_scale') {
        t.setData(this.f32([lengthScale]));
      } else {
        logE(`text2mel unknown input #${i} name=${nm}`);
      }
    }
    logI(`text2mel inputs ready: tokens=${n} length_scale=${lengthScale}`);

    const t0 = Date.now();
    const out1 = await t2m.predict(in1);
    const t1 = Date.now();
    const t2mMs = t1 - t0;

    const mpT = this.byName(out1, 'm_p', 0);
    const lpT = this.byName(out1, 'logs_p', 1);
    const maskT = this.byName(out1, 'y_mask', 2);
    const melFrames = mpT.shape[mpT.shape.length - 1];
    logI(`text2mel out: m_p=${JSON.stringify(mpT.shape)} logs_p=${JSON.stringify(lpT.shape)} ` +
      `y_mask=${JSON.stringify(maskT.shape)} mel_frames=${melFrames}`);

    // copy immediately: native buffers can be reused by later predict calls
    const mpBuf = mpT.getData().slice(0);
    const lpBuf = lpT.getData().slice(0);
    const maskBuf = maskT.getData().slice(0);
    const count = mpBuf.byteLength / 4;
    const mp = new Float32Array(mpBuf);
    const lp = new Float32Array(lpBuf);

    // z = m_p + exp(logs_p) * eps * NOISE_SCALE
    const eps = this.randn(count);
    const z = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      z[i] = mp[i] + Math.exp(lp[i]) * eps[i] * NOISE_SCALE;
    }
    logI(`z sampled: count=${count} melFrames=${melFrames}`);

    // ---- mel2wav ----
    let in2 = m2w.getInputs();
    const dims2: number[][] = [];
    for (let i = 0; i < in2.length; i++) {
      const nm = in2[i].name;
      if (nm === 'z_p') {
        dims2.push([1, 192, melFrames]);
      } else if (nm === 'y_mask') {
        dims2.push([1, 1, melFrames]);
      } else if (nm === 'sid') {
        dims2.push([1]);
      } else {
        dims2.push(in2[i].shape);
      }
    }
    try {
      const ok = m2w.resize(in2, dims2);
      logI(`mel2wav resize(${JSON.stringify(dims2)}) => ${ok}`);
    } catch (e) {
      logE(`mel2wav resize failed: ${errText(e)}`);
    }
    in2 = m2w.getInputs();
    if (in2 === undefined || in2 === null) {
      throw new Error('mel2wav getInputs() undefined');
    }
    const zBuf = z.buffer.slice(0);
    for (let i = 0; i < in2.length; i++) {
      const t = in2[i];
      const nm = t.name;
      if (nm === 'z_p') {
        t.setData(zBuf);
      } else if (nm === 'y_mask') {
        t.setData(maskBuf);
      } else if (nm === 'sid') {
        this.setInt(t, [0]);
      } else {
        logE(`mel2wav unknown input #${i} name=${nm}`);
      }
    }

    const t2 = Date.now();
    const out2 = await m2w.predict(in2);
    const t3 = Date.now();
    const m2wMs = t3 - t2;

    const audioT = out2[0];
    logI(`mel2wav out: ${audioT.name} shape=${JSON.stringify(audioT.shape)}`);
    const audio = new Float32Array(audioT.getData().slice(0));

    let peak = 0;
    for (let i = 0; i < audio.length; i++) {
      const v = Math.abs(audio[i]);
      if (v > peak) {
        peak = v;
      }
    }
    const seconds = audio.length / SAMPLE_RATE;
    const totalMs = t2mMs + m2wMs;
    const rtf = seconds > 0 ? totalMs / 1000 / seconds : 0;

    const wavPath = `${ctx.filesDir}/vits_out.wav`;
    this.writeWav(wavPath, audio);

    const res: SynthResult = {
      loadMs: this.loadMs,
      text2melMs: t2mMs,
      mel2wavMs: m2wMs,
      melFrames: melFrames,
      audioSamples: audio.length,
      seconds: seconds,
      peak: peak,
      rtf: rtf,
      wavPath: wavPath,
      sampleRate: SAMPLE_RATE
    };
    logI(`SYNTH OK model=${this.modeName} tokens=${n} mel=${melFrames} samples=${audio.length} ` +
      `audio=${seconds.toFixed(3)}s peak=${peak.toFixed(4)} t2m=${t2mMs}ms m2w=${m2wMs}ms ` +
      `total=${totalMs}ms RTF=${rtf.toFixed(3)} wav=${wavPath}`);
    return res;
  }

  /**
   * Decode-only path: run mel2wav alone on a synthetic prior sample.
   * Used to validate the audio/WAV/playback chain when text2mel is unavailable.
   */
  async decodeOnly(ctx: common.UIAbilityContext, melFrames: number): Promise<SynthResult> {
    if (this.mMel2Wav === null) {
      throw new Error('mel2wav not loaded');
    }
    const m2w = this.mMel2Wav;
    let in2 = m2w.getInputs();
    // a static-profile model has a concrete T_mel; prefer it and skip resize entirely
    const zpShape: number[] = in2[0].shape;
    const staticT: number = zpShape[zpShape.length - 1];
    let frames = melFrames;
    if (staticT > 0) {
      frames = staticT;
      logI(`mel2wav static profile T_mel=${staticT}, skipping resize`);
    } else {
      const dims2: number[][] = [];
      for (let i = 0; i < in2.length; i++) {
        const nm = in2[i].name;
        if (nm === 'z_p') {
          dims2.push([1, 192, frames]);
        } else if (nm === 'y_mask') {
          dims2.push([1, 1, frames]);
        } else {
          dims2.push(in2[i].shape);
        }
      }
      const ok = m2w.resize(in2, dims2);
      logI(`mel2wav-only resize(${JSON.stringify(dims2)}) => ${ok}`);
      in2 = m2w.getInputs();
    }
    melFrames = frames;

    const z = this.randn(192 * melFrames);
    for (let i = 0; i < z.length; i++) {
      z[i] = z[i] * NOISE_SCALE;
    }
    const mask = new Float32Array(melFrames);
    mask.fill(1);
    const zBuf = z.buffer.slice(0);
    const maskBuf = mask.buffer.slice(0);

    for (let i = 0; i < in2.length; i++) {
      const t = in2[i];
      if (t.name === 'z_p') {
        t.setData(zBuf);
      } else if (t.name === 'y_mask') {
        t.setData(maskBuf);
      } else if (t.name === 'sid') {
        this.setInt(t, [0]);
      }
    }

    const t0 = Date.now();
    const out = await m2w.predict(in2);
    const m2wMs = Date.now() - t0;

    const audio = new Float32Array(out[0].getData().slice(0));
    let peak = 0;
    for (let i = 0; i < audio.length; i++) {
      const v = Math.abs(audio[i]);
      if (v > peak) {
        peak = v;
      }
    }
    const seconds = audio.length / SAMPLE_RATE;
    const wavPath = `${ctx.filesDir}/vits_decode.wav`;
    this.writeWav(wavPath, audio);
    const res: SynthResult = {
      loadMs: this.loadMs,
      text2melMs: 0,
      mel2wavMs: m2wMs,
      melFrames: melFrames,
      audioSamples: audio.length,
      seconds: seconds,
      peak: peak,
      rtf: seconds > 0 ? (m2wMs / 1000) / seconds : 0,
      wavPath: wavPath,
      sampleRate: SAMPLE_RATE
    };
    logI(`DECODE OK mel=${melFrames} samples=${audio.length} audio=${seconds.toFixed(3)}s ` +
      `peak=${peak.toFixed(4)} m2w=${m2wMs}ms decRTF=${res.rtf.toFixed(3)}`);
    return res;
  }
  /** Float32 mono -> 16-bit PCM WAV. */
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
    dv.setUint16(20, 1, true); // PCM
    dv.setUint16(22, 1, true); // mono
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
    logI(`wav written: ${path} bytes=${buf.byteLength}`);
  }
}

export const PRESET_IDS: Map<string, number[]> = new Map<string, number[]>();
// Tong was trained with `data.add_blank = true`: the tokenizer interleaves the
// pad symbol 0 between phonemes, and the duration predictor only behaves in
// distribution on that 81/137-token form.  (Feeding the old 40/68 ids without
// blanks made Japanese read ~1.4 s instead of the model's ~2.7 s.)
PRESET_IDS.set('tong_ja', [0, 19, 0, 23, 0, 66, 0, 22, 0, 22, 0, 58, 0, 17, 0, 26, 0, 35, 0, 17,
  0, 29, 0, 10, 0, 1, 0, 67, 0, 19, 0, 18, 0, 23, 0, 65, 0, 23, 0, 29,
  0, 10, 0, 67, 0, 17, 0, 66, 0, 17, 0, 67, 0, 26, 0, 13, 0, 65, 0, 53,
  0, 19, 0, 17, 0, 12, 0, 13, 0, 25, 0, 38, 0, 60, 0, 22, 0, 13, 0, 2,
  0]);
PRESET_IDS.set('tong_zh', [0, 26, 0, 25, 0, 57, 0, 55, 0, 42, 0, 57, 0, 65, 0, 66, 0, 30, 0, 29,
  0, 13, 0, 39, 0, 64, 0, 19, 0, 55, 0, 29, 0, 10, 0, 22, 0, 64, 0, 1,
  0, 67, 0, 26, 0, 35, 0, 55, 0, 17, 0, 22, 0, 64, 0, 26, 0, 56, 0, 18,
  0, 41, 0, 22, 0, 64, 0, 67, 0, 26, 0, 55, 0, 44, 0, 67, 0, 26, 0, 56,
  0, 18, 0, 41, 0, 22, 0, 64, 0, 26, 0, 35, 0, 56, 0, 17, 0, 65, 0, 67,
  0, 26, 0, 25, 0, 57, 0, 55, 0, 44, 0, 22, 0, 64, 0, 24, 0, 55, 0, 27,
  0, 65, 0, 26, 0, 25, 0, 56, 0, 29, 0, 23, 0, 65, 0, 2, 0]);
