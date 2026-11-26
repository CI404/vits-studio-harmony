# 无限长度分段合成 · 代码落地脚本（chunk 交付）
#
#   python apply_long_patch.py native <app dir> <out dir>   -> NativeVits.new.ets
#   python apply_long_patch.py index  <app dir> <out dir>   -> Index.new.ets
#
# 每个替换都断言「原样出现且只出现一次」，源码被别人改过就立刻报错，不会静默合并。
import os
import sys

# TextSplitter.ets 的唯一真源（工作区），apply 时复制进构建副本
TEXTSPLITTER_SRC = r'<PROJECT_ROOT>\harmony-ondevice\app\entry\src\main\ets\vits\TextSplitter.ets'

# =========================================================== NativeVits.ets
NATIVE_METHODS = r'''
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
    const mel = await this.runText2Mel(seg.ids, seg.dur, speed, lang);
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
'''

NATIVE_WRITEWAV_OLD = r'''  private writeWav(path: string, samples: Float32Array): void {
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
'''

NATIVE_WRITEWAV_NEW = r'''  /** 整段 WAV（单段路径/自检用；与分段路径共用同一套 WAV 头与 PCM 量化）。 */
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
'''

NATIVE_TYPES = r'''/** 段间静音（产品要求 150 ms）。 */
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

'''

# =============================================================== Index.ets
INDEX_IMPORT_OLD = """import {
  NativeVits, NativeTestResult, TierBenchRow, NativeModelSpec, BUILTIN_SPEC,
  NATIVE_THREADS, NATIVE_AFFINITY
} from '../vits/NativeVits';"""

INDEX_IMPORT_NEW = """import {
  NativeVits, NativeTestResult, TierBenchRow, NativeModelSpec, BUILTIN_SPEC,
  NATIVE_THREADS, NATIVE_AFFINITY, LongTask, LongProgress, LongResult, SpeechSegment, TIER_MARGIN
} from '../vits/NativeVits';
import {
  splitText, bisectChunk, phonemeBudget, describeSplit, SplitResult, MAX_SEG_FRAMES
} from '../vits/TextSplitter';"""

INDEX_CHARS_OLD = 'const MAX_CHARS: number = 500;'
INDEX_CHARS_NEW = ('/** 单次输入的字符上限：分段合成后不再受 512 token 限制，放开到 5000 字。 */\n'
                   'const MAX_CHARS: number = 5000;')

INDEX_FIELD_OLD = """  /** `<model>:<symbols>:<cleaner>:<lang>` -> verdict (see g2pGuard). */
  private guardCache: Map<string, G2pGuard> = new Map<string, G2pGuard>();"""
INDEX_FIELD_NEW = """  /** `<model>:<symbols>:<cleaner>:<lang>` -> verdict (see g2pGuard). */
  private guardCache: Map<string, G2pGuard> = new Map<string, G2pGuard>();
  /** 分段合成的取消令牌（长文合成时非 null） */
  private longTask: LongTask | null = null;"""

INDEX_STATE_OLD = '  @State g2pSymbols: number = 68; // Tong / cjke_cleaners2 table, refreshed after load'
INDEX_STATE_NEW = """  @State g2pSymbols: number = 68; // Tong / cjke_cleaners2 table, refreshed after load

  // ---- 分段合成（无限长度）：第 i/N 段 + 进度 + 取消 ----
  @State chunkTotal: number = 0;
  @State chunkIndex: number = 0;
  @State chunkDone: number = 0;
  @State chunkStage: string = '';
  @State chunkPct: number = 0;
  @State chunkSecs: number = 0;
  @State chunkCancel: boolean = false;"""

INDEX_DISAPPEAR_OLD = """  aboutToDisappear(): void {
    this.closeFd();"""
INDEX_DISAPPEAR_NEW = """  aboutToDisappear(): void {
    if (this.longTask !== null) {
      this.longTask.cancel();
    }
    this.closeFd();"""

INDEX_DOGEN_OLD = r'''    this.busy = true;
    try {
      const ctx = this.ctx();
      const sp = this.prepareSpeech(ctx, m, this.speed);
      if (sp === null) {
        const avail = m.languages.length > 0 ? m.languages.join('/') : '无';
        throw new Error(`该模型没有「${langName(this.lang)}」示范句（可用：${avail}）`);
      }
      this.native.activate(ctx, this.specOf(m));
      const r: NativeTestResult = await this.native.synthesize(ctx, sp.ids, sp.dur, this.speed,
        this.lang);
      this.renderSec = (r.t2mMs + r.m2wMs) / 1000;
      this.audioSec = r.seconds;
      this.lastWav = r.wavPath;
      this.playState = 'idle';
      this.pushHistory(m, sp);
      // engineering numbers only in 详情
      this.dlog(`text2mel ${r.t2mMs}ms mel2wav ${r.m2wMs}ms mel=${r.melFrames} ` +
        `tier=T${r.tierFrames} samples=${r.audioSamples} peak=${r.peak.toFixed(4)} rtf=${r.rtf.toFixed(3)}`);
      this.toast(`合成完成：${m.display}`);
      await this.playWav(r.wavPath);
    } catch (e) {
      const msg = this.errTxt(e);
      this.dlog(`合成失败: ${msg}`);
      this.toast(`生成失败：${msg}`, true);
    } finally {
      this.busy = false;
    }
  }'''

INDEX_DOGEN_NEW = r'''    this.busy = true;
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
  }'''

INDEX_BUTTON_OLD = "      Button(this.busy ? '生成中…' : '生成语音')"
INDEX_BUTTON_NEW = """      this.longProgress()

      Button(this.busy ? (this.chunkTotal > 1 ? `生成中 ${this.chunkIndex}/${this.chunkTotal}`
        : '生成中…') : '生成语音')"""

INDEX_BUILDER_OLD = """  @Builder
  playerCard() {"""
INDEX_BUILDER_NEW = r"""  /** 长文合成进度（第 i/N 段 + 进度条 + 取消），只在多段且忙碌时出现。 */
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
  playerCard() {"""


def read(p):
    with open(p, 'r', encoding='utf-8') as f:
        return f.read()


def write(p, s):
    d = os.path.dirname(p)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(p, 'w', encoding='utf-8', newline='\n') as f:
        f.write(s)


def sub_once(src, old, new, name):
    n = src.count(old)
    if n != 1:
        raise SystemExit(f'[patch] {name}: 期望出现 1 次，实际 {n} 次 —— 源码已变，需人工核对')
    return src.replace(old, new)


def patch_native(app):
    p = os.path.join(app, 'entry/src/main/ets/vits/NativeVits.ets')
    s = read(p)
    if 'synthesizeLong' in s:
        raise SystemExit('[patch] NativeVits.ets 已经打过补丁')
    s = sub_once(s, 'const TIER_MARGIN: number = 1.04;',
                 'export const TIER_MARGIN: number = 1.04;', 'export TIER_MARGIN')
    s = sub_once(s, 'export interface TierBenchRow {',
                 NATIVE_TYPES + 'export interface TierBenchRow {', 'insert types')
    s = sub_once(s, '  private writeWav(path: string, samples: Float32Array): void {',
                 NATIVE_METHODS.strip('\n') +
                 '\n\n  private writeWav(path: string, samples: Float32Array): void {',
                 'insert methods')
    s = sub_once(s, NATIVE_WRITEWAV_OLD, NATIVE_WRITEWAV_NEW, 'refactor writeWav')
    return s


def patch_index(app):
    p = os.path.join(app, 'entry/src/main/ets/pages/Index.ets')
    s = read(p)
    if 'synthesizeLong' in s:
        raise SystemExit('[patch] Index.ets 已经打过补丁')
    s = sub_once(s, INDEX_IMPORT_OLD, INDEX_IMPORT_NEW, 'imports')
    s = sub_once(s, INDEX_CHARS_OLD, INDEX_CHARS_NEW, 'MAX_CHARS')
    s = sub_once(s, INDEX_FIELD_OLD, INDEX_FIELD_NEW, 'longTask field')
    s = sub_once(s, INDEX_STATE_OLD, INDEX_STATE_NEW, 'chunk states')
    s = sub_once(s, INDEX_DISAPPEAR_OLD, INDEX_DISAPPEAR_NEW, 'aboutToDisappear')
    s = sub_once(s, INDEX_DOGEN_OLD, INDEX_DOGEN_NEW, 'doGenerate')
    s = sub_once(s, INDEX_BUTTON_OLD, INDEX_BUTTON_NEW, 'generate button')
    s = sub_once(s, INDEX_BUILDER_OLD, INDEX_BUILDER_NEW, 'longProgress builder')
    return s


def main():
    if len(sys.argv) < 3:
        raise SystemExit('usage: apply_long_patch.py <native|index|apply> <app dir> [out dir]')
    mode, app = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else ''
    if mode == 'native':
        write(os.path.join(out, 'NativeVits.new.ets'), patch_native(app))
        print('[patch] NativeVits.new.ets OK')
    elif mode == 'index':
        write(os.path.join(out, 'Index.new.ets'), patch_index(app))
        print('[patch] Index.new.ets OK')
    elif mode == 'apply':
        # 就地打补丁（NativeVits + Index）并把 TextSplitter.ets 放进 vits/
        npath = os.path.join(app, 'entry/src/main/ets/vits/NativeVits.ets')
        ipath = os.path.join(app, 'entry/src/main/ets/pages/Index.ets')
        tpath = os.path.join(app, 'entry/src/main/ets/vits/TextSplitter.ets')
        write(npath, patch_native(app))
        write(ipath, patch_index(app))
        src = TEXTSPLITTER_SRC
        if not os.path.exists(src):
            raise SystemExit(f'[patch] TextSplitter 源文件不存在: {src}')
        write(tpath, read(src))
        print('[patch] 已就地打补丁:', app)
    else:
        raise SystemExit(f'unknown mode {mode}')


if __name__ == '__main__':
    main()
