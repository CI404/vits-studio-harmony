// 分段拼接的 WAV 写入逻辑离线验证（与 NativeVits.ets 里同一套算法，逐字节对比）
//
//   node wav_stream_check.mjs <out dir>
//
// 验证三件事：
//   A. 流式写（占位头 → 逐段 append 静音+PCM → 回填长度）与「一次性写整段」**逐字节相同**；
//   B. 1 段时**没有**静音前缀（与旧单段 writeWav 完全等价）；
//   C. 段间静音正好 3308 样本（150 ms @ 22050）。
import fs from 'node:fs';
import path from 'node:path';

const SR = 22050;
const SIL = Math.round(SR * 150 / 1000); // 3308
const outDir = process.argv[2] || '.';
fs.mkdirSync(outDir, { recursive: true });

function wavHeader(dataBytes) {
  const buf = new ArrayBuffer(44);
  const dv = new DataView(buf);
  const putStr = (off, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); };
  putStr(0, 'RIFF');
  dv.setUint32(4, 36 + dataBytes, true);
  putStr(8, 'WAVE');
  putStr(12, 'fmt ');
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, SR, true);
  dv.setUint32(28, SR * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  putStr(36, 'data');
  dv.setUint32(40, dataBytes, true);
  return Buffer.from(buf);
}

function pcm16(samples) {
  const buf = new ArrayBuffer(samples.length * 2);
  const out = new Int16Array(buf);
  for (let i = 0; i < samples.length; i++) {
    let s = samples[i];
    if (s > 1) s = 1; else if (s < -1) s = -1;
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return Buffer.from(buf);
}

/** 旧路径：一次性把整段样本写成 WAV。 */
function writeOneShot(p, samples) {
  const pcm = pcm16(samples);
  fs.writeFileSync(p, Buffer.concat([wavHeader(pcm.length), pcm]));
}

/** 新路径：流式（占位头 → 逐段 append 静音+本段 → 回填长度）。 */
function writeStreaming(p, segs) {
  const fd = fs.openSync(p, 'w');
  let pos = 44;
  fs.writeSync(fd, wavHeader(0), 0, 44, 0);
  let samples = 0;
  const silence = Buffer.alloc(SIL * 2);
  for (const a of segs) {
    if (samples > 0) {
      fs.writeSync(fd, silence, 0, silence.length, pos);
      pos += silence.length;
      samples += SIL;
    }
    const pcm = pcm16(a);
    fs.writeSync(fd, pcm, 0, pcm.length, pos);
    pos += pcm.length;
    samples += a.length;
  }
  fs.writeSync(fd, wavHeader(samples * 2), 0, 44, 0);
  fs.closeSync(fd);
  return samples;
}

function rnd(n, seed) {
  const a = new Float32Array(n);
  let s = seed;
  for (let i = 0; i < n; i++) {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    a[i] = (s / 0x7fffffff) * 2.4 - 1.2; // 故意越界，验证 clamp
  }
  return a;
}

let pass = 0;
let fail = 0;
function ok(cond, name, extra) {
  if (cond) { pass++; console.log(`  PASS ${name}`); }
  else { fail++; console.log(`  FAIL ${name}${extra ? ' :: ' + extra : ''}`); }
}

// A. 多段（3 段）拼接 vs 一次性写
const segs = [rnd(51200, 1), rnd(40000, 2), rnd(30000, 3)];
const joined = Float32Array.from([
  ...segs[0], ...new Float32Array(SIL), ...segs[1], ...new Float32Array(SIL), ...segs[2],
]);
writeOneShot(path.join(outDir, 'stream_oneshot.wav'), joined);
const nSamples = writeStreaming(path.join(outDir, 'stream_chunked.wav'), segs);
const a = fs.readFileSync(path.join(outDir, 'stream_oneshot.wav'));
const b = fs.readFileSync(path.join(outDir, 'stream_chunked.wav'));
let diff = 0;
for (let i = 0; i < Math.min(a.length, b.length); i++) if (a[i] !== b[i]) diff++;
console.log(`A. 3 段拼接：oneshot=${a.length} B, chunked=${b.length} B, 差异字节=${diff}`);
ok(a.length === b.length && diff === 0, 'A1 流式拼接与一次性写逐字节相同');
ok(nSamples === joined.length, 'A2 样本数一致', `${nSamples} vs ${joined.length}`);
ok(b.length === 44 + nSamples * 2, 'A3 文件长度 = 44 + 样本×2');
const dv = new DataView(b.buffer, b.byteOffset, b.length);
ok(b.toString('ascii', 0, 4) === 'RIFF' && b.toString('ascii', 8, 12) === 'WAVE', 'A4 RIFF/WAVE 头');
ok(dv.getUint32(4, true) === b.length - 8, 'A5 RIFF size = 文件长 - 8');
ok(dv.getUint32(40, true) === b.length - 44, 'A6 data size = 文件长 - 44');
ok(dv.getUint16(22, true) === 1 && dv.getUint32(24, true) === SR && dv.getUint16(34, true) === 16,
  'A7 单声道 / 22050 / 16 bit');

// B. 1 段：不能有静音
writeOneShot(path.join(outDir, 'stream_oneshot_1.wav'), segs[0]);
writeStreaming(path.join(outDir, 'stream_chunked_1.wav'), [segs[0]]);
const c = fs.readFileSync(path.join(outDir, 'stream_oneshot_1.wav'));
const d = fs.readFileSync(path.join(outDir, 'stream_chunked_1.wav'));
let diff2 = 0;
for (let i = 0; i < Math.min(c.length, d.length); i++) if (c[i] !== d[i]) diff2++;
ok(c.length === d.length && diff2 === 0, 'B1 单段：流式与旧 writeWav 逐字节相同（无静音前缀）');
ok(d.length === 44 + segs[0].length * 2, 'B2 单段文件长度 = 44 + 样本×2');

// C. 静音块位置/长度
const seg1Bytes = 44 + segs[0].length * 2;
let zeros = 0;
for (let i = seg1Bytes; i < seg1Bytes + SIL * 2; i++) if (b[i] === 0) zeros++;
ok(zeros === SIL * 2, `C1 段间静音 ${SIL} 样本（${(SIL / SR * 1000).toFixed(1)} ms）全零`, `${zeros}/${SIL * 2}`);

console.log(`\n结果：${pass} 通过 / ${fail} 失败`);
process.exit(fail > 0 ? 1 : 0);
