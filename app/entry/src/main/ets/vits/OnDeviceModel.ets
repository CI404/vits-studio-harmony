import { common } from '@kit.AbilityKit';
import { fileIo as fs } from '@kit.CoreFileKit';
import { zlib } from '@kit.BasicServicesKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { PRESET_IDS } from './VitsEngine';
import { DUR_JA, DUR_ZH } from './NativeVits';

const TAG: string = 'VitsOnDevice';
const BUILTIN_ID: string = 'Tong';
const SAMPLE_RATE: number = 22050;
/** text2mel static token axis, must match the exported graph. */
const T_TEXT: number = 512;

const TEXT_JA: string = 'こんにちは、今日はいい天気ですね。';
const TEXT_ZH: string = '指挥官，今天的天气真不错。';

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

/** demo utterance shipped inside a model package (the device has no G2P yet). */
export interface VitsPrompt {
  text: string;
  ids: number[];
  dur: number[];
}

/** One selectable model = one directory of `<filesDir>/models/<id>/`. */
export interface VitsModelInfo {
  id: string;
  display: string;
  /** '内置' = shipped in the HAP rawfile, '导入' = unzipped by the user. */
  source: string;
  builtin: boolean;
  /** `model.json: engine` — 'ort' = ONNX Runtime pack (§20), else 'mslite'. */
  engine: string;
  lang: string;
  languages: string[];
  outputSr: number;
  addBlank: boolean;
  /** mel2wav tiers actually present (sorted). */
  tiers: number[];
  dir: string;
  sid: number;
  /**
   * The model's own phoneme table (`model.json: symbols`).  §19 maps the G2P's
   * phonemes onto **this** table, so any classic-VITS inventory works as long as
   * its `cleaner` is one the device frontend knows (`Index.g2pGuard`).
   */
  symbols: string[];
  /** `model.json: cleaner` = config `text_cleaners[0]` ('' in pre-§19 packages). */
  cleaner: string;
  /**
   * Symbol-keyed duration tables the packer fitted on this very model
   * (`g2p_dur_zh.json` / `g2p_dur_ja.json`); '' = use the built-in Tong model.
   */
  g2pDurZh: string;
  g2pDurJa: string;
  prompts: Map<string, VitsPrompt>;
  /** required files that are missing -> the card shows 「缺文件」 */
  missing: string[];
  bytes: number;
  ok: boolean;
}

export interface ImportResult {
  id: string;
  display: string;
  dir: string;
  bytes: number;
  files: number;
  overlapped: boolean;
}

/** One progress tick of the import dialog: `stage` 0=读取 1=解压 2=校验. */
export interface ImportProgress {
  stage: number;
  text: string;
  percent: number;
}

/**
 * Cancellation + progress handle for `importModelZip`.
 * The UI owns one per import: it assigns `onProgress` and calls `cancel()`.
 */
export class ImportTask {
  cancelled: boolean = false;
  onProgress: ((p: ImportProgress) => void) | null = null;

  cancel(): void {
    this.cancelled = true;
  }
}

/** Thrown (as Error.message) when the user cancels; the UI just shows a toast. */
export const IMPORT_CANCELLED: string = '已取消导入';

export interface DeleteResult {
  id: string;
  files: number;
  bytes: number;
}

/** Human size for the model card / delete dialog (`197.0 MB`, `1.20 GB`). */
export function formatBytes(n: number): string {
  if (!Number.isFinite(n) || n <= 0) {
    return '0 B';
  }
  const mb = n / 1048576;
  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(2)} GB`;
  }
  if (mb >= 100) {
    return `${Math.round(mb)} MB`;
  }
  if (mb >= 1) {
    return `${mb.toFixed(1)} MB`;
  }
  return `${Math.max(1, Math.round(n / 1024))} KB`;
}

// --------------------------------------------------------------- json helpers

function strField(r: Record<string, Object>, k: string, d: string): string {
  const v = r[k];
  if (v === undefined || v === null) {
    return d;
  }
  return `${v}`;
}

function numField(r: Record<string, Object>, k: string, d: number): number {
  const v = r[k];
  if (v === undefined || v === null) {
    return d;
  }
  const n = typeof v === 'number' ? v as number : Number.parseFloat(`${v}`);
  return Number.isFinite(n) ? n : d;
}

function boolField(r: Record<string, Object>, k: string, d: boolean): boolean {
  const v = r[k];
  if (v === undefined || v === null) {
    return d;
  }
  return v as boolean === true;
}

function numArray(r: Record<string, Object>, k: string): number[] {
  const out: number[] = [];
  const v = r[k];
  if (v === undefined || v === null) {
    return out;
  }
  try {
    const arr = v as Array<Object>;
    for (let i = 0; i < arr.length; i++) {
      const e = arr[i];
      const n = typeof e === 'number' ? e as number : Number.parseFloat(`${e}`);
      if (Number.isFinite(n)) {
        out.push(n);
      }
    }
  } catch (e) {
    logE(`numArray(${k}) failed: ${errText(e)}`);
  }
  return out;
}

function strArray(r: Record<string, Object>, k: string): string[] {
  const out: string[] = [];
  const v = r[k];
  if (v === undefined || v === null) {
    return out;
  }
  try {
    const arr = v as Array<Object>;
    for (let i = 0; i < arr.length; i++) {
      out.push(`${arr[i]}`);
    }
  } catch (e) {
  }
  return out;
}

/** `[a-z0-9_-]`, so the id is safe as a directory name. */
export function sanitizeId(raw: string): string {
  let s = '';
  const lower = raw.toLowerCase();
  for (let i = 0; i < lower.length; i++) {
    const c = lower.charAt(i);
    const keep = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c === '_' || c === '-';
    s += keep ? c : '_';
  }
  while (s.startsWith('_')) {
    s = s.substring(1);
  }
  while (s.endsWith('_')) {
    s = s.substring(0, s.length - 1);
  }
  return s.length > 0 ? s : 'model';
}

// --------------------------------------------------------------- fs helpers

function mkdirp(dir: string): void {
  try {
    fs.mkdirSync(dir, true);
  } catch (e) {
    // exists
  }
}

function rmrf(path: string): void {
  try {
    if (!fs.accessSync(path)) {
      return;
    }
  } catch (e) {
    return;
  }
  try {
    const st = fs.statSync(path);
    if (st.isDirectory()) {
      const kids = fs.listFileSync(path);
      for (let i = 0; i < kids.length; i++) {
        rmrf(`${path}/${kids[i]}`);
      }
      fs.rmdirSync(path);
    } else {
      fs.unlinkSync(path);
    }
  } catch (e) {
    logE(`rmrf ${path} failed: ${errText(e)}`);
  }
}

function isDir(path: string): boolean {
  try {
    return fs.statSync(path).isDirectory();
  } catch (e) {
    return false;
  }
}

function fileSize(path: string): number {
  try {
    return fs.statSync(path).size;
  } catch (e) {
    return 0;
  }
}

/** Text of a small side-car file, '' when absent / unreadable. */
function readSideText(path: string): string {
  try {
    if (!fs.accessSync(path)) {
      return '';
    }
    return fs.readTextSync(path);
  } catch (e) {
    logE(`read ${path} failed: ${errText(e)}`);
    return '';
  }
}

// --------------------------------------------------------------- import plumbing

function report(task: ImportTask, stage: number, text: string, percent: number): void {
  const cb = task.onProgress;
  if (cb === null) {
    return;
  }
  let p = percent;
  if (p < 0) {
    p = 0;
  } else if (p > 100) {
    p = 100;
  }
  const info: ImportProgress = { stage: stage, text: text, percent: p };
  cb(info);
}

function checkCancel(task: ImportTask): void {
  if (task.cancelled) {
    throw new Error(IMPORT_CANCELLED);
  }
}

/** Bytes below `dir` (2 levels: `<stage>/*` and `<stage>/<id>/*`). */
function dirBytes(dir: string): number {
  let total = 0;
  let names: string[] = [];
  try {
    names = fs.listFileSync(dir);
  } catch (e) {
    return 0;
  }
  for (let i = 0; i < names.length; i++) {
    const p = `${dir}/${names[i]}`;
    if (isDir(p)) {
      let kids: string[] = [];
      try {
        kids = fs.listFileSync(p);
      } catch (e) {
        continue;
      }
      for (let k = 0; k < kids.length; k++) {
        total += fileSize(`${p}/${kids[k]}`);
      }
    } else {
      total += fileSize(p);
    }
  }
  return total;
}

/** Bytes actually usable: the picked URI is streamed into the app sandbox. */
function copyFromUri(uri: string, dst: string, task: ImportTask): number {
  let total = 0;
  try {
    total = fs.statSync(uri).size;
  } catch (e) {
    total = 0;
  }
  const src: fs.File = fs.openSync(uri, fs.OpenMode.READ_ONLY);
  let out: fs.File | null = null;
  try {
    out = fs.openSync(dst, fs.OpenMode.READ_WRITE | fs.OpenMode.CREATE | fs.OpenMode.TRUNC);
    const CHUNK = 8 * 1024 * 1024;
    const buf = new ArrayBuffer(CHUNK);
    let pos = 0;
    for (; ;) {
      checkCancel(task);
      const n = fs.readSync(src.fd, buf, { offset: pos, length: CHUNK });
      if (n <= 0) {
        break;
      }
      fs.writeSync(out.fd, buf, { length: n });
      pos += n;
      const pct = total > 0 ? 2 + 36 * (pos / total) : 20;
      const txt = total > 0
        ? `读取 ${formatBytes(pos)} / ${formatBytes(total)}`
        : `读取 ${formatBytes(pos)}`;
      report(task, 0, txt, pct);
    }
    logI(`[import] copied ${pos} bytes -> ${dst}`);
    return pos;
  } finally {
    fs.closeSync(src);
    if (out !== null) {
      fs.closeSync(out);
    }
  }
}

/**
 * `zlib.decompressFile` has no progress callback, so poll the staging directory
 * while it runs.  The expected size is estimated from the zip size (the `.ms`
 * payloads compress to ~85%), which is accurate enough for a progress bar.
 */
async function decompressWithProgress(zipPath: string, stage: string, zipBytes: number,
  task: ImportTask): Promise<void> {
  const expect = Math.max(1, Math.round(zipBytes * 1.18));
  report(task, 1, '解压中…', 42);
  const timer = setInterval(() => {
    if (task.cancelled) {
      return;
    }
    const n = dirBytes(stage);
    const pct = 42 + 40 * Math.min(0.97, n / expect);
    report(task, 1, `解压中 ${formatBytes(n)} / 约 ${formatBytes(expect)}`, pct);
  }, 400);
  try {
    await zlib.decompressFile(zipPath, stage);
  } finally {
    clearInterval(timer);
  }
}

// --------------------------------------------------------------- model meta

function tiersIn(dir: string): number[] {
  const tiers: number[] = [];
  // §20: an `--onnx-pack` package (engine=ort) has no `.ms` at all.  A dynamic
  // `mel2wav.onnx` means "no tiers" (empty array); static `mel2wav.t<N>.onnx`
  // tiers are collected exactly like their `.ms` counterparts.
  try {
    if (fs.accessSync(`${dir}/text2mel.onnx`)) {
      if (fs.accessSync(`${dir}/mel2wav.onnx`)) {
        return tiers;
      }
      const onnxNames = fs.listFileSync(dir);
      for (let i = 0; i < onnxNames.length; i++) {
        const n = onnxNames[i];
        if (!n.startsWith('mel2wav.t') || !n.endsWith('.onnx')) {
          continue;
        }
        const t = Number.parseInt(n.substring('mel2wav.t'.length, n.length - '.onnx'.length), 10);
        if (Number.isFinite(t) && t > 0) {
          tiers.push(t);
        }
      }
      tiers.sort((a: number, b: number) => a - b);
      return tiers;
    }
  } catch (e) {
    logE(`tiersIn(${dir}) onnx probe failed: ${errText(e)}`);
  }
  let names: string[] = [];
  try {
    names = fs.listFileSync(dir);
  } catch (e) {
    return tiers;
  }
  for (let i = 0; i < names.length; i++) {
    const n = names[i];
    if (!n.startsWith('mel2wav.t') || !n.endsWith('.ms')) {
      continue;
    }
    const mid = n.substring('mel2wav.t'.length, n.length - '.ms'.length);
    const t = Number.parseInt(mid, 10);
    if (Number.isFinite(t) && t > 0) {
      tiers.push(t);
    }
  }
  tiers.sort((a: number, b: number) => a - b);
  return tiers;
}

function requiredMissing(dir: string, tiers: number[]): string[] {
  const missing: string[] = [];
  if (!fs.accessSync(`${dir}/model.json`)) {
    missing.push('model.json');
  }
  // §20: split by package type — ONNX packs ship `text2mel.onnx` instead of
  // `text2mel.ms`, and `mel2wav.onnx` instead of `mel2wav.t*.ms`.
  let onnx = false;
  try {
    onnx = fs.accessSync(`${dir}/text2mel.onnx`);
  } catch (e) {
    onnx = false;
  }
  if (onnx) {
    if (!fs.accessSync(`${dir}/mel2wav.onnx`) && tiers.length === 0) {
      missing.push('mel2wav.onnx');
    }
  } else {
    if (!fs.accessSync(`${dir}/text2mel.ms`)) {
      missing.push('text2mel.ms');
    }
    if (tiers.length === 0) {
      missing.push('mel2wav.t*.ms');
    }
  }
  return missing;
}

function readPrompts(root: Record<string, Object>): Map<string, VitsPrompt> {
  const out = new Map<string, VitsPrompt>();
  const pr = root['prompts'];
  if (pr === undefined || pr === null) {
    return out;
  }
  let langs: string[] = [];
  try {
    const rec = pr as Record<string, Object>;
    langs = Object.keys(rec);
    for (let i = 0; i < langs.length; i++) {
      const lang = langs[i];
      const one = rec[lang] as Record<string, Object>;
      const ids = numArray(one, 'ids');
      const dur = numArray(one, 'dur');
      if (ids.length === 0) {
        continue;
      }
      out.set(lang, { text: strField(one, 'text', ''), ids: ids, dur: dur });
    }
  } catch (e) {
    logE(`readPrompts failed: ${errText(e)}`);
  }
  return out;
}

/** Parse `<dir>/model.json` plus the filesystem, into a card model. */
function loadModelDir(dir: string): VitsModelInfo | null {
  const metaPath = `${dir}/model.json`;
  if (!fs.accessSync(metaPath)) {
    return null;
  }
  let root: Record<string, Object> = {};
  try {
    root = JSON.parse(fs.readTextSync(metaPath)) as Record<string, Object>;
  } catch (e) {
    logE(`parse ${metaPath} failed: ${errText(e)}`);
    return null;
  }
  const dirName = dir.substring(dir.lastIndexOf('/') + 1);
  const id = sanitizeId(strField(root, 'id', dirName));
  const tiers = tiersIn(dir);
  const symbols = strArray(root, 'symbols');
  const cleaner = strField(root, 'cleaner', '');
  const g2pDurZh = readSideText(`${dir}/g2p_dur_zh.json`);
  const g2pDurJa = readSideText(`${dir}/g2p_dur_ja.json`);
  const prompts = readPrompts(root);
  const langs: string[] = [];
  prompts.forEach((_v: VitsPrompt, k: string) => {
    langs.push(k);
  });
  const missing = requiredMissing(dir, tiers);
  let bytes = 0;
  try {
    const names = fs.listFileSync(dir);
    for (let i = 0; i < names.length; i++) {
      bytes += fileSize(`${dir}/${names[i]}`);
    }
  } catch (e) {
  }
  const m: VitsModelInfo = {
    id: id,
    display: strField(root, 'display', strField(root, 'speaker', id)),
    source: '导入',
    builtin: false,
    engine: strField(root, 'engine', 'mslite'),
    lang: strField(root, 'language', langs.length > 0 ? langs[0] : 'ja'),
    languages: langs,
    outputSr: numField(root, 'output_sr', SAMPLE_RATE),
    addBlank: boolField(root, 'add_blank', true),
    tiers: tiers,
    dir: dir,
    sid: numField(root, 'sid', 0),
    symbols: symbols,
    cleaner: cleaner,
    g2pDurZh: g2pDurZh,
    g2pDurJa: g2pDurJa,
    prompts: prompts,
    missing: missing,
    bytes: bytes,
    ok: missing.length === 0 && prompts.size > 0
  };
  logI(`[model] ${id} dir=${dir} engine=${m.engine} tiers=${JSON.stringify(tiers)} sr=${m.outputSr} ` +
    `symbols=${symbols.length} cleaner=${cleaner.length > 0 ? cleaner : '(未标注)'} ` +
    `g2p_dur=${g2pDurZh.length > 0 ? 'zh' : ''}${g2pDurJa.length > 0 ? 'ja' : ''} ` +
    `prompts=${JSON.stringify(langs)} missing=${JSON.stringify(missing)} bytes=${bytes}`);
  return m;
}

// --------------------------------------------------------------- public API

/** The model shipped inside the HAP (rawfile); always present. */
export function builtinModel(): VitsModelInfo {
  const prompts = new Map<string, VitsPrompt>();
  const ja = PRESET_IDS.get('tong_ja');
  const zh = PRESET_IDS.get('tong_zh');
  if (ja !== undefined) {
    prompts.set('ja', { text: TEXT_JA, ids: ja, dur: DUR_JA });
  }
  if (zh !== undefined) {
    prompts.set('zh', { text: TEXT_ZH, ids: zh, dur: DUR_ZH });
  }
  const m: VitsModelInfo = {
    id: BUILTIN_ID,
    display: 'Tong · 内置',
    source: '内置',
    builtin: true,
    engine: 'mslite',
    lang: 'ja',
    languages: ['ja', 'zh'],
    outputSr: SAMPLE_RATE,
    addBlank: true,
    tiers: [128, 256, 512, 1024],
    dir: '',
    sid: 0,
    symbols: [],
    cleaner: 'cjke_cleaners2',
    g2pDurZh: '',
    g2pDurJa: '',
    prompts: prompts,
    missing: [],
    bytes: 0,
    ok: true
  };
  return m;
}

export function modelsDir(ctx: common.UIAbilityContext): string {
  return `${ctx.filesDir}/models`;
}

/** Scan `<filesDir>/models/*` for imported packages (builtin is added by the caller). */
export function scanImported(ctx: common.UIAbilityContext): VitsModelInfo[] {
  const root = modelsDir(ctx);
  mkdirp(root);
  const out: VitsModelInfo[] = [];
  let names: string[] = [];
  try {
    names = fs.listFileSync(root);
  } catch (e) {
    logE(`list ${root} failed: ${errText(e)}`);
    return out;
  }
  for (let i = 0; i < names.length; i++) {
    const dir = `${root}/${names[i]}`;
    if (!isDir(dir)) {
      continue;
    }
    const m = loadModelDir(dir);
    if (m !== null) {
      out.push(m);
    } else {
      logI(`[model] ${names[i]}: 没有 model.json，忽略`);
    }
  }
  logI(`[models] dir=${root} imported=${out.length} scanned=${names.length}`);
  return out;
}

function findModelDir(stage: string): string {
  if (fs.accessSync(`${stage}/model.json`)) {
    return stage;
  }
  let names: string[] = [];
  try {
    names = fs.listFileSync(stage);
  } catch (e) {
    return '';
  }
  for (let i = 0; i < names.length; i++) {
    const dir = `${stage}/${names[i]}`;
    if (isDir(dir) && fs.accessSync(`${dir}/model.json`)) {
      return dir;
    }
  }
  // one more level (zip of a folder of a folder)
  for (let i = 0; i < names.length; i++) {
    const dir = `${stage}/${names[i]}`;
    if (!isDir(dir)) {
      continue;
    }
    let kids: string[] = [];
    try {
      kids = fs.listFileSync(dir);
    } catch (e) {
      continue;
    }
    for (let k = 0; k < kids.length; k++) {
      const sub = `${dir}/${kids[k]}`;
      if (isDir(sub) && fs.accessSync(`${sub}/model.json`)) {
        return sub;
      }
    }
  }
  return '';
}

/**
 * Unzip a picked `<id>.zip` into the app sandbox.
 *
 * hdc cannot write into `filesDir` (SELinux / uid), so the only path in is the
 * system file picker: the user picks a file, the app copies it and unpacks it
 * itself.  Everything is validated before anything lands under `models/`.
 */
export async function importModelZip(ctx: common.UIAbilityContext, uri: string,
  task?: ImportTask): Promise<ImportResult> {
  const t: ImportTask = task === undefined ? new ImportTask() : task;
  const base = `${ctx.filesDir}/import`;
  const stage = `${base}/stage`;
  const zipPath = `${base}/incoming.zip`;
  mkdirp(base);
  rmrf(stage);
  mkdirp(stage);

  let bytes = 0;
  try {
    checkCancel(t);
    bytes = copyFromUri(uri, zipPath, t);
    if (bytes <= 0) {
      throw new Error('选择的文件是空的');
    }
    checkCancel(t);
    logI(`[import] unzip ${bytes} bytes -> ${stage}`);
    await decompressWithProgress(zipPath, stage, bytes, t);
    checkCancel(t);
    fs.unlinkSync(zipPath);
  } catch (e) {
    // cancel / failure: never leave a half-unpacked package behind
    rmrf(stage);
    try {
      if (fs.accessSync(zipPath)) {
        fs.unlinkSync(zipPath);
      }
    } catch (ignored) {
    }
    throw new Error(errText(e));
  }
  try {
    fs.unlinkSync(zipPath);
  } catch (e) {
  }

  report(t, 2, '校验文件…', 86);
  const found = findModelDir(stage);
  if (found.length === 0) {
    rmrf(stage);
    throw new Error('包里没有 model.json（不是端上模型包）');
  }
  const tiers = tiersIn(found);
  const missing = requiredMissing(found, tiers);
  if (missing.length > 0) {
    rmrf(stage);
    throw new Error(`缺少必需文件：${missing.join('、')}`);
  }

  let root: Record<string, Object> = {};
  try {
    root = JSON.parse(fs.readTextSync(`${found}/model.json`)) as Record<string, Object>;
  } catch (e) {
    throw new Error(`model.json 不是合法 JSON：${errText(e)}`);
  }
  const fallback = found.substring(found.lastIndexOf('/') + 1);
  const id = sanitizeId(strField(root, 'id', fallback));
  const display = strField(root, 'display', strField(root, 'speaker', id));
  checkCancel(t);

  report(t, 2, '写入模型库…', 94);
  const rootModels = modelsDir(ctx);
  mkdirp(rootModels);
  const dst = `${rootModels}/${id}`;
  const overlapped = fs.accessSync(dst);
  if (overlapped) {
    logI(`[import] ${id} 已存在，覆盖安装`);
    rmrf(dst);
  }
  try {
    fs.renameSync(found, dst);
  } catch (e) {
    // different mount / rename refused -> copy the tree
    logI(`[import] rename failed (${errText(e)}), copying tree`);
    mkdirp(dst);
    const names = fs.listFileSync(found);
    for (let i = 0; i < names.length; i++) {
      fs.copyFileSync(`${found}/${names[i]}`, `${dst}/${names[i]}`);
    }
    rmrf(found);
  }
  let total = 0;
  let files = 0;
  const names = fs.listFileSync(dst);
  for (let i = 0; i < names.length; i++) {
    total += fileSize(`${dst}/${names[i]}`);
    files += 1;
  }
  report(t, 2, '完成', 100);
  logI(`[import] OK id=${id} display=${display} -> ${dst} files=${files} bytes=${total} ` +
    `tiers=${JSON.stringify(tiers)} overlapped=${overlapped}`);
  const res: ImportResult = {
    id: id,
    display: display,
    dir: dst,
    bytes: total,
    files: files,
    overlapped: overlapped
  };
  return res;
}

/**
 * Delete one imported package (`<filesDir>/models/<id>/`).
 *
 * The built-in model lives in the HAP rawfile and cannot be removed.  Callers
 * must release the native graphs first when the model is the active one
 * (`NativeVits.activate(BUILTIN_SPEC)` destroys the MindSpore Lite models),
 * otherwise the `.ms` files may still be mapped and unlink can fail.
 *
 * Errors are thrown with a readable message so the UI can show them verbatim.
 */
export function deleteModel(ctx: common.UIAbilityContext, m: VitsModelInfo): DeleteResult {
  if (m.builtin) {
    throw new Error('内置模型不能删除');
  }
  const root = modelsDir(ctx);
  const dir = m.dir.length > 0 ? m.dir : `${root}/${m.id}`;
  if (dir.indexOf(`${root}/`) !== 0) {
    throw new Error(`模型目录不在沙箱内：${dir}`);
  }
  if (!isDir(dir)) {
    // already gone: treat as success so the list can refresh
    return { id: m.id, files: 0, bytes: 0 };
  }
  let names: string[] = [];
  try {
    names = fs.listFileSync(dir);
  } catch (e) {
    throw new Error(`读取模型目录失败：${errText(e)}`);
  }
  let bytes = 0;
  let files = 0;
  for (let i = 0; i < names.length; i++) {
    const p = `${dir}/${names[i]}`;
    if (isDir(p)) {
      let kids: string[] = [];
      try {
        kids = fs.listFileSync(p);
      } catch (e) {
        continue;
      }
      for (let k = 0; k < kids.length; k++) {
        bytes += fileSize(`${p}/${kids[k]}`);
        files += 1;
      }
    } else {
      bytes += fileSize(p);
      files += 1;
    }
  }
  try {
    for (let i = 0; i < names.length; i++) {
      const p = `${dir}/${names[i]}`;
      if (isDir(p)) {
        const kids = fs.listFileSync(p);
        for (let k = 0; k < kids.length; k++) {
          fs.unlinkSync(`${p}/${kids[k]}`);
        }
        fs.rmdirSync(p);
      } else {
        fs.unlinkSync(p);
      }
    }
    fs.rmdirSync(dir);
  } catch (e) {
    const msg = errText(e);
    logE(`[delete] ${m.id} failed: ${msg}`);
    throw new Error(`删除失败：${msg}（文件可能仍被推理栈占用，请重启 App 后再试）`);
  }
  logI(`[delete] OK id=${m.id} files=${files} bytes=${bytes} dir=${dir}`);
  return { id: m.id, files: files, bytes: bytes };
}

/** Pad a prompt's per-token durations to the graph's fixed token axis. */
export function packDur(p: VitsPrompt): Float32Array {
  const out = new Float32Array(T_TEXT);
  const n = Math.min(p.dur.length, T_TEXT);
  for (let i = 0; i < n; i++) {
    out[i] = p.dur[i];
  }
  return out;
}

export function promptFor(m: VitsModelInfo, lang: string): VitsPrompt | null {
  const p = m.prompts.get(lang);
  if (p !== undefined) {
    return p;
  }
  const d = m.prompts.get(m.lang);
  if (d !== undefined) {
    return d;
  }
  let first: VitsPrompt | null = null;
  m.prompts.forEach((v: VitsPrompt) => {
    if (first === null) {
      first = v;
    }
  });
  return first;
}
