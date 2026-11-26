r"""一键把「经典 VITS 模型」打包成鸿蒙端可导入的 zip。

端上（`com.vitsstudio.ondvice`）跑的是**经典 VITS v1（22.05 kHz）**：
text2mel + mel2wav 两张前馈图 → MindSpore Lite `.ms`。它需要的东西比桌面推理多一层：

  1. text2mel 必须**静态 shape**：`x[1,512]`、`x_lengths[1]`、`length_scale[]`、
     `dur[1,512]`；随机时长预测器（spline / NonZero / GatherND）端上跑不了，
     所以逐 token 时长由 PC 侧用真模型 `dp(..., noise_scale=0)` 算好，端上当输入喂进去。
  2. mel2wav 必须按档位固定 T_MEL：128 / 256 / 512 / 1024，运行时按帧数挑最小可用档。
  3. 端上没有 G2P，所以包里要带**示范句的音素 id 序列 + 时长**（`model.json` 的
     `prompts`，以及 `dur_ja.json` / `dur_zh.json` 兜底）。
  4. §19：端上 G2P 现在用**模型自己的符号表**映射音素，所以 `model.json` 里要写
     `cleaner`（= config 的 `text_cleaners[0]`，端上据此选 IPA / 罗马字前端），
     并用该模型自己的 teacher 时长拟合一张**按符号索引**的时长表
     `g2p_dur_zh.json` / `g2p_dur_ja.json`（任意文本都能用）。

产物（`<out>/<id>.zip` 解压即 `filesDir/models/<id>/`）：

    <id>/
      text2mel.ms          # 静态图，输入 x/x_lengths/length_scale/dur
      mel2wav.t128.ms      # 四档（可用 --tiers 裁剪）
      mel2wav.t256.ms
      mel2wav.t512.ms
      mel2wav.t1024.ms
      model.json           # id/speaker/language/output_sr/add_blank/profile/symbols/cleaner/prompts
      g2p_dur_zh.json      # §19 端上 G2P 时长表（按音素符号索引）
      g2p_dur_ja.json
      dur_ja.json          # 可选：示范句逐 token 时长
      dur_zh.json
      README.txt           # 人看的说明

支持的输入
----------
  A. registry 里的模型名          --model xya
  B. 经典 VITS 模型目录           --dir "D:\...\inference - xya"
     （自动找 config：config.json / finetune_speaker.json / moegoe_config.json；
       自动找权重：G_*.pth / *.pth，跳过 D_*.pth）
  C. 已导出的 ONNX 目录           --onnx <dir>   （text2mel.onnx + mel2wav.onnx，
     其中 text2mel 必须是本项目导出的「dur 作为输入」版本；speaker 等由 --meta 给）

用法
----
    $py = '<PROJECT_ROOT>\vits-upgrade\.venv\Scripts\python.exe'

    # 打 xya（四档全出）
    & $py tools\make_ondevice_model.py build --model xya --id xya --speaker "xya 星野爱"

    # 只出 128/256 两档（包更小，中文短句够用）
    & $py tools\make_ondevice_model.py build --model Tong --id tong --tiers 128,256

    # §20：ONNX 包（端上用 ONNX Runtime，不做 .ms 转换；mel2wav 动态轴不分档）
    & $py tools\make_ondevice_model.py build --model Tong --id tong_ort --onnx-pack
    & $py tools\make_ondevice_model.py build --onnx "D:\...\onnx目录" --onnx-pack --id xya_ort

    # 检查一个包
    & $py tools\make_ondevice_model.py inspect <BUILD_DIR>\out\packs\xya.zip

注意
----
* converter_lite 2.5.0 对**非 ASCII 路径**不友好，工作目录默认放在
  `<BUILD_DIR>\out\packs\<id>\_work`（可用 --work 改）。
* 不要给 text2mel 加 `--infer=true`：本机环境会在 `/encoder/attn_layers.0/Where`
  报 `NNACL where op failed ret 137`（见 HANDOFF §14.7.5），不加也能用。
* `--tiers` 里如果缺某一档，App 会把句子落到**存在的最大档**；档太小会截断音频。
* `--onnx-pack` 跳过 converter_lite / `--tiers`：包里是 `text2mel.onnx` +
  `mel2wav.onnx`（动态 T_mel）或静态 `mel2wav.t<N>.onnx`，`model.json` 写
  `engine:"ort"`。ONNX 体积比 fp16 `.ms` 大（约 2×），但省掉 PC 转换、支持任意长度。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

# --------------------------------------------------------------------- console
try:  # Windows 控制台默认 GBK，音素串里有 IPA 会直接炸
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

HERE = Path(__file__).resolve().parent
VITS_ROOT = Path(os.environ.get("VITS_ROOT", r"<PROJECT_ROOT>\vits-upgrade"))
sys.path.insert(0, str(VITS_ROOT))
sys.path.insert(0, str(HERE))

from vits import commons  # noqa: E402

DEFAULT_CONVERTER = Path(r"<BUILD_DIR>\tools\mslite\converter-2.5.0")
DEFAULT_OUT = Path(r"<BUILD_DIR>\out\packs")
DEFAULT_REGISTRY = VITS_ROOT / "registry.json"

T_TEXT = 512      # text2mel token axis (must match app T_TEXT)
T_MEL = 1024      # text2mel output frame axis (app packZ assumes 1024 source stride)
TIERS = [128, 256, 512, 1024]
SAMPLE_RATE = 22050
HOP = 256

PACK_FORMAT = "vits-ondevice/1"

CONFIG_NAMES = ["config.json", "finetune_speaker.json", "moegoe_config.json"]
CKPT_GLOBS = ["G_*.pth", "G*.pth", "*_e*_s*.pth", "*.pth"]

#: §19: punctuation symbols of text/symbols.py — the duration model tags blanks by
#: their punctuation context, so the fitter must know which symbols count.
PUNCT_CHARS = ",.!?-\u2026~"
#: prosody marks the device cannot predict (no accent model) -> dropped from the
#: Japanese fit so the durations match the id sequence the phone really feeds to
#: text2mel.  **Chinese is different**: `→ ↑ ↓` there are the four TONES produced
#: by bopomofo_to_romaji/ipa, and the word spaces come from jieba — the device
#: emits both, so they must stay in the fit.
DEVICE_DROP = ("\u2191", "\u2193", " ")
#: sentence corpora for the duration fit (see tools/g2p_make_dur_corpus.py)
DUR_CORPUS = HERE / "g2p_dur_corpus.json"

# demo sentences (端上没有 G2P，包里必须自带一句可念的)
DEMO_TEXT = {
    "ja": ["こんにちは、今日はいい天気ですね。", "みんな、準備はいいか？"],
    "zh": ["指挥官，今天的天气真不错。", "这是一段语音合成测试文本。"],
}


def log(msg: str) -> None:
    print(msg, flush=True)


def die(msg: str) -> "NoReturn":  # type: ignore[valid-type]
    print(f"[error] {msg}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def slug(name: str) -> str:
    """Directory-safe id (the app uses it as `filesDir/models/<id>/`)."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_").lower()
    return s or "model"


# --------------------------------------------------------------------- sources

class Source:
    """What the pack is built from."""

    def __init__(self, kind: str):
        self.kind = kind           # "torch" | "onnx"
        self.config: Path | None = None
        self.checkpoint: Path | None = None
        self.t2m_onnx: Path | None = None
        self.m2w_onnx: Path | None = None
        #: `--onnx` dir with static `mel2wav.t<N>.onnx` instead of one dynamic graph
        self.m2w_tiers: dict[int, Path] = {}
        self.model = None          # VitsModel when kind == "torch"
        self.symbols: list[str] = []
        #: config `text_cleaners[0]` — the device picks its frontend from this (§19)
        self.cleaner: str = ""
        self.n_speakers = 1
        self.speakers: dict[str, int] = {}
        self.sample_rate = SAMPLE_RATE
        self.hop = HOP
        self.add_blank = True
        self.note = ""


def _pick_config(d: Path) -> Path:
    for n in CONFIG_NAMES:
        p = d / n
        if p.is_file():
            return p
    cands = sorted(p for p in d.glob("*.json")
                   if "config" in p.name.lower() or "finetune" in p.name.lower())
    if cands:
        return cands[0]
    die(f"{d} 下找不到 config（找过 {CONFIG_NAMES}）")


def _pick_checkpoint(d: Path) -> Path:
    cands: list[Path] = []
    for pat in CKPT_GLOBS:
        for p in sorted(d.glob(pat)):
            if p.name.startswith("D_"):
                continue
            if p not in cands:
                cands.append(p)
        if cands:
            break
    if not cands:
        die(f"{d} 下找不到 G_*.pth 之类的生成器权重")
    if len(cands) > 1:
        log(f"[warn] 目录里有 {len(cands)} 个候选权重，用第一个：{cands[0].name}")
        log(f"       其它：{[p.name for p in cands[1:]]}")
    return cands[0]


def load_source(args) -> Source:
    if args.model:
        from vits.loader import ModelRegistry  # noqa: E402
        reg = ModelRegistry(args.registry)
        src = Source("torch")
        src.model = reg.load(args.model, device="cpu", verbose=False)
        e = reg._entry(args.model)
        src.config = Path(reg._abs(e["config"]))
        src.checkpoint = Path(reg._abs(e["checkpoint"]))
        src.symbols = list(src.model.spec.symbols)
        src.n_speakers = int(src.model.spec.n_speakers)
        src.speakers = dict(src.model.spec.speakers)
        src.sample_rate = int(src.model.spec.sample_rate)
        src.hop = int(src.model.spec.hop_length)
        src.add_blank = bool(src.model.config.get("data", {}).get("add_blank", False))
        src.cleaner = (list(src.model.spec.cleaners) or [""])[0]
        src.note = f"registry:{args.model}"
        return src

    if args.dir:
        d = Path(args.dir).expanduser().resolve()
        if not d.is_dir():
            die(f"--dir 不是目录：{d}")
        cfg = Path(args.config) if args.config else _pick_config(d)
        ckpt = Path(args.ckpt) if args.ckpt else _pick_checkpoint(d)
        from vits.loader import VitsModel  # noqa: E402
        log(f"[src] config={cfg.name} checkpoint={ckpt.name} ({ckpt.stat().st_size / 1e6:.0f} MB)")
        model = VitsModel(args.id or d.name, str(cfg), str(ckpt), device="cpu",
                          symbols="auto", verbose=False)
        src = Source("torch")
        src.model = model
        src.config = cfg
        src.checkpoint = ckpt
        src.symbols = list(model.spec.symbols)
        src.n_speakers = int(model.spec.n_speakers)
        src.speakers = dict(model.spec.speakers)
        src.sample_rate = int(model.spec.sample_rate)
        src.hop = int(model.spec.hop_length)
        src.add_blank = bool(model.config.get("data", {}).get("add_blank", False))
        src.cleaner = (list(model.spec.cleaners) or [""])[0]
        src.note = f"dir:{d.name}"
        return src

    if args.onnx:
        d = Path(args.onnx).expanduser().resolve()
        if not d.is_dir():
            die(f"--onnx 不是目录：{d}")
        t2m = d / "text2mel.onnx"
        m2w = d / "mel2wav.onnx"
        if not t2m.is_file():
            die(f"{d} 下没有 text2mel.onnx")
        # §20: an ONNX pack may ship one dynamic mel graph *or* static tiers
        m2w_tiers: dict[int, Path] = {}
        for p in sorted(d.glob("mel2wav.t*.onnx")):
            mid = p.name[len("mel2wav.t"):-len(".onnx")]
            if mid.isdigit():
                m2w_tiers[int(mid)] = p
        if not m2w.is_file() and not m2w_tiers:
            die(f"{d} 下没有 mel2wav.onnx / mel2wav.t<N>.onnx")
        src = Source("onnx")
        src.t2m_onnx = t2m
        src.m2w_onnx = m2w if m2w.is_file() else None
        src.m2w_tiers = m2w_tiers
        meta = {}
        if args.meta:
            meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
        else:
            for n in ("model.json", "meta.json"):
                p = d / n
                if p.is_file():
                    meta = json.loads(p.read_text(encoding="utf-8"))
                    break
        src.symbols = list(meta.get("symbols") or [])
        src.cleaner = str(meta.get("cleaner") or "")
        src.speakers = dict(meta.get("speakers") or {})
        src.n_speakers = int(meta.get("n_speakers") or max(1, len(src.speakers)))
        src.sample_rate = int(meta.get("output_sr") or SAMPLE_RATE)
        src.hop = int(meta.get("hop") or HOP)
        src.add_blank = bool(meta.get("add_blank", True))
        #: per-language duration tables may sit next to the graphs (the zip pack
        #: writes them as g2p_dur_<lang>.json; model.json only lists the langs)
        src.g2p_dur = {}
        for lang in ("zh", "ja"):
            gp = d / f"g2p_dur_{lang}.json"
            if gp.is_file():
                try:
                    src.g2p_dur[lang] = json.loads(gp.read_text(encoding="utf-8"))
                except Exception as e:  # noqa: BLE001
                    log(f"[warn] {gp.name} 读不出来：{e}")
        src.note = f"onnx:{d.name}"
        src.meta = meta
        return src

    die("要给输入：--model <registry 名> / --dir <经典 VITS 目录> / --onnx <ONNX 目录>")


# --------------------------------------------------------------------- export

def _import_exporter():
    """Reuse the proven static-graph rewriter from export_text2mel_static.py."""
    import importlib
    for path in (HERE, Path(r"<BUILD_DIR>\tools")):
        if (path / "export_text2mel_static.py").is_file():
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
            return importlib.import_module("export_text2mel_static")
    die("找不到 export_text2mel_static.py（应在 tools/ 下）")


class Mel2Wav(torch.nn.Module):
    """flow 反变换 + HiFi-GAN 解码器（与 vits-upgrade/export_onnx.py 的 Mel2Wav 等价）。"""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, z_p, y_mask, sid):
        g = self.net.emb_g(sid).unsqueeze(-1)
        z = self.net.flow(z_p, y_mask, g=g, reverse=True)
        return self.net.dec(z * y_mask, g=g)


@torch.no_grad()
def teacher_durations(net, ids: list[int], sid: int = 0) -> np.ndarray:
    """`ceil(exp(logw))` with noise 0 — the model's own deterministic pacing."""
    x = torch.LongTensor([ids])
    L = len(ids)
    x_mask = torch.ones(1, 1, L)
    h = torch.transpose(net.enc_p.emb(x) * math.sqrt(net.enc_p.hidden_channels), 1, -1)
    h = net.enc_p.encoder(h * x_mask, x_mask)
    g = net.emb_g(torch.LongTensor([sid])).unsqueeze(-1)
    logw = net.dp(h, x_mask, g=g, reverse=True, noise_scale=0.0)
    return torch.ceil(torch.exp(logw) * x_mask)[0, 0].numpy().astype(np.float32)


def export_text2mel(src: Source, work: Path, sid: int) -> Path:
    """Static text2mel with `dur[1,T_TEXT]` as a runtime input."""
    e2m = _import_exporter()
    net = src.model.net
    demo_ids = _demo_ids(src, sid, lang="ja")["ids"]
    x = torch.zeros(1, T_TEXT, dtype=torch.int64)
    x[0, :len(demo_ids)] = torch.LongTensor(demo_ids)
    x_lengths = torch.LongTensor([len(demo_ids)])
    length_scale = torch.tensor(1.0)
    dur = torch.zeros(1, T_TEXT, dtype=torch.float32)
    dur[0, :len(demo_ids)] = torch.from_numpy(
        teacher_durations(net, demo_ids, sid))

    wrapper = e2m.StaticText2MelFixed(net, t_text=T_TEXT, t_mel=T_MEL).eval()
    with torch.no_grad():
        m_p, logs_p, y_mask, y_len = wrapper(x, x_lengths, length_scale, dur)
    log(f"[t2m] trace tokens={len(demo_ids)} mel={int(y_len)} "
        f"m_p {tuple(m_p.shape)} mean={float(m_p.mean()):.4f} std={float(m_p.std()):.4f}")

    raw = work / "text2mel.onnx"
    torch.onnx.export(
        wrapper, (x, x_lengths, length_scale, dur), str(raw),
        input_names=["x", "x_lengths", "length_scale", "dur"],
        output_names=["m_p", "logs_p", "y_mask", "y_lengths"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    # ORT/ONNX 会给 MatMul 输出推一个符号 batch 轴，MindSpore Lite 不接受 → 钉成 1
    import onnx
    mo = onnx.load(str(raw))
    for o in mo.graph.output:
        if o.name in ("m_p", "logs_p", "y_lengths") and len(o.type.tensor_type.shape.dim) > 0:
            o.type.tensor_type.shape.dim[0].dim_value = 1
    onnx.save(mo, str(raw))
    log(f"[t2m] onnx {raw.name} ({raw.stat().st_size / 1e6:.1f} MB)")

    # Pow(x,2) -> Mul(x,x)：MS Lite 2.5 的 PowFusion 没有 CPU 内核
    import rewrite_pow_to_mul as rp
    nopow = work / "text2mel.nopow.onnx"
    rp.main(str(raw), str(nopow))

    # 数值自检：torch vs onnxruntime（dur 作为输入）
    _verify_t2m(nopow, x, x_lengths, length_scale, dur, m_p, logs_p, y_len)
    return nopow


def _verify_t2m(path: Path, x, x_lengths, length_scale, dur, ref_mp, ref_lp, ref_len) -> None:
    try:
        import onnxruntime as ort
    except Exception as e:  # noqa: BLE001
        log(f"[t2m][warn] 跳过 ORT 自检：{e}")
        return
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {
        "x": x.numpy(), "x_lengths": x_lengths.numpy(),
        "length_scale": np.asarray([1.0], dtype=np.float32),
        "dur": dur.numpy(),
    }
    got = dict(zip([o.name for o in s.get_outputs()], s.run(None, feeds)))
    mel = int(got["y_lengths"][0])
    dmp = float(np.abs(got["m_p"] - ref_mp.numpy()).max())
    dlp = float(np.abs(got["logs_p"] - ref_lp.numpy()).max())
    log(f"[t2m] verify torch-vs-ort mel {int(ref_len)}/{mel} "
        f"m_p max|d|={dmp:.2e} logs_p max|d|={dlp:.2e}")


def export_mel2wav(src: Source, work: Path, sid: int) -> Path:
    net = src.model.net
    wrapper = Mel2Wav(net).eval()
    # trace 用 128 帧就够（图里没有依赖 T_MEL 的常量）
    z_p = torch.randn(1, 192, 128)
    y_mask = torch.ones(1, 1, 128)
    sids = torch.LongTensor([sid])
    with torch.no_grad():
        audio = wrapper(z_p, y_mask, sids)
    log(f"[m2w] trace audio {tuple(audio.shape)}")
    raw = work / "mel2wav.onnx"
    torch.onnx.export(
        wrapper, (z_p, y_mask, sids), str(raw),
        input_names=["z_p", "y_mask", "sid"], output_names=["audio"],
        dynamic_axes={"z_p": {2: "T_mel"}, "y_mask": {2: "T_mel"}, "audio": {2: "T_audio"}},
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    log(f"[m2w] onnx {raw.name} ({raw.stat().st_size / 1e6:.1f} MB)")
    return raw


# --------------------------------------------------------------------- dur (§22)

def export_dur(src: "Source", work: Path, sid: int) -> Path:
    """§22: the model's own duration predictor as a small static graph.

    `ids int32[1,512] + x_lengths int32[1] -> logw f32[1,512]`, i.e.
    `dp(h, x_mask, g, reverse=True, noise_scale=0)` with the spline flow blocks
    re-implemented without NonZero/GatherND/Where (see export_dur_model.py).
    Verified against the torch reference inside `export_onnx`.
    """
    import importlib
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    dur = importlib.import_module("export_dur_model")
    out = work / "dur.onnx"
    dur.export_onnx(src.model.net, sid, T_TEXT, out, model=src.model)
    log(f"[dur] onnx {out.name} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


# --------------------------------------------------------------------- convert

def converter_cmd(conv_root: Path) -> list[str]:
    exe = conv_root / "converter" / "converter_lite.exe"
    if not exe.is_file():
        exe = conv_root / "converter_lite.exe"
    if not exe.is_file():
        die(f"{conv_root} 下找不到 converter_lite.exe")
    return [str(exe)]


def run_converter(conv_root: Path, args: list[str], tag: str) -> bool:
    exe = converter_cmd(conv_root)
    env = dict(os.environ)
    lib = str(conv_root / "lib")
    env["PATH"] = lib + os.pathsep + env.get("PATH", "")
    t0 = time.time()
    p = subprocess.run(exe + args, capture_output=True, text=True, env=env,
                       encoding="utf-8", errors="replace")
    ok = "CONVERT RESULT SUCCESS:0" in (p.stdout + p.stderr)
    tagline = [l for l in (p.stdout or "").splitlines() if "RESULT" in l]
    log(f"[conv] {tag}: {'OK' if ok else 'FAIL'} {tagline[:1]} ({time.time() - t0:.0f}s)")
    if not ok:
        log((p.stdout or "")[-3000:])
        log((p.stderr or "")[-3000:])
    return ok


def _unlink_soft(p: Path, tries: int = 5) -> None:
    """Delete a previous build artefact; Windows sometimes holds it for a moment."""
    for i in range(tries):
        try:
            if p.exists():
                p.unlink()
            return
        except OSError as e:  # noqa: BLE001
            if i == tries - 1:
                log(f"[warn] 删不掉 {p.name}（{e}），交给 converter 覆盖")
                return
            time.sleep(0.5)


def convert_all(conv_root: Path, t2m_onnx: Path, m2w_onnx: Path, work: Path,
                tiers: list[int], fp16: bool, dur_onnx: Path | None = None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    t2m_ms = work / "text2mel.ms"
    _unlink_soft(t2m_ms)
    ok = run_converter(conv_root, [
        "--fmk=ONNX", f"--modelFile={t2m_onnx}",
        f"--outputFile={work / 'text2mel'}",
        f"--inputShape=x:1,{T_TEXT};x_lengths:1;length_scale:1;dur:1,{T_TEXT}",
    ], "text2mel")
    if not ok or not t2m_ms.is_file():
        die("text2mel 转换失败（见上面的 converter 输出）")
    out["text2mel"] = t2m_ms

    if dur_onnx is not None and dur_onnx.is_file():
        dur_ms = work / "dur.ms"
        _unlink_soft(dur_ms)
        # §22: with the static spline + no Where the graph *does* pass --infer=true
        ok = run_converter(conv_root, [
            "--fmk=ONNX", f"--modelFile={dur_onnx}",
            f"--outputFile={work / 'dur'}",
            "--infer=true",
            f"--inputShape=x:1,{T_TEXT};x_lengths:1",
        ], "dur")
        if not ok or not dur_ms.is_file():
            die("dur 转换失败（见上面的 converter 输出）")
        out["dur"] = dur_ms

    for t in tiers:
        dst = work / f"mel2wav.t{t}.ms"
        _unlink_soft(dst)
        cmd = ["--fmk=ONNX", f"--modelFile={m2w_onnx}",
               f"--outputFile={work / f'mel2wav.t{t}'}",
               "--infer=true"]
        if fp16:
            cmd.append("--fp16=on")
        cmd.append(f"--inputShape=z_p:1,192,{t};y_mask:1,1,{t};sid:1")
        if not run_converter(conv_root, cmd, f"mel2wav.t{t}"):
            die(f"mel2wav t{t} 转换失败")
        if not dst.is_file():
            die(f"mel2wav t{t} 没有产出 {dst.name}")
        out[f"mel2wav.t{t}"] = dst
    return out


# --------------------------------------------------------------------- onnx pack

def onnx_pack_files(src: Source, t2m_onnx: Path, m2w_onnx: Path | None,
                    tiers: list[int]) -> tuple[dict[str, Path], list[int], str]:
    """Files of an `engine: "ort"` pack (§20).

    Preferred layout is one dynamic `mel2wav.onnx` (any sentence length, no tier
    padding).  If the source only has static `mel2wav.t<N>.onnx`, keep the tiers
    the caller asked for (or everything present).

    Returns `(files, meta_tiers, profile)`: `meta_tiers == []` means dynamic.
    """
    files: dict[str, Path] = {"text2mel.onnx": t2m_onnx}
    if m2w_onnx is not None and m2w_onnx.is_file():
        files["mel2wav.onnx"] = m2w_onnx
        log("[onnx-pack] mel2wav.onnx 动态 T_mel（不需要分档）")
        return files, [], "t2m:onnx+dur;m2w:dyn"

    tiers_map = getattr(src, "m2w_tiers", {}) or {}
    if not tiers_map:
        die("--onnx-pack 需要 mel2wav.onnx（动态）或 mel2wav.t<N>.onnx（静态档）")
    use = [t for t in tiers if t in tiers_map]
    if not use:
        use = sorted(tiers_map)
        log(f"[onnx-pack][warn] 请求的 {tiers} 里没有可用档，改用现有的 {use}")
    for t in use:
        files[f"mel2wav.t{t}.onnx"] = tiers_map[t]
    log(f"[onnx-pack] mel2wav 静态档 {use}")
    return files, use, f"t2m:onnx+dur;m2w:{'/'.join(str(t) for t in use)}"


# --------------------------------------------------------------------- g2p dur

def _dur_corpus() -> dict:
    """Sentences used to fit the per-model on-device duration table."""
    if DUR_CORPUS.is_file():
        data = json.loads(DUR_CORPUS.read_text(encoding="utf-8"))
        return {"zh": list(data.get("zh") or []), "ja": list(data.get("ja") or [])}
    # fallback: whatever the consistency corpus has (kana for ja, still works)
    alt = HERE / "g2p_corpus.json"
    out: dict[str, list[str]] = {"zh": [], "ja": []}
    if alt.is_file():
        for c in json.loads(alt.read_text(encoding="utf-8")):
            out.setdefault(c["lang"], []).append(c["text"])
    return out


def blank_class(ids: list[int], k: int, punct_ids: set) -> int:
    """Same definition as G2pCore.blankClass (ids are this model's own)."""
    prev = ids[k - 1] if k > 0 else -1
    nxt = ids[k + 1] if k + 1 < len(ids) else -1
    prev_p = prev < 0 or prev in punct_ids
    next_p = nxt < 0 or nxt in punct_ids
    if prev_p and next_p:
        return 3
    if prev_p:
        return 2
    if next_p:
        return 1
    return 0


def device_like_ids(model, text: str, lang: str) -> list[int]:
    """The id sequence the *phone* feeds to text2mel for `text`.

    Same cleaner, but the prosody the device cannot produce (accent arrows,
    bunsetsu spaces) is dropped — exactly what G2pCore.mapPhonemes does to the
    device phoneme string.  Fitting on this sequence keeps the duration model
    honest about the tokens that will really be synthesised.
    """
    _ids, cleaned = model.tokenize(text, lang=lang)
    s2i = {s: i for i, s in enumerate(model.spec.symbols)}
    drop = DEVICE_DROP if lang == "ja" else ()
    plain = [s2i[c] for c in cleaned if c in s2i and c not in drop]
    if not plain:
        return []
    if model.config.get("data", {}).get("add_blank", False):
        return list(commons.intersperse(plain, 0))
    return plain


def _token_key(ids: list[int], k: int, symbols: list[str], punct_ids: set) -> str:
    tid = ids[k]
    if tid == 0:
        return "@b" + str(blank_class(ids, k, punct_ids))
    return symbols[tid]


def _counts(ids: list[int], symbols: list[str], punct_ids: set) -> dict:
    """Must stay byte-for-byte equivalent to G2pCore.tokenDurations' features."""
    d: dict[str, float] = {}
    for k, tid in enumerate(ids):
        sym = symbols[tid]
        d[sym] = d.get(sym, 0) + 1
        if tid == 0:
            bk = "@b" + str(blank_class(ids, k, punct_ids))
            d[bk] = d.get(bk, 0) + 1
    n = len(ids)
    d["@n"] = float(n)
    d["@logn"] = math.log(max(n, 1))
    d["@invn"] = 1.0 / max(n, 1)
    d["@n2"] = float(n) * float(n)
    d["@bfirst"] = 1.0
    d["@blast"] = 1.0
    if ids and ids[0] == 0:
        d["@b_first"] = 1.0
    if ids and ids[-1] == 0:
        d["@b_last"] = 1.0
    return d


#: candidate sentence-level feature sets; the fitter picks the one with the best
#: 5-fold CV error per language (zh likes plain counts, ja the length/position
#: terms — the pack ships whichever won, the device computes all of them).
VARIANTS = (
    ("counts", ()),
    ("length", ("@n", "@logn", "@invn")),
    ("length+pos", ("@n", "@logn", "@invn", "@n2", "@bfirst", "@blast",
                    "@b_first", "@b_last")),
)


def fit_g2p_dur(model, sid: int) -> dict:
    """Fit a symbol-keyed duration table on this model's own teacher durations.

    Layers (same shape as the built-in rawfile tables, but keyed by *symbol* so
    it works for any inventory):
      * `sym` / `blank` per-symbol mean frames (the "look up the phone" shape)
      * `reg`           small ridge model on symbol counts that predicts the
                        sentence total; per-symbol values are scaled so their sum
                        matches it (G2pCore.tokenDurations)
    """
    symbols = list(model.spec.symbols)
    punct_ids = {i for i, s in enumerate(symbols) if s in PUNCT_CHARS}
    corpus = _dur_corpus()
    out: dict[str, dict] = {}
    for lang in ("zh", "ja"):
        texts = [t for t in corpus.get(lang, []) if t]
        recs = []
        for text in texts:
            try:
                ids = device_like_ids(model, text, lang)
            except Exception:  # noqa: BLE001 — cleaner cannot read that sentence
                continue
            if not (4 <= len(ids) <= 480):
                continue
            dur = teacher_durations(model.net, ids, sid)
            recs.append({"ids": [int(v) for v in ids], "dur": [float(v) for v in dur],
                         "total": float(dur.sum())})
            if len(recs) >= 400:
                break
        if len(recs) < 20:
            log(f"[g2p-dur] {lang}: 只有 {len(recs)} 句可用，跳过时长表")
            continue
        # the transcript order is not random (topics cluster), so shuffle before
        # the holdout split; the final fit uses every record either way
        random.Random(20261126 + (0 if lang == "zh" else 1)).shuffle(recs)
        # per-symbol LUT
        sums: dict[str, float] = {}
        cnt: dict[str, int] = {}
        vals: list[float] = []
        for r in recs:
            for k, tid in enumerate(r["ids"]):
                key = _token_key(r["ids"], k, symbols, punct_ids)
                sums[key] = sums.get(key, 0.0) + r["dur"][k]
                cnt[key] = cnt.get(key, 0) + 1
                vals.append(r["dur"][k])
        gm = float(np.mean(vals)) if vals else 3.0
        lut = {k: sums[k] / cnt[k] for k in sums if cnt[k] >= 5}

        # sentence-level regression: pick the feature set + λ with the best
        # *repeated* 5-fold CV (a single 80/20 split / one shuffle is far too
        # noisy at ~70-150 sentences — it happily picks λ=5 on 67 ja records and
        # then overfits), and never trust a λ below 20 when data is scarce
        feats = [_counts(r["ids"], symbols, punct_ids) for r in recs]
        base_keys = sorted({k for f in feats for k in f if not k.startswith("@")})
        Y = np.array([r["total"] for r in recs], dtype=float)
        fold = max(1, len(recs) // 5)
        lams = [lam for lam in (0.1, 1.0, 5.0, 20.0, 50.0, 200.0, 800.0, 3000.0)
                if lam >= 20.0 or len(recs) >= 120]
        best = (None, None, 1e9)
        for tag, derived in VARIANTS:
            keys = base_keys + list(derived)
            X = np.array([[float(f.get(k, 0.0)) for k in keys] + [1.0] for f in feats])
            for lam in lams:
                errs = []
                for seed in (1, 2, 3, 4, 5):
                    order = np.arange(len(recs))
                    np.random.RandomState(seed).shuffle(order)
                    for f in range(5):
                        ho = order[f * fold:(f + 1) * fold]
                        rest = np.setdiff1d(order, ho)
                        if len(rest) < 10:
                            continue
                        wt = np.linalg.solve(X[rest].T @ X[rest] + lam * np.eye(X.shape[1]),
                                             X[rest].T @ Y[rest])
                        errs.append(np.abs(X[ho] @ wt - Y[ho]) / np.maximum(Y[ho], 1e-6))
                if not errs:
                    continue
                e = float(np.mean(np.concatenate(errs)))
                if e < best[2]:
                    best = (tag, lam, e)
        tag, lam, _ = best
        derived = dict(VARIANTS)[tag]
        keys = base_keys + list(derived)
        X = np.array([[float(f.get(k, 0.0)) for k in keys] + [1.0] for f in feats])
        w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
        pred = X @ w
        rel = np.abs(pred - Y) / np.maximum(Y, 1e-6)
        log(f"[g2p-dur] {lang}: {len(recs)} 句, {len(lut)} 符号, {len(keys)} 特征({tag}), "
            f"λ={lam:g}, 训练残差 {100 * rel.mean():.1f}% / 命中<10% {100 * (rel < .1).mean():.0f}%"
            f"（5 折 CV {100 * best[2]:.1f}%）")
        out[lang] = {
            "lang": lang,
            "format": "g2p-dur/1",
            "cleaner": (list(model.spec.cleaners) or [""])[0],
            "symbols": len(symbols),
            "fallback": round(gm, 4),
            "sym": {k: round(v, 4) for k, v in sorted(lut.items()) if not k.startswith("@b")},
            # blank classes stay `b0`..`b3` (same key shape as the rawfile tables;
            # only the *regression features* use the `@b<k>` prefix)
            "blank": {k[1:]: round(v, 4) for k, v in sorted(lut.items()) if k.startswith("@b")},
            "reg": {"keys": keys, "weights": [round(float(v), 6) for v in w]},
            "fit": {"sentences": len(recs), "lambda": lam, "variant": tag,
                    "cv_rel_err": round(float(best[2]), 4)},
        }
    return out


# --------------------------------------------------------------------- prompts

def _demo_ids(src: Source, sid: int, lang: str = "ja") -> dict:
    """The model's own tokenizer for the demo sentence (blank interleaved if add_blank)."""
    model = src.model
    last_err = None
    for text in DEMO_TEXT.get(lang, []):
            try:
                ids, _cleaned = model.tokenize(text, lang=lang)
            except Exception as e:  # noqa: BLE001
                last_err = e
                continue
            if not ids or len(ids) > T_TEXT:
                continue
            dur = teacher_durations(model.net, ids, sid)
            return {
                "lang": lang,
                "text": text,
                "ids": [int(v) for v in ids],
                "dur": [float(v) for v in dur],
                "tokens": len(ids),
                "frames": float(dur.sum()),
                "seconds": float(dur.sum()) * src.hop / src.sample_rate,
            }
    die(f"demo 句子都过不了这个模型的 cleaner（{src.spec if hasattr(src, 'spec') else ''}）：{last_err}")


def build_prompts(src: Source, sid: int) -> dict:
    prompts: dict[str, dict] = {}
    for lang in ("ja", "zh"):
        try:
            prompts[lang] = _demo_ids(src, sid, lang=lang)
        except SystemExit:
            log(f"[prompt] {lang}: 该模型的 cleaner 不支持这句，跳过")
        except Exception as e:  # noqa: BLE001
            log(f"[prompt] {lang}: {type(e).__name__}: {e}")
    if not prompts:
        die("一句话都 tokenize 不出来，不能给端上做示范句")
    for lang, p in prompts.items():
        log(f"[prompt] {lang}: tokens={p['tokens']} frames={p['frames']:.0f} "
            f"({p['seconds']:.2f}s) \"{p['text']}\"")
    return prompts


# --------------------------------------------------------------------- pack

def write_pack(pkg: Path, files: dict[str, Path], meta: dict,
               prompts: dict, g2p_dur: dict | None = None) -> Path:
    pkg.mkdir(parents=True, exist_ok=True)
    for name, src in files.items():
        shutil.copyfile(src, pkg / name)
    (pkg / "model.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    for lang, p in prompts.items():
        (pkg / f"dur_{lang}.json").write_text(json.dumps({
            "lang": lang, "text": p["text"], "tokens": p["tokens"],
            "total": p["frames"], "ids": p["ids"], "dur": p["dur"],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    for lang, table in (g2p_dur or {}).items():
        (pkg / f"g2p_dur_{lang}.json").write_text(
            json.dumps(table, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (pkg / "README.txt").write_text(_readme(meta, prompts), encoding="utf-8")
    return pkg


def _readme(meta: dict, prompts: dict) -> str:
    lines = [
        f"{meta['speaker']} —— 鸿蒙端 VITS 模型包",
        "",
        f"id        : {meta['id']}",
        f"语言      : {meta['language']}",
        f"输出采样率: {meta['output_sr']} Hz（hop {meta['hop']}）",
        f"add_blank : {meta['add_blank']}",
        f"符号表    : {len(meta.get('symbols') or [])} 个",
        f"cleaner   : {meta.get('cleaner') or '(未标注)'}"
        "（端上据此选 IPA / 罗马字 G2P 前端）",
        f"mel2wav 档: {meta['tiers'] or '动态（mel2wav.onnx，不限长度）'}",
        f"profile   : {meta['profile']}",
        f"engine    : {meta.get('engine', 'mslite')}"
        + ("（端上用 ONNX Runtime 直接加载，无需 .ms）" if meta.get("engine") == "ort" else "（MindSpore Lite .ms）"),
        "",
        "用法：App「模型」区 → 导入模型 → 选本 zip → 列表出现后点卡片切换 → "
        "输入任意中日文 → 生成语音。",
        "",
        "端上 G2P（§19）：音素由 cleaner 对应的前端生成，再按本模型自己的符号表映射 id；",
        "模型里没有的音素会被丢弃（日志里有 [g2p] 降级 一行），时长用 g2p_dur_*.json。",
        "",
        "包内示范句（G2P 不可用时回退用）：",
    ]
    for lang, p in prompts.items():
        lines.append(f"  [{lang}] {p['text']}  ({p['tokens']} tokens / {p['frames']:.0f} 帧"
                     f" / {p['seconds']:.2f}s)")
    lines += [
        "",
        ("文件：text2mel.onnx / mel2wav.onnx（或 mel2wav.t*.onnx）/ model.json / dur_*.json"
         if meta.get("engine") == "ort" else
         "文件：text2mel.ms / mel2wav.t*.ms / model.json / dur_*.json"),
        "由 tools/make_ondevice_model.py 生成"
        + ("（--onnx-pack）。" if meta.get("engine") == "ort" else "。"),
    ]
    return "\n".join(lines) + "\n"


def make_zip(pkg: Path, zip_path: Path, compress: bool = True) -> Path:
    if zip_path.exists():
        zip_path.unlink()
    mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    root = pkg.parent
    with zipfile.ZipFile(zip_path, "w", mode, compresslevel=6) as z:
        for f in sorted(pkg.rglob("*")):
            if f.is_file():
                z.write(f, str(f.relative_to(root)))     # keeps the <id>/ prefix
    return zip_path


# --------------------------------------------------------------------- commands

def cmd_build(args) -> int:
    src = load_source(args)
    if args.id:
        mid = slug(args.id)
    elif args.model:
        mid = slug(args.model)
    elif args.dir:
        mid = slug(Path(args.dir).name.replace("inference", "") or Path(args.dir).name)
    else:
        mid = slug(args.onnx)
    sid = 0
    if args.sid is not None:
        sid = int(args.sid)
    elif args.speaker and args.speaker in src.speakers:
        sid = src.speakers[args.speaker]
    elif src.speakers:
        sid = min(src.speakers.values())

    out_root = Path(args.out).expanduser().resolve()
    work = Path(args.work).expanduser().resolve() if args.work else out_root / mid / "_work"
    work.mkdir(parents=True, exist_ok=True)
    pkg = work / mid
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)

    log(f"[build] id={mid} sid={sid} sr={src.sample_rate} hop={src.hop} "
        f"add_blank={src.add_blank} symbols={len(src.symbols)} "
        f"cleaner={src.cleaner or '(未标注)'} speakers={src.speakers}")
    if src.sample_rate != SAMPLE_RATE:
        die(f"端上只支持 22.05 kHz 的经典 VITS，这个模型是 {src.sample_rate} Hz")
    if args.tiers:
        tiers = sorted({int(v) for v in str(args.tiers).split(",") if v.strip()})
        for t in tiers:
            if t not in TIERS:
                die(f"档位只能是 {TIERS}，收到 {t}")
    else:
        tiers = list(TIERS)
    log(f"[build] tiers={tiers} fp16={not args.no_fp16}")

    g2p_dur: dict[str, dict] = {}
    dur_onnx: Path | None = None
    if src.kind == "torch":
        prompts = build_prompts(src, sid)
        # §19: the phone maps *its* phonemes onto this model's symbols, so the
        # durations must be fitted on this model's own teacher + inventory.
        g2p_dur = fit_g2p_dur(src.model, sid)
        t2m_onnx = export_text2mel(src, work, sid)
        m2w_onnx = export_mel2wav(src, work, sid)
        if getattr(args, "no_dur", False):
            log("[dur] --no-dur：不导出 dur.ms（端上时长回退 G2P/LUT）")
        else:
            dur_onnx = export_dur(src, work, sid)
    else:
        t2m_onnx, m2w_onnx = src.t2m_onnx, src.m2w_onnx
        prompts = dict(getattr(src, "meta", {}).get("prompts") or {})
        g2p_dur = dict(getattr(src, "g2p_dur", {}) or {})
        if not prompts:
            log("[warn] --onnx 没有 prompts，端上无法示范合成（只会有列表卡片）")

    conv = Path(args.converter).expanduser().resolve() if args.converter else DEFAULT_CONVERTER
    if args.onnx_pack:
        # §20: no converter_lite, no .ms — the phone loads the ONNX with ORT.
        files, pack_tiers, prof = onnx_pack_files(src, t2m_onnx, m2w_onnx, tiers)
        engine = "ort"
        log(f"[build] engine=ort (--onnx-pack) files={list(files)}")
    else:
        ms = convert_all(conv, t2m_onnx, m2w_onnx, work, tiers, fp16=not args.no_fp16,
                         dur_onnx=dur_onnx)
        files = {f"{name}.ms": p for name, p in ms.items()}
        pack_tiers = tiers
        prof = f"t2m:t{T_TEXT}+dur;m2w:{'/'.join(str(t) for t in tiers)}"
        if "dur.ms" in files:
            prof += "+durmodel"
        engine = "mslite"

    meta = {
        "format": PACK_FORMAT,
        "id": mid,
        "speaker": args.speaker or (src.speakers and next(iter(src.speakers)) or mid),
        "display": args.display or (args.speaker or mid),
        "language": args.language or (prompts.get("ja") and "ja" or "zh"),
        "languages": sorted(prompts.keys()),
        "output_sr": src.sample_rate,
        "hop": src.hop,
        "add_blank": src.add_blank,
        "n_speakers": src.n_speakers,
        "sid": sid,
        #: "ort" = ONNX Runtime on the phone (no converter_lite, no .ms)
        "engine": engine,
        "tiers": pack_tiers,
        "profile": prof,
        "symbols": src.symbols,
        "cleaner": src.cleaner,
        "g2p_dur": sorted(g2p_dur.keys()),
        #: §22 on-device duration model (ids -> logw); None in older packs
        "dur_model": ("dur.ms" if "dur.ms" in files else None),
        "dur_t": (T_TEXT if "dur.ms" in files else None),
        "prompts": {k: {"text": v["text"], "ids": v["ids"], "dur": v["dur"],
                        "tokens": v["tokens"], "frames": v["frames"],
                        "seconds": round(v["seconds"], 3)}
                    for k, v in prompts.items()},
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source": src.note,
        "config": src.config.name if src.config else None,
        "checkpoint": src.checkpoint.name if src.checkpoint else None,
        "tool": "tools/make_ondevice_model.py",
    }
    if engine == "ort":
        meta["onnx"] = {"text2mel": "text2mel.onnx",
                        "mel2wav": "mel2wav.onnx" if not pack_tiers else None}
        meta["ort"] = {"min_version": "1.16.3", "lib": "libonnxruntime.so"}
    write_pack(pkg, files, meta, prompts, g2p_dur)
    total = sum(f.stat().st_size for f in pkg.iterdir() if f.is_file())
    log(f"[pack] {pkg} files={len(list(pkg.iterdir()))} size={total / 1e6:.1f} MB")

    zip_path = out_root / f"{mid}.zip"
    make_zip(pkg, zip_path, compress=not args.store)
    log(f"[zip ] {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
    if not args.keep_work:
        # keep the .ms but drop the huge ONNX intermediates
        for f in list(work.glob("*.onnx")):
            try:
                f.unlink()
            except OSError:
                pass
    log(f"[done] 推到设备：hdc file send \"{zip_path}\" "
        f"/storage/media/100/local/files/Docs/Download/")
    return 0


def cmd_inspect(args) -> int:
    p = Path(args.pack).expanduser().resolve()
    if not p.is_file():
        die(f"没有这个文件：{p}")
    with zipfile.ZipFile(p) as z:
        names = z.namelist()
        log(f"[zip] {p.name} {p.stat().st_size / 1e6:.1f} MB, {len(names)} entries")
        for n in sorted(names):
            log(f"   {n}  {z.getinfo(n).file_size / 1e6:.1f} MB")
        metas = [n for n in names if n.endswith("model.json")]
        if not metas:
            log("[zip] !! 缺 model.json —— App 会拒绝导入")
            return 1
        meta = json.loads(z.read(metas[0]).decode("utf-8"))
        engine = meta.get("engine") or "mslite"
        log(f"[meta] id={meta.get('id')} speaker={meta.get('speaker')} "
            f"lang={meta.get('language')} sr={meta.get('output_sr')} "
            f"engine={engine} tiers={meta.get('tiers')}")
        d = metas[0].rsplit("/", 1)[0] + "/" if "/" in metas[0] else ""
        if engine == "ort":
            need = ["text2mel.onnx"]
            tier_list = meta.get("tiers") or []
            need += ([f"mel2wav.t{t}.onnx" for t in tier_list] if tier_list
                     else ["mel2wav.onnx"])
        else:
            need = ["text2mel.ms"] + [f"mel2wav.t{t}.ms" for t in meta.get("tiers") or []]
        miss = [n for n in need if d + n not in names]
        log(f"[meta] 必需文件缺失：{miss if miss else '无'}")
        sym = meta.get("symbols") or []
        log(f"[meta] symbols={len(sym)} cleaner={meta.get('cleaner') or '(未标注)'} "
            f"prompts={list((meta.get('prompts') or {}).keys())}")
        dur_entries = [n for n in names if "g2p_dur_" in n]
        log(f"[meta] 端上 G2P 时长表：{dur_entries if dur_entries else '无（端上用内置时长）'}")
        dm = meta.get("dur_model")
        log(f"[meta] 端上时长模型：{dm if dm else '无（老包 → 回退 G2P/LUT）'}"
            + (f"（T={meta.get('dur_t')}，x[1,T]+x_lengths[1] -> logw[1,T]）" if dm else ""))
        if engine == "ort":
            log("[meta] ONNX 包：真机需 libonnxruntime.so（ORT for OHOS ≥1.16.3）+ "
                "OrtEngine；mel2wav.onnx 动态轴时 tiers 为空。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="经典 VITS -> 鸿蒙端模型包(.zip)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="导出并打包")
    b.add_argument("--model", help="registry.json 里的模型名（如 xya / HK416 / Tong）")
    b.add_argument("--dir", help="经典 VITS 模型目录（config + G_*.pth）")
    b.add_argument("--onnx", help="已导出的 ONNX 目录（text2mel.onnx + mel2wav.onnx）")
    b.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    b.add_argument("--config", default="", help="--dir 时显式指定 config")
    b.add_argument("--ckpt", default="", help="--dir 时显式指定权重")
    b.add_argument("--meta", default="", help="--onnx 时的元信息 json")
    b.add_argument("--id", default="", help="模型 id（目录名），默认由名字生成")
    b.add_argument("--speaker", default="", help="显示名")
    b.add_argument("--display", default="", help="卡片显示名（默认同 speaker）")
    b.add_argument("--language", default="", choices=["", "ja", "zh", "en"])
    b.add_argument("--sid", type=int, default=None, help="说话人 id，默认取模型自己的第一个")
    b.add_argument("--tiers", default="128,256,512,1024")
    b.add_argument("--no-fp16", action="store_true", help="mel2wav 不压 fp16（更大）")
    b.add_argument("--no-dur", action="store_true",
                   help="§22：不导出 dur.ms（端上时长回退 G2P/LUT，等同老包）")
    b.add_argument("--onnx-pack", action="store_true",
                   help="§20：直接打包 ONNX（engine=ort，端上用 ONNX Runtime，不做 .ms 转换；"
                        "mel2wav 优先动态图）")
    b.add_argument("--converter", default="", help="converter_lite 2.5.0 目录")
    b.add_argument("--out", default=str(DEFAULT_OUT))
    b.add_argument("--work", default="", help="中间文件目录（必须 ASCII）")
    b.add_argument("--keep-work", action="store_true", help="保留 ONNX 中间文件")
    b.add_argument("--store", action="store_true", help="zip 不压缩（设备解压更快）")
    b.set_defaults(func=cmd_build)

    i = sub.add_parser("inspect", help="检查一个包")
    i.add_argument("pack")
    i.set_defaults(func=cmd_inspect)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
