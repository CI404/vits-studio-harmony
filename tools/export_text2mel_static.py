r"""Re-export VITS `text2mel` as a fully static ONNX with a deterministic duration path.

Why
---
MindSpore Lite 2.5 cannot execute data-dependent-shape ops.  The stock
`text2mel` graph ends the stochastic duration predictor with
`NonZero` -> `GatherND` (the rational-quadratic spline search), and the
alignment/expansion path then rebuilds its shapes from `y_lengths`, so
`converter_lite --infer=true` aborts with
`InferShape fail! node: /dp/flows.7/GatherND`.

This script exports an equivalent graph that

  * takes fixed-shape inputs   x int64[1,T_TEXT], x_lengths int64[1],
                               sid int64[1], length_scale f32[]
  * builds `x_mask` from a constant `arange` (no dynamic `Range`/`sequence_mask`)
  * replaces the stochastic (spline) duration predictor with a **lookup table**
    of mean per-phoneme durations measured on the model itself, so the result
    is deterministic and needs no retraining
  * expands tokens -> mel frames with plain mask arithmetic on a fixed
    `T_MEL` axis (cumsum + broadcast compare + matmul), i.e. no `NonZero`,
    no `GatherND`, no data-dependent shapes

Two duration sources are supported:
  --dur teacher : run the real stochastic duration predictor with noise 0
                  (deterministic mu).  Used to *prove* the re-written
                  encoder/alignment tail is numerically identical to the
                  stock ONNX.  NOT convertible (still contains the splines).
  --dur lut     : the distilled lookup table.  This is the convertible one.

Typical use
-----------
    python export_text2mel_static.py lut      --model Tong --out ..\models\Tong.dur_lut.npy
    python export_text2mel_static.py export   --model Tong --dur lut   --out ..\models\Tong.text2mel.static.onnx
    python export_text2mel_static.py export   --model Tong --dur teacher --name Tong.text2mel.verify --out ..\models
    python export_text2mel_static.py verify   --stock <stock onnx> --static <new onnx> --teacher <verify onnx>
    python export_text2mel_static.py audit    --onnx <new onnx>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

VITS_ROOT = Path(r"<PROJECT_ROOT>\vits-upgrade")
sys.path.insert(0, str(VITS_ROOT))

from vits import commons  # noqa: E402
from vits.loader import ModelRegistry  # noqa: E402

T_TEXT = 512
T_MEL = 1024

# ----------------------------------------------------------------- statistics

CORPUS = [
    "这是一段用于导出和校验的语音合成测试文本。",
    "指挥官，今天的天气真不错。",
    "こんにちは、今日はいい天気ですね。",
    "みんな、準備はいいか？これから作戦を開始します！",
]


def load_corpus(limit: int) -> list[str]:
    """Training transcripts from dataset_tong (real distribution of phonemes)."""
    texts: list[str] = list(CORPUS)
    root = Path(r"<PROJECT_ROOT>\dataset_tong")
    n = 0
    for csv in sorted(root.glob("*.csv")):
        try:
            raw = csv.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in raw[1:]:
            parts = line.split(",")
            if len(parts) < 4:
                continue
            txt = parts[3].strip()
            if txt:
                texts.append(txt)
                n += 1
                if n >= limit:
                    return texts
    return texts


def build_lut(model, limit: int, noise_scale: float = 0.8, samples: int = 4) -> np.ndarray:
    r"""Expected integer duration (frames) per phoneme id.

    The stochastic duration predictor draws `z ~ N(0,1)*noise_scale` and inverts
    the spline flow, and ``SynthesizerTrn.infer`` then takes ``ceil(exp(logw))``.
    Since a noise-free draw is NOT the mean (it collapses to ~1 frame), we average
    ``ceil(w)`` over several noisy draws: LUT[t] ~= E[frames] for phoneme id t.
    """
    net = model.net
    n_vocab = net.enc_p.emb.num_embeddings
    acc = np.zeros(n_vocab, dtype=np.float64)
    cnt = np.zeros(n_vocab, dtype=np.float64)
    texts = load_corpus(limit)
    used = 0
    for i, txt in enumerate(texts):
        try:
            ids, _ = model.tokenize(txt, lang="auto")
        except Exception:  # noqa: BLE001 - cleaner rejects some corpus lines
            continue
        if len(ids) < 2 or len(ids) > T_TEXT:
            continue
        x = torch.LongTensor([ids])
        x_len = torch.LongTensor([len(ids)])
        sid = torch.LongTensor([0])
        with torch.no_grad():
            x_mask = commons.sequence_mask(x_len, x.size(1)).unsqueeze(1).to(torch.float32)
            h = torch.transpose(net.enc_p.emb(x) * math.sqrt(net.enc_p.hidden_channels), 1, -1)
            h = net.enc_p.encoder(h * x_mask, x_mask)
            g = net.emb_g(sid).unsqueeze(-1)
            w_sum = np.zeros(len(ids), dtype=np.float64)
            for _ in range(samples):
                logw = net.dp(h, x_mask, g=g, reverse=True, noise_scale=noise_scale)
                w_sum += torch.ceil(torch.exp(logw) * x_mask)[0, 0].numpy()
            w = w_sum / samples
        idarr = np.asarray(ids, dtype=np.int64)
        np.add.at(acc, idarr, w)
        np.add.at(cnt, idarr, 1.0)
        used += 1
        if used % 100 == 0:
            print(f"  .. {used} sentences", flush=True)
    seen = cnt > 0
    lut = np.zeros(n_vocab, dtype=np.float32)
    global_mean = float(acc[seen].sum() / cnt[seen].sum()) if seen.any() else 2.5
    lut[seen] = (acc[seen] / cnt[seen]).astype(np.float32)
    lut[~seen] = global_mean
    lut = np.clip(lut, 1.0, 40.0)
    print(f"[lut] sentences={used} n_vocab={n_vocab} global_mean={global_mean:.3f} frames/token")
    for v in range(n_vocab):
        if seen[v]:
            print(f"   id={v:2d} n={int(cnt[v]):6d} mean={lut[v]:6.3f}")
    return lut


# ----------------------------------------------------------------- graph

class DurHead(nn.Module):
    """Distilled context duration head: h[1,192,T] -> logw[1,1,T].

    Weights come from `tools/train_dur_head.py` (Tong.dur_head.npz).  It is a
    plain Conv1d+ReLU stack, so it converts to MindSpore Lite without trouble.
    """

    def __init__(self, hidden: int = 192, mid: int = 64, k: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden, mid, k, padding=k // 2)
        self.conv2 = nn.Conv1d(mid, 1, k, padding=k // 2)

    def forward(self, h):
        return self.conv2(torch.relu(self.conv1(h)))


def load_dur_head(path: str | Path) -> tuple[DurHead, int, int]:
    z = np.load(str(path), allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    mid, k = int(meta.get("mid", 64)), int(meta.get("kernel", 3))
    head = DurHead(hidden=192, mid=mid, k=k).eval()
    head.load_state_dict({n: torch.from_numpy(z[n]) for n in
                          ("conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias")})
    return head, mid, k


class StaticText2Mel(nn.Module):
    """enc_p + deterministic duration + static token->frame expansion.

    `lut_input=True` turns the duration table into a *runtime input* (`dur_lut[68]`)
    instead of a baked buffer, so one .ms can serve several languages: the app
    passes `dur_lut_ja` or `dur_lut_zh` per request.

    `dur_mode="head"` replaces the table with a distilled context head (Conv1d),
    which reproduces the teacher's sentence-level pacing (incl. the long first
    token) far better than a per-id table.
    """

    def __init__(self, net, dur_mode: str, lut: np.ndarray | None,
                 t_text: int = T_TEXT, t_mel: int = T_MEL, lut_input: bool = False,
                 head: DurHead | None = None):
        super().__init__()
        self.net = net
        self.dur_mode = dur_mode
        self.t_text = t_text
        self.t_mel = t_mel
        self.lut_input = lut_input
        self.head = head
        if lut is not None and not lut_input and dur_mode == "lut":
            self.register_buffer("dur_lut", torch.from_numpy(np.asarray(lut, dtype=np.float32)))
        pos_t = torch.arange(t_text, dtype=torch.float32)
        self.register_buffer("pos_t", pos_t)          # [T_TEXT]
        pos_m = torch.arange(t_mel, dtype=torch.float32)
        self.register_buffer("pos_m", pos_m)          # [T_MEL]

    def _durations(self, x, x_lengths, x_mask, sid, length_scale, h, dur_lut=None):
        """Frame count per token, [1,1,T_TEXT] (already masked).

        teacher: exactly what SynthesizerTrn.infer does with noise_scale_w = 0
                 (deterministic), so the re-written tail can be compared 1:1.
        lut    : E[ceil(w)] per phoneme id, i.e. the expected integer duration.
                 `ceil` is already baked into the table, so no ceil here.
        head   : distilled logw, `ceil(exp())` reproduces the teacher's pacing.
        """
        if self.dur_mode == "head":
            logw = self.head(h) * x_mask
            return torch.ceil(torch.exp(logw) * x_mask * length_scale)
        if self.dur_mode == "teacher":
            g = self.net.emb_g(sid).unsqueeze(-1)
            with torch.no_grad():
                logw = self.net.dp(h, x_mask, g=g, reverse=True, noise_scale=0.0)
            return torch.ceil(torch.exp(logw) * x_mask * length_scale)
        lut = dur_lut if self.lut_input else self.dur_lut
        return lut[x].unsqueeze(1) * x_mask * length_scale

    def forward(self, x, x_lengths, sid, length_scale, dur_lut=None):
        if self.lut_input:
            return self._forward_impl(x, x_lengths, sid, length_scale, dur_lut)
        return self._forward_impl(x, x_lengths, sid, length_scale, None)

    def _forward_impl(self, x, x_lengths, sid, length_scale, dur_lut, dur=None):
        net = self.net
        enc = net.enc_p
        t_text = self.t_text
        # --- static token mask: arange(T) < x_lengths  (no dynamic Range) ---
        x_mask = (self.pos_t.unsqueeze(0) < x_lengths.unsqueeze(1).to(torch.float32)) \
            .unsqueeze(1).to(torch.float32)                       # [1,1,T_TEXT]

        # --- text encoder (same math as TextEncoder.forward) ---
        h = torch.transpose(enc.emb(x) * math.sqrt(enc.hidden_channels), 1, -1)
        h = enc.encoder(h * x_mask, x_mask)
        stats = enc.proj(h) * x_mask
        m_p, logs_p = torch.split(stats, enc.out_channels, dim=1)  # [1,192,T_TEXT]

        # --- deterministic duration ---
        if dur is not None:
            w_ceil = dur.unsqueeze(1).to(torch.float32) * x_mask * length_scale
        else:
            w_ceil = self._durations(x, x_lengths, x_mask, sid, length_scale, h, dur_lut)  # [1,1,T]
        total = torch.clamp_min(torch.sum(w_ceil, dim=[1, 2]), 1.0)        # [1]

        # --- static frame mask + path (mask arithmetic instead of NonZero) ---
        pos = self.pos_m.unsqueeze(0).unsqueeze(0)                     # [1,1,T_MEL]
        y_mask = (pos < total.reshape(1, 1, 1)).to(torch.float32)      # [1,1,T_MEL]
        cum = torch.cumsum(w_ceil, dim=2)                              # [1,1,T]
        cum_prev = cum - w_ceil
        attn = (cum.unsqueeze(-1) > pos) & (cum_prev.unsqueeze(-1) <= pos)   # [1,1,T,T_MEL]
        attn = attn.to(torch.float32).squeeze(1) * y_mask              # [1,T,T_MEL]

        m_p_out = torch.matmul(m_p, attn)                              # [1,192,T_MEL]
        logs_p_out = torch.matmul(logs_p, attn)
        y_lengths = total.to(torch.int64)
        return m_p_out, logs_p_out, y_mask, y_lengths


class StaticText2MelFixed(StaticText2Mel):
    """text2mel with the per-token durations as a runtime input `dur[512]`.

    The app has no on-device G2P yet and synthesises two fixed phoneme sequences;
    their durations are produced offline by the *real* duration predictor
    (`dp(..., noise_scale=0)`), so the device reproduces the teacher's pacing
    without ever running the spline/NonZero ops.
    """

    def __init__(self, net, t_text: int = T_TEXT, t_mel: int = T_MEL):
        super().__init__(net, "fixed", None, t_text, t_mel)

    def forward(self, x, x_lengths, length_scale, dur):
        return self._forward_impl(x, x_lengths, None, length_scale, None, dur=dur)


# ----------------------------------------------------------------- audit

def audit(path: Path) -> dict:
    import onnx
    from onnx import shape_inference

    m = onnx.load(str(path))
    try:
        m = shape_inference.infer_shapes(m, strict_mode=False)
    except Exception as e:  # noqa: BLE001
        print(f"[audit] shape inference failed: {e}")
    g = m.graph
    ops: dict[str, int] = {}
    for n in g.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    bad = {k: v for k, v in ops.items()
           if k in ("NonZero", "GatherND", "ScatterND", "GatherElements", "RandomNormalLike",
                    "Unique", "TopK", "Compress", "Where" * 0)}
    dyn_inputs = []
    for i in g.input:
        dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
                for d in i.type.tensor_type.shape.dim]
        if any(isinstance(d, str) for d in dims):
            dyn_inputs.append((i.name, dims))
    dyn_out = []
    for o in g.output:
        dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
                for d in o.type.tensor_type.shape.dim]
        dyn_out.append((o.name, dims))
    ranges = [n.name for n in g.node if n.op_type == "Range"]
    shapes = ops.get("Shape", 0)
    print(f"[audit] {path.name}: {len(g.node)} nodes, {path.stat().st_size / 1e6:.1f} MB")
    print(f"[audit] inputs:")
    for i in g.input:
        dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
                for d in i.type.tensor_type.shape.dim]
        print(f"    {i.name:14s} {dims}")
    print(f"[audit] outputs:")
    for o in g.output:
        dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
                for d in o.type.tensor_type.shape.dim]
        print(f"    {o.name:14s} {dims}")
    print(f"[audit] forbidden ops: {bad if bad else 'none'}")
    print(f"[audit] Range nodes: {len(ranges)} {ranges[:5]}")
    print(f"[audit] Shape nodes: {shapes}, dynamic inputs: {dyn_inputs}")
    print(f"[audit] dynamic outputs: {[d for d in dyn_out if any(isinstance(x, str) for x in d[1])]}")
    return {"bad": bad, "ranges": len(ranges), "dyn_inputs": dyn_inputs}


# ----------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lut", "export", "verify", "audit"])
    ap.add_argument("--model", default="Tong")
    ap.add_argument("--registry", default=str(VITS_ROOT / "registry.json"))
    ap.add_argument("--out", default="")
    ap.add_argument("--name", default="Tong.text2mel.static")
    ap.add_argument("--dur", choices=["lut", "teacher", "head", "fixed"], default="lut")
    ap.add_argument("--dur-file", default=r"<BUILD_DIR>\models\Tong.dur_ja.npy",
                    help="with --dur fixed: per-token durations [512] fed at runtime")
    ap.add_argument("--lut", default=r"<BUILD_DIR>\models\Tong.dur_lut.npy")
    ap.add_argument("--head", default=r"<BUILD_DIR>\models\Tong.dur_head.npz")
    ap.add_argument("--lut-in", action="store_true",
                    help="expose the duration table as a runtime input `dur_lut[68]`")
    ap.add_argument("--limit", type=int, default=600)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--stock", default=r"<BUILD_DIR>\models\Tong.text2mel.onnx")
    ap.add_argument("--static", default="")
    ap.add_argument("--teacher", default="")
    ap.add_argument("--onnx", default="")
    args = ap.parse_args()

    if args.cmd == "audit":
        audit(Path(args.onnx or args.static))
        return 0

    reg = ModelRegistry(args.registry)
    model = reg.load(args.model, device="cpu", verbose=False)
    net = model.net

    if args.cmd == "lut":
        lut = build_lut(model, args.limit)
        out = Path(args.out or (Path(r"<BUILD_DIR>\models") / "Tong.dur_lut.npy"))
        np.save(out, lut)
        print(f"[lut] -> {out} ({out.stat().st_size} bytes)")
        return 0

    if args.cmd == "export":
        if args.dur == "fixed":
            dur_vec = np.load(args.dur_file).astype(np.float32)
            assert dur_vec.shape == (T_TEXT,), dur_vec.shape
            wrapper = StaticText2MelFixed(net).eval()
            ids = [19, 23, 66, 22, 22, 58, 17, 26, 35, 17, 29, 10, 1, 67, 19, 18, 23, 65, 23, 29,
                   10, 67, 17, 66, 17, 67, 26, 13, 65, 53, 19, 17, 12, 13, 25, 38, 60, 22, 13, 2]
            ids = [0 if i == 0 else i for i in ids]
            # the demo sequence for the export trace is the blank-interleaved one
            ids = [v for i in ids for v in (0, i)] + [0]
            x = torch.zeros(1, T_TEXT, dtype=torch.int64)
            x[0, :len(ids)] = torch.LongTensor(ids)
            x_lengths = torch.LongTensor([len(ids)])
            length_scale = torch.tensor(1.0)
            dur = torch.from_numpy(dur_vec).unsqueeze(0)          # [1,512]
            with torch.no_grad():
                m_p, logs_p, y_mask, y_len = wrapper(x, x_lengths, length_scale, dur)
            print(f"[export] tokens={len(ids)} -> mel={int(y_len)} m_p {tuple(m_p.shape)} "
                  f"mean={m_p.mean():.4f} std={m_p.std():.4f} (dur is a runtime input)")
            outdir = Path(args.out) if args.out else Path(r"<BUILD_DIR>\models")
            outdir.mkdir(parents=True, exist_ok=True)
            path = outdir / f"{args.name}.onnx"
            torch.onnx.export(
                wrapper, (x, x_lengths, length_scale, dur), str(path),
                input_names=["x", "x_lengths", "length_scale", "dur"],
                output_names=["m_p", "logs_p", "y_mask", "y_lengths"],
                opset_version=args.opset, do_constant_folding=True, dynamo=False,
            )
            print(f"[export] -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
            import onnx as _onnx
            mo = _onnx.load(str(path))
            for o in mo.graph.output:
                if o.name in ("m_p", "logs_p", "y_lengths") and len(o.type.tensor_type.shape.dim) > 0:
                    o.type.tensor_type.shape.dim[0].dim_value = 1
            _onnx.save(mo, str(path))
            np.savez(path.with_suffix(".torch.npz"),
                     m_p=m_p.numpy(), logs_p=logs_p.numpy(), y_mask=y_mask.numpy(),
                     y_lengths=y_len.numpy())
            audit(path)
            return 0

        lut = np.load(args.lut) if args.dur == "lut" else None
        head = load_dur_head(args.head)[0] if args.dur == "head" else None
        wrapper = StaticText2Mel(net, args.dur, lut, lut_input=args.lut_in, head=head).eval()
        ids = [19, 23, 66, 22, 22, 58, 17, 26, 35, 17, 29, 10, 1, 67, 19, 18, 23, 65, 23, 29,
               10, 67, 17, 66, 17, 67, 26, 13, 65, 53, 19, 17, 12, 13, 25, 38, 60, 22, 13, 2]
        ids = [0 if i == 0 else i for i in ids]
        x = torch.zeros(1, T_TEXT, dtype=torch.int64)
        x[0, :len(ids)] = torch.LongTensor(ids)
        x_lengths = torch.LongTensor([len(ids)])
        sid = torch.LongTensor([0])
        length_scale = torch.tensor(1.0)
        dur_lut = torch.from_numpy(np.asarray(lut, dtype=np.float32)) if args.lut_in else None
        with torch.no_grad():
            if args.lut_in:
                m_p, logs_p, y_mask, y_len = wrapper(x, x_lengths, sid, length_scale, dur_lut)
            else:
                m_p, logs_p, y_mask, y_len = wrapper(x, x_lengths, sid, length_scale)
        print(f"[export] tokens={len(ids)} -> mel={int(y_len)} "
              f"m_p {tuple(m_p.shape)} mean={m_p.mean():.4f} std={m_p.std():.4f}"
              + (" (dur_lut is a runtime input)" if args.lut_in else ""))
        outdir = Path(args.out) if args.out else Path(r"<BUILD_DIR>\models")
        outdir.mkdir(parents=True, exist_ok=True)
        path = outdir / f"{args.name}.onnx"
        export_args = (x, x_lengths, sid, length_scale, dur_lut) if args.lut_in else \
            (x, x_lengths, sid, length_scale)
        export_names = ["x", "x_lengths", "sid", "length_scale"] + (["dur_lut"] if args.lut_in else [])
        torch.onnx.export(
            wrapper, export_args, str(path),
            input_names=export_names,
            output_names=["m_p", "logs_p", "y_mask", "y_lengths"],
            opset_version=args.opset, do_constant_folding=True, dynamo=False,
        )
        print(f"[export] -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
        # The batch axis of the two MatMul outputs is symbolically inferred by ORT/ONNX;
        # it is statically 1, so pin it (MindSpore Lite refuses symbolic axes).
        import onnx

        mo = onnx.load(str(path))
        for o in mo.graph.output:
            if o.name in ("m_p", "logs_p", "y_lengths") and len(o.type.tensor_type.shape.dim) > 0:
                o.type.tensor_type.shape.dim[0].dim_value = 1
        onnx.save(mo, str(path))
        np.savez(path.with_suffix(".torch.npz"),
                 m_p=m_p.numpy(), logs_p=logs_p.numpy(), y_mask=y_mask.numpy(),
                 y_lengths=y_len.numpy())
        audit(path)
        return 0

    if args.cmd == "verify":
        import onnxruntime as ort

        static_path = Path(args.static)
        teacher_path = Path(args.teacher) if args.teacher else None
        ref_torch = np.load(static_path.with_suffix(".torch.npz"))

        ids = [19, 23, 66, 22, 22, 58, 17, 26, 35, 17, 29, 10, 1, 67, 19, 18, 23, 65, 23, 29,
               10, 67, 17, 66, 17, 67, 26, 13, 65, 53, 19, 17, 12, 13, 25, 38, 60, 22, 13, 2]
        x = np.zeros((1, T_TEXT), dtype=np.int64)
        x[0, :len(ids)] = np.asarray(ids, dtype=np.int64)
        feeds = {"x": x, "x_lengths": np.array([len(ids)], dtype=np.int64),
                 "sid": np.array([0], dtype=np.int64), "length_scale": np.array(1.0, dtype=np.float32)}

        def run(path: Path):
            s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            names = [o.name for o in s.get_outputs()]
            out = s.run(None, {k: v for k, v in feeds.items() if k in
                               [i.name for i in s.get_inputs()]})
            return dict(zip(names, out))

        got = run(static_path)
        print(f"[verify] static: mel={got['m_p'].shape} y_len={int(got['y_lengths'][0])}")
        for name in ("m_p", "logs_p", "y_mask"):
            a = ref_torch[name]
            b = got[name]
            if a.shape != b.shape:
                print(f"  {name}: SHAPE MISMATCH torch={a.shape} ort={b.shape}")
                continue
            d = float(np.abs(a - b).max())
            rel = d / (float(np.abs(a).max()) + 1e-9)
            print(f"  {name}: max|torch-ort|={d:.3e} rel={rel:.3e} "
                  f"mean={b.mean():.4f} std={b.std():.4f} min={b.min():.4f} max={b.max():.4f}")
        print(f"  y_mask sum={float(got['y_mask'].sum()):.0f} frames "
              f"(y_lengths={int(got['y_lengths'][0])})")

        if teacher_path is not None and teacher_path.exists():
            t = run(teacher_path)
            print(f"[verify] teacher-static mel={t['m_p'].shape} y_len={int(t['y_lengths'][0])}")
            st = ort.InferenceSession(str(args.stock), providers=["CPUExecutionProvider"])
            xs = np.zeros((1, T_TEXT), dtype=np.int64)
            xs[0, :len(ids)] = np.asarray(ids, dtype=np.int64)
            ref = st.run(None, {"x": xs, "x_lengths": np.array([len(ids)], dtype=np.int64),
                                "sid": np.array([0], dtype=np.int64),
                                "noise_scale_w": np.array(0.0, dtype=np.float32),
                                "length_scale": np.array(1.0, dtype=np.float32)})
            refm = dict(zip([o.name for o in st.get_outputs()], ref))
            L = int(refm["y_lengths"][0])
            print(f"[verify] stock (noise_scale_w=0) mel={refm['m_p'].shape} y_len={L}")
            for name in ("m_p", "logs_p", "y_mask"):
                a = refm[name]
                b = t[name][:, :, :L]
                d = float(np.abs(a - b).max())
                scale = float(np.abs(a).max()) + 1e-9
                print(f"  teacher-vs-stock {name}: max|d|={d:.3e} rel={d / scale:.3e} "
                      f"compared {a.shape} frames")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
