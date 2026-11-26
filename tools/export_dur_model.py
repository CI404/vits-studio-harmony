# -*- coding: utf-8 -*-
r"""Export the (deterministic) duration predictor of a classic VITS as a tiny static ONNX.

What goes in
------------
The phone only has token ids (its own G2P output), so the graph has to contain

    ids -> enc_p (emb + 6 attention layers) -> StochasticDurationPredictor(reverse, z=0) -> logw

`SynthesizerTrn.infer` computes ``w = ceil(exp(logw)) * length_scale`` with
``logw = dp(h, x_mask, g=g, reverse=True, noise_scale=noise_scale_w)``.
With ``noise_scale_w = 0`` the reverse path starts from ``z = 0`` and is a pure
function of ``h`` — *but it is not just "conv stack + linear head"*: the 4
rational-quadratic spline flow blocks are still applied (to a zero vector), so
they carry a context-dependent bias the phone needs.  Dropping them yields
``logw ≡ 0`` (1 frame per token) and a 60 % shortfall, see `probe`.

What is rewritten
-----------------
``vits/transforms.py`` handles the spline tails with boolean-mask indexing
(``inputs[mask]``), which exports to NonZero/GatherND + data-dependent shapes —
MindSpore Lite cannot schedule those.  This module re-implements the *same*
maths with static shapes only:

  * ``searchsorted`` is already comparison based  -> keep, add eps as a tensor op
  * ``gather(-1, bin_idx)``  -> one-hot x bin-parameter + ReduceSum
  * ``outputs[outside] = inputs[outside]`` -> ``inside*y + (1-inside)*x``
  * inputs are clamped into the spline domain before the (discarded) tail maths
    so no NaN can leak through the arithmetic select

Numerics are verified (torch vs onnxruntime) against ``dp(..., noise_scale=0)``
in `verify`: per-token ``ceil(exp())`` equality and max |delta|.

Usage
-----
    python export_dur_model.py export --model Tong --out ..\models\Tong.dur.onnx
    python export_dur_model.py verify --model Tong --onnx ..\models\Tong.dur.nopow.onnx
    python export_dur_model.py probe  --model Tong          # why the flows matter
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
from torch.nn import functional as F

VITS_ROOT = Path(r"<PROJECT_ROOT>\vits-upgrade")
sys.path.insert(0, str(VITS_ROOT))

from vits import modules  # noqa: E402
from vits.loader import ModelRegistry  # noqa: E402

T_TEXT = 512
#: same constants as vits/transforms.py
MIN_BIN_WIDTH = 1e-3
MIN_BIN_HEIGHT = 1e-3
MIN_DERIVATIVE = 1e-3
TAIL_BOUND = 5.0
#: transforms.py: unconstrained_rational_quadratic_spline(tails='linear')
TAIL_CONST = float(np.log(np.exp(1 - MIN_DERIVATIVE) - 1))
#: searchsorted() adds this to the last bin location
SORT_EPS = 1e-6
DOMAIN_EPS = 1e-6


# --------------------------------------------------------------------- spline

def _pin_cols(t: torch.Tensor, first: float, last: float) -> torch.Tensor:
    """``t[...,0] = first; t[...,-1] = last`` without index assignment."""
    inner = t[..., 1:-1]
    col0 = torch.full_like(t[..., :1], first)
    colN = torch.full_like(t[..., -1:], last)
    return torch.cat([col0, inner, colN], dim=-1)


def _bin_select(par: torch.Tensor, onehot: torch.Tensor) -> torch.Tensor:
    """``par.gather(-1, bin_idx)[...,0]`` for flattened ``par`` [N, nb]."""
    return (onehot * par).sum(dim=-1)


def static_spline_inverse(x: torch.Tensor, uw: torch.Tensor, uh: torch.Tensor,
                          ud: torch.Tensor) -> torch.Tensor:
    r"""Inverse rational-quadratic spline, tails='linear', tail_bound=5.0.

    ``x``: [B, C, T]; ``uw/uh/ud``: [B, C, T, nb] (bin params).  Bit-for-bit the
    maths of ``vits.transforms.unconstrained_rational_quadratic_spline`` with
    ``inverse=True``; only the indexing is static.
    """
    b, c, t = x.shape
    nb = uw.shape[-1]
    n = b * c * t
    xf = x.reshape(n)
    uw = uw.reshape(n, nb)
    uh = uh.reshape(n, nb)
    ud = ud.reshape(n, nb - 1)          # transforms.py pads (1,1) -> nb+1 cols
    left, right = -TAIL_BOUND, TAIL_BOUND
    bottom, top = -TAIL_BOUND, TAIL_BOUND

    # --- widths / cumwidths (transforms.py:115-122) ---
    widths = F.softmax(uw, dim=-1)
    widths = MIN_BIN_WIDTH + (1 - MIN_BIN_WIDTH * nb) * widths
    cum = F.pad(torch.cumsum(widths, dim=-1), (1, 0))
    cumw = (right - left) * cum + left
    cumw = _pin_cols(cumw, left, right)
    widths = cumw[..., 1:] - cumw[..., :-1]

    # --- derivatives (transforms.py:72-75, 124) ---
    udp = F.pad(ud, (1, 1))
    udp = _pin_cols(udp, TAIL_CONST, TAIL_CONST)
    derivatives = MIN_DERIVATIVE + F.softplus(udp)                      # [n, nb+1]

    # --- heights / cumheights (transforms.py:126-133) ---
    heights = F.softmax(uh, dim=-1)
    heights = MIN_BIN_HEIGHT + (1 - MIN_BIN_HEIGHT * nb) * heights
    cum = F.pad(torch.cumsum(heights, dim=-1), (1, 0))
    cumh = (top - bottom) * cum + bottom
    cumh = _pin_cols(cumh, bottom, top)
    heights = cumh[..., 1:] - cumh[..., :-1]

    # --- bin index: searchsorted(cumheights, inputs) (transforms.py:47-52) ---
    cumh_eps = torch.cat([cumh[..., :-1], cumh[..., -1:] + SORT_EPS], dim=-1)
    idx = (xf.unsqueeze(-1) >= cumh_eps).to(xf.dtype).sum(dim=-1) - 1.0
    idx = torch.clamp(idx, 0.0, float(nb - 1))
    bins = torch.tensor(list(range(nb)), dtype=xf.dtype).reshape(1, nb)
    onehot = (bins == idx.unsqueeze(-1)).to(xf.dtype)                   # [n, nb]

    iw = _bin_select(widths, onehot)
    idelta = _bin_select(heights / widths, onehot)
    ich = _bin_select(cumh[..., :nb], onehot)
    icw = _bin_select(cumw[..., :nb], onehot)
    ih = _bin_select(heights, onehot)
    idv = _bin_select(derivatives[..., :nb], onehot)
    idv1 = _bin_select(derivatives[..., 1:], onehot)

    # --- inverse transform (transforms.py:152-177) ---
    xin = torch.clamp(xf, -TAIL_BOUND + DOMAIN_EPS, TAIL_BOUND - DOMAIN_EPS)
    u = xin - ich
    a = u * (idv + idv1 - 2 * idelta) + ih * (idelta - idv)
    bb = ih * idv - u * (idv + idv1 - 2 * idelta)
    cc = -idelta * u
    disc = bb * bb - 4 * a * cc
    root = (2 * cc) / (-bb - torch.sqrt(torch.clamp(disc, min=0.0)))
    y_in = root * iw + icw

    # --- tails: outputs[outside] = inputs[outside] (transforms.py:65-78) ---
    inside = ((xf >= left) & (xf <= right)).to(xf.dtype)
    y = inside * y_in + (1.0 - inside) * xf
    return y.reshape(b, c, t)


# ------------------------------------------------------------------ dp reverse

class StaticDurationPredictor(nn.Module):
    r"""``dp(h, x_mask, g=g, reverse=True, noise_scale=0)`` with static shapes.

    ``z`` starts at exactly zero, so every flow block is a deterministic
    function of the encoder output.  Flow order = ``reversed(flows)[:-2] +
    [reversed(flows)[-1]]`` (the stock code drops one useless flow).
    """

    def __init__(self, net, sid: int = 0, t_text: int = T_TEXT):
        super().__init__()
        self.net = net
        self.t_text = t_text
        #: static position vector (an range inside forward exports to Range)
        self.register_buffer("pos_t", torch.arange(t_text, dtype=torch.float32), persistent=False)
        dp = net.dp
        assert isinstance(dp, modules.__dict__.get("StochasticDurationPredictor", object)) or \
            type(dp).__name__ == "StochasticDurationPredictor", type(dp).__name__
        #: `g = emb_g(sid)[:, :, None]` — baked as a constant (one speaker/pack)
        self.register_buffer("g", net.emb_g.weight[sid].detach().reshape(-1, 1).clone())
        self.hidden = net.enc_p.hidden_channels
        self.sid = sid

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _cond(z: torch.Tensor) -> torch.Tensor:
        return z

    def _flow(self, f: nn.Module, z: torch.Tensor, x_mask: torch.Tensor,
              g: torch.Tensor) -> torch.Tensor:
        name = type(f).__name__
        if name == "ElementwiseAffine":
            m = f.m.reshape(1, -1, 1)
            logs = f.logs.reshape(1, -1, 1)
            return (z - m) * torch.exp(-logs) * x_mask
        if name == "Flip":
            return torch.flip(z, [1])
        if name == "ConvFlow":
            x0, x1 = torch.split(z, [f.half_channels, f.half_channels], dim=1)
            h = f.pre(x0)
            h = f.convs(h, x_mask, g=g)
            h = f.proj(h) * x_mask
            b, c, t = x0.shape
            h = h.reshape(b, c, -1, t).permute(0, 1, 3, 2)              # [b, c, t, ?]
            nb = f.num_bins
            scale = math.sqrt(f.filter_channels)
            uw = h[..., :nb] / scale
            uh = h[..., nb:2 * nb] / scale
            ud = h[..., 2 * nb:]
            x1 = static_spline_inverse(x1, uw, uh, ud)
            return torch.cat([x0, x1], dim=1) * x_mask
        raise NotImplementedError(f"flow {name}")

    def dp_logw(self, h: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        r"""`StochasticDurationPredictor.forward(reverse=True, noise_scale=0)`.

        ``cond`` = the 192-ch conv stack output that conditions every flow;
        ``z`` = the 2-ch flow state, which starts at exactly zero.
        """
        dp = self.net.dp
        cond = dp.pre(h)
        cond = cond + dp.cond(self.g)
        cond = dp.convs(cond, x_mask)
        cond = dp.proj(cond) * x_mask
        flows = list(reversed(dp.flows))
        flows = flows[:-2] + [flows[-1]]
        z = torch.zeros(cond.shape[0], 2, cond.shape[2], dtype=cond.dtype)
        for f in flows:
            z = self._flow(f, z, x_mask, g=cond)
        return z[:, :1]

    def forward(self, x: torch.Tensor, x_lengths: torch.Tensor) -> torch.Tensor:
        """x: int32/int64 [1, T]  x_lengths: [1]  ->  logw f32 [1, T]."""
        net = self.net
        enc = net.enc_p
        pos = self.pos_t[:x.shape[1]].reshape(1, -1)
        x_mask = (pos < x_lengths.reshape(1, 1).to(torch.float32)).unsqueeze(1).to(torch.float32)
        h = torch.transpose(enc.emb(x.long()) * math.sqrt(enc.hidden_channels), 1, -1)
        h = enc.encoder(h * x_mask, x_mask)
        return self.dp_logw(h, x_mask)[:, 0]


# --------------------------------------------------------------------- corpus

CASES = {
    "zh": [
        "指挥官，我们需要立刻转移阵地。",
        "这次任务的成功率只有三成。",
        "请把研究报告放在我的桌上。",
        "这是一段用于导出和校验的语音合成测试文本。",
        "明天上午九点我们在总部大楼开会。",
    ],
    "ja": [
        "今日はとてもいい天気ですね。",
        "この作戦の成功率は三割しかない。",
        "報告書を私の机の上に置いてください。",
        "みんな、準備はいいか？これから作戦を開始します！",
        "駅まで歩いて十分くらいかかります。",
    ],
}


def load_corpus(model, limit_extra: int = 70):
    """Acceptance sentences + training transcripts (real phoneme distribution)."""
    out = [("zh", t) for t in CASES["zh"]] + [("ja", t) for t in CASES["ja"]]
    root = Path(r"<PROJECT_ROOT>\dataset_tong")
    n = 0
    for csv in sorted(root.glob("*.csv")):
        lang = "ja" if "_ja_" in csv.name else "zh"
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
                out.append((lang, txt))
                n += 1
                if n >= limit_extra:
                    return out
    return out


def ids_for(model, text: str, lang: str) -> list[int]:
    ids, _ = model.tokenize(text, lang=lang)
    return [int(v) for v in ids]


# --------------------------------------------------------------------- verify

@torch.no_grad()
def reference_durations(net, ids: list[int], sid: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``dp(noise_scale=0)`` — the desktop reference (`logw`, `dur`)."""
    x = torch.LongTensor([ids])
    L = len(ids)
    x_mask = torch.ones(1, 1, L)
    h = torch.transpose(net.enc_p.emb(x) * math.sqrt(net.enc_p.hidden_channels), 1, -1)
    h = net.enc_p.encoder(h * x_mask, x_mask)
    g = net.emb_g(torch.LongTensor([sid])).unsqueeze(-1)
    logw = net.dp(h, x_mask, g=g, reverse=True, noise_scale=0.0)
    return logw[0, 0].numpy(), torch.ceil(torch.exp(logw) * x_mask)[0, 0].numpy()


def _onnx_session(path: Path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def cmd_verify(args) -> int:
    reg = ModelRegistry(args.registry)
    model = reg.load(args.model, device="cpu", verbose=False)
    net = model.net
    sess = _onnx_session(Path(args.onnx))
    in_names = [i.name for i in sess.get_inputs()]

    same = total = 0
    maxd = 0.0
    per_sentence = []
    for lang, text in load_corpus(model):
        try:
            ids = ids_for(model, text, lang)
        except Exception:  # noqa: BLE001
            continue
        if not (2 <= len(ids) <= T_TEXT):
            continue
        x = np.zeros((1, T_TEXT), dtype=np.int32)
        x[0, :len(ids)] = np.asarray(ids, dtype=np.int32)
        feeds = {"x": x, "x_lengths": np.array([len(ids)], dtype=np.int32)}
        got = sess.run(["logw"], {k: v for k, v in feeds.items() if k in in_names})[0][0, :len(ids)]
        ref_logw, ref_dur = reference_durations(net, ids, args.sid)
        got_dur = np.ceil(np.exp(got.astype(np.float64)))
        eq = (got_dur == ref_dur[:len(ids)]).sum()
        same += int(eq)
        total += len(ids)
        d = float(np.abs(got - ref_logw[:len(ids)]).max())
        maxd = max(maxd, d)
        per_sentence.append((lang, text, len(ids), float(got_dur.sum()), float(ref_dur.sum()),
                            int(len(ids) - eq), d))
    print(f"[verify] {args.onnx}")
    print(f"  tokens {total}  per-token ceil-equal {same}/{total} "
          f"= {100.0 * same / max(total, 1):.3f}%   max|dlogw| = {maxd:.3e}")
    bad = [r for r in per_sentence if r[5] > 0]
    for lang, text, n, got, ref, neq, d in per_sentence:
        flag = "OK  " if neq == 0 else f"DIFF({neq})"
        print(f"  {flag} [{lang}] {text[:26]:28s} tok={n:3d} dur {got:6.0f} vs {ref:6.0f} "
              f"(max|dlogw|={d:.2e})")
    frame_delta = max(abs(r[3] - r[4]) for r in per_sentence) if per_sentence else 0
    print(f"  max |sum(dur) - sum(ref)| = {frame_delta:.1f} frames, "
          f"{len(bad)} sentence(s) with a differing token")
    return 0 if same == total and maxd < 1e-3 else 1


def cmd_probe(args) -> int:
    """How much of the deterministic duration comes from the flow blocks?"""
    reg = ModelRegistry(args.registry)
    model = reg.load(args.model, device="cpu", verbose=False)
    net = model.net
    for lang, text in [(l, t) for l, ts in CASES.items() for t in ts[:2]]:
        ids = ids_for(model, text, lang)
        ref_logw, ref_dur = reference_durations(net, ids, args.sid)
        x = torch.LongTensor([ids])
        x_mask = torch.ones(1, 1, len(ids))
        with torch.no_grad():
            h = torch.transpose(net.enc_p.emb(x) * math.sqrt(net.enc_p.hidden_channels), 1, -1)
            h = net.enc_p.encoder(h * x_mask, x_mask)
            dp = net.dp
            z = dp.pre(h)
            z = z + dp.cond(net.emb_g(torch.LongTensor([args.sid])).unsqueeze(-1))
            z = dp.convs(z, x_mask)
            z = dp.proj(z) * x_mask
            # the "linear head only" fiction: the 192-ch conv stack has no 1-ch head
            # in this architecture, so the closest stand-in is the mean over channels
            head = z.mean(dim=1, keepdim=True) * x_mask
        head_dur = np.ceil(np.exp(head[0, 0].numpy()))
        print(f"[probe] [{lang}] {text[:24]:26s} tokens={len(ids)}")
        print(f"        dp(reverse, noise=0) : {ref_dur.sum():7.0f} frames "
              f"({ref_dur.sum() * 256 / 22050:.2f}s)")
        print(f"        flows removed (z=0)  : {len(ids):7.0f} frames "
              f"({len(ids) * 256 / 22050:.2f}s)   <- logw == 0 everywhere")
        print(f"        conv stack mean      : {head_dur.sum():7.0f} frames "
              f"({head_dur.sum() * 256 / 22050:.2f}s)")
    return 0


# --------------------------------------------------------------------- export

def export_onnx(net, sid: int, t_text: int, out: Path, model=None, quiet: bool = False) -> Path:
    """Write a static, flow-exact `dur.onnx` (x,x_lengths -> logw[1,T]).

    Returns the path; raises if the traced graph disagrees with the reference
    `dp(..., noise_scale=0)`.
    """
    say = (lambda *a, **k: None) if quiet else print
    wrapper = StaticDurationPredictor(net, sid=sid, t_text=t_text).eval()

    if model is not None:
        ids = ids_for(model, CASES["ja"][1], "ja")
    else:
        ids = [0, 26, 0, 25, 0, 57, 0, 55, 0, 42, 0, 57, 0, 17, 0, 66, 0, 22]
    ids = ids[:t_text]
    x = torch.zeros(1, t_text, dtype=torch.int32)
    x[0, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
    x_lengths = torch.tensor([len(ids)], dtype=torch.int32)
    with torch.no_grad():
        logw = wrapper(x, x_lengths)
    ref_logw, _ = reference_durations(net, ids, sid)
    dmax = float(np.abs(logw[0, :len(ids)].numpy() - ref_logw).max())
    say(f"[dur] expr {t_text} tokens={len(ids)} torch-vs-dp max|dlogw|={dmax:.3e}")
    if dmax > 1e-3:
        raise RuntimeError(f"static spline does not match dp(noise_scale=0): {dmax}")

    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".raw.onnx")
    torch.onnx.export(
        wrapper, (x, x_lengths), str(raw),
        input_names=["x", "x_lengths"], output_names=["logw"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    say(f"[dur] onnx {raw.name} ({raw.stat().st_size / 1e6:.2f} MB)")

    # MS Lite 2.5 has no CPU kernel for the fused PowFusion node (Pow(x,2) -> Mul)
    import rewrite_pow_to_mul as rp
    nopow = out.with_suffix(".nopow.onnx")
    rp.main(str(raw), str(nopow))
    nwhere = _rewrite_where(str(nopow))
    say(f"[dur] Where -> arithmetic select: {nwhere} nodes")

    stats = audit(nopow) if not quiet else {"bad": {}}
    if stats["bad"]:
        raise RuntimeError(f"forbidden ops remain in dur.onnx: {stats['bad']}")
    # MS Lite refuses symbolic / zero dims on graph outputs: pin `logw` to [1,T]
    import onnx
    mo = onnx.load(str(nopow))
    for o in mo.graph.output:
        if o.name == "logw":
            dims = o.type.tensor_type.shape.dim
            dims[0].dim_value = 1
            dims[1].dim_value = t_text
    onnx.save(mo, str(nopow))
    nopow.replace(out)
    raw.unlink(missing_ok=True)
    say(f"[dur] -> {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def cmd_export(args) -> int:
    reg = ModelRegistry(args.registry)
    model = reg.load(args.model, device="cpu", verbose=False)
    export_onnx(model.net, args.sid, int(args.t), Path(args.out), model=model)
    return 0


def _rewrite_where(path: str) -> int:
    """Where(cond, X, Y) -> cond*X + (1-cond)*Y (float Cond, exact for 0/1).

    MS Lite's NNACL `where` kernel dies on the broadcasting pattern that
    `scores.masked_fill(mask == 0, -1e4)` exports to, which makes
    `converter_lite --infer=true` abort during pre-inference.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(path)
    g = m.graph
    new_nodes, made = [], 0
    for n in g.node:
        if n.op_type != "Where":
            new_nodes.append(n)
            continue
        cond, xv, yv = n.input
        cname = f"{n.name}/condf"
        one = f"{n.name}/one"
        cx = n.name + "/cx"
        pr = n.name + "/pr"
        cy = n.name + "/cy"
        new_nodes.append(helper.make_node("Cast", [cond], [cname],
                                          to=TensorProto.FLOAT, name=f"{n.name}/cast"))
        new_nodes.append(helper.make_node("Mul", [cname, xv], [cx], name=f"{n.name}/mulx"))
        new_nodes.append(helper.make_node("Sub", [one, cname], [pr], name=f"{n.name}/sub"))
        new_nodes.append(helper.make_node("Mul", [pr, yv], [cy], name=f"{n.name}/muly"))
        new_nodes.append(helper.make_node("Add", [cx, cy], list(n.output), name=n.name + "/add"))
        g.initializer.append(numpy_helper.from_array(np.asarray([1.0], dtype=np.float32), one))
        made += 1
    if made:
        del g.node[:]
        g.node.extend(new_nodes)
        onnx.checker.check_model(m)
        onnx.save(m, path)
    return made


def audit(path: Path) -> dict:
    import onnx
    from onnx import shape_inference

    m = onnx.load(str(path))
    m = shape_inference.infer_shapes(m, strict_mode=False)
    g = m.graph
    ops: dict[str, int] = {}
    for n in g.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    bad = {k: v for k, v in ops.items()
           if k in ("NonZero", "GatherND", "ScatterND", "GatherElements", "RandomNormalLike",
                    "Unique", "TopK", "Compress", "Where", "Range")}
    print(f"[audit] {path.name}: {len(g.node)} nodes, "
          f"{path.stat().st_size / 1e6:.2f} MB, {len(ops)} op types")
    for i in g.input:
        print(f"    in  {i.name:12s} {[d.dim_value for d in i.type.tensor_type.shape.dim]}")
    for o in g.output:
        print(f"    out {o.name:12s} {[d.dim_value for d in o.type.tensor_type.shape.dim]}")
    print(f"[audit] forbidden ops: {bad if bad else 'none'}")
    print(f"[audit] top ops: {sorted(ops.items(), key=lambda kv: -kv[1])[:10]}")
    return {"bad": bad, "ops": ops}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "verify", "probe", "audit"])
    ap.add_argument("--model", default="Tong")
    ap.add_argument("--registry", default=str(VITS_ROOT / "registry.json"))
    ap.add_argument("--sid", type=int, default=0)
    ap.add_argument("--t", type=int, default=T_TEXT)
    ap.add_argument("--out", default=r"<BUILD_DIR>\models\Tong.dur.onnx")
    ap.add_argument("--onnx", default=r"<BUILD_DIR>\models\Tong.dur.nopow.onnx")
    args = ap.parse_args()
    if args.cmd == "export":
        return cmd_export(args)
    if args.cmd == "verify":
        return cmd_verify(args)
    if args.cmd == "probe":
        return cmd_probe(args)
    audit(Path(args.onnx))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
