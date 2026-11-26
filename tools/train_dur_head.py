r"""Distil the VITS stochastic duration predictor into a tiny context head.

Why
---
The per-id duration LUT (`build_lut_lang.py`) cannot see context: it gives a
Japanese 40-token line ~79 frames where the model's own duration predictor says
109.  The biggest misses are the sentence-initial token (14 vs 2 frames) and
phonemes right after punctuation.

This trains a 2-layer 1-D conv head that maps the text-encoder hidden states
`h[1,192,T]` to `logw[1,1,T]` using the *teacher* (the real duration predictor,
`noise_scale=0`) as supervision on dataset_tong.  The head is ~13 k parameters,
exports as Conv/Relu (MindSpore Lite friendly) and is spliced into the static
text2mel ONNX by `export_text2mel_static.py export --dur head`.

Typical use
-----------
    python tools\train_dur_head.py --epochs 60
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

from vits.loader import ModelRegistry  # noqa: E402

DATASET = Path(r"<PROJECT_ROOT>\dataset_tong")
OUT_DIR = Path(r"<BUILD_DIR>\models")
T_TEXT = 512

PRESET_JA = [19, 23, 66, 22, 22, 58, 17, 26, 35, 17, 29, 10, 1, 67, 19, 18, 23, 65, 23, 29,
             10, 67, 17, 66, 17, 67, 26, 13, 65, 53, 19, 17, 12, 13, 25, 38, 60, 22, 13, 2]
PRESET_ZH = [26, 25, 57, 55, 42, 57, 65, 66, 30, 29, 13, 39, 64, 19, 55, 29, 10, 22, 64, 1,
             67, 26, 35, 55, 17, 22, 64, 26, 56, 18, 41, 22, 64, 67, 26, 55, 44, 67, 26, 56, 18,
             41, 22, 64, 26, 35, 56, 17, 65, 67, 26, 25, 57, 55, 44, 22, 64, 24, 55, 27, 65, 26,
             25, 56, 29, 23, 65, 2]


class DurHead(nn.Module):
    """h[1,192,T] -> logw[1,1,T]  (same weights loadable by the ONNX exporter)."""

    def __init__(self, hidden: int = 192, mid: int = 64, k: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden, mid, k, padding=k // 2)
        self.conv2 = nn.Conv1d(mid, 1, k, padding=k // 2)

    def forward(self, h):
        return self.conv2(torch.relu(self.conv1(h)))


def has_kana(text: str) -> bool:
    return any(0x3040 <= ord(c) <= 0x309F or 0x30A0 <= ord(c) <= 0x30FF for c in text)


def load_corpus() -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for csv in sorted(DATASET.glob("*.csv")):
        for line in csv.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            parts = line.split(",")
            if len(parts) < 4 or not parts[3].strip():
                continue
            txt = parts[3].strip()
            rows.append(("ja" if has_kana(txt) else "zh", txt))
    return rows


def tokenize_noblank(model, text: str, lang: str) -> list[int]:
    ids, _ = model.tokenize(text, lang=lang)
    return [i for i in ids if i != 0]


def tokenize_ids(model, text: str, lang: str, keep_blank: bool) -> list[int]:
    ids, _ = model.tokenize(text, lang=lang)
    return ids if keep_blank else [i for i in ids if i != 0]


def intersperse(ids: list[int]) -> list[int]:
    out: list[int] = []
    for i in ids:
        out += [0, i]
    out.append(0)
    return out


@torch.no_grad()
def encode(net, ids: list[int]):
    x = torch.LongTensor([ids])
    L = len(ids)
    x_mask = torch.ones(1, 1, L)
    h = torch.transpose(net.enc_p.emb(x) * math.sqrt(net.enc_p.hidden_channels), 1, -1)
    h = net.enc_p.encoder(h * x_mask, x_mask)
    return h, x_mask


@torch.no_grad()
def teacher_logw(net, h, x_mask, sid: int = 0, noise_scale: float = 0.0):
    g = net.emb_g(torch.LongTensor([sid])).unsqueeze(-1)
    return net.dp(h, x_mask, g=g, reverse=True, noise_scale=noise_scale)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Tong")
    ap.add_argument("--registry", default=str(VITS_ROOT / "registry.json"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--mid", type=int, default=64)
    ap.add_argument("--kernel", type=int, default=3)
    ap.add_argument("--noise-samples", type=int, default=2,
                    help="teacher draws per line used as extra targets (0.8 noise augment)")
    ap.add_argument("--keep-blank", action="store_true",
                    help="train on the tokenizer's add_blank=0 sequence (what the model was trained on)")
    ap.add_argument("--out", default=str(OUT_DIR / "Tong.dur_head.npz"))
    args = ap.parse_args()

    reg = ModelRegistry(args.registry)
    model = reg.load(args.model, device="cpu", verbose=False)
    net = model.net

    rows = load_corpus()
    print(f"[corpus] {len(rows)} lines")

    # ---- encode every line once and cache the teacher target ----
    samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for tag, txt in rows:
        try:
            ids = tokenize_ids(model, txt, "ja" if tag == "ja" else "zh", args.keep_blank)
        except Exception:  # noqa: BLE001
            continue
        if not (2 <= len(ids) <= T_TEXT):
            continue
        h, x_mask = encode(net, ids)
        tgt = teacher_logw(net, h, x_mask, noise_scale=0.0)
        samples.append((h[0], x_mask[0, 0], tgt[0, 0]))
        for _ in range(args.noise_samples):
            tgt_n = teacher_logw(net, h, x_mask, noise_scale=0.8)
            samples.append((h[0], x_mask[0, 0], tgt_n[0, 0]))
    print(f"[data] usable lines={len(samples)} tokens={sum(int(s[1].sum()) for s in samples)}")

    rng = np.random.default_rng(0)
    order = rng.permutation(len(samples))
    n_val = max(1, len(samples) // 10)
    val_idx = set(order[:n_val].tolist())

    head = DurHead(hidden=192, mid=args.mid, k=args.kernel)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def batch_loss(idx: list[int]) -> torch.Tensor:
        # pad to the longest line in the batch: conv is position-wise, pad tokens are
        # excluded from the loss, so the padding value never leaks into real positions.
        L = max(samples[i][0].shape[1] for i in idx)
        hh = torch.zeros(len(idx), 192, L)
        m = torch.zeros(len(idx), 1, L)
        t = torch.zeros(len(idx), 1, L)
        for j, i in enumerate(idx):
            h, mask, tgt = samples[i]
            n = h.shape[1]
            hh[j, :, :n] = h
            m[j, 0, :n] = mask
            t[j, 0, :n] = tgt
        pred = head(hh)
        diff = (pred - t) * m
        return (diff * diff).sum() / m.sum().clamp_min(1.0)

    for ep in range(1, args.epochs + 1):
        head.train()
        idx = [i for i in order.tolist() if i not in val_idx]
        rng.shuffle(idx)
        tot, nb = 0.0, 0
        for k in range(0, len(idx), 32):
            opt.zero_grad()
            loss = batch_loss(idx[k:k + 32])
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()
        if ep % 10 == 0 or ep == args.epochs:
            head.eval()
            with torch.no_grad():
                vl = float(batch_loss(sorted(val_idx)))
            print(f"[train] epoch {ep:3d} train_mse={tot / max(nb, 1):.4f} val_mse={vl:.4f}")

    # ---- evaluate: frame count per sentence vs teacher ----
    head.eval()
    with torch.no_grad():
        presets = (("preset_ja", PRESET_JA), ("preset_zh", PRESET_ZH))
        for name, ids in presets:
            if args.keep_blank:
                ids = intersperse(ids)
            h, x_mask = encode(net, ids)
            pred = head(h)
            frames = float(torch.ceil(torch.exp(pred) * x_mask).sum())
            t_mu = float(torch.ceil(torch.exp(teacher_logw(net, h, x_mask, noise_scale=0.0)) * x_mask).sum())
            print(f"[eval] {name}: head={frames:.0f} frames  teacher(mu)={t_mu:.0f} frames  "
                  f"ratio={frames / t_mu:.2f}")

        errs = []
        for i in sorted(val_idx):
            h, mask, tgt = samples[i]
            pred = head(h.unsqueeze(0))
            t_frames = float(torch.ceil(torch.exp(tgt.unsqueeze(0).unsqueeze(0)) * mask).sum())
            p_frames = float(torch.ceil(torch.exp(pred) * mask).sum())
            errs.append(abs(p_frames - t_frames))
        print(f"[eval] held-out frame error: mean={np.mean(errs):.1f} p90={np.percentile(errs, 90):.1f} "
              f"max={np.max(errs):.1f} frames")

    state = {k: v.detach().numpy() for k, v in head.state_dict().items()}
    np.savez(args.out, **state, meta=json.dumps({"mid": args.mid, "kernel": args.kernel,
                                                 "epochs": args.epochs}))
    out = Path(args.out)
    print(f"[save] {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
