r"""Precompute the teacher durations for the two fixed phoneme sequences.

The app has no on-device G2P yet: it always synthesises the two baked presets
(Japanese 40 phonemes / Chinese 68).  Tong was trained with
``data.add_blank = true``, so the model's own input is the tokenizer output with
the pad symbol 0 interleaved (81 / 137 tokens).

For each preset this script runs the *real* duration predictor
``net.dp(..., reverse=True, noise_scale=0)`` and stores
``dur[i] = ceil(exp(logw[i]))`` padded to 512.  The .ms graph takes that vector
as a runtime input (``dur``), so the device reproduces the teacher's pacing
without running the spline / NonZero ops that MindSpore Lite cannot execute.

Outputs
-------
    models/Tong.dur_ja.npy  + .json   (81 tokens, 230 frames)
    models/Tong.dur_zh.npy  + .json   (137 tokens, 183 frames)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

VITS_ROOT = Path(r"<PROJECT_ROOT>\vits-upgrade")
sys.path.insert(0, str(VITS_ROOT))

from vits.loader import ModelRegistry  # noqa: E402

T_TEXT = 512
OUT_DIR = Path(r"<BUILD_DIR>\models")

PRESET_JA = [19, 23, 66, 22, 22, 58, 17, 26, 35, 17, 29, 10, 1, 67, 19, 18, 23, 65, 23, 29,
             10, 67, 17, 66, 17, 67, 26, 13, 65, 53, 19, 17, 12, 13, 25, 38, 60, 22, 13, 2]
PRESET_ZH = [26, 25, 57, 55, 42, 57, 65, 66, 30, 29, 13, 39, 64, 19, 55, 29, 10, 22, 64, 1,
             67, 26, 35, 55, 17, 22, 64, 26, 56, 18, 41, 22, 64, 67, 26, 55, 44, 67, 26, 56, 18,
             41, 22, 64, 26, 35, 56, 17, 65, 67, 26, 25, 57, 55, 44, 22, 64, 24, 55, 27, 65, 26,
             25, 56, 29, 23, 65, 2]


def intersperse(ids: list[int]) -> list[int]:
    out: list[int] = []
    for i in ids:
        out += [0, i]
    out.append(0)
    return out


@torch.no_grad()
def teacher_durations(net, ids: list[int], sid: int = 0) -> np.ndarray:
    x = torch.LongTensor([ids])
    L = len(ids)
    x_mask = torch.ones(1, 1, L)
    h = torch.transpose(net.enc_p.emb(x) * math.sqrt(net.enc_p.hidden_channels), 1, -1)
    h = net.enc_p.encoder(h * x_mask, x_mask)
    g = net.emb_g(torch.LongTensor([sid])).unsqueeze(-1)
    logw = net.dp(h, x_mask, g=g, reverse=True, noise_scale=0.0)
    return torch.ceil(torch.exp(logw) * x_mask)[0, 0].numpy().astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Tong")
    ap.add_argument("--registry", default=str(VITS_ROOT / "registry.json"))
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    reg = ModelRegistry(args.registry)
    model = reg.load(args.model, device="cpu", verbose=False)
    net = model.net
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for lang, base in (("ja", PRESET_JA), ("zh", PRESET_ZH)):
        ids = intersperse(base)
        dur = teacher_durations(net, ids)
        print(f"[{lang}] tokens={len(ids)} total={dur.sum():.0f} frames "
              f"({dur.sum() * 256 / 22050:.3f}s)")
        padded = np.zeros(T_TEXT, dtype=np.float32)
        padded[:len(dur)] = dur
        np.save(out / f"Tong.dur_{lang}.npy", padded)
        (out / f"Tong.dur_{lang}.json").write_text(json.dumps({
            "lang": lang,
            "tokens": len(ids),
            "total": float(dur.sum()),
            "ids": ids,
            "dur": [float(v) for v in dur],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{lang}] -> Tong.dur_{lang}.npy/.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
