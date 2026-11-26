r"""Build per-language phoneme duration LUTs for the static text2mel graph.

Why
---
`export_text2mel_static.py lut` averages ``E[ceil(exp(logw))]`` over the whole
`dataset_tong` corpus.  That corpus is dominated by Chinese lines, while the
model speaks Japanese noticeably slower (109 vs 59 frames for the same 40
tokens).  One global table therefore makes Japanese sound rushed.

This script splits the corpus by *language of the line* (kana => ja, otherwise
zh), re-runs the model's own stochastic duration predictor (the teacher) and
writes one table per language:

    Tong.dur_lut_ja.npy / Tong.dur_lut_ja.json
    Tong.dur_lut_zh.npy / Tong.dur_lut_zh.json

The tables are meant to be fed to the .ms as a runtime `dur_lut[68]` input, so a
single text2mel model serves both languages (the UI picks the table).

Typical use
-----------
    python tools\build_lut_lang.py --samples 4 --limit 400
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

from vits import commons  # noqa: E402
from vits.loader import ModelRegistry  # noqa: E402

T_TEXT = 512
DATASET = Path(r"<PROJECT_ROOT>\dataset_tong")
OUT_DIR = Path(r"<BUILD_DIR>\models")

# The 40-token preset ids baked into the app (VitsEngine.PRESET_IDS).
PRESET_JA = [19, 23, 66, 22, 22, 58, 17, 26, 35, 17, 29, 10, 1, 67, 19, 18, 23, 65, 23, 29,
             10, 67, 17, 66, 17, 67, 26, 13, 65, 53, 19, 17, 12, 13, 25, 38, 60, 22, 13, 2]
PRESET_ZH = [26, 25, 57, 55, 42, 57, 65, 66, 30, 29, 13, 39, 64, 19, 55, 29, 10, 22, 64, 1,
             67, 26, 35, 55, 17, 22, 64, 26, 56, 18, 41, 22, 64, 67, 26, 55, 44, 67, 26, 56, 18,
             41, 22, 64, 26, 35, 56, 17, 65, 67, 26, 25, 57, 55, 44, 22, 64, 24, 55, 27, 65, 26,
             25, 56, 29, 23, 65, 2]


def has_kana(text: str) -> bool:
    for ch in text:
        o = ord(ch)
        if (0x3040 <= o <= 0x309F) or (0x30A0 <= o <= 0x30FF):
            return True
    return False


def load_lines(limit: int) -> list[tuple[str, str]]:
    """[(lang, text)] with lang derived from the line content (kana => ja)."""
    rows: list[tuple[str, str]] = []
    for csv in sorted(DATASET.glob("*.csv")):
        try:
            raw = csv.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in raw[1:]:
            parts = line.split(",")
            if len(parts) < 4:
                continue
            txt = parts[3].strip()
            if not txt:
                continue
            rows.append(("ja" if has_kana(txt) else "zh", txt))
            if limit > 0 and len(rows) >= limit:
                return rows
    return rows


def teacher_frames(net, ids: list[int], sid: int = 0, samples: int = 4,
                   noise_scale: float = 0.8) -> np.ndarray:
    """Mean per-token ``ceil(exp(logw))`` over `samples` noisy draws -> [len(ids)]."""
    x = torch.LongTensor([ids])
    x_len = torch.LongTensor([len(ids)])
    sid_t = torch.LongTensor([sid])
    with torch.no_grad():
        x_mask = commons.sequence_mask(x_len, x.size(1)).unsqueeze(1).to(torch.float32)
        h = torch.transpose(net.enc_p.emb(x) * math.sqrt(net.enc_p.hidden_channels), 1, -1)
        h = net.enc_p.encoder(h * x_mask, x_mask)
        g = net.emb_g(sid_t).unsqueeze(-1)
        w_sum = np.zeros(len(ids), dtype=np.float64)
        for _ in range(samples):
            logw = net.dp(h, x_mask, g=g, reverse=True, noise_scale=noise_scale)
            w_sum += torch.ceil(torch.exp(logw) * x_mask)[0, 0].numpy()
    return w_sum / samples


def tokenize_ids(model, text: str, lang: str, keep_blank: bool = False) -> list[int]:
    """Tokenize the way the *app* feeds the graph.

    `add_blank` is true in the Tong config, so `Model.tokenize` interleaves the
    pad symbol 0 between phonemes.  The app's preset ids have no 0 (they came
    from the original no-blank export), and the model's duration predictor was
    evidently trained without them: blanks get ~3 frames each (i.e. 1.5 s of
    silence for a 40-token line).  We therefore strip the pad symbol.
    """
    ids, _ = model.tokenize(text, lang=lang)
    if not keep_blank:
        ids = [i for i in ids if i != 0]
    return ids


def build(model, lang: str, rows: list[tuple[str, str]], samples: int,
          keep_blank: bool = False) -> dict:
    net = model.net
    n_vocab = net.enc_p.emb.num_embeddings
    acc = np.zeros(n_vocab, dtype=np.float64)
    cnt = np.zeros(n_vocab, dtype=np.float64)
    per_sentence_frames: list[float] = []
    used = 0
    for tag, txt in rows:
        if tag != lang:
            continue
        try:
            ids = tokenize_ids(model, txt, "ja" if lang == "ja" else "zh", keep_blank)
        except Exception:  # noqa: BLE001
            continue
        if len(ids) < 2 or len(ids) > T_TEXT:
            continue
        w = teacher_frames(net, ids, samples=samples)
        idarr = np.asarray(ids, dtype=np.int64)
        np.add.at(acc, idarr, w)
        np.add.at(cnt, idarr, 1.0)
        per_sentence_frames.append(float(np.ceil(w.sum())))
        used += 1
        if used % 100 == 0:
            print(f"  [{lang}] .. {used} sentences", flush=True)
    seen = cnt > 0
    lut = np.zeros(n_vocab, dtype=np.float32)
    global_mean = float(acc[seen].sum() / cnt[seen].sum()) if seen.any() else 2.5
    lut[seen] = (acc[seen] / cnt[seen]).astype(np.float32)
    lut[~seen] = global_mean
    lut = np.clip(lut, 1.0, 40.0)
    # tokens with no evidence fall back to that language's own mean
    print(f"[lut:{lang}] sentences={used} n_vocab={n_vocab} "
          f"mean={global_mean:.3f} frames/token unseen={int((~seen).sum())}")
    return {
        "lang": lang,
        "n_vocab": int(n_vocab),
        "sentences": used,
        "frames_per_token": round(global_mean, 4),
        "frames_mean_per_sentence": round(float(np.mean(per_sentence_frames)), 2) if per_sentence_frames else 0.0,
        "seen": int(seen.sum()),
        "lut": [round(float(v), 6) for v in lut],
        "_raw": lut,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Tong")
    ap.add_argument("--registry", default=str(VITS_ROOT / "registry.json"))
    ap.add_argument("--limit", type=int, default=0, help="0 = every corpus line")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--keep-blank", action="store_true",
                    help="keep the pad symbol 0 that add_blank inserts (diagnostics only)")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()

    rows = load_lines(args.limit)
    n_ja = sum(1 for t, _ in rows if t == "ja")
    print(f"[corpus] lines={len(rows)} ja={n_ja} zh={len(rows) - n_ja}")

    reg = ModelRegistry(args.registry)
    model = reg.load(args.model, device="cpu", verbose=False)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables: dict[str, np.ndarray] = {}
    for lang in ("ja", "zh"):
        info = build(model, lang, rows, args.samples, args.keep_blank)
        lut = info.pop("_raw")
        tables[lang] = lut
        npy = out_dir / f"Tong.dur_lut_{lang}.npy"
        js = out_dir / f"Tong.dur_lut_{lang}.json"
        np.save(npy, lut)
        js.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[lut:{lang}] -> {npy.name} ({npy.stat().st_size} B), {js.name}")

    # ---- report: preset frame counts under each table, plus the teacher truth ----
    for name, ids in (("tong_ja", PRESET_JA), ("tong_zh", PRESET_ZH)):
        ids = [0 if i == 0 else i for i in ids]
        print(f"\n[preset] {name} tokens={len(ids)}")
        for lang in ("ja", "zh"):
            frames = float(sum(tables[lang][i] for i in ids))
            print(f"   lut_{lang:2s} -> {frames:7.1f} frames")
        w_stoch = teacher_frames(model.net, ids, samples=16)
        w_mu = teacher_frames(model.net, ids, samples=1, noise_scale=0.0)
        print(f"   teacher noise=0.8 (16 draws) -> {float(np.ceil(w_stoch.sum())):.0f} frames "
              f"(mean per token {float(w_stoch.mean()):.2f})")
        print(f"   teacher noise=0.0 (mu)        -> {float(np.ceil(w_mu.sum())):.0f} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
