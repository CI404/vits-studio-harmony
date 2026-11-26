# -*- coding: utf-8 -*-
"""Device evidence: WAV stats + a spectrogram panel for the G2P acceptance runs.

Runs with the bundled python (numpy + Pillow):
    python make_evidence.py
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
OUT = r'<BUILD_DIR>\out\evidence'
DOC = r'<BUILD_DIR>\docs\evidence'

CASES = [
    ('ja', 'これからたんさくにでかけます。', 'g2p_ja2.wav', 150, 146),
    ('zh', '今天的风有点大，我们早点回去吧。', 'g2p_zh1_final.wav', 200, 204),
    ('ja', 'すこしやすみましょう。', 'g2p_ja3.wav', 103, 101),
]


def read_wav(path):
    with wave.open(path, 'rb') as f:
        sr = f.getframerate()
        n = f.getnframes()
        ch = f.getnchannels()
        raw = f.readframes(n)
    x = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    if ch == 2:
        x = x.reshape(-1, 2).mean(axis=1)
    return sr, x


def log_spec(x, sr, n_fft=1024, hop=256, bins=96):
    win = np.hanning(n_fft).astype(np.float32)
    frames = 1 + max(0, (len(x) - n_fft) // hop)
    out = np.zeros((frames, bins), dtype=np.float32)
    for i in range(frames):
        seg = x[i * hop:i * hop + n_fft] * win
        mag = np.abs(np.fft.rfft(seg))[: bins]
        out[i] = np.log1p(mag)
    # per-utterance normalisation
    mx = out.max() if out.size else 0
    if mx > 0:
        out = out / mx
    return out


def colorize(mat):
    """mat [frames, bins] -> RGB image, time on x."""
    img = np.clip(mat.T, 0, 1)  # [bins, frames]
    # simple viridis-like ramp
    r = np.clip(1.6 * img - 0.2, 0, 1)
    g = np.clip(1.4 * img - 0.35, 0, 1)
    b = np.clip(0.6 + 0.4 * np.sin(3.0 * img), 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray((rgb[::-1] * 255).astype(np.uint8), 'RGB')


def main():
    os.makedirs(DOC, exist_ok=True)
    stats = []
    panels = []
    for lang, text, fname, dev_frames, onnx_frames in CASES:
        path = os.path.join(OUT, fname)
        sr, x = read_wav(path)
        dur = len(x) / sr
        peak = float(np.abs(x).max()) if len(x) else 0.0
        rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
        spec = log_spec(x, sr)
        img = colorize(spec).resize((720, 200))
        panels.append((lang, text, img, dur, dev_frames, onnx_frames, peak, rms, len(x)))
        stats.append({
            'lang': lang, 'text': text, 'wav': path,
            'sample_rate': sr, 'samples': len(x), 'seconds': round(dur, 3),
            'peak': round(peak, 4), 'rms': round(rms, 4),
            'mel_frames_device': dev_frames, 'mel_frames_desktop_onnx': onnx_frames,
            'frame_diff_pct': round(100 * (dev_frames - onnx_frames) / onnx_frames, 2),
            'device_seconds': round(dev_frames * 256 / 22050, 3),
        })
    W = 760
    H = 40 + len(panels) * 250
    canvas = Image.new('RGB', (W, H), (11, 13, 18))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 14)
    except Exception:
        font = ImageFont.load_default()
    y = 10
    for lang, text, img, dur, dev, onnx, peak, rms, n in panels:
        label = f'{lang} | {text[:34]} | {dur:.2f}s | mel {dev} vs ONNX {onnx}'
        draw.text((14, y), label, fill=(220, 228, 244), font=font)
        canvas.paste(img, (14, y + 20))
        y += 250
    canvas.save(os.path.join(DOC, 'spectro_g2p.png'))
    json.dump(stats, open(os.path.join(DOC, 'g2p_wav_stats.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    for s in stats:
        print(f'{s["lang"]} {s["text"]}  {s["seconds"]}s  {s["samples"]} samples  '
              f'mel {s["mel_frames_device"]} vs ONNX {s["mel_frames_desktop_onnx"]} '
              f'({s["frame_diff_pct"]:+.2f}%)')
    print('wrote', os.path.join(DOC, 'spectro_g2p.png'), 'and g2p_wav_stats.json')


if __name__ == '__main__':
    raise SystemExit(main())
