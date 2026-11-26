# -*- coding: utf-8 -*-
"""Compare the device frame count (G2P + duration LUT) with the desktop ONNX.

Desktop reference = the original `Tong.text2mel.onnx` (the graph that still has
the random duration predictor) with `noise_scale_w = 0`, i.e. the teacher's
deterministic durations for the *same* add_blank ids.  Frames = y_lengths.

    python compare_frames.py            # fixed acceptance sentences
    python compare_frames.py "文本" --lang zh
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, r'<BUILD_DIR>\tools')
import g2p_ref  # noqa: E402

ONNX = r'<BUILD_DIR>\models\Tong.text2mel.onnx'
OUT = r'<BUILD_DIR>\models\g2p\frame_compare.json'
T = g2p_ref.prepare()
PUNCT_IDS = {T['sym_index'][c] for c in ',.!?-~\u2026'}


class DesktopOnnx:
    def __init__(self, path=ONNX):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        self.ins = [i.name for i in self.sess.get_inputs()]
        print('onnx inputs:', self.ins)
        self.outs = [o.name for o in self.sess.get_outputs()]
        print('onnx outputs:', self.outs)

    def run(self, ids, noise_w=0.0, length_scale=1.0):
        x = np.zeros((1, 512), dtype=np.int64)
        x[0, :len(ids)] = np.array(ids, dtype=np.int64)
        feed = {'x': x, 'x_lengths': np.array([len(ids)], dtype=np.int64),
                'sid': np.array([0], dtype=np.int64),
                'noise_scale_w': np.array(noise_w, dtype=np.float32),
                'length_scale': np.array(length_scale, dtype=np.float32)}
        res = dict(zip(self.outs, self.sess.run(None, feed)))
        frames = int(np.round(res['y_lengths'][0]))
        return frames, res


def frames_for(text: str, lang: str, onnx: DesktopOnnx, speed=1.0):
    ph = g2p_ref.zh_phonemes(text, T) if lang == 'zh' else g2p_ref.ja_phonemes(text, T)
    ids = g2p_ref.intersperse(g2p_ref.phonemes_to_ids(ph, T))
    cut = ids[:510] if len(ids) > 511 else ids
    table = T['dur_zh'] if lang == 'zh' else T['dur_ja']
    dur = g2p_ref.token_durations(cut, table, PUNCT_IDS)
    dev_frames = float(sum(dur)) / speed
    onnx_frames, _ = onnx.run(cut, noise_w=0.0, length_scale=1.0 / speed)
    return {
        'text': text, 'lang': lang, 'phonemes': ph, 'tokens': len(cut),
        'device_frames': round(dev_frames, 1), 'onnx_frames': onnx_frames,
        'diff_pct': round(100 * (dev_frames - onnx_frames) / onnx_frames, 2),
        'device_seconds': round(dev_frames * 256 / 22050, 3),
        'onnx_seconds': round(onnx_frames * 256 / 22050, 3),
    }


ACCEPT = [
    ('zh', '今天的风有点大，我们早点回去吧。'),
    ('zh', '请把窗户关上，外面下雨了。'),
    ('ja', 'これからたんさくにでかけます。'),
    ('ja', 'すこしやすみましょう。'),
    ('ja', 'きょうはとてもいいひですね。'),
    ('zh', '系统已经启动，请稍等片刻。'),
    ('ja', 'おかえりなさい、こまんだー。'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('text', nargs='?')
    ap.add_argument('--lang', default='zh')
    ap.add_argument('--speed', type=float, default=1.0)
    args = ap.parse_args()
    onnx = DesktopOnnx()
    rows = []
    cases = [(args.lang, args.text)] if args.text else ACCEPT
    for lang, text in cases:
        r = frames_for(text, lang, onnx, args.speed)
        rows.append(r)
        print(f'[{lang}] {text}')
        print(f'  phonemes : {r["phonemes"]}')
        print(f'  tokens   : {r["tokens"]}')
        print(f'  device   : {r["device_frames"]:7.1f} frames  ({r["device_seconds"]} s)')
        print(f'  onnx     : {r["onnx_frames"]:7d} frames  ({r["onnx_seconds"]} s)')
        print(f'  diff     : {r["diff_pct"]:+.2f}%   {"PASS" if abs(r["diff_pct"]) < 10 else "FAIL"}')
    if not args.text:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(rows, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('wrote', OUT)


if __name__ == '__main__':
    raise SystemExit(main())
