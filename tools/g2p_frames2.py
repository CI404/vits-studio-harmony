# -*- coding: utf-8 -*-
"""§19 frame-count acceptance: device G2P durations vs the desktop teacher.

For each model pack (`model.json` + `g2p_dur_*.json`) and a set of sentences that
are **not** in the duration-corpus, this:

  1. runs the *same* `G2pCore.ets` on Node against the pack (its own symbols,
     cleaner and duration table) -> device ids + dur sum  (what the phone does)
  2. runs the model's own duration predictor (`dp`, noise_scale_w=0) on those
     ids -> the frame count the desktop graph produces for the same tokens
  3. reports the difference (acceptance: < 10 %)

    python tools/g2p_frames2.py            -> models/g2p/frames2.json + table
"""
from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, r'<PROJECT_ROOT>\vits-upgrade')

import torch  # noqa: E402
from vits.loader import ModelRegistry  # noqa: E402

TOOLS = r'<BUILD_DIR>\tools'
MODELS_DIR = r'<BUILD_DIR>\models\g2p'
TABLE_DIR = r'<BUILD_DIR>\app\entry\src\main\resources\rawfile\g2p'
OUT_DIR = r'<BUILD_DIR>\out\packs'

#: (registry model, pack dir, sid)  — packs built by tools/make_ondevice_model.py
PACKS = {
    'Tong': (os.path.join(OUT_DIR, 'tong', '_work', 'tong'), 0),
    'HK416': (os.path.join(OUT_DIR, 'hk416', '_work', 'hk416'), 0),
    'xya': (os.path.join(OUT_DIR, 'xya', '_work', 'xya'), 0),
}

#: the acceptance sentences: kanji / natural Chinese, held out from the fit
CASES = {
    'zh': [
        '指挥官，我们需要立刻转移阵地。',
        '这次任务的成功率只有三成。',
        '请把研究报告放在我的桌上。',
    ],
    'ja': [
        '今日はとてもいい天気ですね。',
        'この作戦の成功率は三割しかない。',
        '報告書を私の机の上に置いてください。',
    ],
}


@torch.no_grad()
def teacher_durations(net, ids, sid=0):
    x = torch.LongTensor([ids])
    L = len(ids)
    x_mask = torch.ones(1, 1, L)
    h = torch.transpose(net.enc_p.emb(x) * math.sqrt(net.enc_p.hidden_channels), 1, -1)
    h = net.enc_p.encoder(h * x_mask, x_mask)
    g = net.emb_g(torch.LongTensor([sid])).unsqueeze(-1)
    logw = net.dp(h, x_mask, g=g, reverse=True, noise_scale=0.0)
    return torch.ceil(torch.exp(logw) * x_mask)[0, 0].numpy().astype("float32")


def run_pack(model_name: str, pack_dir: str, sid: int):
    if not os.path.isdir(pack_dir):
        return None
    cases = [{'id': f'{lang}{i}', 'lang': lang, 'text': t}
             for lang, items in CASES.items() for i, t in enumerate(items)]
    cases_path = os.path.join(MODELS_DIR, f'frames2_cases_{model_name}.json')
    out_path = os.path.join(MODELS_DIR, f'frames2_{model_name}.json')
    json.dump(cases, open(cases_path, 'w', encoding='utf-8'), ensure_ascii=False)
    subprocess.run(['node', os.path.join(TOOLS, 'g2p_pack_node.mjs'),
                    TABLE_DIR, pack_dir, cases_path, out_path], check=True)
    dev = json.load(open(out_path, encoding='utf-8'))
    reg = ModelRegistry(r'<PROJECT_ROOT>\vits-upgrade\registry.json')
    net = reg.load(model_name, device='cpu', verbose=False).net
    rows = []
    for c in dev['cases']:
        teacher = teacher_durations(net, c['ids'], sid)
        frames = float(teacher.sum())
        diff = 100.0 * (c['durSum'] - frames) / frames
        rows.append({
            'model': model_name, 'id': c['id'], 'lang': c['lang'], 'text': c['text'],
            'phonemes': c['phonemes'], 'tokens': c['tokens'],
            'device_frames': round(c['durSum'], 2), 'desktop_frames': round(frames, 2),
            'diff_pct': round(diff, 2), 'dev_seconds': round(c['durSum'] * 256 / 22050, 3),
            'desktop_seconds': round(frames * 256 / 22050, 3),
            'kept': c['kept'], 'dropped': c['dropped'], 'lost': c['lost'],
            'dur_symbols': c['durTable'],
        })
    return {'model': dev['model'], 'rows': rows}


def main():
    all_out = {}
    for name, (pack, sid) in PACKS.items():
        res = run_pack(name, pack, sid)
        if res is None:
            print(f'[{name}] 跳过：没有包 {pack}')
            continue
        all_out[name] = res
        m = res['model']
        print(f"[{name}] cleaner={m['cleaner']} fe={m['fe']} symbols={m['symbols']} "
              f"packDur={m['hasPackDur']}")
        for r in res['rows']:
            print(f"  [{r['lang']}] {r['text'][:22]}  tokens={r['tokens']:3d} "
                  f"device={r['device_frames']:6.1f} desktop={r['desktop_frames']:6.1f} "
                  f"({r['desktop_seconds']:.2f}s) diff={r['diff_pct']:+.2f}% "
                  f"{'PASS' if abs(r['diff_pct']) < 10 else 'FAIL'}"
                  f"{f'  丢弃={r[chr(108)+chr(111)+chr(115)+chr(116)]}' if r['dropped'] else ''}")
    json.dump(all_out, open(os.path.join(MODELS_DIR, 'frames2.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('wrote', os.path.join(MODELS_DIR, 'frames2.json'))


if __name__ == '__main__':
    main()
