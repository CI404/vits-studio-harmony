# -*- coding: utf-8 -*-
"""Evaluate a duration table on the §19 hold-out corpus (30 zh + 30 ja).

For every case: device ids (G2pCore via Node) -> the model's own duration
predictor (`dp`, noise_scale_w=0) = desktop frames; the pack/builtin duration
table = device frames.  Reports mean/max relative error and the share within 10%.

    python tools/g2p_dur_eval.py <model> <pack dir> [<corpus2.json>]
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
from vits.loader import ModelRegistry  # noqa: E402

TOOLS = r'<BUILD_DIR>\tools'
MODELS_DIR = r'<BUILD_DIR>\models\g2p'
TABLE_DIR = r'<BUILD_DIR>\app\entry\src\main\resources\rawfile\g2p'
CORPUS = os.path.join(TOOLS, 'g2p_corpus2.json')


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


def main():
    model = sys.argv[1]
    pack = sys.argv[2]
    corpus_path = sys.argv[3] if len(sys.argv) > 3 else CORPUS
    corpus = [c for c in json.load(open(corpus_path, encoding='utf-8')) if c['model'] == model]
    cases = [{'id': c['line'], 'lang': c['lang'], 'text': c['desktop']} for c in corpus]
    # `desktop` (kanji) is what a user types; the device kanji/kana pipeline reads it
    cases_path = os.path.join(MODELS_DIR, f'dureval_cases_{model}.json')
    out_path = os.path.join(MODELS_DIR, f'dureval_{model}.json')
    json.dump(cases, open(cases_path, 'w', encoding='utf-8'), ensure_ascii=False)
    subprocess.run(['node', os.path.join(TOOLS, 'g2p_pack_node.mjs'),
                    TABLE_DIR, pack, cases_path, out_path], check=True)
    dev = json.load(open(out_path, encoding='utf-8'))
    reg = ModelRegistry(r'<PROJECT_ROOT>\vits-upgrade\registry.json')
    net = reg.load(model, device='cpu', verbose=False).net
    per_lang: dict = {}
    detail = []
    for c in dev['cases']:
        teacher = teacher_durations(net, c['ids'], 0)
        frames = float(teacher.sum())
        diff = 100.0 * (c['durSum'] - frames) / max(frames, 1e-6)
        slot = per_lang.setdefault(c['lang'], [])
        slot.append(diff)
        detail.append({'id': c['id'], 'lang': c['lang'], 'tokens': c['tokens'],
                       'device': round(c['durSum'], 1), 'desktop': round(frames, 1),
                       'diff_pct': round(diff, 2)})
    print(f'[{model}] pack={pack} cleaner={dev["model"]["cleaner"]} fe={dev["model"]["fe"]} '
          f'symbols={dev["model"]["symbols"]} packDur={dev["model"]["hasPackDur"]}')
    for lang, ds in per_lang.items():
        a = np.array(ds)
        print(f'  {lang}: n={len(a)} mean|err|={np.abs(a).mean():.1f}% '
              f'median={np.median(np.abs(a)):.1f}% p90={np.percentile(np.abs(a), 90):.1f}% '
              f'within10%={100 * (np.abs(a) < 10).mean():.0f}%')
    json.dump({'model': model, 'per_lang': {k: v for k, v in per_lang.items()},
               'detail': detail},
              open(os.path.join(MODELS_DIR, f'dureval_{model}.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
