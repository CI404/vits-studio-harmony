# -*- coding: utf-8 -*-
"""Build the on-device duration model from the teacher duration predictor.

The ids are produced by the *device* G2P (`g2p_ref.py`), so the model is fitted
to exactly the token sequences the phone feeds to text2mel:
  - zh: unspaced natural sentences (jieba word spaces are part of the ids)
  - ja: hiragana sentences (no bunsetsu spaces / accent arrows, like the device)

Two layers, both shipped in rawfile/g2p/dur_<lang>.json:
  * `ids` / `blank`  per-token mean frames (the "按音素查表" shape)
  * `reg`            small ridge model on token counts that predicts the total
                     frame count; per-token values are scaled so they sum to it
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

VITS_ROOT = Path(r'<PROJECT_ROOT>\vits-upgrade')
sys.path.insert(0, str(VITS_ROOT))
sys.path.insert(0, r'<BUILD_DIR>\tools')

from vits.loader import ModelRegistry  # noqa: E402
import g2p_ref  # noqa: E402

BASE = r'<PROJECT_ROOT>\dataset_tong'
RAWFILE = r'<BUILD_DIR>\app\entry\src\main\resources\rawfile\g2p'
MODELS = r'<BUILD_DIR>\models\g2p'
random.seed(20261126)
# ridge strength: zh has 150 train sentences, ja only 53 -> more regularisation
LAMBDA = {'zh': 10.0, 'ja': 50.0}

T = g2p_ref.prepare()
PUNCT_IDS = {T['sym_index'][c] for c in ',.!?-~\u2026'}
g2p_ref.PUNCT_IDS = PUNCT_IDS


def load_corpus():
    zh, ja = [], []
    for f, dst in (('t_transcript_zh_1.csv', zh), ('t_transcript_zh_2.csv', zh),
                   ('t_transcript_ja_1.csv', ja), ('t_transcript_ja_2.csv', ja)):
        with open(os.path.join(BASE, f), encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                t = r['text'].strip()
                if t:
                    dst.append(t)
    random.shuffle(zh)
    random.shuffle(ja)
    return zh, ja


def ja_to_kana(text):
    import pyopenjtalk
    return g2p_ref.katakana_to_hiragana(pyopenjtalk.g2p(text, kana=True)).replace(' ', '')


@torch.no_grad()
def teacher_durations(net, ids, sid=0):
    x = torch.LongTensor([ids])
    L = len(ids)
    x_mask = torch.ones(1, 1, L)
    h = torch.transpose(net.enc_p.emb(x) * math.sqrt(net.enc_p.hidden_channels), 1, -1)
    h = net.enc_p.encoder(h * x_mask, x_mask)
    g = net.emb_g(torch.LongTensor([sid])).unsqueeze(-1)
    logw = net.dp(h, x_mask, g=g, reverse=True, noise_scale=0.0)
    return torch.ceil(torch.exp(logw) * x_mask)[0, 0].numpy().astype(np.float32)


def build_records(net, texts, lang):
    recs = []
    for text in texts:
        ph = g2p_ref.zh_phonemes(text, T) if lang == 'zh' else g2p_ref.ja_phonemes(text, T)
        ids = g2p_ref.intersperse(g2p_ref.phonemes_to_ids(ph, T))
        if 4 <= len(ids) <= 480:
            dur = teacher_durations(net, ids)
            recs.append({'text': text, 'phonemes': ph, 'ids': ids,
                         'dur': [int(v) for v in dur], 'total': int(dur.sum())})
    return recs


def counts(rec):
    d = {}
    for k, tid in enumerate(rec['ids']):
        d[f'i{tid}'] = d.get(f'i{tid}', 0) + 1
        if tid == 0:
            d[f'b{g2p_ref.blank_class(rec["ids"], k, PUNCT_IDS)}'] = \
                d.get(f'b{g2p_ref.blank_class(rec["ids"], k, PUNCT_IDS)}', 0) + 1
    return d


def fit_lut(recs, min_count=5):
    sums, cnt, vals = {}, {}, []
    for r in recs:
        for k, d in enumerate(r['dur']):
            tid = r['ids'][k]
            key = str(tid) if tid != 0 else 'b' + str(g2p_ref.blank_class(r['ids'], k, PUNCT_IDS))
            sums[key] = sums.get(key, 0.0) + float(d)
            cnt[key] = cnt.get(key, 0) + 1
            vals.append(float(d))
    gm = float(np.mean(vals))
    lut = {k: sums[k] / cnt[k] for k in sums if cnt[k] >= min_count}
    return lut, gm


def fit_reg(recs, lam):
    keys = set()
    for r in recs:
        keys.update(counts(r).keys())
    keys = sorted(keys)
    X = np.stack([np.array([counts(r).get(k, 0) for k in keys] + [1.0], dtype=float)
                  for r in recs])
    Y = np.array([r['total'] for r in recs], dtype=float)
    w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    return keys, w


def predict_total(rec, keys, w):
    x = np.array([counts(rec).get(k, 0) for k in keys] + [1.0], dtype=float)
    return float(x @ w)


def lut_total(rec, lut, gm):
    s = 0.0
    for k, tid in enumerate(rec['ids']):
        key = str(tid) if tid != 0 else 'b' + str(g2p_ref.blank_class(rec['ids'], k, PUNCT_IDS))
        s += lut.get(key, gm)
    return s


def report(name, recs, keys, w):
    errs = np.array([abs(predict_total(r, keys, w) - r['total']) / r['total'] for r in recs])
    print(f'  {name}: mean {errs.mean()*100:.1f}%  median {np.median(errs)*100:.1f}%  '
          f'p90 {np.percentile(errs,90)*100:.1f}%  within10% {(errs<0.1).mean()*100:.0f}%')
    return errs


def main():
    zh, ja = load_corpus()
    print('corpus zh', len(zh), 'ja', len(ja))
    reg = ModelRegistry(str(VITS_ROOT / 'registry.json'))
    net = reg.load('Tong', device='cpu', verbose=False).net
    Path(MODELS).mkdir(parents=True, exist_ok=True)

    corpora = {
        'zh': ([t.replace(' ', '') for t in zh[:160]], [t.replace(' ', '') for t in zh[160:]]),
        'ja': ([ja_to_kana(t) for t in ja[:60]], [ja_to_kana(t) for t in ja[60:]]),
    }
    out = {}
    for lang in ('zh', 'ja'):
        cache = os.path.join(MODELS, f'dur_dev_records_{lang}.json')
        if os.path.exists(cache):
            data = json.load(open(cache, encoding='utf-8'))
            train, test = data['train'], data['test']
            print(f'[{lang}] cached records train={len(train)} test={len(test)}')
        else:
            print(f'[{lang}] teacher durations ...')
            train = build_records(net, corpora[lang][0], lang)
            test = build_records(net, corpora[lang][1], lang)
            json.dump({'train': train, 'test': test}, open(cache, 'w', encoding='utf-8'),
                      ensure_ascii=False)
            print(f'[{lang}] records train={len(train)} test={len(test)}')

        lut, gm = fit_lut(train)
        keys, w = fit_reg(train, LAMBDA[lang])
        print(f'  lut keys {len(lut)} fallback {gm:.2f}; reg features {len(keys)}')
        report(f'{lang} LUT train', train, keys, w)
        report(f'{lang} LUT+reg test', test, keys, w)
        out[lang] = {
            'lambda': LAMBDA[lang], 'train': len(train), 'test': len(test),
            'lut': {k: round(v, 3) for k, v in lut.items()},
            'reg': {k: round(float(v), 4) for k, v in zip(keys + ['intercept'], w)},
            'test_sentences': [
                {'text': r['text'][:50], 'tokens': len(r['ids']), 'teacher_frames': r['total'],
                 'pred_frames': round(predict_total(r, keys, w), 1)}
                for r in test],
        }
        dur = {'lang': lang, 'fallback': round(gm, 4),
               'ids': {k: round(v, 4) for k, v in lut.items() if not k.startswith('b')},
               'blank': {k: round(v, 4) for k, v in lut.items() if k.startswith('b')},
               'reg': {'keys': keys, 'weights': [round(float(v), 6) for v in w]}}
        for d in (RAWFILE, MODELS):
            Path(d).mkdir(parents=True, exist_ok=True)
            with open(os.path.join(d, f'dur_{lang}.json'), 'wb') as f:
                f.write(json.dumps(dur, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
    json.dump(out, open(os.path.join(MODELS, 'dur_report.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('wrote dur_zh.json / dur_ja.json / dur_report.json')


if __name__ == '__main__':
    raise SystemExit(main())
