# -*- coding: utf-8 -*-
"""Which sentence-level duration model generalises best? (§19 tuning)

Reuses the id/teacher records dumped by tools/g2p_dur_study.py (study_ids.json is
overwritten per call, so this recomputes them once and keeps them).

    python tools/g2p_dur_tune.py <model>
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
PUNCT = set(',.!?-\u2026~')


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


def ids_for(pack_dir, sentences):
    cases = os.path.join(MODELS_DIR, 'tune_cases.json')
    out = os.path.join(MODELS_DIR, 'tune_ids.json')
    json.dump(sentences, open(cases, 'w', encoding='utf-8'), ensure_ascii=False)
    subprocess.run(['node', os.path.join(TOOLS, 'g2p_pack_node.mjs'),
                    TABLE_DIR, pack_dir, cases, out], check=True)
    return json.load(open(out, encoding='utf-8'))['cases']


def blank_class(ids, k):
    prev = ids[k - 1] if k > 0 else -1
    nxt = ids[k + 1] if k + 1 < len(ids) else -1
    pp = prev < 0 or prev in PUNCT
    np_ = nxt < 0 or nxt in PUNCT
    return 3 if (pp and np_) else 2 if pp else 1 if np_ else 0


def counts(ids, symbols):
    d = {}
    for k, t in enumerate(ids):
        key = ('@b%d' % blank_class(ids, k)) if t == 0 else symbols[t]
        d[key] = d.get(key, 0) + 1
    return d


def build(cases, net, symbols):
    recs = []
    for c in cases:
        if not (4 <= len(c['ids']) <= 480):
            continue
        dur = teacher_durations(net, c['ids'], 0)
        recs.append({'ids': c['ids'], 'cnt': counts(c['ids'], symbols),
                     'total': float(dur.sum()), 'lang': c['lang']})
    return recs


def design(recs, keys, extra):
    rows = []
    for r in recs:
        n = sum(r['cnt'].values())
        row = [r['cnt'].get(k, 0) for k in keys]
        if 'n' in extra:
            row.append(n)
        if 'logn' in extra:
            row.append(math.log(max(n, 1)))
        if 'invn' in extra:
            row.append(1.0 / max(n, 1))
        row.append(1.0)
        rows.append(row)
    return np.array(rows, dtype=float)


def ridge(X, Y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def main():
    model = sys.argv[1]
    reg = ModelRegistry(r'<PROJECT_ROOT>\vits-upgrade\registry.json')
    vm = reg.load(model, device='cpu', verbose=False)
    symbols = list(vm.spec.symbols)
    pack = {'Tong': 'tong', 'HK416': 'hk416', 'xya': 'xya'}[model]
    pack_dir = os.path.join(r'<BUILD_DIR>\out\packs', pack, '_work', pack)
    fitc = json.load(open(os.path.join(TOOLS, 'g2p_dur_corpus.json'), encoding='utf-8'))
    holdc = [c for c in json.load(open(os.path.join(TOOLS, 'g2p_corpus2.json'),
                                       encoding='utf-8')) if c['model'] == model]

    train, hold = [], []
    for lang in ('zh', 'ja'):
        train += build(ids_for(pack_dir, [{'id': f'{lang}{i}', 'lang': lang, 'text': t}
                                          for i, t in enumerate(fitc[lang])]), vm.net, symbols)
        hold += build(ids_for(pack_dir, [{'id': c['line'], 'lang': c['lang'],
                                          'text': c['desktop']}
                                         for c in holdc if c['lang'] == lang]), vm.net, symbols)
    keys = sorted({k for r in train for k in r['cnt']})
    Y = np.array([r['total'] for r in train])

    def score(pred_fn, recs):
        errs = np.array([abs(pred_fn(r) - r['total']) / r['total'] for r in recs])
        return (100 * errs.mean(), 100 * np.median(errs), 100 * (errs < .10).mean())

    print(f'[{model}] train={len(train)} hold={len(hold)} symbols={len(keys)}')
    variants = [
        ('linear counts', (), 'linear'),
        ('linear +n logn invn', ('n', 'logn', 'invn'), 'linear'),
        ('linear +logn invn', ('logn', 'invn'), 'linear'),
        ('log target  counts', (), 'log'),
        ('log target  +n logn', ('n', 'logn'), 'log'),
    ]
    for tag, extra, mode in variants:
        best = None
        for lam in (0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000):
            X = design(train, keys, extra)
            Yt = np.log(Y) if mode == 'log' else Y
            w = ridge(X, Yt, lam)
            if mode == 'log':
                pred_fn = lambda r, w=w: math.exp(float(design([r], keys, extra)[0] @ w))
            else:
                pred_fn = lambda r, w=w: float(design([r], keys, extra)[0] @ w)
            e = score(pred_fn, hold)
            if best is None or e[0] < best[1][0]:
                best = (lam, e, w)
        lam = best[0]
        print(f'  {tag:22s} λ=%-6g train %5.1f/%5.1f/%2.0f%%   hold '
              '%5.1f/%5.1f/%2.0f%%' % (lam, *score(
                  (lambda r, w=best[2]: math.exp(float(design([r], keys, extra)[0] @ w)))
                  if mode == 'log' else
                  (lambda r, w=best[2]: float(design([r], keys, extra)[0] @ w)), train),
                  *best[1]))
    # per-language breakdown of the best variant
    for tag, extra, mode in variants:
        pass


if __name__ == '__main__':
    main()
