# -*- coding: utf-8 -*-
"""Feature-set experiment for the on-device duration model (§19).

Caches (ids, teacher durations) per model, then scores candidate count-feature
sets with the same 5-fold CV the packer uses + the §19 hold-out.

    python tools/g2p_dur_exp.py HK416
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
VITS_ROOT = r'<PROJECT_ROOT>\vits-upgrade'


@torch.no_grad()
def teacher(net, ids):
    x = torch.LongTensor([ids])
    n = len(ids)
    m = torch.ones(1, 1, n)
    h = torch.transpose(net.enc_p.emb(x) * math.sqrt(net.enc_p.hidden_channels), 1, -1)
    h = net.enc_p.encoder(h * m, m)
    g = net.emb_g(torch.LongTensor([0])).unsqueeze(-1)
    lw = net.dp(h, m, g=g, reverse=True, noise_scale=0.0)
    return torch.ceil(torch.exp(lw) * m)[0, 0].numpy()


def ids_for(pack_dir, sentences):
    c = os.path.join(MODELS_DIR, 'exp_cases.json')
    o = os.path.join(MODELS_DIR, 'exp_ids.json')
    json.dump(sentences, open(c, 'w', encoding='utf-8'), ensure_ascii=False)
    subprocess.run(['node', os.path.join(TOOLS, 'g2p_pack_node.mjs'),
                    TABLE_DIR, pack_dir, c, o], check=True)
    return json.load(open(o, encoding='utf-8'))['cases']


def cache_recs(model, pack_dir):
    path = os.path.join(MODELS_DIR, f'exp_recs_{model}.json')
    if os.path.exists(path):
        return json.load(open(path, encoding='utf-8'))
    reg = ModelRegistry(os.path.join(VITS_ROOT, 'registry.json'))
    vm = reg.load(model, device='cpu', verbose=False)
    data = {'symbols': list(vm.spec.symbols), 'train': [], 'hold': []}
    fitc = json.load(open(os.path.join(TOOLS, 'g2p_dur_corpus.json'), encoding='utf-8'))
    holdc = [c for c in json.load(open(os.path.join(TOOLS, 'g2p_corpus2.json'), encoding='utf-8'))
             if c['model'] == model]
    for lang in ('zh', 'ja'):
        cases = {
            'train': [{'id': f'{lang}{i}', 'lang': lang, 'text': t}
                      for i, t in enumerate(fitc[lang])],
            'hold': [{'id': c['line'], 'lang': c['lang'], 'text': c['desktop']}
                     for c in holdc if c['lang'] == lang],
        }
        for split in ('train', 'hold'):
            for c in ids_for(pack_dir, cases[split]):
                if not (4 <= len(c['ids']) <= 480):
                    continue
                dur = teacher(vm.net, c['ids'])
                data[split].append({'id': c['id'], 'lang': c['lang'], 'ids': c['ids'],
                                    'dur': [float(v) for v in dur],
                                    'total': float(dur.sum())})
    json.dump(data, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
    return data


def bclass(ids, k):
    prev = ids[k - 1] if k > 0 else -1
    nxt = ids[k + 1] if k + 1 < len(ids) else -1
    pp = prev < 0 or prev in PUNCT
    np_ = nxt < 0 or nxt in PUNCT
    return 3 if (pp and np_) else 2 if pp else 1 if np_ else 0


def featset(r, symbols, extras):
    ids = r['ids']
    d = {}
    for k, t in enumerate(ids):
        key = ('@b%d' % bclass(ids, k)) if t == 0 else symbols[t]
        d[key] = d.get(key, 0) + 1
    n = len(ids)
    if 'n' in extras:
        d['@n'] = n
    if 'logn' in extras:
        d['@logn'] = math.log(max(n, 1))
    if 'invn' in extras:
        d['@invn'] = 1.0 / max(n, 1)
    if 'pos' in extras:
        d['@bfirst'] = 1.0
        d['@blast'] = 1.0
        if ids[0] == 0:
            d['@b_first'] = 1.0
        if ids[-1] == 0:
            d['@b_last'] = 1.0
    if 'nn' in extras:
        d['@n2'] = n * n
    return d


def design(recs, keys, extras, symbols):
    return np.array([[f.get(k, 0.0) for k in keys] + [1.0]
                     for f in (featset(r, symbols, extras) for r in recs)])


def cv_err(X, Y, lams, folds=5):
    fold = max(1, len(Y) // folds)
    out = {}
    idx = np.arange(len(Y))
    for lam in lams:
        errs = []
        for f in range(folds):
            ho = idx[f * fold:(f + 1) * fold]
            rest = np.setdiff1d(idx, ho)
            if len(rest) < 10:
                continue
            w = np.linalg.solve(X[rest].T @ X[rest] + lam * np.eye(X.shape[1]),
                                X[rest].T @ Y[rest])
            errs.append(np.abs(X[ho] @ w - Y[ho]) / np.maximum(Y[ho], 1e-6))
        out[lam] = float(np.mean(np.concatenate(errs)))
    return out


def score(X, w, Y):
    e = np.abs(X @ w - Y) / np.maximum(Y, 1e-6)
    return 100 * e.mean(), 100 * np.median(e), 100 * (e < .10).mean()


def main():
    model = sys.argv[1]
    pack = {'Tong': 'tong', 'HK416': 'hk416', 'xya': 'xya'}[model]
    pack_dir = os.path.join(r'<BUILD_DIR>\out\packs', pack, '_work', pack)
    data = cache_recs(model, pack_dir)
    symbols = data['symbols']
    lams = (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000)
    print('[%s] train=%d hold=%d' % (model, len(data['train']), len(data['hold'])))
    variants = [('counts', ()),
                ('counts+n logn invn', ('n', 'logn', 'invn')),
                ('+pos', ('n', 'logn', 'invn', 'pos')),
                ('+pos+n2', ('n', 'logn', 'invn', 'pos', 'nn'))]
    for tag, extras in variants:
        for lang in ('zh', 'ja', 'all'):
            t = [r for r in data['train'] if lang == 'all' or r['lang'] == lang]
            h = [r for r in data['hold'] if lang == 'all' or r['lang'] == lang]
            keys = sorted({k for r in t for k in featset(r, symbols, extras)})
            X = design(t, keys, extras, symbols)
            Xh = design(h, keys, extras, symbols)
            Y = np.array([r['total'] for r in t])
            Yh = np.array([r['total'] for r in h])
            cv = cv_err(X, Y, lams)
            lam = min(cv, key=cv.get)
            w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
            a = score(X, w, Y)
            b = score(Xh, w, Yh)
            print('  %-20s %-3s lam=%-6g CV %4.1f%%  train %4.1f/%2.0f%%  '
                  'hold %4.1f/%4.1f/%2.0f%%'
                  % (tag, lang, lam, 100 * cv[lam], a[0], a[2], b[0], b[1], b[2]))


if __name__ == '__main__':
    main()
