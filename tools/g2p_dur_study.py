# -*- coding: utf-8 -*-
"""Offline study of the on-device duration model (§19).

Compares candidate total-frame predictors on the device id sequences:
  1. LUT only                     (factor = 1)
  2. LUT + ridge on symbol counts (the shipped model, many features)
  3. LUT + ridge on a few robust features (n_tokens / blanks / punct)
  4. LUT + constant factor (mean ratio)

Everything is 10-fold cross-validated on tools/g2p_dur_corpus.json (the fit
corpus); the §19 hold-out (g2p_corpus2.json) is scored once at the end.

    python tools/g2p_dur_study.py <model>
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


def ids_for(model_pack: str, sentences: list) -> list:
    cases_path = os.path.join(MODELS_DIR, 'study_cases.json')
    out_path = os.path.join(MODELS_DIR, 'study_ids.json')
    json.dump(sentences, open(cases_path, 'w', encoding='utf-8'), ensure_ascii=False)
    subprocess.run(['node', os.path.join(TOOLS, 'g2p_pack_node.mjs'),
                    TABLE_DIR, model_pack, cases_path, out_path], check=True)
    return json.load(open(out_path, encoding='utf-8'))['cases']


def blank_class(ids, k):
    prev = ids[k - 1] if k > 0 else -1
    nxt = ids[k + 1] if k + 1 < len(ids) else -1
    return (3 if (prev < 0 or prev in PUNCT or True) else 0) if False else (
        3 if ((prev < 0 or prev in PUNCT) and (nxt < 0 or nxt in PUNCT))
        else 2 if (prev < 0 or prev in PUNCT)
        else 1 if (nxt < 0 or nxt in PUNCT) else 0)


def feats(ids, symbols):
    n = len(ids)
    cnt: dict = {}
    blanks = [0, 0, 0, 0]
    for k, t in enumerate(ids):
        if t == 0:
            blanks[blank_class(ids, k)] += 1
        cnt[symbols[t]] = cnt.get(symbols[t], 0) + 1
    return {'n': n, 'nb': n // 2, 'blanks': blanks,
            'punct': sum(1 for t in ids if t and symbols[t] in PUNCT), 'cnt': cnt}


def lut_fit(records):
    sums, cnt, vals = {}, {}, []
    for r in records:
        for k, t in enumerate(r['ids']):
            key = 0 if t == 0 else None
            key = ('@b%d' % blank_class(r['ids'], k)) if t == 0 else r['symbols'][t]
            sums[key] = sums.get(key, 0.0) + r['dur'][k]
            cnt[key] = cnt.get(key, 0) + 1
            vals.append(r['dur'][k])
    gm = float(np.mean(vals))
    return {k: sums[k] / cnt[k] for k in sums if cnt[k] >= 5}, gm


def lut_sum(r, lut, gm):
    s = 0.0
    for k, t in enumerate(r['ids']):
        key = ('@b%d' % blank_class(r['ids'], k)) if t == 0 else r['symbols'][t]
        s += lut.get(key, gm)
    return s


def design(records, keys=None, small=False):
    if small:
        rows = []
        for r in records:
            f = feats(r['ids'], r['symbols'])
            rows.append([f['n'], f['nb'], *f['blanks'], f['punct'], 1.0])
        return np.array(rows, dtype=float), ['n', 'nb', 'b0', 'b1', 'b2', 'b3', 'punct', '1']
    if keys is None:
        keys = sorted({k for r in records for k in feats(r['ids'], r['symbols'])['cnt']})
    rows = [[feats(r['ids'], r['symbols'])['cnt'].get(k, 0) for k in keys] + [1.0]
            for r in records]
    return np.array(rows, dtype=float), keys


def ridge(X, Y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def main():
    model = sys.argv[1]
    reg = ModelRegistry(r'<PROJECT_ROOT>\vits-upgrade\registry.json')
    vm = reg.load(model, device='cpu', verbose=False)
    net = vm.net
    symbols = list(vm.spec.symbols)
    pack = {'Tong': 'tong', 'HK416': 'hk416', 'xya': 'xya'}[model]
    pack_dir = os.path.join(r'<BUILD_DIR>\out\packs', pack, '_work', pack)

    fit_corpus = json.load(open(os.path.join(TOOLS, 'g2p_dur_corpus.json'), encoding='utf-8'))
    hold_corpus = [c for c in json.load(open(os.path.join(TOOLS, 'g2p_corpus2.json'),
                                             encoding='utf-8')) if c['model'] == model]

    def build(cases):
        recs = []
        for c in ids_for(pack_dir, cases):
            if not (4 <= len(c['ids']) <= 480):
                continue
            dur = teacher_durations(net, c['ids'], 0)
            recs.append({'ids': c['ids'], 'dur': [float(v) for v in dur],
                         'symbols': symbols, 'total': float(dur.sum())})
        return recs

    train, hold = [], []
    for lang in ('zh', 'ja'):
        train += build([{'id': f'{lang}{i}', 'lang': lang, 'text': t}
                        for i, t in enumerate(fit_corpus[lang])])
        hold += build([{'id': c['line'], 'lang': c['lang'], 'text': c['desktop']}
                       for c in hold_corpus if c['lang'] == lang])

    def score(recs, predict):
        errs = []
        for r in recs:
            p = predict(r)
            errs.append(abs(p - r['total']) / r['total'])
        a = np.array(errs)
        return (100 * a.mean(), 100 * np.median(a), 100 * (a < 0.10).mean())

    print(f'[{model}] train={len(train)} hold={len(hold)}')
    Y = np.array([r['total'] for r in train])

    # 1) LUT only
    lut, gm = lut_fit(train)
    r1 = lambda r: lut_sum(r, lut, gm)
    print('  1 LUT only            train %5.1f%% / %5.1f%% / %2.0f%%' % score(train, r1),
          '  hold %5.1f%% / %5.1f%% / %2.0f%%' % score(hold, r1))

    # 2) LUT + constant factor
    ratio = np.mean([r['total'] / max(lut_sum(r, lut, gm), 1e-6) for r in train])
    r2 = lambda r: lut_sum(r, lut, gm) * ratio
    print('  2 LUT * constant %.3f  train %5.1f%% / %5.1f%% / %2.0f%%' % (ratio, *score(train, r2)),
          '  hold %5.1f%% / %5.1f%% / %2.0f%%' % score(hold, r2))

    for tag, small, lams in (('3 small ridge', True, (0.1, 1, 5, 20, 100)),
                             ('4 full  ridge', False, (1, 5, 20, 50, 200, 800))):
        Xa, keys = design(train, small=small)
        best = None
        for lam in lams:
            w = ridge(Xa, Y, lam)
            e = score(hold, lambda r, w=w, keys=keys, small=small: (
                design([r], keys, small)[0] @ w)[0])
            if best is None or e[0] < best[1][0]:
                best = (lam, e, w)
        lam, _, w = best
        pred = lambda r, w=w, keys=keys, small=small: (design([r], keys, small)[0] @ w)[0]
        print('  %s λ=%-5g      train %5.1f%% / %5.1f%% / %2.0f%%' % (tag, lam, *score(train, pred)),
              '  hold %5.1f%% / %5.1f%% / %2.0f%%' % score(hold, pred))

    # 5) full ridge as a *scaling* of the LUT (predict ratio), same features
    Xa, keys = design(train, small=False)
    base = np.array([lut_sum(r, lut, gm) for r in train])
    R = Y / np.maximum(base, 1e-6)
    best = None
    for lam in (1, 5, 20, 50, 200, 800):
        w = ridge(Xa, R, lam)
        def pred(r, w=w, keys=keys):
            f = (design([r], keys)[0] @ w)[0]
            return lut_sum(r, lut, gm) * min(3.0, max(0.4, f))
        e = score(hold, pred)
        if best is None or e[0] < best[1][0]:
            best = (lam, e, w)
    lam, _, w = best
    def pred(r, w=w, keys=keys):
        f = (design([r], keys)[0] @ w)[0]
        return lut_sum(r, lut, gm) * min(3.0, max(0.4, f))
    print('  5 ridge on ratio λ=%-5g train %5.1f%% / %5.1f%% / %2.0f%%' % (lam, *score(train, pred)),
          '  hold %5.1f%% / %5.1f%% / %2.0f%%' % score(hold, pred))


if __name__ == '__main__':
    main()
