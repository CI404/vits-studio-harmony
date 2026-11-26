# -*- coding: utf-8 -*-
"""Build the 50+50 consistency corpus and the desktop reference frontends.

zh: random 50 sentences from dataset_tong, spaces stripped (real user input).
    desktop reference = cjke_cleaners2's [ZH] branch = chinese_to_ipa + tail.
ja: random 50 sentences from dataset_tong, converted to a user-typed kana
    reading with pyopenjtalk.g2p(kana=True) (hiragana, no spaces).
    desktop reference = japanese_to_ipa2(kanji text, spaces stripped) + tail.

Writes tools/g2p_corpus.json (also used by g2p_node.mjs / g2p_report.py).
"""
from __future__ import annotations

import csv
import difflib
import io
import json
import os
import random
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, r'<PROJECT_ROOT>\vits-upgrade')
sys.path.insert(0, r'<BUILD_DIR>\tools')

import pyopenjtalk
from text.mandarin import chinese_to_ipa
from text.japanese import japanese_to_ipa2
import g2p_ref

BASE = r'<PROJECT_ROOT>\dataset_tong'
OUT = r'<BUILD_DIR>\tools\g2p_corpus.json'
SEED = 20261126
N = 50


def load(lang):
    out = []
    for f in (['t_transcript_zh_1.csv', 't_transcript_zh_2.csv'] if lang == 'zh'
              else ['t_transcript_ja_1.csv', 't_transcript_ja_2.csv']):
        with open(os.path.join(BASE, f), encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                t = r['text'].strip()
                if len(t) >= 6:
                    out.append(t)
    random.Random(SEED + (0 if lang == 'zh' else 1)).shuffle(out)
    return out


def tail(s: str) -> str:
    s = re.sub(r'\s+$', '', s)
    if s and s[-1] not in ',.!?-\u2026~':
        s += '.'
    return s


def mismatch(a: str, b: str):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    same = sum(bl.size for bl in sm.get_matching_blocks())
    return max(len(a), len(b)) - same, max(len(a), len(b))


def norm_ja(s: str) -> str:
    """phoneme-level comparison: drop accent arrows, bunsetsu spaces, devoicing marks."""
    return re.sub(r'[\u2191\u2193 *]', '', s)


def main():
    T = g2p_ref.prepare()
    corpus = []

    zh = load('zh')[:N]
    for i, t in enumerate(zh):
        text = t.replace(' ', '')
        desktop = tail(chinese_to_ipa(text))
        ref = g2p_ref.zh_phonemes(text, T)
        ids = g2p_ref.intersperse(g2p_ref.phonemes_to_ids(ref, T))
        corpus.append({'line': f'zh{i:02d}', 'lang': 'zh', 'text': text,
                       'desktop': desktop, 'ref': ref, 'ref_ids': ids})

    ja_texts = load('ja')[:N]
    for i, t in enumerate(ja_texts):
        kana = g2p_ref.katakana_to_hiragana(
            pyopenjtalk.g2p(t.replace(' ', ''), kana=True)).replace(' ', '')
        desktop = tail(japanese_to_ipa2(t.replace(' ', '')))
        ref = g2p_ref.ja_phonemes(kana, T)
        ids = g2p_ref.intersperse(g2p_ref.phonemes_to_ids(ref, T))
        corpus.append({'line': f'ja{i:02d}', 'lang': 'ja', 'text': kana,
                       'desktop': desktop, 'ref': ref, 'ref_ids': ids})

    json.dump(corpus, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    for lang in ('zh', 'ja'):
        items = [c for c in corpus if c['lang'] == lang]
        tot = 0
        bad_chars = 0
        bad_sents = 0
        samples = []
        for c in items:
            a = c['desktop'] if lang == 'zh' else norm_ja(c['desktop'])
            b = c['ref'] if lang == 'zh' else norm_ja(c['ref'])
            d, n = mismatch(a, b)
            tot += n
            bad_chars += d
            if d:
                bad_sents += 1
                if len(samples) < 6:
                    samples.append({'line': c['line'], 'text': c['text'],
                                    'diff_chars': d, 'desktop': a, 'device': b})
        print(f'[{lang}] device-ref vs desktop: char mismatch {bad_chars}/{tot} = '
              f'{100.0 * bad_chars / max(1, tot):.2f}%  sentences with diff {bad_sents}/{len(items)}')
        for s in samples:
            print(f'  {s["line"]} {s["text"][:30]}')
            print(f'    desktop {s["desktop"][:110]}')
            print(f'    device  {s["device"][:110]}')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
