# -*- coding: utf-8 -*-
"""Build the sentence corpus used to fit the per-model on-device duration table
(`tools/make_ondevice_model.py: fit_g2p_dur`).

Sources:
  * dataset_tong transcripts (zh + ja) — real game/dialogue lines, 8..60 chars
  * tools/g2p_corpus.json (the §16 device-like corpus, kana for ja)

The 30+30 sentences of the §19 acceptance corpus (tools/g2p_corpus2.json) are
**excluded**, so the frame-count acceptance is a genuine hold-out.

    python tools/g2p_make_dur_corpus.py  -> tools/g2p_dur_corpus.json
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, r'<BUILD_DIR>\tools')

BASE = r'<PROJECT_ROOT>\dataset_tong'
TOOLS = r'<BUILD_DIR>\tools'
OUT = os.path.join(TOOLS, 'g2p_dur_corpus.json')
HOLDOUT = os.path.join(TOOLS, 'g2p_corpus2.json')
OLD = os.path.join(TOOLS, 'g2p_corpus.json')


def load(lang):
    out = []
    files = (['t_transcript_zh_1.csv', 't_transcript_zh_2.csv'] if lang == 'zh'
             else ['t_transcript_ja_1.csv', 't_transcript_ja_2.csv'])
    for f in files:
        with open(os.path.join(BASE, f), encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                t = r['text'].strip().replace(' ', '')
                if 6 <= len(t) <= 60:
                    out.append(t)
    return out


def main():
    hold = set()
    if os.path.exists(HOLDOUT):
        for c in json.load(open(HOLDOUT, encoding='utf-8')):
            hold.add(c['desktop'].replace(' ', ''))
    data = {}
    for lang in ('zh', 'ja'):
        items = [t for t in load(lang) if t not in hold]
        seen = set()
        uniq = []
        for t in items:
            if t in seen:
                continue
            seen.add(t)
            uniq.append(t)
        data[lang] = uniq
    if os.path.exists(OLD):
        for c in json.load(open(OLD, encoding='utf-8')):
            t = c['text'].replace(' ', '')
            if 6 <= len(t) <= 60 and t not in data[c['lang']]:
                data[c['lang']].append(t)
    json.dump(data, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'wrote {OUT}: zh={len(data["zh"])} ja={len(data["ja"])} '
          f'(holdout excluded {len(hold)})')


if __name__ == '__main__':
    main()
