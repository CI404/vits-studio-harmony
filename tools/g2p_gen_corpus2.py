# -*- coding: utf-8 -*-
"""Build the §19 cross-model consistency corpus + the desktop reference.

For every (model, language) pair we store, for 30 sentences:

  text      the string the *device* receives (kana for ja, no spaces for zh)
  ref       the desktop cleaner's phoneme string for the same utterance
            (`cjke_cleaners2` for Tong, `zh_ja_mixture_cleaners` for xya/HK416)
  refIds    the add_blank id sequence the *model* really consumes
  desktop   the original (kanji/mixed) sentence the reference was computed from

The Japanese device input is the pyopenjtalk kana reading of `desktop`, so both
sides say the same thing; the device cannot read kanji without its own
dictionary, which is why §17 ships one.

    python tools/g2p_gen_corpus2.py     -> tools/g2p_corpus2.json
"""
from __future__ import annotations

import csv
import io
import json
import os
import random
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, r'<PROJECT_ROOT>\vits-upgrade')

import pyopenjtalk  # noqa: E402
from vits.loader import ModelRegistry  # noqa: E402
from text.tagger import auto_tag  # noqa: E402
from text import text_to_sequence  # noqa: E402
from vits import commons  # noqa: E402

BASE = r'<PROJECT_ROOT>\dataset_tong'
OUT = r'<BUILD_DIR>\tools\g2p_corpus2.json'
SEED = 20261127
N = 30
MODELS = ['Tong', 'HK416', 'xya']


def load(lang):
    out = []
    for f in (['t_transcript_zh_1.csv', 't_transcript_zh_2.csv'] if lang == 'zh'
              else ['t_transcript_ja_1.csv', 't_transcript_ja_2.csv']):
        with open(os.path.join(BASE, f), encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                t = r['text'].strip()
                # 8..40 chars: what a user actually types (and what fits 512 tokens)
                if 8 <= len(t) <= 40:
                    out.append(t)
    random.Random(SEED + (0 if lang == 'zh' else 1)).shuffle(out)
    return out


def kana_of(text: str) -> str:
    return pyopenjtalk.g2p(text.replace(' ', ''), kana=True).replace(' ', '').strip()


def main():
    reg = ModelRegistry(r'<PROJECT_ROOT>\vits-upgrade\registry.json')
    zh = load('zh')[:N]
    ja = load('ja')[:N]
    corpus = []
    for name in MODELS:
        model = reg.load(name, device='cpu', verbose=False)
        symbols = list(model.spec.symbols)
        cleaners = list(model.spec.cleaners)
        print(f'[{name}] symbols={len(symbols)} cleaners={cleaners}')
        for lang, srcs in (('zh', zh), ('ja', ja)):
            for i, raw in enumerate(srcs):
                desktop = raw.replace(' ', '')
                text = desktop if lang == 'zh' else kana_of(desktop)
                tagged = auto_tag(desktop, cleaners, lang=lang)
                ids, cleaned = text_to_sequence(tagged, symbols, cleaners)
                if not ids:
                    print(f'  [warn] {name}/{lang}{i:02d} no ids: {desktop}')
                    continue
                add_blank = bool(model.config.get('data', {}).get('add_blank', False))
                ref_ids = list(commons.intersperse(ids, 0)) if add_blank else list(ids)
                corpus.append({
                    'model': name, 'line': f'{lang}{i:02d}', 'lang': lang,
                    'text': text, 'desktop': desktop, 'cleaner': cleaners[0],
                    'symbols': len(symbols), 'ref': cleaned, 'refIds': ref_ids,
                })
    json.dump(corpus, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'wrote {OUT}: {len(corpus)} cases')
    for name in MODELS:
        for lang in ('zh', 'ja'):
            n = sum(1 for c in corpus if c['model'] == name and c['lang'] == lang)
            print(f'  {name:6s} {lang}: {n}')


if __name__ == '__main__':
    main()
