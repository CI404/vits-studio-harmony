# -*- coding: utf-8 -*-
"""Build the on-device Japanese kanji dictionary (``rawfile/g2p/ja_kanji*.json``).

Source of truth = the **same** UniDic/open_jtalk binary dictionary that the
desktop cleaner (`text/japanese.py` -> pyopenjtalk) uses, so readings agree with
the model's real frontend instead of a hand-made guess list:

    <venv>/Lib/site-packages/pyopenjtalk/dictionary/sys.dic   (~103 MB)

MeCab 0.996 binary layout (verified against the file, see HANDOFF §17):

    72 B header | darts trie (8 B units: i32 base, u32 check)
    | tokens (16 B: l16 r16 pos16 cost16 feature_off32 compound32)
    | feature CSV pool (NUL separated)

Trie: state = base value; child at ``p = state + byte + 1`` when
``check[p] == state``; terminal value node at index ``state`` when
``check[state] == state and base[state] < 0``, value = ``-base - 1``;
``token_start = value >> 8``, ``token_count = value & 0xff``.

The feature CSV is naist-jdic's 12-field form:
``pos,pos1,pos2,pos3,ctype,cform,orig,read,pron,accent,chain,…`` — we keep
``pron`` (発音, already carries ー for long vowels and ワ/エ for は/へ).

Selection:
  * surface must contain at least one kanji (kana input needs no table);
  * len(surface) <= 8 (longest-match window);
  * multi-char surfaces: keep only entries with word cost <= 10000 (frequency
    proxy: lower = more common); one reading per surface = lowest cost;
  * single kanji: every dictionary entry is kept (cheap, and they are the
    fallback for unknown words); the in-sentence fallback uses the lowest-cost
    reading.
  * 常用漢字 (Jōyō, tools/g2p_joyo.txt) without a dictionary entry get the
    pyopenjtalk reading of the character alone (covers all 2136).
  * ``ja_kanji_solo.json``: standalone input (the whole text is a single kanji)
    uses the reading the desktop frontend itself produces for that character in
    isolation, which is what ``japanese_to_ipa2(char)`` gives.  In-sentence
    fallback keeps the dictionary-frequency reading (e.g. 間=あいだ, 者=しゃ),
    which is measurably better in sentences.

Usage:
    python g2p_kanji_build.py            # rebuild + copy to both app copies
    python g2p_kanji_build.py --check    # rebuild in memory, print stats only
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

sys.stdout.reconfigure(encoding='utf-8')

# ---------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_ROOT = r'<PROJECT_ROOT>\harmony-ondevice'
BUILD_ROOT = r'<BUILD_DIR>'
RAW_SRC = os.path.join(SOURCE_ROOT, 'app', 'entry', 'src', 'main', 'resources', 'rawfile', 'g2p')
RAW_BUILD = os.path.join(BUILD_ROOT, 'app', 'entry', 'src', 'main', 'resources', 'rawfile', 'g2p')
MODELS = os.path.join(BUILD_ROOT, 'models', 'g2p')
JOYO = os.path.join(HERE, 'g2p_joyo.txt')

MAX_WCOST = 10000     # multi-char entry cutoff (word-frequency proxy)
MAX_LEN = 8           # longest surface kept (longest-match window)
KANJI_MAX = 0x9fff


def find_dict() -> str:
    """Locate pyopenjtalk's sys.dic (bundled with the wheel)."""
    import pyopenjtalk
    d = os.path.join(os.path.dirname(pyopenjtalk.__file__), 'dictionary', 'sys.dic')
    if os.path.exists(d):
        return d
    raise SystemExit('sys.dic not found next to pyopenjtalk; is pyopenjtalk installed?')


def is_kanji(ch: str) -> bool:
    o = ord(ch)
    return (0x4e00 <= o <= 0x9fff) or o == 0x3005 or (0x3400 <= o <= 0x4dbf)


def kata_to_hira(s: str) -> str:
    """Katakana pronunciation -> hiragana reading; drop non-kana marks (’, etc.)."""
    out = []
    for ch in s:
        o = ord(ch)
        if 0x30a1 <= o <= 0x30f6:
            out.append(chr(o - 0x60))
        elif o == 0x30fc:            # ー keep
            out.append(ch)
        elif 0x3041 <= o <= 0x3096 or ch in '\u309d\u309e':
            out.append(ch)
        # else: devoicing apostrophe / punctuation -> dropped
    return ''.join(out)


# ---------------------------------------------------------------- sys.dic
class SysDic:
    def __init__(self, path: str):
        t0 = time.time()
        self.b = data = open(path, 'rb').read()
        magic, version, dtype, lex, lsz, rsz, da_size, tok_size, feat_size, dummy = \
            struct.unpack_from('<10I', data, 0)
        assert magic ^ 0xef718f77 == len(data), 'not a MeCab sys.dic (bad magic)'
        assert version == 102, f'unexpected dic version {version}'
        self.nunits = da_size // 8
        self.tok_off = 72 + da_size
        self.feat_off = self.tok_off + tok_size
        self.tokens = tok_size // 16
        fmt = struct.Struct('<iI')
        base = [0] * self.nunits
        check = [0] * self.nunits
        for i in range(self.nunits):
            b_, c_ = fmt.unpack_from(data, 72 + i * 8)
            base[i] = b_
            check[i] = c_
        self.base = base
        self.check = check
        # child edges grouped by parent base value
        children: dict[int, list[tuple[int, int]]] = {}
        for p in range(1, self.nunits):
            c = check[p]
            if c >= self.nunits:
                continue
            label = p - c - 1
            if 0 <= label < 255:
                lst = children.get(c)
                if lst is None:
                    children[c] = [(label, base[p])]
                else:
                    lst.append((label, base[p]))
        self.children = children
        self.load_s = time.time() - t0

    def feature(self, off: int) -> str:
        start = self.feat_off + off
        end = self.b.find(b'\0', start)
        return self.b[start:end].decode('utf-8')

    def token(self, index: int):
        o = self.tok_off + index * 16
        lc, rc, pos, wc = struct.unpack_from('<HHHh', self.b, o)
        fo, comp = struct.unpack_from('<II', self.b, o + 8)
        return wc, self.feature(fo)

    def entries(self):
        """Yield (surface, [(wcost, csv_feature), ...]) for every trie key."""
        stack = [(self.base[0], bytearray())]
        check, base = self.check, self.base
        while stack:
            node, buf = stack.pop()
            if 0 <= node < self.nunits and check[node] == node and base[node] < 0:
                value = -base[node] - 1
                start, count = value >> 8, value & 0xFF
                toks = [self.token(start + k) for k in range(count)]
                yield buf.decode('utf-8', 'ignore'), toks
            for label, child in self.children.get(node, ()):
                if len(buf) >= 60:
                    continue
                stack.append((child, buf + bytes([label])))


def best_readings(dic: SysDic) -> dict[str, str]:
    """surface -> hiragana reading (lowest word cost entry), kanji surfaces only."""
    best: dict[str, tuple[int, str]] = {}
    n = 0
    for surf, toks in dic.entries():
        n += 1
        if not surf or len(surf) > MAX_LEN:
            continue
        if not any(is_kanji(ch) for ch in surf):
            continue
        if len(surf) > 1 and min(t[0] for t in toks) > MAX_WCOST:
            continue
        toks.sort(key=lambda t: t[0])
        wc, feat = toks[0]
        f = feat.split(',')
        if len(f) < 9:
            continue
        reading = kata_to_hira(f[8])
        if not reading:
            continue
        old = best.get(surf)
        if old is None or wc < old[0]:
            best[surf] = (wc, reading)
    print(f'[dic] {n} trie keys -> {len(best)} kanji surfaces '
          f'(len<={MAX_LEN}, multi-char cost<={MAX_WCOST})')
    return {k: v[1] for k, v in best.items()}


def solo_reading(ch: str) -> str:
    """Reading the desktop frontend gives the character alone (pyopenjtalk g2p)."""
    import pyopenjtalk
    txt = pyopenjtalk.g2p(ch, kana=True)
    return kata_to_hira(txt).replace(' ', '')


def build(check_only: bool = False) -> int:
    import pyopenjtalk  # noqa: F401  (imported for solo_reading / fallback)
    path = find_dict()
    dic = SysDic(path)
    print(f'[dic] {path} ({len(dic.b)/1e6:.1f} MB) parsed in {dic.load_s:.2f}s')

    table = best_readings(dic)

    # 常用漢字 coverage: pyopenjtalk's unknown-kanji path (Unihan) fills the gaps.
    joyo = open(JOYO, encoding='utf-8').read().strip()
    added = 0
    for ch in joyo:
        if ch in table:
            continue
        r = solo_reading(ch)
        if r:
            table[ch] = r
            added += 1
    covered = sum(1 for ch in joyo if ch in table)
    print(f'[joyo] {covered}/{len(joyo)} covered (+{added} from pyopenjtalk)')

    # standalone-input readings (always the desktop-consistent one)
    singles = [s for s in table if len(s) == 1]
    solo: dict[str, str] = {}
    for ch in singles:
        r = solo_reading(ch)
        solo[ch] = r or table[ch]
    print(f'[solo] {len(solo)} single kanji')

    kanji_json = json.dumps(table, ensure_ascii=False, separators=(',', ':'))
    solo_json = json.dumps(solo, ensure_ascii=False, separators=(',', ':'))
    print(f'[out] ja_kanji.json      {len(table):>7} entries  '
          f'{len(kanji_json.encode("utf-8"))/1e6:.2f} MB')
    print(f'[out] ja_kanji_solo.json {len(solo):>7} entries  '
          f'{len(solo_json.encode("utf-8"))/1e6:.2f} MB')
    total = len(kanji_json.encode('utf-8')) + len(solo_json.encode('utf-8'))
    print(f'[out] total {total/1e6:.2f} MB (limit 15 MB)')
    if check_only:
        return 0

    payloads = {
        'ja_kanji.json': kanji_json.encode('utf-8'),
        'ja_kanji_solo.json': solo_json.encode('utf-8'),
    }
    for d in (RAW_SRC, RAW_BUILD, MODELS):
        os.makedirs(d, exist_ok=True)
        for name, data in payloads.items():
            with open(os.path.join(d, name), 'wb') as f:
                f.write(data)
        print(f'[copy] {d}')
    # build metadata for the reports (not read by the device)
    meta = {
        'source': 'pyopenjtalk sys.dic (naist-jdic, MeCab 0.996 binary)',
        'dict_path': path,
        'dict_bytes': len(dic.b),
        'max_wcost': MAX_WCOST,
        'max_len': MAX_LEN,
        'entries': len(table),
        'single_kanji': len(solo),
        'joyo_total': len(joyo),
        'joyo_covered': covered,
        'ja_kanji_bytes': len(kanji_json.encode('utf-8')),
        'ja_kanji_solo_bytes': len(solo_json.encode('utf-8')),
        'built_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(os.path.join(MODELS, 'ja_kanji_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='build in memory, do not write files')
    a = ap.parse_args()
    raise SystemExit(build(a.check))
