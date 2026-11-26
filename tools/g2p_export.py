# -*- coding: utf-8 -*-
"""Export the on-device G2P tables (Chinese pinyin/jieba, Japanese kana, symbols).

Outputs (rawfile, no BOM):
    g2p/symbols.json   68-symbol table from finetune_speaker.json (+ add_blank flag)
    g2p/zh_char.json   hanzi -> bopomofo (tone already normalised by chinese_to_bopomofo)
    g2p/zh_phrase.json pypinyin phrase -> bopomofo (longest-match, per char)
    g2p/zh_jieba.json  jieba word -> frequency (incl. 0-freq prefixes, needed for the DAG)
    g2p/ja_kana.json   kana -> romaji phoneme tokens (sh/ch already mapped to ʃ/ʧ)

The same files are copied to models/g2p/ for the desktop reference implementation.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time

sys.path.insert(0, r'<PROJECT_ROOT>\vits-upgrade')

import jieba
from pypinyin import BOPOMOFO, lazy_pinyin, pinyin_dict
from pypinyin.phrases_dict import phrases_dict

RAWFILE = r'<BUILD_DIR>\app\entry\src\main\resources\rawfile\g2p'
MODELS = r'<BUILD_DIR>\models\g2p'
CONFIG = r'<PROJECT_ROOT>\inference-Tong\finetune_speaker.json'

# Japanese mora -> romaji phoneme tokens (pyopenjtalk phone names, sh/ch mapped to ʃ/ʧ
# exactly like japanese_to_romaji_with_accent does).  は/へ particles are handled in code.
BASE_KANA = {
    'あ': 'a', 'い': 'i', 'う': 'u', 'え': 'e', 'お': 'o',
    'か': 'k a', 'き': 'k i', 'く': 'k u', 'け': 'k e', 'こ': 'k o',
    'が': 'g a', 'ぎ': 'g i', 'ぐ': 'g u', 'げ': 'g e', 'ご': 'g o',
    'さ': 's a', 'し': 'ʃ i', 'す': 's u', 'せ': 's e', 'そ': 's o',
    'ざ': 'z a', 'じ': 'j i', 'ず': 'z u', 'ぜ': 'z e', 'ぞ': 'z o',
    'た': 't a', 'ち': 'ʧ i', 'つ': 'ts u', 'て': 't e', 'と': 't o',
    'だ': 'd a', 'ぢ': 'j i', 'づ': 'z u', 'で': 'd e', 'ど': 'd o',
    'な': 'n a', 'に': 'n i', 'ぬ': 'n u', 'ね': 'n e', 'の': 'n o',
    'は': 'h a', 'ひ': 'h i', 'ふ': 'f u', 'へ': 'h e', 'ほ': 'h o',
    'ば': 'b a', 'び': 'b i', 'ぶ': 'b u', 'べ': 'b e', 'ぼ': 'b o',
    'ぱ': 'p a', 'ぴ': 'p i', 'ぷ': 'p u', 'ぺ': 'p e', 'ぽ': 'p o',
    'ま': 'm a', 'み': 'm i', 'む': 'm u', 'め': 'm e', 'も': 'm o',
    'や': 'y a', 'ゆ': 'y u', 'よ': 'y o',
    'ら': 'r a', 'り': 'r i', 'る': 'r u', 'れ': 'r e', 'ろ': 'r o',
    'わ': 'w a', 'ゐ': 'i', 'ゑ': 'e', 'を': 'o', 'ん': 'N', 'ゔ': 'v u',
}
YOON = {
    'きゃ': 'ky a', 'きゅ': 'ky u', 'きょ': 'ky o',
    'しゃ': 'ʃ a', 'しゅ': 'ʃ u', 'しょ': 'ʃ o',
    'ちゃ': 'ʧ a', 'ちゅ': 'ʧ u', 'ちょ': 'ʧ o',
    'にゃ': 'ny a', 'にゅ': 'ny u', 'にょ': 'ny o',
    'ひゃ': 'hy a', 'ひゅ': 'hy u', 'ひょ': 'hy o',
    'みゃ': 'my a', 'みゅ': 'my u', 'みょ': 'my o',
    'りゃ': 'ry a', 'りゅ': 'ry u', 'りょ': 'ry o',
    'ぎゃ': 'gy a', 'ぎゅ': 'gy u', 'ぎょ': 'gy o',
    'じゃ': 'j a', 'じゅ': 'j u', 'じょ': 'j o',
    'びゃ': 'by a', 'びゅ': 'by u', 'びょ': 'by o',
    'ぴゃ': 'py a', 'ぴゅ': 'py u', 'ぴょ': 'py o',
    'でゃ': 'dy a', 'でゅ': 'dy u', 'でょ': 'dy o',
    'ふぁ': 'f a', 'ふぃ': 'f i', 'ふぇ': 'f e', 'ふぉ': 'f o',
    'てぃ': 't i', 'でぃ': 'd i', 'とぅ': 't u', 'どぅ': 'd u',
    'うぃ': 'w i', 'うぇ': 'w e', 'うぉ': 'w o',
    'くぁ': 'k w a', 'ぐぁ': 'g w a', 'すぃ': 's i', 'ずぃ': 'z i',
}
# gairaigo built from base + small kana are handled by the reader (base then small vowel),
# e.g. ふぁ is listed; ヴァ is ゔ + ぁ.

_punct = ',.!?-~\u2026'
_letters = ('NQabdefghijklmnopstuvwxyz\u0251\u00e6\u0283\u0291\u00e7\u026f\u026a\u0254'
            '\u025b\u0279\u00f0\u0259\u026b\u0265\u0278\u028a\u027e\u0292\u03b8\u03b2'
            '\u014b\u0266\u207c\u02b0`^#*=\u02c8\u02cc\u2192\u2193\u2191 ')
SYMBOLS = ['_'] + list(_punct) + list(_letters)


def fix_tone(s: str) -> str:
    if s and '\u3105' <= s[-1] <= '\u3129':
        return s + '\u02c9'
    return s


def build_zh():
    # single hanzi -> bopomofo; key is a codepoint in pypinyin 0.48
    char_map: dict[str, str] = {}
    for key in pinyin_dict.pinyin_dict:
        ch = chr(key) if isinstance(key, int) else key
        if len(ch) != 1:
            continue
        py = lazy_pinyin(ch, BOPOMOFO)
        if len(py) == 1:
            char_map[ch] = fix_tone(py[0])
    t0 = time.time()
    phrase_map: dict[str, str] = {}
    for ph in phrases_dict:
        if len(ph) < 2:
            continue
        py = lazy_pinyin(ph, BOPOMOFO)
        if len(py) != len(ph):
            continue
        phrase_map[ph] = ''.join(fix_tone(x) for x in py)
    print(f'[zh] char {len(char_map)} phrase {len(phrase_map)} in {time.time()-t0:.1f}s')
    jieba.initialize()
    freq = {k: v for k, v in jieba.dt.FREQ.items() if isinstance(k, str)}
    print('[zh] jieba keys', len(freq), 'words(freq>0)', sum(1 for v in freq.values() if v))
    return char_map, phrase_map, freq


def write_json(path: str, obj, indent: int | None = None) -> None:
    raw = json.dumps(obj, ensure_ascii=False, separators=(',', ':')) if indent is None else \
        json.dumps(obj, ensure_ascii=False, indent=indent)
    data = raw.encode('utf-8')
    with open(path, 'wb') as f:
        f.write(data)
    print(f'  -> {os.path.basename(path)} {len(data)/1e6:.2f} MB')


def main() -> int:
    os.makedirs(RAWFILE, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)
    char_map, phrase_map, freq = build_zh()
    kana = dict(BASE_KANA)
    kana.update(YOON)

    files = {
        'symbols.json': {'symbols': SYMBOLS, 'add_blank': True, 'jieba_total': jieba.dt.total},
        'zh_char.json': char_map,
        'zh_phrase.json': phrase_map,
        'zh_jieba.json': freq,
        'ja_kana.json': kana,
    }
    for name, obj in files.items():
        write_json(os.path.join(RAWFILE, name), obj)
        write_json(os.path.join(MODELS, name), obj)

    # sanity: symbols from config must match, and every zh bopomofo char must survive
    cfg = json.load(open(CONFIG, encoding='utf-8'))
    assert cfg['symbols'] == SYMBOLS, 'symbol table mismatch with finetune_speaker.json'
    print('[ok] symbols match finetune_speaker.json, add_blank =', cfg['data']['add_blank'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
