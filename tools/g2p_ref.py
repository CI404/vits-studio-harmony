# -*- coding: utf-8 -*-
"""Desktop mirror of the on-device G2P (`G2pCore.ets`).

Every table is the rawfile JSON the device loads, and the algorithms below are
written to be line-by-line portable to ArkTS.  Use this to check the device.

    python g2p_ref.py "指挥官，今天的天气真不错。" --lang zh
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

TABLES = r'<BUILD_DIR>\app\entry\src\main\resources\rawfile\g2p'

# bopomofo -> ipa (order matters, copied from text/mandarin.py _bopomofo_to_ipa)
BOPOMOFO_TO_IPA = [
    ('ㄅㄛ', 'p⁼wo'), ('ㄆㄛ', 'pʰwo'), ('ㄇㄛ', 'mwo'), ('ㄈㄛ', 'fwo'),
    ('ㄅ', 'p⁼'), ('ㄆ', 'pʰ'), ('ㄇ', 'm'), ('ㄈ', 'f'), ('ㄉ', 't⁼'), ('ㄊ', 'tʰ'),
    ('ㄋ', 'n'), ('ㄌ', 'l'), ('ㄍ', 'k⁼'), ('ㄎ', 'kʰ'), ('ㄏ', 'x'), ('ㄐ', 'tʃ⁼'),
    ('ㄑ', 'tʃʰ'), ('ㄒ', 'ʃ'), ('ㄓ', 'ts`⁼'), ('ㄔ', 'ts`ʰ'), ('ㄕ', 's`'),
    ('ㄖ', 'ɹ`'), ('ㄗ', 'ts⁼'), ('ㄘ', 'tsʰ'), ('ㄙ', 's'), ('ㄚ', 'a'), ('ㄛ', 'o'),
    ('ㄜ', 'ə'), ('ㄝ', 'ɛ'), ('ㄞ', 'aɪ'), ('ㄟ', 'eɪ'), ('ㄠ', 'ɑʊ'), ('ㄡ', 'oʊ'),
    ('ㄧㄢ', 'jɛn'), ('ㄩㄢ', 'ɥæn'), ('ㄢ', 'an'), ('ㄧㄣ', 'in'), ('ㄩㄣ', 'ɥn'),
    ('ㄣ', 'ən'), ('ㄤ', 'ɑŋ'), ('ㄧㄥ', 'iŋ'), ('ㄨㄥ', 'ʊŋ'), ('ㄩㄥ', 'jʊŋ'),
    ('ㄥ', 'əŋ'), ('ㄦ', 'əɻ'), ('ㄧ', 'i'), ('ㄨ', 'u'), ('ㄩ', 'ɥ'),
    ('ˉ', '→'), ('ˊ', '↑'), ('ˇ', '↓↑'), ('ˋ', '↓'), ('˙', ''),
    ('，', ','), ('。', '.'), ('！', '!'), ('？', '?'), ('—', '-'),
]

# latin -> bopomofo (mandarin.py _latin_to_bopomofo, regex with IGNORECASE)
LATIN_TO_BOPOMOFO = [
    ('a', 'ㄟˉ'), ('b', 'ㄅㄧˋ'), ('c', 'ㄙㄧˉ'), ('d', 'ㄉㄧˋ'), ('e', 'ㄧˋ'),
    ('f', 'ㄝˊㄈㄨˋ'), ('g', 'ㄐㄧˋ'), ('h', 'ㄝˇㄑㄩˋ'), ('i', 'ㄞˋ'), ('j', 'ㄐㄟˋ'),
    ('k', 'ㄎㄟˋ'), ('l', 'ㄝˊㄛˋ'), ('m', 'ㄝˊㄇㄨˋ'), ('n', 'ㄣˉ'), ('o', 'ㄡˉ'),
    ('p', 'ㄆㄧˉ'), ('q', 'ㄎㄧㄡˉ'), ('r', 'ㄚˋ'), ('s', 'ㄝˊㄙˋ'), ('t', 'ㄊㄧˋ'),
    ('u', 'ㄧㄡˉ'), ('v', 'ㄨㄧˉ'), ('w', 'ㄉㄚˋㄅㄨˋㄌㄧㄡˋ'), ('x', 'ㄝˉㄎㄨˋㄙˋ'),
    ('y', 'ㄨㄞˋ'), ('z', 'ㄗㄟˋ'),
]

# romaji -> ipa2 (text/japanese.py _romaji_to_ipa2, order matters)
ROMAJI_TO_IPA2 = [
    ('u', 'ɯ'), ('ʧ', 'tʃ'), ('j', 'dʑ'), ('y', 'j'), ('ni', 'n^i'), ('nj', 'n^'),
    ('hi', 'çi'), ('hj', 'ç'), ('f', 'ɸ'), ('I', 'i*'), ('U', 'ɯ*'), ('r', 'ɾ'),
]

TONE_MARKS = set('ˉˊˇˋ˙')
PUNCT_ZH = set(',.!?-~\u2026')

# ------------------------------------------------------------------ kanji
# Markers that tell `ja_romaji` "these kana come from a dictionary reading, so
# は/へ are literal here (花=はな), not topic particles".  They never reach the
# phoneme string.  Same constants in G2pCore.ets.
KANJI_START = '\ue000'
KANJI_END = '\ue001'

# Characters ignored when deciding "the whole input is a single kanji" (mirror
# of JA_IGNORABLE in G2pCore.ets).
JA_IGNORABLE = ' \t\r\n\u3000、。，．！？!?,.;:：；～〜…「」『』（）()[]【】'


def is_kanji_char(ch: str) -> bool:
    o = ord(ch)
    return (0x4e00 <= o <= 0x9fff) or o == 0x3005 or (0x3400 <= o <= 0x4dbf)


def _ja_longest(text: str, i: int, tables: dict):
    """Longest dictionary match at `i` -> (length, reading) or None."""
    table = tables['ja_kanji']
    n = len(text)
    top = min(tables.get('ja_kanji_max') or 1, n - i)
    for L in range(top, 1, -1):
        val = table.get(text[i:i + L])
        if val is not None:
            return (L, val)
    val = table.get(text[i])
    if val is not None:
        return (1, val)
    return None


def ja_kanji_to_kana(text: str, tables: dict) -> str:
    """Kanji/word -> hiragana reading, longest match with a kanji-anchor guard.

    Matching is attempted at every position (so お金 -> おかね works), longest
    window first.  A match that starts with kana is dropped when a
    kanji-anchored match a bit further on reaches at least as far; that kills
    the cross-word entries that Japanese dictionaries are full of
    (「さい」+「少」-> さい少, 「な」+「種」-> な種) without losing お金/お茶.
    Unmatched characters are copied through (kana untouched; unknown kanji are
    left for `ja_romaji`, which drops them).
    """
    if not tables.get('ja_kanji'):
        return text
    out = []
    i = 0
    n = len(text)
    while i < n:
        hit = _ja_longest(text, i, tables)
        if hit is None:
            out.append(text[i])
            i += 1
            continue
        if not is_kanji_char(text[i]):
            end = i + hit[0]
            k = None
            for j in range(i + 1, end):
                if is_kanji_char(text[j]):
                    k = j
                    break
            if k is not None:
                alt = _ja_longest(text, k, tables)
                if alt is not None and k + alt[0] > end:
                    out.append(text[i])
                    i += 1
                    continue
        out.append(KANJI_START + hit[1] + KANJI_END)
        i += hit[0]
    return ''.join(out)


def solo_kanji_reading(text: str, tables: dict) -> str:
    """If the whole text is exactly one kanji (punctuation ignored), its solo reading."""
    if not tables.get('ja_kanji'):
        return ''
    found = ''
    count = 0
    for ch in text:
        if ch in JA_IGNORABLE:
            continue
        if not is_kanji_char(ch) or count > 0:
            return ''
        found = ch
        count = 1
    if count != 1:
        return ''
    return tables.get('ja_kanji_solo', {}).get(found, '')


JA_ALWAYS_PUNCT = {'、': ',', '。': '.', '，': ',', '．': '.', '！': '!',
                   '？': '?', '!': '!', '?': '?', ',': ',', '.': '.', '～': '~',
                   '〜': '~', '：': ',', '；': ',', '「': '', '」': ''}



def load_tables(tables_dir: str = TABLES) -> dict:
    def rd(name):
        with open(os.path.join(tables_dir, name), encoding='utf-8') as f:
            return json.load(f)
    meta = rd('symbols.json')
    kanji_path = os.path.join(tables_dir, 'ja_kanji.json')
    solo_path = os.path.join(tables_dir, 'ja_kanji_solo.json')
    return {
        'symbols': meta['symbols'],
        'jieba_total': meta['jieba_total'],
        'zh_char': rd('zh_char.json'),
        'zh_phrase': rd('zh_phrase.json'),
        'zh_jieba': rd('zh_jieba.json'),
        'ja_kana': rd('ja_kana.json'),
        'ja_kanji': rd('ja_kanji.json') if os.path.exists(kanji_path) else {},
        'ja_kanji_solo': rd('ja_kanji_solo.json') if os.path.exists(solo_path) else {},
        'dur_zh': rd('dur_zh.json') if os.path.exists(os.path.join(tables_dir, 'dur_zh.json')) else {},
        'dur_ja': rd('dur_ja.json') if os.path.exists(os.path.join(tables_dir, 'dur_ja.json')) else {},
    }


# --------------------------------------------------------------------- Chinese
CN_DIGITS = '零一二三四五六七八九'
CN_UNITS = ['', '十', '百', '千', '万', '十', '百', '千', '亿', '十', '百', '千', '万',
            '十', '百', '千']


def an2cn(num: str) -> str:
    """cn2an.an2cn(..., mode='low') for a plain ASCII number (portable subset)."""
    neg = num.startswith('-')
    if neg:
        num = num[1:]
    if '.' in num:
        ip, _, dp = num.partition('.')
        out = integer_an2cn(ip) + decimal_an2cn(dp)
    else:
        out = integer_an2cn(num)
    return ('负' if neg else '') + out


def integer_an2cn(s: str) -> str:
    s = s.lstrip('0') or '0'
    n = len(s)
    out = ''
    for i, d in enumerate(s):
        v = int(d)
        unit = n - i - 1
        if v:
            out += CN_DIGITS[v] + CN_UNITS[unit]
        else:
            if unit % 4 == 0:
                out += CN_DIGITS[0] + CN_UNITS[unit]
            if i > 0 and out and out[-1] != '零':
                out += CN_DIGITS[0]
    out = out.replace('零零', '零').replace('零万', '万').replace('零亿', '亿').replace('亿万', '亿')
    out = out.strip('零')
    if out[:2] == '一十':
        out = out[1:]
    return out or '零'


def decimal_an2cn(dp: str) -> str:
    if len(dp) > 16:
        dp = dp[:16]
    if not dp:
        return ''
    return '点' + ''.join(CN_DIGITS[int(c)] for c in dp)


def number_to_chinese(text: str) -> str:
    """mirror of text/mandarin.number_to_chinese (re.sub + str.replace one by one)."""
    import re
    nums = re.findall(r'\d+(?:\.?\d+)?', text)
    for num in nums:
        text = text.replace(num, an2cn(num), 1)
    return text


def is_han(ch: str) -> bool:
    return '\u4e00' <= ch <= '\u9fff'


def jieba_lcut(text: str, freq: Dict[str, int], total: int) -> List[str]:
    """jieba.lcut(cut_all=False) without the finalseg HMM re-segmentation."""
    import math
    logtotal = math.log(total)
    out: List[str] = []
    blocks: List[str] = []
    buf = ''
    for ch in text:
        if ('\u4e00' <= ch <= '\u9fd5') or (ch.isascii() and (ch.isalnum() or ch in '+#&._%-')):
            buf += ch
        else:
            if buf:
                blocks.append(buf)
                buf = ''
            blocks.append(ch)
    if buf:
        blocks.append(buf)
    for blk in blocks:
        if not blk:
            continue
        c0 = blk[0]
        if ('\u4e00' <= c0 <= '\u9fd5') or (c0.isascii() and (c0.isalnum() or c0 in '+#&._%-')):
            out.extend(dag_cut(blk, freq, logtotal))
        else:
            # re_skip_default.split: whitespace chars become their own tokens
            j = 0
            nb = len(blk)
            while j < nb:
                k = j
                ws = blk[j] in ' \t\r\n'
                while k < nb and (blk[k] in ' \t\r\n') == ws:
                    k += 1
                out.append(blk[j:k])
                j = k
    return out


def dag_cut(s: str, freq: Dict[str, int], logtotal: float) -> List[str]:
    import math
    n = len(s)
    dag: List[List[int]] = []
    for k in range(n):
        ends = []
        for L in range(1, 17):
            if k + L > n:
                break
            if freq.get(s[k:k + L]):
                ends.append(k + L - 1)
        dag.append(ends or [k])
    route = [None] * (n + 1)
    route[n] = (0.0, 0)
    for idx in range(n - 1, -1, -1):
        best = None
        for x in dag[idx]:
            cand = (math.log(freq.get(s[idx:x + 1]) or 1) - logtotal + route[x + 1][0], x)
            if best is None or cand > best:
                best = cand
        route[idx] = best
    out: List[str] = []
    x = 0
    buf = ''
    while x < n:
        y = route[x][1] + 1
        if y - x == 1:
            buf += s[x]
        else:
            if buf:
                out.extend(list(buf))
                buf = ''
            out.append(s[x:y])
        x = y
    if buf:
        out.extend(list(buf))
    return out


def word_to_bopomofo(word: str, tables: dict, max_len: int) -> str:
    char_map = tables['zh_char']
    phrase_map = tables['zh_phrase']
    out: List[str] = []
    i = 0
    n = len(word)
    while i < n:
        hit = None
        for L in range(min(max_len, n - i), 1, -1):
            cand = word[i:i + L]
            if cand in phrase_map:
                hit = (L, phrase_map[cand])
                break
        if hit is not None:
            out.append(hit[1])
            i += hit[0]
            continue
        ch = word[i]
        out.append(char_map.get(ch, ch))
        i += 1
    return ''.join(out)


def replace_all(s: str, old: str, new: str) -> str:
    return s.replace(old, new)


def zh_bopomofo_to_ipa(s: str) -> str:
    for a, b in BOPOMOFO_TO_IPA:
        s = s.replace(a, b)
    return s


def zh_latin_to_bopomofo(s: str) -> str:
    for a, b in LATIN_TO_BOPOMOFO:
        s = s.replace(a, b).replace(a.upper(), b)
    return s


def zh_rule_i(s: str) -> str:
    out = []
    i = 0
    while i < len(s):
        if s[i] == 'i' and i + 1 < len(s) and s[i + 1] in 'aoe':
            out.append('j' + s[i + 1])
            i += 2
        else:
            out.append(s[i])
            i += 1
    return ''.join(out)


def zh_rule_u(s: str) -> str:
    out = []
    i = 0
    while i < len(s):
        if s[i] == 'u' and i + 1 < len(s) and s[i + 1] in 'aoəe':
            out.append('w' + s[i + 1])
            i += 2
        else:
            out.append(s[i])
            i += 1
    return ''.join(out)


def _tone_run(s: str, i: int) -> int:
    """length of the [→↓↑ ]+ run starting at i."""
    j = i
    while j < len(s) and s[j] in '→↓↑ ':
        j += 1
    return j - i


def zh_rule_retroflex1(s: str) -> str:
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] in 'sɹ' and i + 1 < n and s[i + 1] == '`':
            j = i + 2
            if j < n and s[j] in '⁼ʰ':
                j += 1
            run = _tone_run(s, j)
            if j >= n or run > 0:
                out.append(s[i:j] + 'ɹ`')
                out.append(s[j:j + run])
                i = j + run
                continue
        out.append(s[i])
        i += 1
    return ''.join(out).replace('ɻ', 'ɹ`')


def zh_rule_retroflex2(s: str) -> str:
    out = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == 's':
            j = i + 1
            if j < n and s[j] in '⁼ʰ':
                j += 1
            run = _tone_run(s, j)
            if j >= n or run > 0:
                out.append(s[i:j] + 'ɹ')
                out.append(s[j:j + run])
                i = j + run
                continue
        out.append(s[i])
        i += 1
    return ''.join(out)


def zh_phonemes(text: str, tables: dict) -> str:
    s = number_to_chinese(text)
    s = s.replace('、', '，').replace('；', '，').replace('：', '，')
    freq = tables['zh_jieba']
    words = jieba_lcut(s, freq, tables['zh_total'])
    max_len = tables['zh_phrase_max']
    out = ''
    for w in words:
        bpmf = word_to_bopomofo(w, tables, max_len)
        if not any(is_han(c) for c in w):
            out += w
            continue
        if out != '':
            out += ' '
        out += bpmf
    out = zh_latin_to_bopomofo(out)
    out = zh_bopomofo_to_ipa(out)
    out = zh_rule_i(out)
    out = zh_rule_u(out)
    out = zh_rule_retroflex1(out)
    out = zh_rule_retroflex2(out)
    # cjke_cleaners2 tail
    out = out.rstrip()
    if out and out[-1] not in PUNCT_ZH:
        out += '.'
    return out


# -------------------------------------------------------------------- Japanese
VOWELS = set('aiueo')


def katakana_to_hiragana(s: str) -> str:
    out = []
    for ch in s:
        o = ord(ch)
        out.append(chr(o - 0x60) if 0x30a1 <= o <= 0x30f6 else ch)
    return ''.join(out)


def ja_romaji(kana: str, table: Dict[str, str]) -> str:
    """kana -> concatenated romaji phones (no bunsetsu spaces, no accent)."""
    toks: List[str] = []
    i = 0
    n = len(kana)
    phrase_start = True
    prev_particle = False
    in_reading = False
    while i < n:
        ch = kana[i]
        if ch == KANJI_START:
            in_reading = True
            i += 1
            continue
        if ch == KANJI_END:
            in_reading = False
            phrase_start = False
            prev_particle = False
            i += 1
            continue
        if ch == 'っ':
            toks.append('Q')
            phrase_start = False
            prev_particle = False
            i += 1
            continue
        if ch == 'ー':
            v = ''
            for t in reversed(toks):
                if t in VOWELS:
                    v = t
                    break
            toks.append(v or 'o')
            phrase_start = False
            prev_particle = False
            i += 1
            continue
        if ch in JA_ALWAYS_PUNCT:
            rep = JA_ALWAYS_PUNCT[ch]
            if rep:
                toks.append(rep)
            phrase_start = True
            prev_particle = False
            i += 1
            continue
        if ch == ' ' or ch == '\u3000':
            phrase_start = True
            prev_particle = False
            i += 1
            continue
        if ch == 'は':
            if in_reading or phrase_start or prev_particle:
                toks.extend(['h', 'a'])
                prev_particle = False
            else:
                toks.extend(['w', 'a'])
                prev_particle = True
            phrase_start = False
            i += 1
            continue
        if ch == 'へ':
            if in_reading or phrase_start or prev_particle:
                toks.extend(['h', 'e'])
                prev_particle = False
            else:
                toks.append('e')
                prev_particle = True
            phrase_start = False
            i += 1
            continue
        if ch == 'を':
            toks.append('o')
            phrase_start = False
            prev_particle = True
            i += 1
            continue
        hit = None
        for L in (2, 1):
            cand = kana[i:i + L]
            if cand in table:
                hit = (L, table[cand])
                break
        if hit is None:
            i += 1
            continue
        toks.extend(hit[1].split(' '))
        phrase_start = False
        prev_particle = False
        i += hit[0]
    return ''.join(toks)


def ja_sokuon(s: str) -> str:
    out = []
    i = 0
    while i < len(s):
        if s[i] == 'Q' and i + 1 < len(s):
            c = s[i + 1]
            if c in 'kg':
                out.append('k#' + c)
                i += 2
                continue
            if c in 'td' or c == 'j' or c == 'ʧ':
                out.append('t#' + c)
                i += 2
                continue
            if c in 's' or c == 'ʃ':
                out.append('s' + c)
                i += 2
                continue
            if c in 'pb':
                out.append('p#' + c)
                i += 2
                continue
        out.append(s[i])
        i += 1
    return ''.join(out)


def ja_hatsuon(s: str) -> str:
    out = []
    i = 0
    while i < len(s):
        if s[i] == 'N' and i + 1 < len(s):
            c = s[i + 1]
            if c in 'pbm':
                out.append('m' + c)
                i += 2
                continue
            if c in 'tdn':
                out.append('n' + c)
                i += 2
                continue
            if c == 'ʧ' or c == 'ʥ' or c == 'j':
                out.append('n^' + c)
                i += 2
                continue
            if c in 'kg':
                out.append('ŋ' + c)
                i += 2
                continue
        out.append(s[i])
        i += 1
    return ''.join(out)


def ja_phonemes(text: str, tables: dict) -> str:
    solo = solo_kanji_reading(text, tables)
    if solo:
        marked = KANJI_START + solo + KANJI_END
    else:
        marked = ja_kanji_to_kana(text, tables)
    kana = katakana_to_hiragana(marked)
    s = ja_romaji(kana, tables['ja_kana'])
    s = ja_sokuon(s)
    s = ja_hatsuon(s)
    for a, b in ROMAJI_TO_IPA2:
        s = s.replace(a, b)
    s = s.replace('...', '\u2026')
    s = s.rstrip()
    if s and s[-1] not in PUNCT_ZH:
        s += '.'
    return s


# ----------------------------------------------------------------- ids + dur
PUNCT_IDS = set()


def phonemes_to_ids(ph: str, tables: dict) -> List[int]:
    idx = tables['sym_index']
    out = []
    for ch in ph:
        i = idx.get(ch, -1)
        if i >= 0:
            out.append(i)
    return out


def intersperse(ids: List[int]) -> List[int]:
    out: List[int] = []
    for i in ids:
        out.append(0)
        out.append(i)
    out.append(0)
    return out


def blank_class(ids: List[int], k: int, punct_ids) -> int:
    n = len(ids)
    prev = ids[k - 1] if k > 0 else -1
    nxt = ids[k + 1] if k + 1 < n else -1
    prev_p = prev < 0 or prev in punct_ids
    next_p = nxt < 0 or nxt in punct_ids
    if prev_p and next_p:
        return 3
    if prev_p:
        return 2
    if next_p:
        return 1
    return 0


def token_durations(ids: List[int], table: dict, punct_ids) -> List[float]:
    """Per-token LUT shape, scaled so the total matches the ridge model."""
    lut = table['ids']
    blank = table['blank']
    fallback = table['fallback']
    base = []
    for k, tid in enumerate(ids):
        if tid == 0:
            v = blank.get('b' + str(blank_class(ids, k, punct_ids)))
            base.append(v if v is not None else fallback)
        else:
            v = lut.get(str(tid))
            base.append(v if v is not None else fallback)
    base_sum = sum(base)
    keys = table['reg']['keys']
    weights = table['reg']['weights']
    counts = {}
    for k, tid in enumerate(ids):
        counts['i' + str(tid)] = counts.get('i' + str(tid), 0) + 1
        if tid == 0:
            key = 'b' + str(blank_class(ids, k, punct_ids))
            counts[key] = counts.get(key, 0) + 1
    pred = weights[len(keys)]
    for i, key in enumerate(keys):
        pred += counts.get(key, 0) * weights[i]
    factor = pred / base_sum if base_sum > 1e-6 else 1.0
    factor = min(3.0, max(0.4, factor))
    return [b * factor for b in base]


def dur_vector(ids: List[int], table: dict, punct_ids, t_text: int = 512,
               length_scale: float = 1.0) -> List[float]:
    d = token_durations(ids, table, punct_ids)
    out = [0.0] * t_text
    for i in range(min(len(d), t_text)):
        out[i] = d[i] * length_scale
    return out


def prepare(tables_dir: str = TABLES) -> dict:
    global PUNCT_IDS
    t = load_tables(tables_dir)
    t['sym_index'] = {s: i for i, s in enumerate(t['symbols'])}
    t['zh_total'] = sum(t['zh_jieba'].values())
    t['zh_phrase_max'] = max(len(k) for k in t['zh_phrase'])
    t['ja_kanji_max'] = max((len(k) for k in t['ja_kanji']), default=1)
    PUNCT_IDS = {t['sym_index'][c] for c in ',.!?-~\u2026' if c in t['sym_index']}
    return t


def main(argv: List[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('text')
    ap.add_argument('--lang', default='zh')
    ap.add_argument('--tables', default=TABLES)
    args = ap.parse_args(argv)
    t = prepare(args.tables)
    ph = zh_phonemes(args.text, t) if args.lang == 'zh' else ja_phonemes(args.text, t)
    ids = intersperse(phonemes_to_ids(ph, t))
    print('phonemes:', ph)
    print('ids:', ids)
    print('tokens:', len(ids))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
