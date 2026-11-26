# -*- coding: utf-8 -*-
"""Merge the Node run of the device core with the desktop frontend and emit the
consistency report (docs/evidence/g2p_consistency.{json,md}).

It checks, per sentence:
  1. ArkTS core output == Python reference output  (port correctness)
  2. Python reference output vs the desktop cleaner (the model's real frontend)
  3. duration sum of the ArkTS core vs the Python reference
"""
from __future__ import annotations

import difflib
import io
import json
import os
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, r'<BUILD_DIR>\tools')
import g2p_ref  # noqa: E402

CORPUS = r'<BUILD_DIR>\tools\g2p_corpus.json'
ARKTS = r'<BUILD_DIR>\tools\g2p_arkts_out.json'
OUT_DIR = r'<BUILD_DIR>\docs\evidence'
T = g2p_ref.prepare()


def diff_chars(a: str, b: str):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    same = sum(bl.size for bl in sm.get_matching_blocks())
    return max(len(a), len(b)) - same, max(len(a), len(b))


def norm_ja(s: str) -> str:
    return re.sub(r'[\u2191\u2193 *]', '', s)


def main():
    corpus = {c['line']: c for c in json.load(open(CORPUS, encoding='utf-8'))}
    ark = json.load(open(ARKTS, encoding='utf-8'))
    lines = ark['lines']
    report = {'corpus': {'zh': 0, 'ja': 0}, 'arkts_equal_ref': 0, 'arkts_total': 0,
              'per_lang': {}, 'samples': [], 'dur_checks': 0, 'dur_mismatch': 0}
    agg = {}
    dur_max = 0.0
    for ln in lines:
        c = corpus[ln['line']]
        lang = ln['lang']
        report['corpus'][lang] += 1
        # ref duration for the same ids (python path) vs arkts dur sum
        table = T['dur_zh'] if lang == 'zh' else T['dur_ja']
        ref_dur = g2p_ref.token_durations(ln['ids'], table, g2p_ref.PUNCT_IDS)[:512]
        d = abs(sum(ref_dur) - ln['durSum'])
        dur_max = max(dur_max, d)
        report['dur_checks'] += 1
        if d > 0.11:
            report['dur_mismatch'] += 1
        a = agg.setdefault(lang, {'chars': 0, 'mis': 0, 'sents': 0, 'bad': 0,
                                  'arkts_same': 0, 'arkts_bad': 0})
        a['sents'] += 1
        same_arkts = ln['phonemes'] == c['ref'] and ln['ids'] == c['ref_ids']
        if same_arkts:
            a['arkts_same'] += 1
        else:
            a['arkts_bad'] += 1
        if lang == 'ja':
            desktop = norm_ja(c['desktop'])
            device = norm_ja(ln['phonemes'])
        else:
            desktop = c['desktop']
            device = ln['phonemes']
        mis, total = diff_chars(desktop, device)
        a['chars'] += total
        a['mis'] += mis
        if mis:
            a['bad'] += 1
            if len(report['samples']) < 8:
                report['samples'].append({'line': ln['line'], 'lang': lang, 'text': c['text'],
                                          'diff_chars': mis, 'desktop': desktop,
                                          'arkts': device})
    report['arkts_total'] = len(lines)
    report['arkts_equal_ref'] = sum(1 for ln in lines if ln['phonemes'] ==
                                    corpus[ln['line']]['ref'])
    for lang, a in agg.items():
        report['per_lang'][lang] = {
            'sentences': a['sents'],
            'char_mismatch': a['mis'],
            'char_total': a['chars'],
            'mismatch_pct': round(100.0 * a['mis'] / max(1, a['chars']), 3),
            'sentences_with_diff': a['bad'],
            'arkts_vs_python_ref_identical': a['arkts_same'],
        }
    report['dur_max_diff'] = round(dur_max, 4)
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(report, open(os.path.join(OUT_DIR, 'g2p_consistency.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    md = ['# G2P 一致性报告（桌面前端 vs 端上 ArkTS）', '',
          f"语料：中文 50 句（随机，去空格）+ 日语 50 句（随机，kana 读音）",
          f"端上实现：`app/.../vits/G2pCore.ets`（Node 直接运行同一文件）", '']
    md.append('| 语言 | 句数 | 桌面前端 | 字符串不一致率 | 不一致句 |')
    md.append('|---|---|---|---|---|')
    for lang, a in agg.items():
        front = 'chinese_to_ipa（jieba+pypinyin+cn2an）' if lang == 'zh' else \
            'japanese_to_ipa2（pyopenjtalk）'
        md.append(f'| {lang} | {a["sents"]} | {front} | '
                  f'{100.0*a["mis"]/max(1,a["chars"]):.2f}% ({a["mis"]}/{a["chars"]} 字符) | {a["bad"]} |')
    md.append('')
    md.append(f'- 端上 ArkTS 与桌面 Python 参考实现（同规则表）：'
              f'{report["arkts_equal_ref"]}/{report["arkts_total"]} 句音素串完全一致。')
    md.append(f'- 日语比较前做音素级归一化：去重音箭头 ↑↓、帮节空格、清化标记 *（音位不变）。')
    md.append(f'- 时长（端上 LUT+回归 vs Python 参考）最大偏差 {report["dur_max_diff"]:.3f} token。')
    md.append('')
    md.append('## 差异样本')
    md.append('')
    for s in report['samples']:
        md.append(f'### {s["line"]} ({s["lang"]}) {s["text"]}')
        md.append('```')
        md.append('桌面 ' + s['desktop'])
        md.append('端上 ' + s['arkts'])
        md.append('```')
    open(os.path.join(OUT_DIR, 'g2p_consistency.md'), 'w', encoding='utf-8').write('\n'.join(md))
    print(json.dumps(report['per_lang'], ensure_ascii=False, indent=1))
    print('arkts==python-ref', report['arkts_equal_ref'], '/', report['arkts_total'],
          'dur_max', report['dur_max_diff'])
    print('wrote', OUT_DIR + r'\g2p_consistency.json/.md')


if __name__ == '__main__':
    main()
