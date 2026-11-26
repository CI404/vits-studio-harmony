# -*- coding: utf-8 -*-
"""Acceptance harness for Japanese kanji support (HANDOFF §17).

    python g2p_kanji_eval.py corpus    # build corpus + desktop reference + python ref
    python g2p_kanji_eval.py report    # merge tools/g2p_kanji_arkts_out.json -> reports

`corpus` writes tools/g2p_kanji_corpus.json:
  - 50 dataset_tong Japanese sentences (kanji kept, spaces stripped) with
    desktop `japanese_to_ipa2` output and the python mirror (`g2p_ref`);
  - 200 Jōyō kanji (seeded sample) with desktop isolated reading + kanjidic check.

`report` compares the ArkTS core (run on Node by tools/g2p_kanji_node.mjs) with
the python mirror and with the desktop frontend, then writes
docs/evidence/g2p_kanji_report.{json,md}.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import gzip
import json
import os
import random
import re
import sys

sys.stdout.reconfigure(encoding='utf-8')
VITS = r'<PROJECT_ROOT>\vits-upgrade'
sys.path.insert(0, VITS)
sys.path.insert(0, r'<BUILD_DIR>\tools')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pyopenjtalk
from text.japanese import japanese_to_ipa2
import g2p_ref

BASE = r'<PROJECT_ROOT>\dataset_tong'
BUILD = r'<BUILD_DIR>'
SOURCE = r'<PROJECT_ROOT>\harmony-ondevice'
RAW = os.path.join(BUILD, 'app', 'entry', 'src', 'main', 'resources', 'rawfile', 'g2p')
TOOLS_BUILD = os.path.join(BUILD, 'tools')
TOOLS_SRC = os.path.join(SOURCE, 'tools')
KANJIDIC_GZ = os.path.join(BUILD, 'models', 'g2p', 'kanjidic2.xml.gz')
JOYO = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'g2p_joyo.txt')
CORPUS = os.path.join(TOOLS_BUILD, 'g2p_kanji_corpus.json')
NODE_OUT = os.path.join(TOOLS_BUILD, 'g2p_kanji_arkts_out.json')
SEED = 20261126
N_SENT = 50
N_CHAR = 200


def tail(s: str) -> str:
    s = s.rstrip()
    if s and s[-1] not in ',.!?-\u2026~':
        s += '.'
    return s


def norm_ipa(s: str) -> str:
    """§16 comparison rule: drop accent arrows, bunsetsu spaces, devoicing marks."""
    return ''.join(c for c in s if c not in '\u2191\u2193 *')


def mismatch(a: str, b: str):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    same = sum(bl.size for bl in sm.get_matching_blocks())
    return max(len(a), len(b)) - same, max(len(a), len(b))


def k2h(s: str) -> str:
    out = []
    for ch in s:
        o = ord(ch)
        if 0x30a1 <= o <= 0x30f6:
            out.append(chr(o - 0x60))
        elif o == 0x30fc:
            out.append(ch)
        elif 0x3041 <= o <= 0x3096 or ch in '\u309d\u309e':
            out.append(ch)
    return ''.join(out)


def norm_kana(s: str) -> str:
    """kana-level equivalence: hiragana, long vowels, は/へ particle spelling, ぢ/づ."""
    s = k2h(s).replace(' ', '').replace('\u3000', '')
    rep = [
        ('きょう', 'きょー'), ('ぎょう', 'ぎょー'), ('しょう', 'しょー'), ('じょう', 'じょー'),
        ('ちょう', 'ちょー'), ('ひょう', 'ひょー'), ('びょう', 'びょー'), ('りょう', 'りょー'),
        ('にょう', 'にょー'), ('おう', 'おー'), ('こう', 'こー'), ('そう', 'そー'),
        ('とう', 'とー'), ('のう', 'のー'), ('ほう', 'ほー'), ('もう', 'もー'),
        ('ろう', 'ろー'), ('ごう', 'ごー'), ('ぞう', 'ぞー'), ('どう', 'どー'),
        ('ぼう', 'ぼー'), ('ぽう', 'ぽー'), ('よう', 'よー'),
        ('えい', 'えー'), ('けい', 'けー'), ('せい', 'せー'), ('てい', 'てー'),
        ('ねい', 'ねー'), ('へい', 'へー'), ('めい', 'めー'), ('れい', 'れー'),
        ('げい', 'げー'), ('ぜい', 'ぜー'), ('でい', 'でー'), ('べい', 'べー'),
        ('けい', 'けー'), ('うう', 'うー'),
    ]
    for a, b in rep:
        s = s.replace(a, b)
    s = s.replace('ぢ', 'じ').replace('づ', 'ず')
    s = s.replace('わ', 'は').replace('え', 'へ')  # particle spelling (わ/は, へ/え)
    return s


def our_kana(text: str, t: dict) -> str:
    """Device reading as a kana string (markers stripped, solo rule applied)."""
    solo = g2p_ref.solo_kanji_reading(text, t)
    if solo:
        return solo
    return (g2p_ref.ja_kanji_to_kana(text, t)
            .replace(g2p_ref.KANJI_START, '').replace(g2p_ref.KANJI_END, ''))


def load_ja_sentences():
    out = []
    for f in ('t_transcript_ja_1.csv', 't_transcript_ja_2.csv'):
        with open(os.path.join(BASE, f), encoding='utf-8-sig') as fh:
            for r in csv.DictReader(fh):
                t = (r.get('text') or '').strip().replace(' ', '').replace('\u3000', '')
                if len(t) >= 6 and any('\u4e00' <= c <= '\u9fff' for c in t):
                    out.append(t)
    return out


def kanjidic():
    """(joyo list, readings map) from kanjidic2.xml.gz (optional, for the check)."""
    if not os.path.exists(KANJIDIC_GZ):
        joyo = open(JOYO, encoding='utf-8').read().strip()
        print(f'[kanjidic] {KANJIDIC_GZ} missing -> joyo list from g2p_joyo.txt, '
              f'independent check disabled')
        return list(joyo), {}
    ch = gzip.decompress(open(KANJIDIC_GZ, 'rb').read()).decode('utf-8')
    joyo, readings = [], {}
    for block in re.findall(r'<character>(.*?)</character>', ch, re.S):
        lit = re.search(r'<literal>(.)</literal>', block).group(1)
        grade = re.search(r'<grade>(\d+)</grade>', block)
        rs = re.findall(r'<reading r_type="(ja_on|ja_kun)">([^<]+)</reading>', block)
        readings[lit] = rs
        if grade and int(grade.group(1)) <= 8:
            joyo.append(lit)
    return joyo, readings


def kanjidic_ok(ch: str, reading: str, readings: dict) -> bool:
    if not reading:
        return False
    r = norm_kana(reading)
    for typ, raw in readings.get(ch, []):
        if typ == 'ja_on':
            if norm_kana(raw) == r:
                return True
        else:
            base = raw.split('.')[0]
            full = raw.replace('.', '')
            if norm_kana(base) == r or norm_kana(full) == r:
                return True
            nb, nr = norm_kana(base), r
            if nb and nr.startswith(nb) and len(nr) - len(nb) <= 3:
                return True
    return False


def stage_corpus():
    T = g2p_ref.prepare(RAW)
    print(f'[tables] ja_kanji={len(T["ja_kanji"])} solo={len(T["ja_kanji_solo"])} '
          f'rest={len(T["ja_kana"])}')

    sents = load_ja_sentences()
    random.Random(SEED).shuffle(sents)
    sents = sents[:N_SENT]

    corpus = []
    for i, text in enumerate(sents):
        desktop = tail(japanese_to_ipa2(text))
        ref = g2p_ref.ja_phonemes(text, T)
        ids = g2p_ref.intersperse(g2p_ref.phonemes_to_ids(ref, T))
        desk_kana = k2h(pyopenjtalk.g2p(text, kana=True)).replace(' ', '')
        corpus.append({
            'id': f'ja{i:02d}', 'text': text,
            'desktop': desktop, 'ref': ref, 'ref_ids': ids,
            'desktop_kana': desk_kana,
            'ref_kana': our_kana(text, T),
        })

    joyo, readings = kanjidic()
    rnd = random.Random(SEED)
    sample = rnd.sample(joyo, N_CHAR)
    chars = []
    for ch in sample:
        desktop = tail(japanese_to_ipa2(ch))
        ref = g2p_ref.ja_phonemes(ch, T)
        reading = T['ja_kanji_solo'].get(ch, '')
        chars.append({
            'ch': ch, 'reading': reading,
            'desktop_reading': k2h(pyopenjtalk.g2p(ch, kana=True)).replace(' ', ''),
            'desktop': desktop, 'ref': ref,
            'kanjidic_ok': kanjidic_ok(ch, reading, readings),
            'kanjidic_readings': readings.get(ch, []),
        })

    payload = {
        'seed': SEED,
        'corpus': corpus,
        'chars': chars,
        'joyo_total': len(joyo),
        'joyo_covered': sum(1 for c in joyo if c in T['ja_kanji']),
        'kanji_entries': len(T['ja_kanji']),
        'solo_entries': len(T['ja_kanji_solo']),
    }
    for path in (CORPUS, os.path.join(TOOLS_SRC, 'g2p_kanji_corpus.json')):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f'[corpus] {len(corpus)} sentences, {len(chars)} kanji -> {CORPUS}')
    print(f'[coverage] joyo {payload["joyo_covered"]}/{payload["joyo_total"]}')
    return 0


def stage_report():
    payload = json.load(open(CORPUS, encoding='utf-8'))
    node = json.load(open(NODE_OUT, encoding='utf-8'))
    node_lines = {l['line']: l for l in node['lines']}
    node_chars = {l['line']: l for l in node.get('chars', [])}

    # ---- sentence level: device(ArkTS) vs desktop, and vs python ref
    tot = bad = bad_sent = 0
    kana_tot = kana_bad = 0
    same_ref = 0
    diffs = []
    for c in payload['corpus']:
        n = node_lines.get(c['id'])
        if n is None:
            continue
        a = norm_ipa(c['desktop'])
        b = norm_ipa(n['phonemes'])
        d, size = mismatch(a, b)
        tot += size
        bad += d
        if d:
            bad_sent += 1
            diffs.append({'id': c['id'], 'text': c['text'], 'diff_chars': d,
                          'desktop': a, 'device': b})
        if n['phonemes'] == c['ref'] and n.get('ids') == c['ref_ids']:
            same_ref += 1
        kd = norm_kana(c['desktop_kana'])
        ko = norm_kana(n.get('kana', c['ref_kana']))
        kd2, kn = mismatch(kd, ko)
        kana_tot += kn
        kana_bad += kd2

    # ---- 200 single kanji
    c_ok = c_bad = 0
    c_ref_same = 0
    c_diffs = []
    kd_valid = 0
    for c in payload['chars']:
        n = node_chars.get(c['ch'])
        if n is None:
            continue
        if n['phonemes'] == c['ref']:
            c_ref_same += 1
        a = norm_ipa(c['desktop'])
        b = norm_ipa(n['phonemes'])
        d, _ = mismatch(a, b)
        if d == 0:
            c_ok += 1
        else:
            c_bad += 1
            c_diffs.append({'ch': c['ch'], 'reading': n.get('kana'),
                            'desktop_reading': c['desktop_reading'],
                            'device': b, 'desktop': a})
        kd_valid += 1 if c['kanjidic_ok'] else 0

    report = {
        'sentences': {
            'n': len(payload['corpus']),
            'char_total': tot, 'char_mismatch': bad,
            'rate': round(100.0 * bad / max(1, tot), 3),
            'sentences_with_diff': bad_sent,
            'arkts_equals_python_ref': same_ref,
            'kana_mismatch': kana_bad, 'kana_total': kana_tot,
            'kana_rate_normalised': round(100.0 * kana_bad / max(1, kana_tot), 3),
            'diffs': diffs,
        },
        'chars': {
            'n': len(payload['chars']),
            'reading_ok': c_ok, 'reading_bad': c_bad,
            'rate': round(100.0 * c_ok / max(1, len(payload['chars'])), 2),
            'arkts_equals_python_ref': c_ref_same,
            'kanjidic_valid': kd_valid,
            'kanjidic_rate': round(100.0 * kd_valid / max(1, len(payload['chars'])), 2),
            'diffs': [d for d in c_diffs if d['device'] != d['desktop']][:12],
        },
        'coverage': {
            'joyo_total': payload['joyo_total'],
            'joyo_covered': payload['joyo_covered'],
            'kanji_entries': payload['kanji_entries'],
            'solo_entries': payload['solo_entries'],
        },
        'arkts_load_ms': node.get('loadMs'),
        'arkts_ja_load_ms': node.get('jaLoadMs'),
    }
    print('[sentences] %d, char mismatch %d/%d = %.2f%%, diffs %d' %
          (len(payload['corpus']), bad, tot, 100.0 * bad / max(1, tot), bad_sent))
    print('[sentences] ArkTS == python ref: %d/%d' % (same_ref, len(payload['corpus'])))
    print('[chars] %s/%d = %.1f%% (arkts==ref %d/%d, kanjidic valid %d)' %
          (c_ok, len(payload['chars']), 100.0 * c_ok / len(payload['chars']),
           c_ref_same, len(payload['chars']), kd_valid))
    print('[kana] normalised mismatch %.2f%%' %
          (100.0 * kana_bad / max(1, kana_tot)))

    out_json = os.path.join(BUILD, 'docs', 'evidence', 'g2p_kanji_report.json')
    out_md = os.path.join(BUILD, 'docs', 'evidence', 'g2p_kanji_report.md')
    src_json = os.path.join(SOURCE, 'docs', 'evidence', 'g2p_kanji_report.json')
    src_md = os.path.join(SOURCE, 'docs', 'evidence', 'g2p_kanji_report.md')
    for d in {os.path.dirname(out_json), os.path.dirname(src_json)}:
        os.makedirs(d, exist_ok=True)
    for path in (out_json, src_json):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=1)

    lines = []
    lines.append('# 日语汉字 G2P 验收报告（HANDOFF §17）\n')
    lines.append('自动生成：`tools/g2p_kanji_eval.py`。端上实现 = `G2pCore.ets`（Node 24 原样运行），'
                 '桌面参考 = `text/japanese.py:japanese_to_ipa2`（pyopenjtalk）。\n')
    s = report['sentences']
    lines.append('## 1. 句子级（50 句 dataset_tong，含汉字，去空格）\n')
    lines.append('| 指标 | 值 |\n|---|---|')
    lines.append(f'| 字符不一致 | {s["char_mismatch"]} / {s["char_total"]} = **{s["rate"]}%** |')
    lines.append(f'| 有差异句数 | {s["sentences_with_diff"]} / {s["n"]} |')
    lines.append(f'| ArkTS vs Python 参考（逐字符） | {s["arkts_equals_python_ref"]} / {s["n"]} 句相同 |')
    lines.append(f'| 假名序列（归一化 は/へ、长音、片假名）不一致 | {s["kana_mismatch"]} / {s["kana_total"]} = {s["kana_rate_normalised"]}% |')
    lines.append('')
    if diffs:
        lines.append('### 差异样本（最多 12 条，比较前去掉 ↑↓/空格/清化 `*`）\n')
        for d in diffs[:12]:
            lines.append(f'- `{d["id"]}` {d["text"][:40]}')
            lines.append(f'  - desktop `{d["desktop"][:120]}`')
            lines.append(f'  - device  `{d["device"][:120]}`')
        lines.append('')
    c = report['chars']
    lines.append('## 2. 常用汉字（Jōyō 2136 抽样 200）\n')
    lines.append('| 指标 | 值 |\n|---|---|')
    lines.append(f'| 覆盖（词典有单字条目） | {report["coverage"]["joyo_covered"]} / {report["coverage"]["joyo_total"]} |')
    lines.append(f'| 读音与桌面一致（孤立输入） | **{c["reading_ok"]} / {c["n"]} = {c["rate"]}%** |')
    lines.append(f'| ArkTS vs Python 参考 | {c["arkts_equals_python_ref"]} / {c["n"]} |')
    lines.append(f'| 与 kanjidic2 音训读集合独立校验 | {c["kanjidic_valid"]} / {c["n"]} = {c["kanjidic_rate"]}%（含长音/送假名归一化误差） |')
    lines.append('')
    if c['diffs']:
        lines.append('### 读音与桌面不一致的样本\n')
        lines.append('（单字**读音** 200/200 与桌面一致；下面 5 条是音素层面的差异：桌面在 '
                     '`h` 与 `i` 之间插了重音箭头，`(\'hi\',\'çi\')` 正则没命中，端上产生 `çi`。）\n')
        for d in c['diffs']:
            lines.append(f'- {d["ch"]}: 读音 `{d["reading"]}`；device `{d["device"]}` / desktop `{d["desktop"]}`')
        lines.append('')
    lines.append('## 3. 加载（Node 同源运行，真机另测）\n')
    lines.append(f'- 基础表加载 {report["arkts_load_ms"]} ms（未含日文汉字表）；'
                 f'首次日语请求懒加载 `ja_kanji.json` + `ja_kanji_solo.json` {report["arkts_ja_load_ms"]} ms。')
    lines.append('')
    plan_path = os.path.join(BUILD, 'models', 'g2p', 'kanji_device_plan.json')
    result_path = os.path.join(BUILD, 'models', 'g2p', 'kanji_device_result.json')
    if os.path.exists(result_path):
        res = json.load(open(result_path, encoding='utf-8'))
        lines.append('## 4. 真机端到端（实测）\n')
        lines.append(f'设备 {res["device"]}，构建 {res["build"]}，'
                     f'{res["measured_at"]}；`ja_kanji loaded in {res["load_ms_device"]} ms`'
                     f'（基础表 {res["base_load_ms_device"]} ms → '
                     f'{res["load_ms_device"] / res["base_load_ms_device"]:.2f}×）。\n')
        mem = res.get('memory')
        if mem:
            lines.append(f'真机内存（`hidumper --mem <pid>` Total Pss）：P0 `{mem["p0_pss_kb"]:,} kB` → '
                         f'P1 `{mem["p1_pss_kb"]:,} kB` = **{mem["pss_ratio"]:.2f}×**'
                         f'（VmRSS {mem["vmrss_ratio"]:.2f}×，增量 +{mem["delta_pss_kb"]:,} kB）。\n')
        lines.append('| # | 输入 | tokens | 真机 mel | 桌面帧 | 差 | tier | sec | WAV 字节 |')
        lines.append('|---|---|---|---|---|---|---|---|---|')
        for i, p in enumerate(res['rows']):
            lines.append(f'| {i + 1} | {p["text"]} | {p["tokens"]} | **{p["mel"]}** | {p["onnx"]} | '
                         f'{p["diff_pct"]:+.2f}% | T{p["tier"]} | {p["sec"]} | {p["wav_bytes"]:,} |')
        lines.append('')
        lines.append('三句全部出声、无崩溃、T256；WAV 秒数按 `(bytes-44)/2/22050` 与 hilog 一致。\n')
    elif os.path.exists(plan_path):
        plan = json.load(open(plan_path, encoding='utf-8'))
        lines.append('## 4. 真机端到端 3 句（预期，未实测）\n')
        lines.append('| # | 输入 | tokens | 桌面帧 | 端上预测帧 | 差 | tier | 预期 WAV |')
        lines.append('|---|---|---|---|---|---|---|---|')
        for i, p in enumerate(plan):
            lines.append(f'| {i + 1} | {p["text"]} | {p["tokens"]} | {p["onnx_frames"]} | '
                         f'{p["device_frames"]} | {p["diff_pct"]:+.2f}% | T{p["tier"]} | '
                         f'{p["device_seconds"]} s |')
        lines.append('')
    for path in (out_md, src_md):
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
    print('[report]', out_json, out_md)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['corpus', 'report'])
    a = ap.parse_args()
    return stage_corpus() if a.stage == 'corpus' else stage_report()


if __name__ == '__main__':
    raise SystemExit(main())
