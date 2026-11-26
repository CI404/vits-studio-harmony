# -*- coding: utf-8 -*-
"""§19 consistency report: device frontend (Node running G2pCore.ets) vs the
desktop cleaner in text/cleaners.py, for every model (IPA and romaji).

Pipeline:
  1. tools/g2p_gen_corpus2.py   -> g2p_corpus2.json   (text + desktop cleaner output)
  2. dump every model's symbol table -> g2p_symbols.json
  3. node tools/g2p_eval.mjs    -> g2p_eval_out.json  (device phonemes + ids)
  4. this script                -> docs/evidence/g2p_models_report.{json,md}

Japanese is compared after dropping accent arrows ↑↓, bunsetsu spaces and the
devoicing mark * (the same normalisation as §16.6 / §17.6): those are prosody
marks the device cannot predict without an accent model, not phonemes.
"""
from __future__ import annotations

import difflib
import io
import json
import os
import re
import subprocess
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, r'<PROJECT_ROOT>\vits-upgrade')

TOOLS = r'<BUILD_DIR>\tools'
MODELS_DIR = r'<BUILD_DIR>\models\g2p'
OUT_DIR = r'<BUILD_DIR>\docs\evidence'
CORPUS = os.path.join(TOOLS, 'g2p_corpus2.json')
SYMBOLS = os.path.join(MODELS_DIR, 'g2p_symbols.json')
NODE_OUT = os.path.join(MODELS_DIR, 'g2p_eval_out.json')
TABLE_DIR = r'<BUILD_DIR>\app\entry\src\main\resources\rawfile\g2p'
MODELS = ['Tong', 'HK416', 'xya']


def norm_ja(s: str) -> str:
    return re.sub(r'[\u2191\u2193 *]', '', s)


def diff_chars(a: str, b: str):
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    same = sum(bl.size for bl in sm.get_matching_blocks())
    return max(len(a), len(b)) - same, max(len(a), len(b))


def step1_corpus():
    if not os.path.exists(CORPUS):
        subprocess.run([sys.executable, os.path.join(TOOLS, 'g2p_gen_corpus2.py')], check=True)
    return json.load(open(CORPUS, encoding='utf-8'))


def step2_symbols():
    from vits.loader import ModelRegistry
    reg = ModelRegistry(r'<PROJECT_ROOT>\vits-upgrade\registry.json')
    out = {}
    for name in MODELS:
        model = reg.load(name, device='cpu', verbose=False)
        out[name] = list(model.spec.symbols)
    os.makedirs(MODELS_DIR, exist_ok=True)
    json.dump(out, open(SYMBOLS, 'w', encoding='utf-8'), ensure_ascii=False)
    return out


def step3_node():
    subprocess.run(['node', os.path.join(TOOLS, 'g2p_eval.mjs'),
                    TABLE_DIR, CORPUS, SYMBOLS, NODE_OUT], check=True)
    return json.load(open(NODE_OUT, encoding='utf-8'))


def main():
    corpus = {c['line'] + '@' + c['model']: c for c in step1_corpus()}
    step2_symbols()
    ark = step3_node()

    agg: dict = {}
    samples: dict = {}
    rows = []
    for ln in ark['lines']:
        key = f'{ln["model"]}/{ln["lang"]}'
        c = corpus[ln['line'] + '@' + ln['model']]
        a = norm_ja(ln['phonemes']) if ln['lang'] == 'ja' else ln['phonemes']
        b = norm_ja(c['ref']) if ln['lang'] == 'ja' else c['ref']
        mis, total = diff_chars(a, b)
        same_ids = ln['deviceIds'] == ln['refIds']
        s = agg.setdefault(key, {
            'model': ln['model'], 'lang': ln['lang'], 'cleaner': ln['cleaner'],
            'symbols': ln['symbols'], 'frontend': ln['fe'],
            'cases': 0, 'chars': 0, 'mis': 0, 'bad': 0, 'ids_match': 0,
            'kept': 0, 'dropped': 0, 'lost': {},
        })
        s['cases'] += 1
        s['chars'] += total
        s['mis'] += mis
        s['kept'] += ln['kept']
        s['dropped'] += ln['dropped']
        for ch in ln['lost']:
            s['lost'][ch] = s['lost'].get(ch, 0) + 1
        if mis:
            s['bad'] += 1
            bucket = samples.setdefault(key, [])
            if len(bucket) < 4:
                bucket.append({'line': ln['line'], 'text': ln['text'],
                               'desktop': ln['desktop'], 'diff': mis, 'total': total,
                               'ref': b, 'dev': a})
        if same_ids:
            s['ids_match'] += 1
        rows.append({
            'model': ln['model'], 'line': ln['line'], 'lang': ln['lang'],
            'text': ln['text'], 'desktop': ln['desktop'],
            'device': ln['phonemes'], 'desktopClean': c['ref'],
            'tokens': ln['deviceTokens'], 'ref_tokens': ln['refTokens'],
            'diff_chars': mis, 'diff_total': total, 'ids_match': same_ids,
            'kept': ln['kept'], 'dropped': ln['dropped'], 'lost': ln['lost'],
        })

    for s in agg.values():
        s['mismatch_pct'] = round(100.0 * s['mis'] / max(1, s['chars']), 3)
        s['ids_match_pct'] = round(100.0 * s['ids_match'] / max(1, s['cases']), 1)
        s['drop_pct'] = round(100.0 * s['dropped'] / max(1, s['kept'] + s['dropped']), 2)

    os.makedirs(OUT_DIR, exist_ok=True)
    report = {'load_ms': ark['loadMs'], 'per_model_lang': agg, 'rows': rows,
              'samples': samples}
    json.dump(report, open(os.path.join(OUT_DIR, 'g2p_models_report.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)

    md = ['# §19 通用 G2P 一致性报告（端上 ArkTS vs 桌面前端）', '',
          '端上实现：`app/.../vits/G2pCore.ets`（Node 24 直接运行同一份文件，未改一行）',
          '桌面参考：`vits-upgrade/text/cleaners.py` —— `cjke_cleaners2`(Tong) / '
          '`zh_ja_mixture_cleaners`(HK416/xya)',
          '', '| 模型 | cleaner | 前端 | 符号表 | 语言 | 句数 | 字符不一致 | 不一致句 | '
          'id 序列完全一致 | 丢弃音素 |', '|---|---|---|---|---|---|---|---|---|---|']
    for key in [f'{m}/{l}' for m in MODELS for l in ('zh', 'ja')]:
        s = agg[key]
        md.append(f"| {s['model']} | `{s['cleaner']}` | {s['frontend']} | {s['symbols']} | "
                  f"{s['lang']} | {s['cases']} | **{s['mismatch_pct']}%** "
                  f"({s['mis']}/{s['chars']}) | {s['bad']}/{s['cases']} | "
                  f"{s['ids_match']}/{s['cases']} | {s['drop_pct']}% |")
    md += ['', '日语比较前做与 §17 相同的归一化（去 ↑↓ 重音箭头、文节空格、清化 `*`）。', '']
    for key, items in samples.items():
        md += [f'## 差异样本 {key}', '']
        for s in items:
            md += [f'**{s["line"]}** `{s["text"]}`（{s["diff"]}/{s["total"]} 字符）', '```',
                   '桌面 ' + s['ref'], '端上 ' + s['dev'], '```']
    open(os.path.join(OUT_DIR, 'g2p_models_report.md'), 'w', encoding='utf-8').write(
        '\n'.join(md))
    for key in [f'{m}/{l}' for m in MODELS for l in ('zh', 'ja')]:
        s = agg[key]
        print(f"[{key}] {s['cleaner']} {s['symbols']}sym: {s['mismatch_pct']}% "
              f"({s['mis']}/{s['chars']}) bad {s['bad']}/{s['cases']} "
              f"ids {s['ids_match']}/{s['cases']} drop {s['drop_pct']}%")
    print('wrote', os.path.join(OUT_DIR, 'g2p_models_report.md'))


if __name__ == '__main__':
    main()
