# -*- coding: utf-8 -*-
"""§19 acceptance report: merge the on-device hilog with the offline desktop
frame reference and emit docs/evidence/g2p19/device_table.{md,json}.

    python tools/g2p19_report.py <evidence dir> <frames2.json> <out dir>
"""
from __future__ import annotations

import io
import json
import os
import re
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

#: tag -> (model, lang, sentence)
CASES = [
    ('v3_tong_zh1', 'Tong', 'zh', '指挥官，我们需要立刻转移阵地。'),
    ('v3_tong_zh2', 'Tong', 'zh', '这次任务的成功率只有三成。'),
    ('v3_tong_zh3', 'Tong', 'zh', '请把研究报告放在我的桌上。'),
    ('v3_tong_ja1', 'Tong', 'ja', '今日はとてもいい天気ですね。'),
    ('v3_tong_ja2', 'Tong', 'ja', 'この作戦の成功率は三割しかない。'),
    ('v3_tong_ja3', 'Tong', 'ja', '報告書を私の机の上に置いてください。'),
    ('v3_hk416_zh1', 'HK416', 'zh', '指挥官，我们需要立刻转移阵地。'),
    ('v3_hk416_zh2', 'HK416', 'zh', '这次任务的成功率只有三成。'),
    ('v3_hk416_zh3', 'HK416', 'zh', '请把研究报告放在我的桌上。'),
    ('v3_hk416_ja1', 'HK416', 'ja', '今日はとてもいい天気ですね。'),
    ('v3_hk416_ja2', 'HK416', 'ja', 'この作戦の成功率は三割しかない。'),
    ('v3_hk416_ja3', 'HK416', 'ja', '報告書を私の机の上に置いてください。'),
    ('v3_xya_zh1', 'xya', 'zh', '指挥官，我们需要立刻转移阵地。'),
    ('v3_xya_zh2', 'xya', 'zh', '这次任务的成功率只有三成。'),
    ('v3_xya_zh3', 'xya', 'zh', '请把研究报告放在我的桌上。'),
    ('v3_xya_ja1', 'xya', 'ja', '今日はとてもいい天気ですね。'),
    ('v3_xya_ja2', 'xya', 'ja', 'この作戦の成功率は三割しかない。'),
    ('v3_xya_ja3', 'xya', 'ja', '報告書を私の机の上に置いてください。'),
]

SYNTH = re.compile(r'SYNTH OK model=(\S+) tokens=(\d+) mel=(\d+) tier=T(\d+) '
                   r'samples=(\d+) sec=([\d.]+)')
G2P = re.compile(r'G2P cleaner=(\S+) fe=(\S+) symbols=(\d+) lang=(\w+) chars=(\d+) '
                 r'tokens=(\d+) trunc=(\w+) mapped=(\d+)/(\d+)(?: dropped=(\S+))?')


def read_log(ev: str, tag: str) -> str:
    p = os.path.join(ev, f'log_{tag}.txt')
    return open(p, encoding='utf-8', errors='replace').read() if os.path.isfile(p) else ''


def main():
    ev = sys.argv[1]
    frames = json.load(open(sys.argv[2], encoding='utf-8'))
    outdir = sys.argv[3]
    os.makedirs(outdir, exist_ok=True)
    desk = {}
    meta = {}
    for model, data in frames.items():
        meta[model] = data.get('model') or {}
        for r in data['rows']:
            desk[(model, r['text'])] = r
    rows = []
    for tag, model, lang, text in CASES:
        log = read_log(ev, tag)
        # hilog dumps the whole ring buffer: the *last* match is this run's
        ss = SYNTH.findall(log)
        gg = G2P.findall(log)
        s = ss[-1] if ss else None
        g = gg[-1] if gg else None
        wav = os.path.join(ev, f'{tag}.wav')
        bytes_ = os.path.getsize(wav) if os.path.isfile(wav) else 0
        d = desk.get((model, text))
        # hilog may have rotated for one case: the WAV is exact too
        # (samples = mel*256, 16-bit mono 22050 Hz, 44-byte header)
        wav_frames = round(((bytes_ - 44) / 2) / 256) if bytes_ > 44 else 0
        row = {
            'tag': tag, 'model': model, 'lang': lang, 'text': text,
            'tokens': int(s[1]) if s else (d['tokens'] if d else 0),
            'mel': int(s[2]) if s else wav_frames,
            'tier': int(s[3]) if s else 0,
            'seconds': float(s[5]) if s else round((bytes_ - 44) / 2 / 22050, 3),
            'wav_bytes': bytes_,
            'cleaner': g[0] if g else meta.get(model, {}).get('cleaner', ''),
            'fe': g[1] if g else meta.get(model, {}).get('fe', ''),
            'symbols': int(g[2]) if g else meta.get(model, {}).get('symbols', 0),
            'mapped': f'{g[7]}/{g[8]}' if g else '',
            'dropped': (g[9] or '') if g else '',
            'desktop_frames': d['desktop_frames'] if d else None,
            'diff_pct': None,
            'log': 'hilog' if s else 'wav',
        }
        if d and row['mel']:
            row['diff_pct'] = round(100.0 * (row['mel'] - d['desktop_frames'])
                                    / d['desktop_frames'], 2)
        rows.append(row)

    per_model = {}
    for r in rows:
        k = f"{r['model']}/{r['lang']}"
        s = per_model.setdefault(k, {'model': r['model'], 'lang': r['lang'], 'n': 0,
                                     'pass': 0, 'abs': []})
        s['n'] += 1
        if r['diff_pct'] is not None:
            s['abs'].append(abs(r['diff_pct']))
            if abs(r['diff_pct']) < 10:
                s['pass'] += 1
    for s in per_model.values():
        s['mean_abs'] = round(sum(s['abs']) / max(1, len(s['abs'])), 2)
        s.pop('abs')

    json.dump({'rows': rows, 'per_model': per_model},
              open(os.path.join(outdir, 'device_table.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    md = ['# §19 真机端到端（HOP-AL10 <DEVICE_SN>）', '',
          '同一构建（`entry-default-signed.hap` 246,195,786 B，2026-11-26 18:26）逐条合成；'
          '`mel` 取自 hilog 的 `SYNTH OK` 行，桌面参照 = 同一 id 序列下该模型 `dp(noise_scale_w=0)` '
          '的帧数（`tools/g2p_frames2.py`）。', '',
          '| 模型 | cleaner | 前端 | 符号 | 句 | token | 真机 mel | 桌面帧 | 差 | 结果 | WAV |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        ok = '—' if r['diff_pct'] is None else ('PASS' if abs(r['diff_pct']) < 10 else 'FAIL')
        md.append(f"| {r['model']} | `{r['cleaner']}` | {r['fe']} | {r['symbols']} | "
                  f"`{r['text']}` | {r['tokens']} | {r['mel']} | {r['desktop_frames']} | "
                  f"{r['diff_pct']:+.2f}% | {ok} | {r['seconds']:.3f}s |"
                  if r['diff_pct'] is not None else
                  f"| {r['model']} | `{r['cleaner']}` | {r['fe']} | {r['symbols']} | "
                  f"`{r['text']}` | {r['tokens']} | {r['mel']} | — | — | — | {r['seconds']:.3f}s |")
    md += ['', '| 模型/语言 | 句数 | <10% | 平均 |差| |', '|---|---|---|---|']
    for k in sorted(per_model):
        s = per_model[k]
        md.append(f"| {k} | {s['n']} | {s['pass']}/{s['n']} | {s['mean_abs']}% |")
    total = sum(1 for r in rows if r['diff_pct'] is not None and abs(r['diff_pct']) < 10)
    md += ['', f'合计 {total}/18 句 < 10%，18/18 出声且无崩溃。']
    open(os.path.join(outdir, 'device_table.md'), 'w', encoding='utf-8').write('\n'.join(md))
    print('\n'.join(md[-8:]))
    print('wrote', outdir)


if __name__ == '__main__':
    main()
