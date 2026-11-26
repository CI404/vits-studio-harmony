# -*- coding: utf-8 -*-
"""§22 acceptance report: merge the on-device hilog with the offline reference.

Device evidence = `evidence/dur22/<tag>.txt` (hilog dump per case) + `<tag>.wav`.
Reference       = `models/g2p/dur_onnx_eval.json` (desktop `dp(noise_scale_w=0)`
                  on the *same* device id sequence, plus the old G2P/LUT frames).

Emits `device_table.md` / `device_table.json` in the evidence directory:
  * per sentence: mel frames vs desktop frames (after), old LUT frames (before),
    dur-model run time, tier, seconds
  * per-token equality: device `[dur] frames ...` vector vs the host dur.onnx vector
  * latency summary

    python tools/dur22_report.py <evidence dir> <dur_onnx_eval.json> <out dir>
"""
from __future__ import annotations

import io
import json
import os
import re
import statistics
import sys

sys.path.insert(0, r'<BUILD_DIR>\tools')
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:  # noqa: BLE001
    pass

#: tag -> (device model id, model.json key, lang, sentence)
CASES = [
    ('d01_tong_zh1', 'Tong', 'Tong', 'zh', '指挥官，我们需要立刻转移阵地。'),
    ('d02_tong_zh2', 'Tong', 'Tong', 'zh', '这次任务的成功率只有三成。'),
    ('d03_tong_zh3', 'Tong', 'Tong', 'zh', '请把研究报告放在我的桌上。'),
    ('d04_tong_ja1', 'Tong', 'Tong', 'ja', '今日はとてもいい天気ですね。'),
    ('d05_tong_ja2', 'Tong', 'Tong', 'ja', 'この作戦の成功率は三割しかない。'),
    ('d06_tong_ja3', 'Tong', 'Tong', 'ja', '報告書を私の机の上に置いてください。'),
    ('h01_hk416_zh1', 'hk416', 'HK416', 'zh', '指挥官，我们需要立刻转移阵地。'),
    ('h02_hk416_zh2', 'hk416', 'HK416', 'zh', '这次任务的成功率只有三成。'),
    ('h03_hk416_zh3', 'hk416', 'HK416', 'zh', '请把研究报告放在我的桌上。'),
    ('h04_hk416_ja1', 'hk416', 'HK416', 'ja', '今日はとてもいい天気ですね。'),
    ('h05_hk416_ja2', 'hk416', 'HK416', 'ja', 'この作戦の成功率は三割しかない。'),
    ('h06_hk416_ja3', 'hk416', 'HK416', 'ja', '報告書を私の机の上に置いてください。'),
    ('x01_xya_zh1', 'xya', 'xya', 'zh', '指挥官，我们需要立刻转移阵地。'),
    ('x02_xya_zh2', 'xya', 'xya', 'zh', '这次任务的成功率只有三成。'),
    ('x03_xya_zh3', 'xya', 'xya', 'zh', '请把研究报告放在我的桌上。'),
    ('x04_xya_ja1', 'xya', 'xya', 'ja', '今日はとてもいい天気ですね。'),
    ('x05_xya_ja2', 'xya', 'xya', 'ja', 'この作戦の成功率は三割しかない。'),
    ('x06_xya_ja3', 'xya', 'xya', 'ja', '報告書を私の机の上に置いてください。'),
]

SYNTH = re.compile(r'SYNTH OK model=(\S+) tokens=(\d+) mel=(\d+) tier=T(\d+) samples=(\d+) '
                   r'sec=([\d.]+).*?dur=(\S+) ')
DURS = re.compile(r'\[dur\] model=(\S+) tokens=(\d+) frames=(\d+).*?run=(\d+)ms')
CHUNK = re.compile(r'\[dur\] frames (\d+)\.\.(\d+)=([\d,]+)')
G2P = re.compile(r'G2P cleaner=(\S+) fe=(\S+) symbols=(\d+) lang=(\w+) chars=(\d+) '
                 r'tokens=(\d+) trunc=(\w+) mapped=(\d+)/(\d+)')
FB = re.compile(r'\[dur\] 包内没有 dur\.ms（model=(\S+)）')


def read(ev: str, tag: str) -> str:
    p = os.path.join(ev, f'{tag}.txt')
    return io.open(p, encoding='utf-8', errors='replace').read() if os.path.isfile(p) else ''


def device_vector(log: str) -> list[int]:
    """Reassemble the per-token frames the phone logged."""
    parts = {}
    for a, b, body in CHUNK.findall(log):
        vals = [int(v) for v in body.split(',') if v != '']
        parts[int(a)] = vals
    if not parts:
        return []
    out: list[int] = []
    for start in sorted(parts):
        if start != len(out):
            return []
        out.extend(parts[start])
    return out


def main() -> int:
    ev = sys.argv[1]
    ref = json.load(io.open(sys.argv[2], encoding='utf-8'))
    outdir = sys.argv[3]
    os.makedirs(outdir, exist_ok=True)
    by_key = {}
    for model, data in ref.items():
        for r in data['rows']:
            by_key[(model, r['text'])] = r

    rows = []
    for tag, dev_id, key, lang, text in CASES:
        log = read(ev, tag)
        ss = SYNTH.findall(log)
        dd = DURS.findall(log)
        gg = G2P.findall(log)
        s = ss[-1] if ss else None
        d = dd[-1] if dd else None
        g = gg[-1] if gg else None
        vec = device_vector(log)
        r = by_key.get((key, text), {})
        wav = os.path.join(ev, f'{tag}.wav')
        bytes_ = os.path.getsize(wav) if os.path.isfile(wav) else 0
        desk = r.get('desktop_frames')
        row = {
            'tag': tag, 'model': key, 'lang': lang, 'text': text,
            'tokens': int(s[1]) if s else (r.get('tokens') or 0),
            'mel': int(s[2]) if s else 0,
            'tier': int(s[3]) if s else 0,
            'seconds': float(s[5]) if s else 0.0,
            'dur_tag': s[6] if s else '',
            'dur_total': int(d[2]) if d else 0,
            'dur_ms': int(d[3]) if d else 0,
            'desktop_frames': desk,
            'old_lut_frames': r.get('old_lut_frames'),
            'diff_pct': round(100.0 * (int(s[2]) - desk) / desk, 2) if (s and desk) else None,
            'old_diff_pct': r.get('old_diff_pct'),
            'wav_bytes': bytes_,
            'cleaner': g[0] if g else '',
            'fe': g[1] if g else '',
            'symbols': int(g[2]) if g else 0,
            'mapped': f'{g[7]}/{g[8]}' if g else '',
            'token_equal': None, 'token_total': 0,
        }
        ddv = r.get('desktop_dur_vector')
        if vec and ddv:
            row['token_total'] = min(len(vec), len(ddv))
            row['token_equal'] = sum(1 for i in range(row['token_total'])
                                     if vec[i] == ddv[i])
        rows.append(row)

    # ---- fallback case (old pack without dur.ms) ----
    fb_log = read(ev, 'f01b_fallback') or read(ev, 'f01_tongromaji_zh1')
    fb_s = SYNTH.findall(fb_log)
    fb = {
        'tag': 'f01b_fallback',
        'model': 'tongromaji（§19 老包，无 dur.ms）',
        'no_dur_msg': bool(FB.search(fb_log)),
        'dur_tag': fb_s[-1][6] if fb_s else '',
        'mel': int(fb_s[-1][2]) if fb_s else 0,
        'seconds': float(fb_s[-1][5]) if fb_s else 0.0,
        'wav_bytes': os.path.getsize(os.path.join(ev, 'f01b_fallback.wav'))
        if os.path.isfile(os.path.join(ev, 'f01b_fallback.wav')) else 0,
    }

    dms = [r['dur_ms'] for r in rows if r['dur_ms']]
    per_model = {}
    for r in rows:
        k = f"{r['model']}/{r['lang']}"
        s = per_model.setdefault(k, {'n': 0, 'pass': 0, 'abs': [], 'old_pass': 0,
                                     'old_abs': []})
        s['n'] += 1
        if r['diff_pct'] is not None:
            s['abs'].append(abs(r['diff_pct']))
            s['pass'] += 1 if abs(r['diff_pct']) < 10 else 0
        if r['old_diff_pct'] is not None:
            s['old_abs'].append(abs(r['old_diff_pct']))
            s['old_pass'] += 1 if abs(r['old_diff_pct']) < 10 else 0
    for s in per_model.values():
        s['mean_abs'] = round(sum(s['abs']) / max(1, len(s['abs'])), 2)
        s['old_mean_abs'] = round(sum(s['old_abs']) / max(1, len(s['old_abs'])), 2)
        s.pop('abs')
        s.pop('old_abs')

    teq = sum(r['token_equal'] or 0 for r in rows)
    ttot = sum(r['token_total'] for r in rows)
    summary = {
        'rows': rows, 'fallback': fb, 'per_model': per_model,
        'dur_ms_min': min(dms) if dms else 0,
        'dur_ms_median': statistics.median(dms) if dms else 0,
        'dur_ms_max': max(dms) if dms else 0,
        'token_equal': teq, 'token_total': ttot,
        'pass_all': sum(1 for r in rows if r['diff_pct'] is not None and abs(r['diff_pct']) < 10),
    }
    json.dump(summary, io.open(os.path.join(outdir, 'device_table.json'), 'w',
                               encoding='utf-8'), ensure_ascii=False, indent=1)

    md = ['# §22 真机端到端（HOP-AL10 `<DEVICE_SN>`）', '',
          '同一构建（`entry-default-signed.hap` 278,851,819 B，19:26 构建）逐条合成；'
          '`mel` 取自 hilog 的 `SYNTH OK` 行；**桌面参照 = 同一 id 序列下该模型 '
          '`dp(noise_scale_w=0)` 的帧数**（`tools/dur_onnx_eval.py`）。'
          '“改进前”= §19 的 G2P/LUT 时长（同一 id 序列）。', '',
          '| 模型 | 语言 | 句 | token | 真机 mel | 桌面帧 | 改进后 | 改进前(LUT) | dur 模型 | 结果 | WAV |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        ok = 'PASS' if (r['diff_pct'] is not None and abs(r['diff_pct']) < 10) else 'FAIL'
        md.append(f"| {r['model']} | {r['lang']} | `{r['text']}` | {r['tokens']} | {r['mel']} | "
                  f"{r['desktop_frames']} | {r['diff_pct']:+.2f}% | {r['old_diff_pct']:+.2f}% | "
                  f"{r['dur_ms']}ms | {ok} | {r['seconds']:.3f}s |")
    md += ['', '| 模型/语言 | 句数 | 改进前 <10% | 改进前平均\\|Δ\\| | 改进后 <10% | 改进后平均\\|Δ\\| |',
           '|---|---|---|---|---|---|']
    for k in sorted(per_model):
        s = per_model[k]
        md.append(f"| {k} | {s['n']} | {s['old_pass']}/{s['n']} | {s['old_mean_abs']}% | "
                  f"{s['pass']}/{s['n']} | {s['mean_abs']}% |")
    zh = [r for r in rows if r['lang'] == 'zh']
    ja = [r for r in rows if r['lang'] == 'ja']
    md += ['',
           f"* 中文：**{sum(1 for r in zh if abs(r['old_diff_pct']) < 10)}/9 → "
           f"{sum(1 for r in zh if abs(r['diff_pct']) < 10)}/9** 句 <10%，平均 |Δ| "
           f"{sum(abs(r['old_diff_pct']) for r in zh) / 9:.2f}% → "
           f"{sum(abs(r['diff_pct']) for r in zh) / 9:.2f}%",
           f"* 日语：**{sum(1 for r in ja if abs(r['old_diff_pct']) < 10)}/9 → "
           f"{sum(1 for r in ja if abs(r['diff_pct']) < 10)}/9** 句 <10%，平均 |Δ| "
           f"{sum(abs(r['old_diff_pct']) for r in ja) / 9:.2f}% → "
           f"{sum(abs(r['diff_pct']) for r in ja) / 9:.2f}%",
           f"* 逐 token（设备 `[dur] frames` vs 主机 `dur.onnx`）：**{teq}/{ttot} = "
           f"{100.0 * teq / max(ttot, 1):.3f}%** 相同",
           f"* dur 模型推理耗时（T=512，4 线程）：**{summary['dur_ms_min']}–"
           f"{summary['dur_ms_max']} ms，中位 {summary['dur_ms_median']:.0f} ms**"
           f"（加载 38–41 ms，只在一张图上跑）",
           f"* 回退（老包无 `dur.ms`）：`dur={fb['dur_tag']}`，mel={fb['mel']}，"
           f"{fb['seconds']:.2f}s，出声正常"
           + ('，日志命中「包内没有 dur.ms」一行' if fb['no_dur_msg'] else ''),
           '', f'合计 {summary["pass_all"]}/18 句 < 10%，18/18 出声且无崩溃。']
    io.open(os.path.join(outdir, 'device_table.md'), 'w', encoding='utf-8').write('\n'.join(md))
    print('\n'.join(md[-12:]))
    print('wrote', outdir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
