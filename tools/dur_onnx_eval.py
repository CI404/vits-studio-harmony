# -*- coding: utf-8 -*-
"""§22 offline acceptance: dur model frames vs the old G2P/LUT frames vs desktop dp.

For each model pack and the 6 acceptance sentences (3 zh + 3 ja, kanji / natural
Chinese, none of them in the duration-fit corpus):

  1. run the *same* `G2pCore.ets` on Node against the pack  -> device ids
     plus `durSum` = the duration the **old** G2P LUT/ridge predicts (§19 path)
  2. run that pack's `dur.onnx` on the same ids             -> new frames
     (`ceil(exp(logw))`, what the phone now feeds to text2mel)
  3. run the model's own `dp(h, noise_scale_w=0)`           -> desktop reference

Output: models/g2p/dur_onnx_eval.json + a markdown table
(before = LUT, after = dur model), plus the per-token dur vector for the
device-side equivalence check.

    python tools/dur_onnx_eval.py
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys

sys.path.insert(0, r'<PROJECT_ROOT>\vits-upgrade')
sys.path.insert(0, r'<BUILD_DIR>\tools')

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from vits.loader import ModelRegistry  # noqa: E402

import g2p_frames2 as g2  # noqa: E402

try:  # g2p_frames2 already wrapped stdout; just pin utf-8
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:  # noqa: BLE001
    pass

TOOLS = r'<BUILD_DIR>\tools'
MODELS_DIR = r'<BUILD_DIR>\models\g2p'
TABLE_DIR = r'<BUILD_DIR>\app\entry\src\main\resources\rawfile\g2p'
OUT_DIR = r'<BUILD_DIR>\out\packs'
DUR_ONNX = {
    'Tong': r'<BUILD_DIR>\models\Tong.dur.onnx',
    'HK416': r'<BUILD_DIR>\models\HK416.dur.onnx',
    'xya': r'<BUILD_DIR>\models\xya.dur.onnx',
}
T_TEXT = 512


def dur_session(path: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])


def run_dur(sess, ids: list[int]) -> np.ndarray:
    x = np.zeros((1, T_TEXT), dtype=np.int32)
    x[0, :len(ids)] = np.asarray(ids, dtype=np.int32)
    out = sess.run(['logw'], {'x': x, 'x_lengths': np.array([len(ids)], dtype=np.int32)})[0]
    return np.ceil(np.exp(out[0, :len(ids)].astype(np.float64)))


def evaluate(model_name: str, pack_dir: str, sid: int) -> dict | None:
    if not os.path.isdir(pack_dir):
        print(f'[{model_name}] 跳过：没有包 {pack_dir}')
        return None
    cases = [{'id': f'{lang}{i}', 'lang': lang, 'text': t}
             for lang, items in g2.CASES.items() for i, t in enumerate(items)]
    cases_path = os.path.join(MODELS_DIR, f'dur22_cases_{model_name}.json')
    out_path = os.path.join(MODELS_DIR, f'dur22_node_{model_name}.json')
    json.dump(cases, open(cases_path, 'w', encoding='utf-8'), ensure_ascii=False)
    subprocess.run(['node', os.path.join(TOOLS, 'g2p_pack_node.mjs'),
                    TABLE_DIR, pack_dir, cases_path, out_path], check=True)
    dev = json.load(open(out_path, encoding='utf-8'))

    reg = ModelRegistry(r'<PROJECT_ROOT>\vits-upgrade\registry.json')
    net = reg.load(model_name, device='cpu', verbose=False).net
    sess = dur_session(DUR_ONNX[model_name])
    rows = []
    for c in dev['cases']:
        ids = [int(v) for v in c['ids']]
        teacher = g2.teacher_durations(net, ids, sid)
        ref = float(teacher.sum())
        newdur = run_dur(sess, ids)
        new = float(newdur.sum())
        old = float(c['durSum'])
        row = {
            'model': model_name, 'id': c['id'], 'lang': c['lang'], 'text': c['text'],
            'phonemes': c['phonemes'], 'tokens': int(c['tokens']), 'ids': ids,
            'old_lut_frames': round(old, 2), 'new_dur_frames': round(new, 2),
            'desktop_frames': round(ref, 2),
            'old_diff_pct': round(100.0 * (old - ref) / ref, 2),
            'new_diff_pct': round(100.0 * (new - ref) / ref, 2),
            'new_dur_vector': [int(v) for v in newdur],
            'desktop_dur_vector': [int(v) for v in teacher],
            'per_token_equal': int((newdur == teacher[:len(ids)]).sum()),
            'per_token_total': len(ids),
            'kept': c['kept'], 'dropped': c['dropped'],
        }
        rows.append(row)
        flag_old = 'PASS' if abs(row['old_diff_pct']) < 10 else 'FAIL'
        flag_new = 'PASS' if abs(row['new_diff_pct']) < 10 else 'FAIL'
        print(f"  [{c['lang']}] {c['text'][:20]:22s} tok={row['tokens']:3d} "
              f"desk={ref:6.0f}  old(LUT)={old:6.0f} {row['old_diff_pct']:+7.2f}% {flag_old}  "
              f"new(dur)={new:6.0f} {row['new_diff_pct']:+7.2f}% {flag_new}  "
              f"token-eq {row['per_token_equal']}/{row['per_token_total']}")
    return {'model': dev['model'], 'rows': rows}


def summarize(all_out: dict) -> None:
    print('\n| 模型 | 语言 | 句数 | 改进前 <10% | 改进前平均|Δ| | 改进后 <10% | 改进后平均|Δ| |')
    print('|---|---|---|---|---|---|---|')
    for name in ('Tong', 'HK416', 'xya'):
        res = all_out.get(name)
        if not res:
            continue
        for lang in ('zh', 'ja'):
            rs = [r for r in res['rows'] if r['lang'] == lang]
            o = [abs(r['old_diff_pct']) for r in rs]
            n = [abs(r['new_diff_pct']) for r in rs]
            print(f"| {name} | {lang} | {len(rs)} | {sum(1 for v in o if v < 10)}/{len(o)} | "
                  f"{sum(o) / len(o):.2f}% | {sum(1 for v in n if v < 10)}/{len(n)} | "
                  f"{sum(n) / len(n):.2f}% |")
    rows = [r for res in all_out.values() for r in res['rows']]
    for lang in ('zh', 'ja'):
        rs = [r for r in rows if r['lang'] == lang]
        o = [abs(r['old_diff_pct']) for r in rs]
        n = [abs(r['new_diff_pct']) for r in rs]
        print(f"合计 {lang}: {sum(1 for v in o if v < 10)}/{len(o)} -> "
              f"{sum(1 for v in n if v < 10)}/{len(n)}  平均 |Δ| {sum(o)/len(o):.2f}% -> "
              f"{sum(n)/len(n):.2f}%")
    eq = sum(r['per_token_equal'] for r in rows)
    tot = sum(r['per_token_total'] for r in rows)
    print(f'逐 token 相同：{eq}/{tot} = {100.0 * eq / max(tot, 1):.3f}%')


def main() -> int:
    all_out = {}
    for name, (pack, sid) in g2.PACKS.items():
        print(f'=== {name} ===')
        res = evaluate(name, pack, sid)
        if res is not None:
            all_out[name] = res
    summarize(all_out)
    out = os.path.join(MODELS_DIR, 'dur_onnx_eval.json')
    json.dump(all_out, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('wrote', out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
