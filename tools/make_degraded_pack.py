# -*- coding: utf-8 -*-
"""Build the §19 degradation-test pack: a real model whose declared `cleaner`
produces phonemes its symbol table does **not** contain.

    python tools/make_degraded_pack.py <pack dir> <out zip> --id tongromaji \
        --cleaner zh_ja_mixture_cleaners --display "Tong · 降级测试"

The `.ms` files and the symbol table stay untouched (the weights are unchanged,
so the ids remain valid); only `model.json.cleaner` is overridden.  The device
then runs the romaji frontend against Tong's 68 **IPA** symbols, so `ʦ`/`ʧ`
(every zh z/c/ch/j/q initial) cannot be mapped and is dropped — the `[g2p] 降级`
path, exercised on a real model instead of a fake one.
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('pack')
    ap.add_argument('out')
    ap.add_argument('--id', required=True)
    ap.add_argument('--cleaner', default='zh_ja_mixture_cleaners')
    ap.add_argument('--display', default='降级测试')
    ap.add_argument('--drop-dur', action='store_true',
                    help='also drop g2p_dur_*.json (exercise the builtin fallback)')
    a = ap.parse_args()

    src = Path(a.pack).resolve()
    out = Path(a.out).resolve()
    stage = out.parent / f'_{a.id}'
    if stage.exists():
        shutil.rmtree(stage)
    shutil.copytree(src, stage)
    meta = json.loads((stage / 'model.json').read_text(encoding='utf-8'))
    old = meta.get('cleaner')
    meta['id'] = a.id
    meta['display'] = a.display
    meta['speaker'] = a.display
    meta['cleaner'] = a.cleaner
    if a.drop_dur:
        for f in list(stage.glob('g2p_dur_*.json')):
            f.unlink()
        meta['g2p_dur'] = []
    (stage / 'model.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                      encoding='utf-8')
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(stage.rglob('*')):
            if f.is_file():
                z.write(f, str(Path(a.id) / f.relative_to(stage)))
    print(f'{out.name}: {out.stat().st_size / 1e6:.1f} MB  symbols={len(meta["symbols"])} '
          f'cleaner {old!r} -> {a.cleaner!r}  g2p_dur={meta.get("g2p_dur")}')
    shutil.rmtree(stage)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
