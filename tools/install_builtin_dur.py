# -*- coding: utf-8 -*-
"""Install a model pack's symbol-keyed duration tables as the **built-in** ones.

The built-in Tong model has no `model.json`, so its duration model lives in
`rawfile/g2p/dur_zh.json` / `dur_ja.json`.  Since §19 those are no longer fitted
by tools/dur_build.py (id-keyed, IPA only) but by the packer on the model's own
teacher, in symbol space — the same format every pack carries.  This script
copies `g2p_dur_<lang>.json` from a built pack into both app trees.

    python tools/install_builtin_dur.py <pack dir> [--check]
"""
from __future__ import annotations

import io
import json
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

APPS = [
    r'<PROJECT_ROOT>\harmony-ondevice\app',
    r'<BUILD_DIR>\app',
]
REL = os.path.join('entry', 'src', 'main', 'resources', 'rawfile', 'g2p')


def main() -> int:
    pack = sys.argv[1]
    check = '--check' in sys.argv
    for lang in ('zh', 'ja'):
        src = os.path.join(pack, f'g2p_dur_{lang}.json')
        if not os.path.isfile(src):
            print(f'!! 缺 {src}')
            return 2
        data = json.load(open(src, encoding='utf-8'))
        print(f'[{lang}] sym={len(data["sym"])} blank={len(data["blank"])} '
              f'reg_keys={len(data["reg"]["keys"])} variant={data.get("fit", {}).get("variant")} '
              f'cv={data.get("fit", {}).get("cv_rel_err")}')
        if check:
            continue
        for app in APPS:
            dst = os.path.join(app, REL, f'dur_{lang}.json')
            with open(dst, 'wb') as f:
                f.write(json.dumps(data, ensure_ascii=False,
                                   separators=(',', ':')).encode('utf-8'))
            print(f'  -> {dst} ({os.path.getsize(dst)} B)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
