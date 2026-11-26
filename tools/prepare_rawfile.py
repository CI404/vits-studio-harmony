"""把 web/ 端上资源同步到鸿蒙工程的 rawfile 目录。

用法：
    python tools/prepare_rawfile.py            # 复制 index.html / vits-core.js / ort / models / test_ids.json
    python tools/prepare_rawfile.py --model Tong   # 只带一个角色的模型，减小包体
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
RAW = ROOT / "app" / "entry" / "src" / "main" / "resources" / "rawfile"

FILES = ["index.html", "vits-core.js", "test_ids.json"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", help="只同步这些角色的模型（可多次）")
    ap.add_argument("--no-ort", action="store_true", help="不同步 ort 运行时")
    ap.add_argument("--with-int8", action="store_true", help="同时带 int8 模型（ORT Web 不支持 ConvInteger，默认不带）")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)

    for name in FILES:
        src = WEB / name
        if src.exists():
            shutil.copy2(src, RAW / name)
            print("web  ", name)

    if not args.no_ort:
        dst = RAW / "ort"
        dst.mkdir(exist_ok=True)
        for f in (WEB / "ort").glob("*"):
            shutil.copy2(f, dst / f.name)
            print("ort  ", f.name)

    src_models = WEB / "models"
    dst_models = RAW / "models"
    dst_models.mkdir(exist_ok=True)
    wanted = args.model
    for f in sorted(src_models.glob("*.onnx")):
        if f.name.endswith(".int8.onnx") and not args.with_int8:
            continue
        if wanted and not any(f.name.startswith(m + ".") for m in wanted):
            continue
        shutil.copy2(f, dst_models / f.name)
        print("model", f.name, f"{f.stat().st_size / 1e6:.1f} MB")

    total = sum(p.stat().st_size for p in RAW.rglob("*") if p.is_file())
    print(f"\nrawfile 合计 {total / 1e6:.1f} MB -> {RAW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
