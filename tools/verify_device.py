"""真机验收：确认已安装 → 启动 → 抓 30 秒日志 → 汇总关键行。

用法： python tools/verify_device.py [--seconds 30]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

HDC = Path(r"C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe")
BUNDLE = "com.vitsstudio.ondvice"
ABILITY = "EntryAbility"


def hdc(*args: str, timeout: int = 60) -> str:
    p = subprocess.run([str(HDC), *args], capture_output=True, text=True, timeout=timeout,
                       errors="replace")
    return (p.stdout or "") + (p.stderr or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=30)
    args = ap.parse_args()

    targets = hdc("list", "targets").strip().splitlines()
    if not targets:
        print("没有设备") ; return 1
    print("设备:", targets[0].strip())

    dump = hdc("shell", f"bm dump -n {BUNDLE}")
    if BUNDLE in dump:
        m = re.search(r"versionName[^\w]*([\d.]+)", dump)
        print("已安装:", BUNDLE, "version", m.group(1) if m else "?")
    else:
        print("尚未安装:", BUNDLE)
        print("（在 DevEco 里点 Run 即可）")
        return 2

    print("启动…")
    print(hdc("shell", f"aa start -a {ABILITY} -b {BUNDLE}")[:300])

    print(f"抓日志 {args.seconds}s …")
    p = subprocess.Popen([str(HDC), "shell", "hilog"], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace")
    t0 = time.time()
    keep = []
    try:
        while time.time() - t0 < args.seconds:
            line = p.stdout.readline() if p.stdout else ""
            if not line:
                break
            if any(k in line for k in ("VitsOnDevice", "chromium", "console", "RESULT",
                                       "ort", "wasm", "ArkWeb")):
                keep.append(line.rstrip())
    finally:
        p.kill()

    print(f"\n命中 {len(keep)} 行：")
    for line in keep[-40:]:
        print("  ", line[:200])

    joined = "\n".join(keep)
    for key in ("RESULT=OK", "load_ms", "t2mel_ms", "mel2wav_ms", "rtf", "RESULT=FAIL", "failed"):
        if key in joined:
            print(f"\n关键标记命中: {key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
