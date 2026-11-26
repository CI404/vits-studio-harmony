param(
  [Parameter(Mandatory=$true)][string]$tag,
  [Parameter(Mandatory=$true)][string]$lang,
  [Parameter(Mandatory=$true)][string]$text,
  [int]$cardX = 0,
  [int]$cardY = 0,
  [int]$waitMs = 9000
)
# Appendix: run one acceptance case (select model -> language -> clear -> type -> generate
# -> hilog / wav / screenshot).  Coordinates from `uitest dumpLayout` on 1264x1848.
. <BUILD_DIR>\tools\dev22.ps1
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
LogClear
if ($cardY -gt 0) { Tap $cardX $cardY 1200 }
if ($lang -eq 'zh') { Tap 294 1142 600 } else { Tap 141 1142 600 }
Tap 1011 1142 600        # 清空
Tap 632 942 700          # textarea
TypeText $text 1800
KeyBack 800
Tap 632 1406 800         # 生成语音
Start-Sleep -Milliseconds $waitMs
LogDump $tag
WavRecv $tag
Shot $tag
