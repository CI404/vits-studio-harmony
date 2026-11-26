# Device helpers for the §22 acceptance run (HOP-AL10 <DEVICE_SN>).
# ASCII-only on purpose: PowerShell reads .ps1 as ANSI when it has no BOM.
#   . <BUILD_DIR>\tools\dev22.ps1 ;  Tap 630 1398 ; Shot main
$script:HDC = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
$script:T = '<DEVICE_SN>'
$script:EV = '<BUILD_DIR>\evidence\dur22'
New-Item -ItemType Directory -Force -Path $script:EV | Out-Null

function Hdc([string]$cmd) { & $script:HDC -t $script:T shell $cmd 2>$null }
function Tap([int]$x, [int]$y, [int]$wait = 700) {
    & $script:HDC -t $script:T shell "uitest uiInput click $x $y" 2>$null | Out-Null
    Start-Sleep -Milliseconds $wait
}
function Swipe([int]$x1, [int]$y1, [int]$x2, [int]$y2, [int]$wait = 500) {
    & $script:HDC -t $script:T shell "uitest uiInput swipe $x1 $y1 $x2 $y2 400" 2>$null | Out-Null
    Start-Sleep -Milliseconds $wait
}
function TypeText([string]$s, [int]$wait = 1200) {
    & $script:HDC -t $script:T shell "uitest uiInput text '$s'" 2>$null | Out-Null
    Start-Sleep -Milliseconds $wait
}
function KeyBack([int]$wait = 700) {
    & $script:HDC -t $script:T shell "uitest uiInput keyEvent Back" 2>$null | Out-Null
    Start-Sleep -Milliseconds $wait
}
function Shot([string]$name) {
    Hdc "snapshot_display -f /data/local/tmp/$name.jpeg" | Out-Null
    & $script:HDC -t $script:T file recv "/data/local/tmp/$name.jpeg" "$script:EV\$name.jpeg" 2>$null | Out-Null
    Write-Host "shot -> $script:EV\$name.jpeg"
}
function LogClear() { Hdc "hilog -r" | Out-Null }
function LogDump([string]$name) {
    & $script:HDC -t $script:T shell "hilog -x -T VitsOnDevice" 2>$null |
        Out-File -Encoding UTF8 "$script:EV\$name.txt"
    Write-Host "hilog -> $script:EV\$name.txt"
}
function WavRecv([string]$name) {
    & $script:HDC -t $script:T file recv `
        '/data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/vits_native.wav' `
        "$script:EV\$name.wav" 2>$null | Out-Null
    if (Test-Path "$script:EV\$name.wav") {
        $b = (Get-Item "$script:EV\$name.wav").Length
        Write-Host ("wav -> {0} ({1} B, {2:N3} s)" -f "$script:EV\$name.wav", $b, (($b - 44) / 2 / 22050))
    }
}
function PushFile([string]$local) {
    & $script:HDC -t $script:T file send $local '/storage/media/100/local/files/Docs/Download/' 2>$null | Out-Null
    Write-Host "pushed $local"
}
# Layout dump: find a node by its text and return its on-screen centre.
function Layout([string]$name = 'lay') {
    Hdc "uitest dumpLayout -p /data/local/tmp/$name.json" | Out-Null
    & $script:HDC -t $script:T file recv "/data/local/tmp/$name.json" "$script:EV\$name.json" 2>$null | Out-Null
    return "$script:EV\$name.json"
}
function FindNode([string]$file, [string]$needle) {
    $j = Get-Content $file -Raw -Encoding UTF8 | ConvertFrom-Json
    $hits = New-Object System.Collections.ArrayList
    $queue = New-Object System.Collections.Queue
    $queue.Enqueue($j)
    while ($queue.Count -gt 0) {
        $n = $queue.Dequeue()
        if ($n.attributes -and $n.attributes.text -and ($n.attributes.text -like "*$needle*")) {
            [void]$hits.Add($n.attributes)
        }
        if ($n.children) { foreach ($c in $n.children) { $queue.Enqueue($c) } }
    }
    return $hits
}
