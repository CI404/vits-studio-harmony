# 一键构建（ASCII 路径 + 环境变量已配好）
# 用法： powershell -File tools\build.ps1
# 前置：项目已复制到 <BUILD_DIR>（hvigor 不接受中文路径，见 docs/DEPLOY.md）

$ErrorActionPreference = 'Stop'
$env:DEVECO_SDK_HOME = 'C:\Program Files\Huawei\DevEco Studio\sdk'
$env:NODE_HOME = 'C:\Program Files\Huawei\DevEco Studio\tools\node'
$env:PATH = "C:\Program Files\Huawei\DevEco Studio\tools\node;" + $env:PATH
$hvigor = 'C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat'
$project = '<BUILD_DIR>\app'

Set-Location $project
& $hvigor --mode module -p product=default -p buildMode=debug assembleHap --no-daemon

$hap = Join-Path $project 'entry\build\default\outputs\default\entry-default-unsigned.hap'
if (Test-Path $hap) {
    Write-Host "`n未签名 HAP: $hap" -ForegroundColor Green
    Write-Host "签名：用 DevEco 打开 <BUILD_DIR>\app → Project Structure → Signing Configs → 自动签名 → Run" -ForegroundColor Yellow
} else {
    Write-Host "构建失败，检查 .hvigor\outputs\build-logs" -ForegroundColor Red
}
