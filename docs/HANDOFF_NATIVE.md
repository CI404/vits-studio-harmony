# 交接：鸿蒙端**原生**推理（不走 WebView）

> 上下文：ArkWeb 方案已在真机验证走不通（`resource://rawfile` 不支持 `fetch`，新 SDK 拦截 API 改为 `WebSchemeHandler` 成本高）。
> 用户已明确：**改用 App 内原生推理**。项目独立，**不要碰** `<OTHER_PROJECT>`、`<OTHER_PROJECT>` 及其签名。

## 0. 关键路径与命令（都已验证可用）

| 项 | 值 |
|---|---|
| 设备 | `<DEVICE_SN>`（HUAWEI HOP-AL10，API 26，16 GB，arm64） |
| 工程（**构建用**，ASCII 路径，必须用这份） | `<BUILD_DIR>\app` |
| 工程（工作区源，同步用） | `<PROJECT_ROOT>\harmony-ondevice\app` |
| 包名 | `com.vitsstudio.ondvice` |
| 构建 | 见下方命令 |
| 签名 | `build-profile.json5` 里已有 DevEco 生成的 `signingConfigs`（`default_app_*.p12/p7b`），hvigor 命令行可直接签 |
| 装机 | `hdc install -r ...\entry-default-signed.hap` |
| 启动 | `hdc shell "aa start -a EntryAbility -b com.vitsstudio.ondvice"` |
| 截图 | `hdc shell "snapshot_display -f /data/local/tmp/s.jpeg"` + `hdc file recv` |

```powershell
$env:DEVECO_SDK_HOME = 'C:\Program Files\Huawei\DevEco Studio\sdk'
$env:NODE_HOME = 'C:\Program Files\Huawei\DevEco Studio\tools\node'
$env:PATH = "C:\Program Files\Huawei\DevEco Studio\tools\node;" + $env:PATH
$hdc = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
Set-Location '<BUILD_DIR>\app'
& 'C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat' --mode module -p product=default -p buildMode=debug assembleHap --no-daemon
& $hdc install -r '<BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap'
```

**已踩过的坑（别再踩）**
1. hvigor 拒绝含中文的路径 → 必须在 `<BUILD_DIR>` 构建；
2. 资源 JSON 带 BOM 会报 `format is invalid` → 用 Python 写字时用 `encoding="utf-8"` 并确认无 `\xef\xbb\xbf`；
3. `app_name` 不能在 AppScope 与 entry 同时声明；`$media:app_icon` 必须在 AppScope 和 entry 各放一张 PNG；
4. `products[].signingConfig` 必须写成 `"default"`，`targetSdkVersion: ""` 要删掉；
5. ArkWeb 里 `fetch('resource://rawfile/...')` 必失败 —— 所以本任务不用 Web。

## 1. 目标（验收标准）

在设备上**原生**跑通 VITS 合成：

1. `.ms` 模型放进 rawfile（`entry/src/main/resources/rawfile/models/`）；
2. ArkTS 用系统内置 **MindSpore Lite Kit** 加载 + 推理（不打包第三方推理库）；
3. 输入音素 ID（先用 `web/test_ids.js` 里现成的 `tong_ja.ids`，40 个），输出 22.05 kHz PCM16 WAV；
4. 屏幕显示：加载 ms / text2mel ms / mel2wav ms / 音频秒数 / peak / RTF；
5. 能播放出声（AVPlayer 播放沙箱文件）；
6. 截图 + hilog 证据。

## 2. 模型与张量规格（重要）

源 ONNX：`<PROJECT_ROOT>\harmony-ondevice\web\models\Tong.text2mel.onnx`（27.1 MB）、`Tong.mel2wav.onnx`（88.4 MB）。

```
text2mel:
  inputs : x int64[1,T], x_lengths int64[1], sid int64[1],
           noise_scale_w float32 scalar, length_scale float32 scalar
  outputs: m_p   float32[1,192,T_mel]
           logs_p float32[1,192,T_mel]
           y_mask float32[1,1,T_mel]
           y_lengths int64[1]
mel2wav:
  inputs : z_p float32[1,192,T_mel], y_mask float32[1,1,T_mel], sid int64[1]
  output : audio float32[1,1,T_audio]
```

采样（在 ArkTS 里做，别省）：
`z = m_p + exp(logs_p) * eps * 0.667`，`eps ~ N(0,1)`，`length_scale = 1/speed`。

参考值（桌面 WASM 实测，用于对照）：
```
tokens=40  mel_frames≈106  audio≈1.23s @22050  peak≈0.39
text2mel≈49ms  mel2wav≈1448ms  RTF≈1.18（桌面 x86 单线程）
```

## 3. 执行步骤

### 3.1 找/拿 MindSpore Lite 转换器
- 先查本机是否已有：`Get-ChildItem C:\,D:\,E:\ -Recurse -Filter 'converter_lite*'`、`mindspore*`;
- 没有就下载 Windows x64 包（官方源，选择 2.x 版本，包内含 `converter_lite.exe`）；
  解压后转换命令形如：
  ```
  converter_lite.exe --fmk=ONNX --modelFile=Tong.text2mel.onnx --outputFile=Tong.text2mel --configFile=config.txt
  ```
  `config.txt` 里可设 `inputShape` 动态维度（如 `N,192,T` → 需要固定或动态）。
- 若转换器不可得/转换失败：**立刻停下来汇报**，不要自己发明方案。

### 3.2 ArkTS 原生推理
- 依赖：`import { mindSporeLite } from '@kit.MindSporeLiteKit'`（或 `@ohos.ai.mindSporeLite`，以 SDK d.ts 为准，先 `Select-String` 查真实导出名）。
- 模型来源：rawfile 不可直接给 C 层路径时，用 `resourceManager.getRawFd(path)` 拿 fd + offset/size，
  或先拷到 `filesDir` 用 `context.filesDir + '/xxx.ms'` 路径加载。**后者更稳**。
- 页面：输入框（默认带一句日语）、语言下拉、生成按钮、播放器、耗时文本。
- 音频：Float32 → PCM16 WAV 写入 `filesDir/out.wav`，用 AVPlayer 播放（fdSrc 方案，参考 `app/harmony` 骨架里的写法）。

### 3.3 构建/装机/取证
按 §0 命令，然后截图 + `hdc shell hilog | Select-String 'VitsOnDevice'`。

## 4. 汇报格式（必须包含）

- 用了哪个 MindSpore Lite 版本、转换命令、`.ms` 文件大小；
- 真机耗时：load / text2mel / mel2wav / RTF；
- 截图路径；
- 失败点与替代方案（如有）。
