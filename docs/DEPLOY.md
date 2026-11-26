# 构建与部署（用自己的签名，不碰现有工程）

> 本工程是**独立项目**：包名 `com.vitsstudio.ondvice`，`build-profile.json5` 里 **`signingConfigs` 为空**。
> **不要**复用 `<OTHER_PROJECT>` 或 `<OTHER_PROJECT>` 的 `.p12 / .cer / .p7b`——那些是别的工程/设备的调试证书，
> 混用可能让它们的调试签名失效。

## 1. 先准备资源

```powershell
# 只带一个角色（推荐，包体小）；不带 --model 则三个角色都拷（约 350 MB）
python <PROJECT_ROOT>\harmony-ondevice\tools\prepare_rawfile.py --model Tong
```

会把 `web/` 的 `index.html / vits-core.js / ort/ / models/ / test_ids.json` 拷进
`app\entry\src\main\resources\rawfile\`。

还需要一张图标（工程里没放二进制）：
`app\AppScope\resources\base\media\app_icon.png`（512×512 PNG），否则 `$media:app_icon` 编译失败。

## 2. 用 DevEco Studio 打开并自动签名

1. DevEco Studio → Open → 选 `<PROJECT_ROOT>\harmony-ondevice\app`
2. 首次会提示 Sync；如果报 hvigor 缺失，按提示让 IDE 生成（或新建一个空工程拷 `hvigor/`、`hvigorw*`）
3. **File → Project Structure → Signing Configs → 勾选 Automatically generate certificate**
   → 登录你自己的华为账号 → IDE 会在 `<USER>\.ohos\config\` 下**新建**一套
   `default_vits-ondevice_*.p12/.cer/.p7b`（与已有的 <OTHER_PROJECT>/MCU 文件不同名，互不影响）
4. Build → Build Hap(s)/APP(s) → Build Hap(s)

产物：`app\entry\build\default\outputs\default\entry-default-signed.hap`

## 3. 装到设备（手机空出来后）

```powershell
$hdc = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
& $hdc list targets              # 确认设备
& $hdc install -r "<PROJECT_ROOT>\harmony-ondevice\app\entry\build\default\outputs\default\entry-default-signed.hap"
& $hdc shell aa start -a EntryAbility -b com.vitsstudio.ondvice
```

看日志：

```powershell
& $hdc shell hilog | Select-String 'VitsOnDevice|chromium|console'
```

## 4. 预期现象与排查

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 白屏 | ArkWeb 取 `resource://rawfile/index.html` 失败 | 改成 `$rawfile('index.html')` 路径、或用 `local://` 方案；先在桌面验证页确认页面本身没问题 |
| 页面打开但报 `no available backend` | WASM 路径不对 | 检查 `index.html` 里 `wasmPaths` 指向 `resource://rawfile/ort/...` |
| 加载模型卡住 | 115 MB 从 rawfile 读太慢 | 首次启动把模型拷到 `filesDir` 再从 `file://` 加载 |
| 声音极慢 | ARM 单线程 WASM | 先接受；后续考虑 fp16 / 多线程 / NAPI 原生 ORT |
| 装不上 | 签名或设备未授权调试 | 检查 `hdc list targets`、开发者模式与 USB 调试 |

## 5. 不能做的事（明确边界）

- 不要修改 `<OTHER_PROJECT>`、`<OTHER_PROJECT>` 里的任何文件；
- 不要复用它们的 `signingConfigs`；
- 不要用 `hdc install` 覆盖那两个工程的包（包名不同，正常不会冲突）。
