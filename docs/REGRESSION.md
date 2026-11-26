# 全量回归报告 · 鸿蒙端 HAP + 桌面 EXE

> 日期：2026-11-26 21:51 – 22:22（真机 + 桌面各一轮）
> 执行人：regress（只验证，未改任何功能代码；同时**未修改** `<PROJECT_ROOT>\app`）
> 证据目录：`docs/evidence/regress/`（150 个文件：截图 / hilog / WAV / layout json / API dump / 脚本）
> 复现脚本：`docs/evidence/regress/{rt.ps1,run_case.ps1,run_long.ps1,b_gui.ps1}`

---

## 0. 结论：**有条件发布**

| 端 | 结果 | 说明 |
|---|---|---|
| 鸿蒙端 HAP（307,823,177 B @ 19:34:48） | **10/10 PASS** | 冷启动 / 短句 / 时长头 / 通用 G2P / 无限长度 / ORT / 删除 / 降级 / 稳定性 / 冷启恢复 全部通过 |
| 桌面 EXE（10,288,009 B，目录 86.4 MB） | **B1 部分 FAIL；B2/B3 PASS** | 模型列表 / 合成 / 播放 / `/api/ondevice/status`+导出面板 / 社区模型 都通过；**B1 的「下载 WAV」点了没有任何反应（不出文件、不出对话框）** |

**阻塞项（仅桌面端）**：`#B1-下载` 下载 WAV 无效 —— 合成、播放、历史、导出都正常，只有落盘下载失效。
建议：修掉该缺陷后再对外发布桌面版；**鸿蒙端当前构建可直接发布**。

> 口径提醒：本次只做验证。发现的 bug 只记录，未修复。

---

## 1. 环境与版本（实测记录）

| 项 | 值 |
|---|---|
| 真机 | HOP-AL10 `<DEVICE_SN>`，HUAWEI，API **26**，arm64-v8a，MemTotal 16,004,960 kB，系统 `HOP-AL10 7.0.0.111(SP12C00E111R4P4)`，屏幕 1264×1848 |
| hdc | `C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe` |
| 安装的 HAP | `<BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap`<br>**307,823,177 B**，构建时间 **2026-11-26 19:34:48**，sha256 `D7C5F8BDC7146795E9D2883E03DB9F43F123DE459DBD436C5D9CF64B0FBFFAE2` |
| 覆盖安装 | `hdc install -r` 成功（13.9 s）→ `bm dump` 的 **updateTime = 2026-11-26 21:52:25.715**（首装 installTime 2026-11-26 02:45:55） |
| 桌面 EXE | `<PROJECT_ROOT>\app\dist\VITS Studio\VITS Studio.exe`，目录 86.4 MB；启动 22:04:20（pid 30900），后端端口 **33569**；GPU `NVIDIA GeForce RTX 5070 Ti Laptop GPU` |
| 包样本 | `hk416.zip` 222,428,776 B / `xya.zip` / `tong.zip` / `tong_ort.zip` 110,183,672 B / `unknowncleaner.zip` / `broken_missing_ms.zip`(322 B) / `broken_nojson.zip`(168 B) |
| 设备侧已导入模型（冷启动实测） | 8 个 = 内置 Tong + 7 个导入（xya/hk416/tongromaji/hk416ipa/unknowncleaner/tong_ort/tonglut） |

---

## 2. A. 鸿蒙端（真机）逐项结果

| # | 验收项 | 结果 | 关键数据 | 证据 |
|---|---|---|---|---|
| A1 | 冷启动：装 HAP → 启动 → 模型列表 → 无崩溃 | **PASS** | 进程 1.2 s 起；`[models] imported=7 scanned=7`；列表显示 8 张卡（含「Tong · 内置」）；`[napi] init ok=true`、`[ort] init ok=true onnxruntime/1.16.3`、`[g2p] tables loaded 463ms symbols=68`；恢复上次选中 `switch model Tong -> hk416ipa` | `a1_coldstart.jpeg` `a1_coldstart.txt` `a1_lay.json` |
| A2 | 内置 Tong：中文×2 + 日语×2（含汉字） | **PASS 4/4** | 见表 A2；全部出声、帧数/时长/耗时见图 | `a2_{zh1,zh2,ja1,ja2}.{jpeg,txt,wav}` |
| A3 | 时长头 `dur=model:` 生效、帧数与桌面 `dp(noise=0)` 一致 | **PASS** | 4 条日志均含 `dur=model:NNNf/MMms`；**8/8 句帧数与 §22 桌面口径逐条相等（Δ=0）** | 见表 A3 |
| A4 | 通用 G2P：导入 `hk416.zip`（52 符号 romaji）→ 汉字日文 + 中文各 1 句 | **PASS** | 导入 `[import] OK id=hk416 files=12 bytes=253136544 overlapped=true`；`[g2p] romaji/52 符号 · zh 15 字 → 139 token（音素 69）`；zh `mel=288`、ja `mel=151`（与 §22 桌面参照 288/151 相等） | `a4_import_hk416.txt` `a4_picker.jpeg` `a4_downloads.jpeg` `a4_selected.jpeg` `a4_confirm.jpeg` `a4_hk416_{zh1,ja1}.{txt,wav,jpeg}` |
| A5 | 无限长度：300 字中文 | **PASS** | 312 字 → `CHUNK planned=11 chunks=11`、`LONG OK segments=11 done=11 audio=47.15s total=48.65s render=45.65s tiers=T256×1 T512×10`；WAV 2,145,436 B（48.648 s）；PSS 基线 943,351 → 峰值 **949,109 kB**（+0.6%），运行中最低 697,780 kB | `a5_text300.txt` `a5_zh312.{txt,wav,jpeg}` `a5_zh312_typed.jpeg` `a5_zh312.pss.csv` |
| A6 | ORT：导入 `tong_ort.zip` → 合成 → 帧数与 `.ms` 路一致（±1） | **PASS** | `mel=161`（ORT，t2m 168 ms + m2w 1124 ms，RTF 0.691）vs `mel=161`（同权重 `.ms` LUT 包，t2m 150 + m2w 1529，RTF 0.898）⇒ **Δ0 帧**；`[ort] text2mel mel_frames=161 (y_lengths=161)` | `a6_import_ort.txt` `a6_imported.jpeg` `a6_ort_zh1.txt` `a6_ort_zh1_ort.wav` `a6_lut_zh1.{txt,wav}` |
| A7 | 删除模型 → 确认弹窗 → 自动切回内置 → 再合成成功 | **PASS** | 弹窗「删除模型 / 删除后无法恢复… / Tong LUT.ms / 占用空间 118 MB」→ 确认后 `[delete] OK id=tonglut files=9 bytes=124030388` + `switch model tonglut -> Tong (内置)` + toast「已删除「Tong LUT.ms」，已切回内置模型」→ 再合成 `mel=178 / 2.067 s` | `a7_delete_confirm.jpeg` `a7_delete.txt` `a7_after_delete.jpeg` `a7_after_delete_synth.{txt,wav}` |
| A8 | 降级/错误路径：损坏包、cleaner 不支持的包 | **PASS 3/3** | ① `broken_missing_ms.zip` → 弹窗「导入失败：缺少必需文件：text2mel.ms、mel2wav.t*.ms」② `broken_nojson.zip` → 「导入失败：包里没有 model.json（不是端上模型包）」③ `unknowncleaner.zip`（`cleaner=korean_cleaners`）→ `[g2p] 跳过：… 该模型 cleaner=korean_cleaners 暂不支持（该模型用包内示范句）` + 回退示范句仍出声 `mel=183 / 2.125 s`；三种情况 PID 不变、无崩溃 | `a8_broken1.jpeg` `a8_broken2.jpeg` `a8_broken_missing_ms.txt` `a8_broken_nojson.txt` `a8_import_unknown.txt` `a8_unknown_guard.{txt,wav,jpeg}` `a8_unknown_result.jpeg` |
| A9 | 稳定性：连续 5 次不同模型/语言，同 PID、无 appfreeze、PSS 不持续增长 | **PASS** | 5/5 出声；**PID 全程 27826**；PSS 535,601 → 638,853 → 727,892 → 732,585 → 428,008 → 555,541 kB（随模型切换增减，**无单调增长**，末次反而回落）；`hilog -T appfreeze` 无记录 | `a9_1..a9_5.*.{txt,wav,jpeg}` |
| A10 | 冷启恢复：杀进程重开 → 上次选中的可用模型被恢复 | **PASS** | `aa force-stop` 后 pid 空；重启 **3.3 s**、新 pid **50697**；`[models] imported=6 scanned=6` + `switch model Tong -> tongromaji`；详情标题「Tong · 降级测试」；再合成 `mel=97 / 1.126 s` 成功 | `a10_coldrestore.txt` `a10_restored.jpeg` `a10_lay2.json` `a10_restore_synth.{txt,wav,jpeg}` |

### 表 A2：内置 Tong 短句（`mel`/`tokens` 取自 hilog `SYNTH OK`）

| 句 | 语言 | token | mel 帧 | tier | 采样 | 音频 | 渲染 | dur 头 |
|---|---|---|---|---|---|---|---|---|
| `指挥官，我们需要立刻转移阵地。` | zh | 137 | **178** | T256 | 45,568 | 2.067 s | t2m 126 + m2w 1532 ms，RTF 0.802 | `dur=model:178f/130ms` |
| `这次任务的成功率只有三成。` | zh | 133 | **148** | T256 | 37,888 | 1.718 s | t2m 118 + m2w 1686 ms，RTF 1.050 | `dur=model:148f/136ms` |
| `今日はとてもいい天気ですね。` | ja | 53 | **149** | T256 | 38,144 | 1.730 s | t2m 115 + m2w 1526 ms，RTF 0.949 | `dur=model:149f/141ms` |
| `この作戦の成功率は三割しかない。` | ja | 87 | **211** | T256 | 54,016 | 2.450 s | t2m 122 + m2w 1555 ms，RTF 0.685 | `dur=model:211f/145ms` |

日语两句均含汉字（今日/天気/作戦/成功率/三割），`[g2p] ja_kanji loaded in 737ms: words=382407` 生效。

### 表 A3：帧数 vs 桌面 `dp(noise_scale_w=0)`（§22 表格口径）

| 设备实测（本轮 hilog） | token | 设备 mel | §22 桌面帧 | Δ |
|---|---|---|---|---|
| Tong zh1 `指挥官，我们需要立刻转移阵地。` | 137 | 178 | 178.0 | **0** |
| Tong zh2 `这次任务的成功率只有三成。` | 133 | 148 | 148.0 | **0** |
| Tong zh3 `请把研究报告放在我的桌上。`（A9-1） | 141 | 157 | 157.0 | **0** |
| Tong ja1 `今日はとてもいい天気ですね。` | 53 | 149 | 149.0 | **0** |
| Tong ja2 `この作戦の成功率は三割しかない。` | 87 | 211 | 211.0 | **0** |
| HK416 zh1 `指挥官，我们需要立刻转移阵地。`（A4） | 139 | 288 | 288.0 | **0** |
| HK416 ja1 `今日はとてもいい天気ですね。`（A4） | 53 | 151 | 151.0 | **0** |
| xya ja3 `報告書を私の机の上に置いてください。`（A9-2） | 83 | 274 | 274.0 | **0** |

**8/8 逐条相等（Δ=0 帧）**；同时 `[dur] model=Tong tokens=137 frames=178` 与 `SYNTH OK mel=178` 自洽。

### A9 细节（连续 5 次，同 PID 27826）

| 次 | 模型 | 语言 | token | mel | 音频 | PSS 之后 |
|---|---|---|---|---|---|---|
| 1 | Tong · 内置 | zh | 141 | 157 | 1.823 s | 638,853 kB |
| 2 | xya · 星野爱 | ja | 83 | 274 | 3.181 s | 727,892 kB |
| 3 | HK416 · 战术人形 | zh | 129 | 282 | 3.274 s | 732,585 kB |
| 4 | Tong ONNX（ORT） | zh | 95 | 120 | 1.393 s | 428,008 kB |
| 5 | Tong · 降级测试（romaji+IPA 表） | ja | 49 | 134 | 1.556 s | 555,541 kB |

> 第 5 次同时验证 §19 降级链路：`[g2p] 降级：tongromaji 的 68 符号表里没有 I r U —— 丢弃 3/27 个音素（11.1%），其余照常合成`。

---

## 3. B. 桌面端逐项结果

| # | 验收项 | 结果 | 关键数据 | 证据 |
|---|---|---|---|---|
| B1-a | 启动 EXE → 模型列表（自有 + 社区） | **PASS** | `/api/models` 6 个：`HK416/Tong/xya`（models_out）+ `Yangyang(v2ProPlus)/Theresa(v1)/ShikokuMetan(v2Pro)`（community_models）；侧栏逐个可见；`/api/health` `{ok:true, models:6, gpu:RTX 5070 Ti}` | `b0_screen.png` `b1_placed.png` `b3_sidebar_scrolled.png` `b0_models.json` |
| B1-b | 合成一句 | **PASS** | Tong（ja）`今日はとてもいい天気ですね。` → 播放器「渲染 7.07s · 音频 1.64s · 32 kHz」，历史新增一条；`/api/tts` 另取一次 WAV 107,510 B / 32 kHz / 1.679 s（随机采样，时长与 UI 的 1.64 s 相近但不必相等） | `b1_tong_selected.png` `b1_after_gen.png` `b1_tong_ja.wav` `b_server.log` |
| B1-c | 播放 | **PASS** | 点播放按钮后图标变 ⏸、进度 0:00→0:02（2.35 s 素材），连拍两帧画面不同 | `b1_play_a.png` `b1_play_b.png`（对比 `b3_yangyang_done.png`） |
| B1-d | **下载 WAV** | **FAIL** | 按钮可聚焦（点击后出现描边高亮），但**不生成任何文件、不弹保存框、无 toast**；`<USER>\Downloads` 与常见目录均无新 wav；鼠标点击与「点击后按 Enter」两种方式各试一次均无效 | `b1_dl_a.png`（聚焦高亮）`b1_dl_b.png` `b1_dl_enter.png` `b1_download_context.png` |
| B2 | `/api/ondevice/status` + 「导出到手机」面板（选来源+档位） | **PASS** | status：`tool.cli_ok/converter_ok/registry_ok=true`、`output_ok=true`、`hdc.available=true`（`已连接：<DEVICE_SN>`）、tiers `[128,256,512,1024]`；面板打开即显示「打包工具 ✓ · 转换器 ✓ · 手机 ✓ <DEVICE_SN>」「已生成的包 1（hk416.zip 197 MB）」，来源下拉 3 项（HK416/Tong/xya，均为 registry·22.05 kHz·159 MB），选 Tong 后标题切换、T1024 可取消/恢复 | `b2_export_panel.png` `b2_sources_open.png` `b2_source_tong.png` `b2_tier_toggled.png` `b2_tier_restored.png` `b0_ondevice_status.json` `b2_ondevice_sources.json` |
| B3 | 社区模型加载 + 合成 | **PASS** | `Yangyang`（community_models / v2ProPlus）→ zh `指挥官，我们需要立刻转移阵地。`：播放器「渲染 4.34s · 音频 2.35s · 32 kHz」，`/api/health.loaded_model=Yangyang`，历史新增；`/api/tts` 另取一次 WAV 202,028 B / 32 kHz / 3.156 s（随机采样，故长于 UI 该次的 2.35 s） | `b3_yangyang_selected.png` `b3_yangyang_typed.png` `b3_yangyang_done.png` `b3_yangyang_zh.wav` |

---

## 4. 失败项详情（唯一 FAIL）

### #B1-下载：桌面「下载 WAV」点击无效

**现象**
合成完成后，播放器右侧的「下载 WAV」按钮可以点击、能获得焦点（描边高亮），但点击后：
1. 不弹出「另存为」对话框；
2. 任何目录都不产生 `.wav` 文件（已检查 `Downloads`、`Desktop`、`Documents`、`%TEMP%`、`%APPDATA%`、EXE 同级目录，时间窗 15 分钟内均无新 wav）；
3. 界面无任何提示（toast/错误条都没有），按钮保持可用状态。

**日志原文**（`docs/evidence/regress/b_desktop.log` / `b_server.log`）
```
（点击下载前后，desktop.log 无任何新增行；无异常栈）

server.log 里该次合成是成功的：
INFO:     127.0.0.1:50686 - "POST /api/tts HTTP/1.1" 200 OK
```
**复现步骤**
1. 双击 `<PROJECT_ROOT>\app\dist\VITS Studio\VITS Studio.exe`；
2. 侧栏选 `Tong`（或社区模型 `Yangyang`）；
3. 文本框输入一句 → 点「生成语音」→ 等播放器出现波形与「渲染 x.xxs · 音频 x.xxs」；
4. 点右侧「下载 WAV」→ 观察：无文件、无对话框、无提示。
（重试：换成点击后按 `Enter` 激活链接，结果相同。）

**影响面**
- 桌面端用户**无法从 UI 保存合成结果**（只能听；历史条目只能回填/重放，界面上没有导出入口）。
- 后端无问题：`POST /api/tts` 返回 `audio/wav`（实测 107,510 B，WAV 头校验为 32 kHz / 16-bit / 单声道 / 1.679 s），说明只是前端落盘一环。
- 鸿蒙端不受影响（真机的音频由设备侧落盘，A2/A4/A6/A9 的 WAV 都是从设备 `/data/.../files/vits_native.wav`、`<BUILD_DIR>.wav` 取回后校验的）。
- **不阻塞**鸿蒙端发布；桌面端建议修好再发。

**初步定位线索（未改代码，仅记录）**
- 前端是原生锚点下载：`app.js` 里 `els.download.href = url; els.download.download = safeFilename(modelId)+'_'+stamp+'.wav'`（`url` 为 `blob:`），即依赖 WebView2 的下载通道。
- 打包版用 pywebview（Edge WebView2）承载页面，而 `app/desktop.py` 只创建窗口、**没有处理下载事件**（没有 `DownloadStarting` 之类的接管），与「点击后彻底静默」的现象一致；`desktop.log` 也没有任何下载相关记录。

---

## 5. 观察项（非 FAIL，但值得记录）

1. `/api/tts` 对非法文本返回 **500** 而不是 400：我用错误字符集提交请求时得到 `{"detail":"合成失败: ValueError: 请输入有效文本"}`（HTTP 500）。属客户端编码问题引发，正常 UTF-8 请求 `200 OK`；建议改成 422/400 更合理。
2. 桌面端 ORT 无关系：`/api/ondevice/*` 只列 `registry:*` 三个经典 VITS 来源（HK416/Tong/xya），GPT-SoVITS（models_out 与社区包）按设计不可导出（面板底部已写明），不是缺陷。
3. 真机上 `/data/log/faultlog` 无读权限（`Permission denied`），**无法直接读崩溃日志**；A1/A9 的「无崩溃/appfreeze」结论基于：PID 全程不变、`hilog -T appfreeze` 无记录、每步 UI 均有响应、每次合成都有 `SYNTH OK`。

---

## 6. 与历史验收口径的对照

| 指标 | §22/§23 记录 | 本轮实测 | 结论 |
|---|---|---|---|
| Tong zh1 帧数 | 178（dp(noise=0)） | 178（`dur=model:178f/130ms`） | 一致 |
| Tong 18 句 <10% | 18/18 | 抽测 8 句全部 Δ=0 | 一致 |
| ORT vs `.ms` 同句 | 161 / 161（Δ0） | 161 / 161（Δ0） | 一致 |
| ORT 耗时 | t2m 158 + m2w 1143 ms，RTF 0.696 | t2m 168 + m2w 1124 ms，RTF 0.691 | 同一量级（±7%） |
| 307 字长文 | 10 段 / 46.43 s / render 46.04 s | 312 字 / 11 段 / 47.15 s / render 45.65 s | 同一量级（文本不同） |
| 降级包（romaji 读 68 表 / 未知 cleaner） | 丢弃 4.3%–5.9%、回退示范句 2.125 s | 丢弃 11.1%（本次短句分母小）、回退示范句 **2.125 s** | 行为一致 |
| 内置 Tong 无 dur.ms 时 | `dur=lut`、168 帧 | `dur=lut`、161 帧（同句 LUT 包） | 回退链路一致 |

---

## 7. 复现命令

```powershell
# 0) 环境
$hdc = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
$T   = '<DEVICE_SN>'
$EV  = '<PROJECT_ROOT>\harmony-ondevice\docs\evidence\regress'

# 1) 覆盖安装 + 冷启动
& $hdc -t $T install -r <BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap
& $hdc -t $T shell "aa force-stop com.vitsstudio.ondvice"
& $hdc -t $T shell "aa start -a EntryAbility -b com.vitsstudio.ondvice"

# 2) 真机单项（模型卡名 / 语言 / 文本，自动点击 + 取 hilog + 取 wav + 截图）
cd $EV
. .\rt.ps1
.\run_case.ps1 -tag a2_zh1 -model 'Tong · 内置' -lang zh -text '指挥官，我们需要立刻转移阵地。'
.\run_case.ps1 -tag a4_hk416_zh1 -model '' -lang zh -text '指挥官，我们需要立刻转移阵地。'   # hk416
.\run_case.ps1 -tag a6_ort_zh1  -model 'Tong ONNX' -lang zh -text '指挥官，我们需要立刻转移阵地。'
.\run_long.ps1 -tag a5_zh312 -model 'Tong · 内置' -lang zh -file a5_text300.txt   # 长文 + PSS 采样

# 3) 冷启恢复
& $hdc -t $T shell "aa force-stop com.vitsstudio.ondvice"; & $hdc -t $T shell "aa start -a EntryAbility -b com.vitsstudio.ondvice"

# 4) 桌面端（窗口自动摆到 0,0 并截图；坐标随窗口实测）
cd $EV
Start-Process '<PROJECT_ROOT>\app\dist\VITS Studio\VITS Studio.exe'
. .\b_gui.ps1
PlaceWin 0 0 1400 1000
ShotFull b1_placed
# 端口从 logs\desktop.log 的 "server ready: http://127.0.0.1:PORT/" 取
Invoke-RestMethod http://127.0.0.1:<PORT>/api/models
Invoke-RestMethod http://127.0.0.1:<PORT>/api/ondevice/status
```

---

## 8. 发布就绪度

**判定：有条件发布。**

- ✅ **鸿蒙端 HAP（307,823,177 B / 19:34:48）可以发布**：10/10 项 PASS，含 §22 帧数口径 8/8 逐条相等、ORT 与 `.ms` Δ0、312 字长文 11 段 47.15 s、连续 5 次同 PID、冷启恢复、三类错误/降级路径全部有明确提示且不崩。
- ⚠️ **桌面端需修 1 项后发布**：
  1. **阻塞**：`#B1-下载`「下载 WAV」点击无反应（无文件/无对话框/无提示）。修法方向：在 pywebview/WebView2 侧接管下载（`DownloadStarting`）或把落盘改为后端接口（例如 `POST /api/tts` 直接落盘 + 「打开所在文件夹」）。
- 无其他阻塞项；观察项（`/api/tts` 非法文本返回 500）可排到下个迭代。
