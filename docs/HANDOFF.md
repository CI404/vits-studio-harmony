# 交接总表（HANDOFF · 先读这个）

> 目的：任何接手者（人或智能体）只读本文件即可继续，不必翻对话。
> 最后更新：2026-11-26 19:0x（**无限长度文本合成：分段推理 + 拼接** 真机验收，见 §21；之前：端上 ONNX Runtime 见 §20、通用 G2P 见 §19、UI 对齐 + 删除模型 + 导入进度见 §18）
> 更早：端上日语汉字 G2P 见 §17，外部模型打包/切换见 §15，任意文本 G2P 见 §16。
> ~~原头部：UI 对齐桌面端 + 删除已导入模型 + 导入进度/取消~~
> 见 §18；之前：端上日语汉字 G2P 真机验收见 §17，外部模型打包/切换见 §15，任意文本 G2P 见 §16）

## 0. 项目边界（硬约束）

- 独立项目：`<PROJECT_ROOT>\harmony-ondevice`（构建副本在 `<BUILD_DIR>`）。
- **禁止**修改 `<OTHER_PROJECT>`、`<OTHER_PROJECT>`，**禁止**复用它们的签名材料。
- 包名 `com.vitsstudio.ondvice`；我们自己用 DevEco 自动签名（`default_app_*.p12/p7b`）。
- 目标：鸿蒙设备**离线**跑 VITS 合成；当前优先「模拟器可验证 + 真机可验证」。

## 1. 现状一览

| 事项 | 状态 | 证据/说明 |
|---|---|---|
| 桌面 WASM 原型（端上同款算法） | ✅ 完成 | RTF 1.18；`out/out.wav`；`web/` |
| int8 动态量化 | ❌ 不可用 | ORT Web 缺 `ConvInteger`；要量化得走静态 QDQ |
| ArkWeb 内跑推理 | ❌ 放弃 | `resource://rawfile` 不支持 `fetch`（`Failed to fetch`）；新 SDK 拦截 API 是 `WebSchemeHandler` |
| HAP 构建 | ✅ | `hvigorw assembleHap`，126 MB，**必须 ASCII 路径** |
| 签名 | ✅ | DevEco 自动签名材料，命令行 hvigor 可签，`hdc install` 成功 |
| 真机安装+启动 | ✅ | 设备 `<DEVICE_SN>`，截图 `device_shot.jpeg`（UI 正常） |
| **原生推理（MindSpore Lite NDK / NAPI）** | ✅ **跑通（真机+模拟器）** | `libvitsms.so` 独立线程推理；见 §11 |
| 静态 text2mel（无 NonZero/GatherND） | ✅ **跑通** | LUT 时长 + 固定 shape；见 §12 |
| **mel2wav 4 档（T=128/256/512/1024）** | ✅ **真机实测** | 按帧数选档；m2w 8773→764ms；见 §14 |
| **日语时长（add_blank + teacher dur）** | ✅ **真机 230 帧 / 2.67 s** | 40 音素（81 token）：旧 59 帧 → 230 帧；见 §14.2/14.3 |
| **UI 生成→播放→展示** | ✅ **真机验收** | 3 连发、播放完成、截图/hilog；见 §14.6 |
| **安装/切换「别人的模型」** | ✅ **真机验收** | zip 导入（文件选择器）+ 切换 + 出声；xya 243 帧/2.821 s、导入版 Tong 230 帧/2.670 s；见 §15 |
| **端上 G2P（中/日）** | ✅ **真机验收** | 任意文本 → 音素 → add_blank id → 推理；中 0.45% / 日 0.76% 与桌面前端不一致率；**日语汉字**见 §17（50 句 1.53%） |
| **UI 对齐桌面端（深色令牌/卡片/输入/播放/历史）** | ✅ **真机+模拟器验收** | 桌面 `app/web/{style.css,index.html,app.js}` 对标；工程术语收进「详情」；见 §18 |
| **删除已导入模型（二次确认 + 自动切回内置）** | ✅ **真机+模拟器验收** | 卡片「删除」→ 弹窗（模型名+占用空间）→ 删目录 → 列表刷新；`[delete] OK`；见 §18.5 |
| **导入进度（读取/解压/校验）+ 取消** | ✅ **真机+模拟器验收** | 三阶段 + 百分比 + 取消；取消后 staging 清空、已装模型不受影响；见 §18.4 |
| **无限长度文本合成（分段 + 拼接）** | ✅ **真机验收** | 5000 字内任意长文；993 字中文 → 33 段 / 134.1 s WAV / 渲染 162.3 s；可取消（4.1 s）；PSS 1.63×；见 §21 |
| **时长预测头 `dp` 上端（`dur.ms`）** | ✅ **真机验收** | 中文 <10% 2/9 → **9/9**、日语 8/9 → **9/9**，设备 mel 与桌面 `dp` 逐帧相等；老包回退 LUT；代价 +32.5 MB/包、+146 ms/句；见 §22 |
| 模拟器验证 | ✅ 完成 | 见 §11.4、`docs/EMULATOR.md` |

## 2. 关键路径与命令

| 项 | 值 |
|---|---|
| 构建副本（**要用这份**） | `<BUILD_DIR>\app` |
| 工作区源 | `<PROJECT_ROOT>\harmony-ondevice\app`（改动要双向同步） |
| SDK | `C:\Program Files\Huawei\DevEco Studio\sdk`（HarmonyOS 26.0.0 / API 26） |
| hdc | `...\sdk\default\openharmony\toolchains\hdc.exe` |
| hvigor | `C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat` |
| node | `C:\Program Files\Huawei\DevEco Studio\tools\node` |
| 设备 | `<DEVICE_SN>` · HOP-AL10 · API 26 · 16 GB · arm64 |
| 模型 ONNX | `web/models/Tong.{text2mel,mel2wav}.onnx`（27.1 / 88.4 MB，22.05 kHz） |
| 音素 ID（现成） | `web/test_ids.js` → `window.TEST_IDS.tong_ja.ids`（40 tokens） |

```powershell
$env:DEVECO_SDK_HOME='C:\Program Files\Huawei\DevEco Studio\sdk'
$env:NODE_HOME='C:\Program Files\Huawei\DevEco Studio\tools\node'
$env:PATH="$env:NODE_HOME;"+$env:PATH
Set-Location '<BUILD_DIR>\app'
& "$env:DEVECO_SDK_HOME\..\tools\hvigor\bin\hvigorw.bat" --mode module -p product=default -p buildMode=debug assembleHap --no-daemon
& 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe' install -r '<BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap'
& 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe' shell "aa start -a EntryAbility -b com.vitsstudio.ondvice"
```

## 3. 已踩过的坑（照抄即可避免）

1. hvigor 拒绝中文路径 → 构建必须在 `<BUILD_DIR>`；
2. 资源 JSON 带 UTF-8 BOM → `format is invalid`，写文件时确保无 `EF BB BF`；
3. `app_name` 不能同时在 AppScope 与 entry 声明；
4. `$media:app_icon` 需要在 AppScope **和** entry 各放一张 PNG；
5. `products[].signingConfig` 必须是 `"default"`，`targetSdkVersion: ""` 要删除；
6. `resource://rawfile` 不支持 fetch/XHR（ArkWeb 方案失败根因）；
7. OpenHarmony 自带证书（`OpenHarmony.p12`）签出的 HAP 在华为设备上 `fail to verify pkcs7` → 必须用 DevEco/AGC 材料。

## 4. 模型张量规格（原生实现按这个接）

```
text2mel: x int64[1,T], x_lengths int64[1], sid int64[1],
          noise_scale_w f32 scalar, length_scale f32 scalar
       -> m_p f32[1,192,T], logs_p f32[1,192,T], y_mask f32[1,1,T], y_lengths int64[1]
mel2wav : z_p f32[1,192,T], y_mask f32[1,1,T], sid int64[1] -> audio f32[1,1,T]
采样：z = m_p + exp(logs_p) * eps * 0.667；length_scale = 1/speed；输出 22050 Hz PCM16
基准（桌面 WASM）：tokens=40 → mel≈106 帧 → 1.23 s；text2mel 49 ms；mel2wav 1448 ms
```

## 5. 文档索引

| 文件 | 内容 |
|---|---|
| `docs/ARCHITECTURE.md` | 可行性、实测数据、为什么不用 GPT-SoVITS、风险 |
| `docs/HANDOFF_NATIVE.md` | 原生方案详细交接（转换器、ArkTS、验收） |
| `docs/DEPLOY.md` | 签名/装机/排查 |
| `docs/EMULATOR.md` | 模拟器验证（子智能体产出中） |
| `tools/{serve.py,prepare_rawfile.py,build.ps1,sign_hap.py,verify_device.py}` | 桌面验证 / 资源同步 / 构建 / 签名 / 真机验收 |
| `tools/make_ondevice_model.py` | **把任意经典 VITS 模型打成手机可导入的 `<id>.zip`**（见 §15；§22 起包内还带 `dur.ms`） |
| `tools/export_dur_model.py` | **时长预测头导出**：静态化样条/Where → `dur.onnx`，含 torch/ORT 等价自检（见 §22） |
| `docs/evidence/dur22/REPORT.md` | §22 验收报告（真机 18 句 / 逐 token / 回退 / 性能 / 复现命令） |
| `web/{index.html,vits-core.js,test_ids.js,ort,models}` | 端上同款前端（ArkWeb 已弃用，但算法参考） |

## 6. 模拟器验证要求（用户追加）

1. 先用「极小 .ms 或仅初始化」在模拟器上验证 **MindSpore Lite Kit 是否可用**（模拟器多为 x86_64，可能不支持）；
2. 记录：模拟器 target、系统版本、`const.product.cpu.abilist`、初始化成功/失败原文；
3. 二分结论：
   - A 支持 → 模拟器跑全流程 + 截图 + 耗时；
   - B 不支持 → 说明原因，给出「模拟器可验 UI/流程/音频链路，真机验真实推理」的替代验收；
4. 产出 `docs/EMULATOR.md`（启动模拟器、装 HAP、可验/不可验清单）。

## 7. 下一步（按优先级）

1. 等 `native` 子智能体交付：`.ms` 转换结果 + 原生 ArkTS 推理页 + 真机/模拟器证据；
2. 若 MindSpore Lite 转换或端上部署受阻 → 记录卡点，改为「真机验证 + 模拟器验证 UI 链路」；
3. 后续优化：fp16 / 多线程 / 端上 G2P（中文拼音字典 + 假名 IPA 表）。

---

## 8. 用户追加的硬性要求（2026-11-26 02:5x）

**「可以动态加载训练好的模型然后运算」**，拆成四条：

1. 运行时扫描 `filesDir/models/*.ms`（rawfile 内置兜底），界面列出可选模型；每个模型配同名 `.json`
   （`speaker / language / output_sr / profile`）。
2. 支持 `hdc file send` 把新 `.ms` 推进沙箱，重启/刷新即用 —— 步骤必须写进 `docs/EMULATOR.md`。
3. 任意文本：优先真动态 shape；若 MindSpore Lite pre-infer 过不去，则用**固定最大 shape 作为 profile**
   （如 text2mel `T=512`、mel2wav `T_mel=1024`，ArkTS 内 padding + 按 `y_lengths` 截断），
   保证「新训练的同类模型转成 .ms 直接丢目录即可」。
4. 文档写清「如何放一个新模型」：转换命令（含 shape 参数）、命名、json 字段、push 命令、验证方法。

**当前阻塞（供接手者参考）**：`converter` 报 `x is dynamic shape and will not be pre-infer` +
`Schedule kernels failed: -1`；`infer.err` 报 `Convert model failed`。按第 3 条选型推进，不再试变体。
`Pow` 算子与 `ConstantOfShape` 已在试改写（`rewrite_pow_to_mul.py`）。

**模拟器已连上**：`hdc list targets` 可见 `127.0.0.1:5555`；真机 `<DEVICE_SN>` 同时在。

## 9. UI 要求（2026-11-26 03:0x）

**对标桌面 EXE（VITS Studio）的深色产品级 UI，不要工程验证页。**

- 设计令牌直接抄 `app/web/style.css`；结构抄 `app/web/index.html` + `app/web/app.js`
- 手机竖屏：品牌行 → 模型卡横滑（渐变头像 + 语言/v版本/CER 三个 tag，选中发光）→ 多行输入 + 字数 0/500 + 语言 chips + 语速滑块 → 渐变「生成语音」按钮（忙碌态「生成中…」）→ 播放卡（渲染/音频/采样率 + 保存）→ 历史 8 条
- 文案全中文，不出现 `RESULT=OK`/`t2mel_ms` 之类工程术语；调试信息折叠进「详情」
- 保留动态模型加载（列表来自 `filesDir/models` 扫描，rawfile 兜底）
- 验收：真机 + 模拟器各一张截图，能看出「模型卡片 + 输入框 + 渐变按钮 + 播放器」

---

## 10. 端上推理阻塞与对策（2026-11-26 03:0x）

**已确认阻塞**
1. `Model.predict()` 在 ArkTS Kit 上死锁（真机+模拟器、静态+动态模型都卡；`THREAD_BLOCK_6S`，CPU 0%）。
2. `text2mel` 的随机时长预测器含 `NonZero/GatherND`（数据相关 shape），MS Lite CPU 后端不支持：
   `InferShape fail! node: /dp/flows.7/GatherND`。`mel2wav` 无此问题（`--infer=true` 通过）。
3. 沙箱权限：`hdc file send` 写不进 app `filesDir` → 动态加载需 `DocumentViewPicker`。

**已确认可行**
- 转换器 `converter_lite` 2.5.0（从 `<OTHER_PROJECT>\tools\mslite\mslite-2.5.0` 只读复制到 `<BUILD_DIR>\tools\mslite\converter-2.5.0`，未修改 <OTHER_PROJECT>）。
- `.ms`：text2mel 26.9 MiB、mel2wav 93.0 MiB（静态 profile `T=512 / T_mel=1024`）。
- 模型加载 242 ms；模拟器 `Pura X Max`(x86_64, HarmonyOS 7.0.0) 上 Kit 可用。
- UI 已按 VITS Studio 令牌重做（`docs/evidence/ui_phone.jpeg`、`ui_emulator.jpeg`）。

**用户选择：1 + 2 同时推进**
1. **推理下沉 NAPI**：用 SDK 的 `libmindspore_lite_ndk.so` + `sysroot/usr/include/mindspore` C API，在子线程推理，绕开 Kit 死锁。
2. **重导出 text2mel**：去掉/替换随机时长预测器，产出无 `NonZero/GatherND` 的确定性时长版本，再转 `.ms`。

**关键路径**
- 工程（构建）：`<BUILD_DIR>\app`；源码副本：`<PROJECT_ROOT>\harmony-ondevice\app`
- 转换器：`<BUILD_DIR>\tools\mslite\converter-2.5.0\converter_lite.exe`
- Pow→Mul 预处理：`<BUILD_DIR>\tools\rewrite_pow_to_mul.py`
- 现有 .ms：`<BUILD_DIR>\out\ms\`、`app/.../rawfile/models/`
- 构建/装机/截图命令见 §2；模拟器 target `127.0.0.1:5555`；真机 `<DEVICE_SN>`

---

## 11. 任务 1 交付：推理下沉 NAPI（2026-11-26 03:3x）

**结论：ArkTS Kit 的 `predict()` 死锁已绕开，真机与模拟器都能出数。**

### 11.1 做了什么

| 文件 | 作用 |
|---|---|
| `app/entry/src/main/cpp/vitsms.cpp` | NAPI 模块（`libvitsms.so`）：`init/loadModel/run/destroy/version` |
| `app/entry/src/main/cpp/CMakeLists.txt` | 链 `libace_napi.z.so`、`libhilog_ndk.z.so`、`libmindspore_lite_ndk.so` |
| `app/entry/src/main/cpp/types/libvitsms/{index.d.ts,oh-package.json5}` | ArkTS 类型，`entry/oh-package.json5` 里 `"libvitsms.so": "file:./src/main/cpp/types/libvitsms"` |
| `app/entry/build-profile.json5` | `buildOption.externalNativeOptions`（`abiFilters: arm64-v8a, x86_64`） |
| `app/entry/src/main/ets/vits/NativeVits.ets` | 端到端编排：ids → text2mel → 采样 z → mel2wav → WAV |
| `app/entry/src/main/ets/pages/Index.ets` | 启动即自检；「生成语音」走原生管线；详情面板显示张量统计 |

- 头文件：`<SDK>/native/sysroot/usr/include/mindspore/*.h`；库：`.../usr/lib/<abi>/libmindspore_lite_ndk.so`（**SDK 自带，无需另打包**）。
- API：`OH_AI_ContextCreate/AddDeviceInfo(CPU)/SetThreadNum` → `OH_AI_ModelBuildFromFile(MINDIR)` → 写 input tensor（`OH_AI_TensorGetMutableData`）→ `OH_AI_ModelPredict` → 读 output 统计。
- **线程模型**：`napi_create_async_work` 的 execute 里再起一条 `std::thread` 跑 predict，JS 线程只拿 Promise，永远不会被阻塞（日志里的 `线程=390179375248` 就是这条 pthread）。
- 构建：`ohpm install --all` 一次（生成 `entry/oh_modules/libvitsms.so`），之后 `hvigorw assembleHap` 正常产 `libvitsms.so`（arm64 216 KB / x86_64 216 KB，strip 后）。

### 11.2 实测（两段都跑，静态 profile）

真机 HOP-AL10（arm64-v8a，threadNum=4）：

```
[napi] init ok=true abi=arm64-v8a threadNum=4 lib=libmindspore_lite_ndk.so
[napi] text2mel id=1 load=40ms  in=x int32[1,512] | x_lengths int32[1] | length_scale float32[]
[napi] mel2wav  id=2 load=82ms  in=z_p f32[1,192,1024] | y_mask f32[1,1,1024] | sid int32[1]
t2m  m_p[1,192,1024]    min=-3.0204 max=3.3998 mean=0.000442
t2m  logs_p[1,192,1024] min=-0.8175 max=0.1668 mean=-0.027680
t2m  y_lengths[1] = 59
m2w  audio[1,1,262144]  min=-0.9937 max=0.9991 mean=0.004787
SYNTH OK tokens=40 mel=59 samples=15104 sec=0.685 peak=0.322 t2m=171ms m2w=8773ms RTF=13.06
```

模拟器 Pura X Max（x86_64，threadNum=4）：`t2m=1339ms m2w=45557ms`，同一模型同一组数值。
（模拟器慢 ~5×；RTF 高是因为 mel2wav 固定档 1024 帧而本次只用到 59 帧，见 §13。）

### 11.3 两个坑（新）

1. **ArkTS 把任何 TypedArray 都报成 `napi_uint8_array`**：`napi_get_typedarray_info` 的 `type` 不可信，
   元素个数要按 `byteLength / 声明 dtype 的字节宽` 算（`vitsms.cpp: ParseFeedEntry`）。
2. **C++ 侧 `OH_LOG_Print` 在本项目里打不出日志**（ArkTS `hilog` 正常，native 一行都进不了 buffer，
   domain 0x0000/0x3300 都试过）。目前取证靠 ArkTS 侧把 native 返回值打日志；native 侧只留代码内 LogI/LogE 备用。

### 11.4 证据

| 类型 | 路径 |
|---|---|
| 真机截图（含全部张量统计） | `docs/evidence/napi_device_detail.jpeg` |
| 真机 hilog 全文 | `docs/evidence/hilog_device_pipeline.txt` |
| 模拟器截图 | `docs/evidence/napi_emulator_detail.jpeg` |
| 模拟器 hilog | `docs/evidence/hilog_emulator_pipeline.txt` |

> 真机锁屏会导致 `aa start` 报 `10106102 ... screen is locked`；先 `hdc shell "power-shell wakeup"` 或手动解锁。
> 桌面 <OTHER_PROJECT> 常驻前台，截图前需先 `aa start` 我们的 App。

---

## 12. 任务 2 交付：text2mel 静态重导出（无 NonZero / GatherND）

**结论：不重训就产出了可转换、可推理的 text2mel；图重写部分与原始 ONNX 数值**逐位相同**，只有时长来源换成了查表。**

### 12.1 做法

脚本 `<BUILD_DIR>\tools\export_text2mel_static.py`（子命令 `lut / export / verify / audit`）：

1. **时长改为确定性**：VITS 的随机时长预测器（rational-quadratic spline）在整个图里贡献了
   21×`NonZero` + 15×`GatherND` + 30×`ScatterND` + 21×`GatherElements` + 1×`RandomNormalLike`。
   直接**摘掉整个 `/dp/**` 子树**，换成一张逐音素时长期望表 `dur_lut[68]`：
   `LUT[t] = E[ceil(exp(logw))]`，用模型自己（`net.dp(..., noise_scale=0.8)`）在
   `dataset_tong` 的 268 句真实文本上统计得到（`--limit` 可调）。
2. **对齐/展开改成静态 mask 算术**：`cum = cumsum(w)`，
   `attn[t,k] = (k < cum[t]) & (k >= cum[t-1])`（等价 `commons.generate_path`），
   `m_p/logs_p = matmul(enc_out, attn)`；`T_MEL=1024` 固定。
3. **token mask 用常量 arange**：`arange(T_TEXT=512) < x_lengths`，避免动态 `Range`/`sequence_mask`。
4. 输入 `x[1,512] int64`、`x_lengths[1]`、`length_scale[]`；输出 `m_p/logs_p[1,192,1024]`、`y_mask[1,1,1024]`、`y_lengths[1]`。
   全部静态（导出后把 MatMul 输出的符号 batch 轴钉成 1）。
5. `tools/rewrite_pow_to_mul.py` 把 6 个 `Pow(x,2)` 换成 `Mul`，再 `converter_lite --infer=true`。

### 12.2 验证

| 检查 | 结果 |
|---|---|
| 图内禁用算子 | `forbidden ops: none`（NonZero/GatherND/ScatterND/GatherElements/RandomNormalLike 全为 0），`Range` 0 个 |
| torch vs ORT（LUT 版） | `m_p max|d|=5.5e-06`、`logs_p 6.6e-07`、`y_mask 0` |
| **重写等价性**（teacher 版 vs 原始 `Tong.text2mel.onnx`，noise_scale_w=0） | `m_p/logs_p/y_mask max|d| = 0.000e+00`，长度 109 帧一致（**逐位相同**） |
| `converter_lite --infer=true` | `CONVERT RESULT SUCCESS:0`，唯一提示 `length_scale is dynamic shape and will not be pre-infer`（0 维标量，无害） |
| 端上 .ms 数值 vs 桌面 ORT | `m_p min/max/mean = -3.0204/3.3998/0.000442`、`y_lengths=59` —— **与 ORT 完全一致** |

产物：

| 文件 | 大小 |
|---|---|
| `<BUILD_DIR>\models\Tong.text2mel.static.onnx` | 25.6 MB |
| `<BUILD_DIR>\models\Tong.text2mel.static.nopow.onnx` | 25.6 MB |
| `<BUILD_DIR>\out\ms\Tong.text2mel.static.ms` | **26.3 MB**（旧 28.2 MB） |
| `app/entry/src/main/resources/rawfile/models/Tong.text2mel.ms` | 已替换为上面这版 |
| `<BUILD_DIR>\models\Tong.dur_lut.npy` | 400 B（68 个 float32） |
| 旧版（含 dp）备份 | `out/ms/Tong.text2mel.dp.ms` |

### 12.3 已知质量限制（不是 bug，是取舍）

- LUT 只看「音素 id」，看不到上下文语速，因此：
  - 中文：比模型自带时长**长 1.1–1.3×**（偏慢一点，可接受）；
  - 日语：**短到 ~0.55×**（明显偏快）——因为模型日语本身语速慢，而 LUT 被中文样本主导。
  - 传进来的 40 个 id（`PRESET_IDS.tong_ja`，无 `add_blank` 的 0）得到 59 帧，模型自己给 109 帧。
- 想进一步逼近：用同样的 teacher 数据蒸馏一个**上下文时长头**（Conv1d 192→64→1，k=3），
  再以 MatMul/Conv 节点塞进图里替换 LUT。命令参考脚本里的 `teacher` 分支。
- 不影响「能跑通」：mel 形状/量级正常（`m_p std≈0.045`，音频 peak≈0.32）。

---

## 13. 下一步（按收益排序）

1. ✅ **mel2wav 多档 profile** —— 已交付（4 档 + 选档，真机 m2w 8.8 s → 1.6–1.8 s），见 §14.4。
2. ✅ **日语时长** —— 已交付：根因是 `add_blank`（旧 40 id 无 0 = OOD）；改用 81/137 token +
   teacher 逐 token 时长（`dur` 运行时输入），日语 40 音素 → 230 帧 / 2.67 s，见 §14.2/14.3。
   `dur_head` / 语言 LUT 作为将来接 G2P 后的通用回退保留在 `models/`。
3. ✅ **端上 G2P**（中文拼音字典 / 假名表）—— 已交付（任意文本 → 音素 → add_blank id → 推理），
   见 **§16**；文本不再受内置句限制。剩余项：日语汉字、上下文时长头、英语。
4. **补一档 T192**：中文 141 帧现在落到 T256（1.7 s），若加 T192 预计 1.2 s（RTF 1.1 → 0.8）。
5. 原生日志不可见的问题：可让 `init(ctx, threadNum, affinity, logPath)` 收一个沙箱路径，native 自己写文本日志。
6. 真机锁屏/前台被 <OTHER_PROJECT> 占用：自动化截图前需先 wakeup + `aa start`；`uinput -T -c x y` 点击、
   `snapshot_display -f /data/local/tmp/x.jpeg` 截图（详见 §14.6）。
7. 生命周期：`uinput` 的点击偶尔会残留/重复触发（同一次点击执行两次合成），做自动化验收时用 hilog 计数而不是只看截图。

---

## 14. 任务 3 交付：端上合成可用（分档 + 语言时长 + 真机验收）

> 真机 HOP-AL10 `<DEVICE_SN>`，arm64-v8a，threadNum=4，无亲和性绑定。
> 2026-11-26 04:08 真机实测。

### 14.1 结果一览

| 指标 | 旧版（§11/§12） | 现在（§14） |
|---|---|---|
| 日语 40 音素 | 59 帧 / 0.685 s | **230 帧 / 2.670 s**（模型 teacher 同值） |
| 中文 68 音素 | — | **183 帧 / 2.125 s** |
| text2mel | 171 ms | 140–152 ms |
| mel2wav | 8773 ms（T1024，59 帧） | **1643–1762 ms（T256）** |
| RTF（日语） | 13.06 | **0.67–0.72** |
| RTF（中文） | — | 0.84–0.86 |
| 端到端（点按钮→出声） | ≈ 9.0 s | **1.9–2.1 s（日语）/ 1.9 s（中文）** |

### 14.2 日语“读不完”的根因：add_blank

`<PROJECT_ROOT>\inference-Tong\finetune_speaker.json` 里 **`data.add_blank = true`**：
训练和官方推理的输入都是「0 与音素交替」的序列（40 音素 → **81 token**，68 → **137 token**）。
旧 `test_ids.tong_ja` 是 40 个**没有 0** 的 id，对模型是 OOD 输入。

同一句 `こんにちは、今日はいい天気ですね。` 用桌面 ORT 实测（`tools/compare_durations.py`）：

| 输入 | 方案 | mel 帧数 | 音频 |
|---|---|---|---|
| 40 id（无 0） | 原版 `Tong.text2mel.onnx`（含 dp，noise_scale_w=0.8） | 126 | 1.463 s |
| 40 id（无 0） | 旧静态 LUT（§12） | 79 | 0.92 s |
| 40 id（无 0） | 上下文 head（上一版） | 122 | 1.42 s |
| **81 id（含 0）** | **原版 dp ONNX（随机噪声）** | **244** | **2.833 s** |
| **81 id（含 0）** | **teacher 确定性时长（现在）** | **230** | **2.670 s** |

结论：40-id 路径本来就只有 ~1.4 s（旧 LUT 更短，0.92 s）；不是播放截断。
模型自己的训练形态（含 0）是 ~2.7 s —— 这才是“读完”的时长。
> lead 提到的「106 帧 ≈ 3.7 s」：106 帧在 hop=256 / 22.05 kHz 下是 1.23 s，3.7 s 应是另一句/另一个 length_scale；
> 本模型 teacher 对这句的确定值就是 230 帧（2.67 s），随机期望 ~237 帧（2.75 s）。

### 14.3 时长来源：teacher 逐 token 时长作为运行时输入

- 新导出 `models/Tong.text2mel.fixed.onnx`：在 §12 静态图基础上把时长换成 **运行时输入 `dur[1,512]`**，
  `w_ceil = dur * x_mask * length_scale`，后面的 `cumsum + 比较 + matmul` 对齐完全不变。
  - 没有 `NonZero/GatherND/RandomNormalLike`（`audit` 通过），也没有 dp/spline；
  - 输入：`x[1,512] int32`、`x_lengths[1]`、`length_scale[]`、`dur[1,512] f32`。
- `dur` 离线用**真模型**的 `dp(..., noise_scale=0)` 对两条固定音素序列算 `ceil(exp(logw))`：
  - `models/Tong.dur_ja.npy/json`（81 token，合计 230 帧；句首 blank 16 帧、逗号 48 帧）；
  - `models/Tong.dur_zh.npy/json`（137 token，合计 183 帧）。
  - ArkTS 侧内置 `DUR_JA / DUR_ZH`（`NativeVits.ets`），按 UI 语言选择并随 `length_scale` 缩放。
- `Tong.dur_lut_{ja,zh}` 与 `Tong.dur_head*` 仍保留在 `models/`，作为将来接上 G2P 后的通用回退；
  当前链路不使用它们（per-id LUT / 小 head 都只能到 ~177–186 帧，达不到 teacher 的 230）。

### 14.4 mel2wav 分档（与上一版相同）

| 档位 | out/ms 文件（保留） | 大小 | rawfile | 加载 | 真机推理 | ms/帧 |
|---|---|---|---|---|---|---|
| T128 | `Tong.mel2wav.t128.fp16.ms` | 46,838,952 B | `Tong.mel2wav.t128.ms` | 132 ms | 777 ms | 6.07 |
| T256 | `Tong.mel2wav.t256.fp16.ms` | 47,133,864 B | `Tong.mel2wav.t256.ms` | 104 ms | 1838 ms | 7.18 |
| T512 | `Tong.mel2wav.t512.fp16.ms` | 47,723,688 B | `Tong.mel2wav.t512.ms` | 114 ms | 4034 ms | 7.88 |
| T1024 | `Tong.mel2wav.t1024.fp16.ms` | 48,903,336 B | `Tong.mel2wav.ms` | 124 ms | 8244 ms | 8.05 |

选档：`need = ceil(melFrames * 1.04)`，取第一个 `T >= need`；T128 与 T256 在同 z 上的重叠音频 **SNR 60.8 dB**
（实测补零余量足够）。`z_p` 必须按 channel-major 重排（`packZ`：`index = c*T + t`），不能平铺前缀。

| melFrames | 档 | 典型 |
|---|---|---|
| 1–123 | T128 | 旧 40-id 日语 122 |
| 124–246 | T256 | **新日语 230 / 中文 183** |
| 247–492 | T512 | 长句 |
| 493–1024 | T1024 | 超长/兜底 |

### 14.5 代码改动

| 文件 | 改动 |
|---|---|
| `app/.../ets/vits/VitsEngine.ets` | `PRESET_IDS` 换成含 0 的 81/137 token 序列 |
| `app/.../ets/vits/NativeVits.ets` | `DUR_JA/DUR_ZH` + `dur` 输入；4 档 mel2wav/LRU/`tierFor`/`packZ`/`benchTiers`；`NATIVE_THREADS=4`、`NATIVE_AFFINITY=0` |
| `app/.../ets/pages/Index.ets` | 语言 chip → ids+文本+DUR；历史记录用语言名 + 秒级时间戳（避免 ForEach key 冲突）；播放结束 `closeFd()`；启动只 warm-up |
| `app/.../cpp/vitsms.cpp` + `index.d.ts` | `init(ctx, threadNum, affinityMode)` |
| `tools/export_text2mel_static.py` | 新增 `--dur fixed`（`dur` 运行时输入）+ `--dur head` / `--lut-in` |
| `tools/build_lut_lang.py`、`tools/train_dur_head.py` | 语言 LUT / head 蒸馏（保留，当前不用于链路） |

### 14.6 真机验收（2026-11-26 04:08）

| 证据 | 路径 |
|---|---|
| 生成前（就绪 / 还没有生成音频） | `docs/evidence/final_before.jpeg` |
| 生成中（按钮「生成中…」+ 黄点） | `docs/evidence/final_generating.jpeg` |
| 生成后含播放（「播放中…」+ 渲染 1.91 s · 音频 2.67 s · 22050 Hz） | `docs/evidence/final_playing.jpeg` |
| 3 连发历史（日语 04:08:15 / 中文 04:08:22 / 日语 04:08:30） | `docs/evidence/final_after3.jpeg` |
| 分档基准表（T128/256/512/1024 + SNR） | `docs/evidence/bench_detail.jpeg` |
| 真机 WAV（可直接播放） | `out/evidence/final_ja.wav`（2.670 s）、`final_zh.wav`（2.125 s） |
| 频谱对照（新 81-id vs 原版 81-id vs 旧 40-id） | `docs/evidence/spectro_compare_final.png` |
| 真机 hilog | `docs/evidence/hilog_device_blank.txt` |

三次连续生成（同一进程 PID 35562，无崩溃/无卡死，每次 `播放完成`）：

```
04:08:30 SYNTH OK tokens=81  mel=230 tier=T256 samples=58880 sec=2.670 peak=0.2360 t2m=141ms m2w=1643ms RTF=0.668
04:08:22 SYNTH OK tokens=137 mel=183 tier=T256 samples=46848 sec=2.125 peak=0.2553 t2m=147ms m2w=1676ms RTF=0.858
04:08:15 SYNTH OK tokens=81  mel=230 tier=T256 samples=58880 sec=2.670 peak=0.2619 t2m=147ms m2w=1718ms RTF=0.698
```

WAV 时长按字节核对：117,804 B → (117804-44)/2/22050 = **2.670 s**；93,740 B → **2.125 s**。
内存：连跑 10 次 Pss 556→585 MB（ArkTS 懒回收 + 每轮 ~3.5 MB typed array），静置 60 s 后回落 548 MB，
再跑 3 次 555 MB —— 无线性泄漏；播放 fd 在 `completed/error` 关闭。

### 14.7 剩余限制

1. ~~**没有端上 G2P**~~ → **§16 已解决**：文本框内容走端上 G2P（中文 pinyin / 日语假名），
   时长用「逐音素 LUT + 句级回归」；本节的内置 `DUR_JA/DUR_ZH` 只作为模型包示范句的兜底保留。
2. **3.5–4.0 s 需要 speed < 1**：teacher 的确定性时长 2.67 s（随机期望 2.75 s）。
   真机把语速滑到 **0.70** 实测 **328 帧 / 3.808 s**（T512，m2w 3737 ms，RTF 1.02）——
   正好落在 3.5–4.0 s 区间；`dur * length_scale` 已随滑块缩放。
3. **T128/T256 空档**：183–230 帧都落 T256（1.64–1.74 s）。加一档 T192 可再省 ~0.5 s。
4. **fp16 不提速**（6.07 vs 6.05 ms/帧），只把 rawfile 从 391 MB 减到 211 MB；HAP 213.7 MB。
5. **text2mel 是“无 pre-infer”转换**：本机 `converter_lite --infer=true` 在 `/encoder/attn_layers.0/Where`
   报 `NNACL where op failed ret 137`（旧的已知-good ONNX 现在同样复现，属环境问题）。
   不加 `--infer=true` 的 .ms 真机加载 38 ms、推理正常，体积 30.0 MB。
6. **线程/亲和性**：8 线程略慢；`affinity=1`（大核=1 核）1423 ms、`affinity=2` 2141 ms，故 4 线程不绑定。
7. **英语 chip** 无模型/preset，点它仍走日语序列。

### 14.8 复现命令

```powershell
$py = '<PROJECT_ROOT>\vits-upgrade\.venv\Scripts\python.exe'
$conv = '<BUILD_DIR>\tools\mslite\converter-2.5.0\converter\converter_lite.exe'
$env:PATH = '<BUILD_DIR>\tools\mslite\converter-2.5.0\lib;' + $env:PATH
Set-Location <BUILD_DIR>

# 1) teacher 逐 token 时长（81/137 token，含 add_blank 的 0）
& $py tools\make_dur_fixed.py          # -> models/Tong.dur_{ja,zh}.npy/json

# 2) 导出 dur 运行时输入版并转换（不要 --infer=true，见 §14.7.5）
& $py tools\export_text2mel_static.py export --dur fixed --dur-file models\Tong.dur_ja.npy `
    --name Tong.text2mel.fixed --out models
& $py tools\rewrite_pow_to_mul.py models\Tong.text2mel.fixed.onnx models\Tong.text2mel.fixed.nopow.onnx
& $conv --fmk=ONNX --modelFile=models\Tong.text2mel.fixed.nopow.onnx --outputFile=out\ms\Tong.text2mel.fixed `
    --inputShape="x:1,512;x_lengths:1;length_scale:1;dur:1,512"

# 3) mel2wav 四档（fp16）
foreach ($t in 128,256,512,1024) {
  & $conv --fmk=ONNX --modelFile=models\Tong.mel2wav.onnx --outputFile="out\ms\Tong.mel2wav.t$t.fp16" `
      --infer=true --fp16=on --inputShape="z_p:1,192,$t;y_mask:1,1,$t;sid:1"
}

# 4) 构建/安装见 §2；rawfile 放 5 个文件（见 14.4 表）
```

---

## 15. 任务 4 交付：端上安装 / 切换「别人的模型」（2026-11-26 04:2x）

> 真机 HOP-AL10 `<DEVICE_SN>`，API 26，arm64-v8a。
> 一句话：**任何「经典 VITS v1（22.05 kHz）」模型都能做成一个 zip，在手机上用文件选择器导入、
> 在卡片里切换、立刻出声；GPT-SoVITS 模型仍然不行（原因见 15.5）。**

### 15.1 结果一览

| 事项 | 状态 | 证据 |
|---|---|---|
| PC 侧一键打包工具 `tools/make_ondevice_model.py` | ✅ | 产出 `xya.zip` 196.8 MB、`tong.zip` 196.9 MB |
| App「导入模型」（DocumentViewPicker → 解压 → 校验 → 落盘） | ✅ 真机 | `docs/evidence/imported_01..04.jpeg`、hilog `[import] OK` |
| 模型卡显示来源（内置 / 导入）+ 缺文件红标 | ✅ 真机 | `imported_04_xya_imported.jpeg`、`imported_11_cold_restart.jpeg` |
| 导入 xya → 切换 → 合成出声（日语） | ✅ **243 帧 / 2.821 s** | `imported_05_xya_ja_synth.jpeg`、`xya_ja.wav` |
| 导入 xya → 切「中文」→ 合成（137 token） | ✅ **247 帧 / 2.868 s** | `imported_10_xya_zh_synth.jpeg`、`xya_zh.wav` |
| 再导入 Tong（并存，imported=2）→ 切换 → 合成 | ✅ **230 帧 / 2.670 s** | `imported_06/07`、`tong_imported_ja.wav` |
| 同名 id 再导入（覆盖安装）→ 仍可用 | ✅ `overlapped=true` | `imported_12_tong_overwrite.jpeg` |
| 切回「内置 Tong」（导入↔内置来回切，不崩） | ✅ 同 PID 43288，两次 `播放完成` | `hilog_import_evidence.txt` §5 |
| 杀进程冷启，导入的模型还在 | ✅ PID→49176，`imported=2` | `imported_11_cold_restart.jpeg` |
| 错误路径：包内无 `model.json` | ✅ 弹窗「包里没有 model.json（不是端上模型包）」 | `imported_08_err_no_model_json.jpeg` |
| 错误路径：有 `model.json` 缺 `.ms` | ✅ 弹窗「缺少必需文件：text2mel.ms、mel2wav.t*.ms」 | `imported_09/13` |
| **`--dir` 直接吃「config + `G_latest.pth`」目录**（HK416 经典 VITS） | ✅ `hk416.zip` 110.3 MB，只带 T128/T256 两档；导入后 `imported=3` | `imported_15_hk416_import.jpeg`、hilog `[import] OK id=hk416 … tiers=[128,256]` |

三次导入都是**真的走系统文件选择器**（`file://docs/storage/Users/currentUser/Download/...`），
App 自己把文件拷进沙盒再解压，没有任何「hdc 直接写沙盒」的旁路。

### 15.2 PC 侧工具：`tools/make_ondevice_model.py`

```powershell
$py = '<PROJECT_ROOT>\vits-upgrade\.venv\Scripts\python.exe'

# A. registry 里的模型名（推荐；config+权重自洽校验过）
& $py tools\make_ondevice_model.py build --model xya --id xya --display "xya · 星野爱"

# B. 任意「经典 VITS 目录」（config + G_*.pth；config 名自动找 config.json /
#    finetune_speaker.json / moegoe_config.json，权重找 G_*.pth）
& $py tools\make_ondevice_model.py build --dir "<PROJECT_ROOT>\inference-HK416" --id hk416

# C. 已导出的 ONNX（text2mel.onnx 必须是本项目「dur 作为输入」那一版）
& $py tools\make_ondevice_model.py build --onnx <BUILD_DIR>\out\packs\xya\_work --id xya

# 只带 128/256 两档（包从 197 MB 降到 ~124 MB）
& $py tools\make_ondevice_model.py build --model Tong --id tong --tiers 128,256

# 检查一个包（不需要设备）
& $py tools\make_ondevice_model.py inspect <BUILD_DIR>\out\packs\xya.zip
```

常用参数：`--id`（目录名/卡片 key）、`--speaker/--display`（显示名）、`--language`、
`--sid`（说话人 id，默认取模型自己的第一个）、`--tiers`、`--no-fp16`、`--out`、`--keep-work`。

三条输入路径都实跑过：

| 路径 | 实测 | 结果 |
|---|---|---|
| `--model xya`（registry） | ✅ | `xya.zip` 196.8 MB；ORT 自检 `mel 243/243`、`m_p max\|d\|=1.19e-06` |
| `--model Tong` | ✅ | `tong.zip` 196.9 MB；`mel 230/230`、`m_p max\|d\|=2.98e-06`（= §14 teacher 的 230 帧） |
| `--dir "…\inference-HK416"` | ✅ | `hk416.zip` 110.3 MB（`--tiers 128,256`）；`mel 239/239`、`m_p max\|d\|=9.54e-07` |
| `--onnx <dir>` | 未单独实跑 | 逻辑与 `--dir` 后半段相同（转换+打包），只缺 torch 导出 |
| `inspect <zip>` | ✅ | 列出条目/大小/`model.json` 摘要/必需文件缺失 |

> HK416 包的 zh 示范句是 137 token → **259 帧**，需要 T512，而该包只带了 T128/T256；
> 这种情况 App 不会静默截断，会在 `tierFor()` 里抛
> `该模型最大只有 mel2wav T256…请换更短的句子或重新打包更大的档位`
> （代码路径已覆盖，真机未单独截图——打包时用 `--tiers` 把需要的档位带上即可）。

工具做了 5 件事：

1. **导出 text2mel（静态 + `dur` 运行时输入）**——复用 `tools/export_text2mel_static.py`
   的 `StaticText2MelFixed`：摘掉整个 `/dp/**`（NonZero/GatherND 那套），对齐改成
   mask 算术。图固定 `x[1,512]`、`x_lengths[1]`、`length_scale[]`、**`dur[1,512]`**，
   输出 `m_p/logs_p/y_mask[1,*,1024]`、`y_lengths[1]`。
2. **`dur` 由真模型算**：`net.dp(..., noise_scale=0)` 取 `ceil(exp(logw))`，
   所以端上节奏 = 模型自己的确定性节奏（不掉质量）。
3. **导出 mel2wav**（`net.flow(reverse=True)` + `net.dec`），再按档位转换
   `T_MEL = 128/256/512/1024`（`--infer=true --fp16=on`）。
4. **`Pow(x,2) → Mul`**（`tools/rewrite_pow_to_mul.py`；MS Lite 2.5 的 PowFusion 没 CPU 内核），
   然后 `converter_lite 2.5.0` 转 `.ms`。**text2mel 不加 `--infer=true`**（见 §14.7.5）。
5. **写 `model.json` + `dur_*.json` + `README.txt`，打包成 `<id>.zip`**。

产物结构（zip 内是 `<id>/` 一层目录，解压即 `filesDir/models/<id>/`）：

```
<id>.zip
  <id>/text2mel.ms          30.0 MB   x[1,512]int32 x_lengths[1] length_scale[1] dur[1,512]f32
  <id>/mel2wav.t128.ms      46.8 MB   z_p[1,192,128] y_mask[1,1,128] sid[1]
  <id>/mel2wav.t256.ms      47.1 MB
  <id>/mel2wav.t512.ms      47.7 MB
  <id>/mel2wav.t1024.ms     48.9 MB
  <id>/model.json
  <id>/dur_ja.json          逐 token 时长（可选兜底）
  <id>/dur_zh.json
  <id>/README.txt
```

`model.json`（`format: "vits-ondevice/1"`）：

| 字段 | 例子 | 说明 |
|---|---|---|
| `id` | `xya` | 目录名/卡片 key（`[a-z0-9_-]`） |
| `speaker` / `display` | `xya` / `xya · 星野爱` | 卡片标题 |
| `language` / `languages` | `ja` / `["ja","zh"]` | 默认语言 / 可用示范句语言 |
| `output_sr` / `hop` | `22050` / `256` | 端上只接受 22050（工具会拒别的采样率） |
| `add_blank` | `true` | 音素-0 交替（训练口径） |
| `tiers` / `profile` | `[128,256,512,1024]` / `t2m:t512+dur;m2w:128/256/512/1024` | 决定选档/展示 |
| `sid` / `n_speakers` | `0` / `3` | 说话人 |
| `symbols` | 52 个 | 模型自己的音素表（留给以后接 G2P） |
| `prompts` | `{"ja":{"text","ids","dur","tokens","frames","seconds"}, "zh":...}` | **端上没有 G2P，生成时念的就是这里的 ids+dur** |
| `built_at` / `source` / `config` / `checkpoint` | | 溯源 |

### 15.3 App 侧改动

| 文件 | 改动 |
|---|---|
| `ets/vits/OnDeviceModel.ets`（**新增**） | 模型包模型：`scanImported()`（扫 `filesDir/models/*/model.json` + `mel2wav.t*.ms`）、`importModelZip()`（拷→解压→校验→rename）、`builtinModel()`（内置 Tong 的 ja/zh 示范句）、`promptFor()/packDur()/sanitizeId()`、缺文件判定 |
| `ets/vits/NativeVits.ets` | 从「写死 Tong 两个 rawfile」改成 `NativeModelSpec{id,builtin,dir,tiers,sid}`：`activate()` 换模型（destroy 旧图再 load）、`t2mPath()/tierPath()` 分内置/导入、`tierFor()` 只在**该模型实际带的档位**里选、`synthesize(ctx, ids, dur, speed, lang)` 收显式 ids+dur；`benchTiers` 也按模型档位跑；`DUR_JA/DUR_ZH` 改为导出 |
| `ets/pages/Index.ets` | 模型卡改成「一个模型一张卡」+ 右上角 `导入模型`；卡片显示来源标签（内置/导入）、语言、档位数、缺文件红标；`DocumentViewPicker` 选 `.zip`（`fileSuffixFilters=['.zip']`）；导入失败/模型不可用用 `promptAction.showDialog` 弹出**具体缺什么**；语言 chip 按当前模型可用语言置灰 |
| `cpp/vitsms.cpp` / `vitsms.cpp` 的 `index.d.ts` | **未改**（NAPI 只需 path，模型无关） |

内存/切换开销：换模型会 `destroy` 旧 text2mel + 所有 mel2wav，再按需 load
（text2mel 24–35 ms、单档 mel2wav 129–146 ms），真机来回切 4 次无崩溃、无 OOM。

### 15.4 导入链路（为什么必须走文件选择器）

```
hdc file send xya.zip /storage/media/100/local/files/Docs/Download/xya.zip   # ← 可以！hdcd 有权限
        ↓  用户在 App 点「导入模型」
DocumentViewPicker（系统文件选择器）浏览 → 下载 → 勾选 xya.zip → 完成
        ↓  返回 file://docs/storage/Users/currentUser/Download/xya.zip
App: fs.openSync(uri) → 8 MB 分块拷贝 → filesDir/import/incoming.zip
        ↓  zlib.decompressFile → filesDir/import/stage
校验 model.json / text2mel.ms / mel2wav.t*.ms → 全过才 rename 到 filesDir/models/<id>/
        ↓  重新 scan → 列表出现 → 自动选中
```

**关键发现（补 §10.3 / EMULATOR §4 的坑）**：

- `hdc shell` 以 `uid=2000(shell)` 写 `/storage/media/100/local/files/Docs/Download/` 会被
  SELinux 拒（`Permission denied`），**但 `hdc file send` 由 hdcd 执行、不受这个限制**，
  所以「把 zip 放到设备 Download 目录」是可行的；
- `hdc file recv` 同理，能从 App 沙盒把 `vits_native.wav` 拉出来取证；
- App 自己**仍然**不能直接读 `/storage/media/...`（沙盒 + 无权限），所以还是得走 picker。

沙箱实际路径（真机）：

```
/data/storage/el2/base/haps/entry/files/models/<id>/     ← 别名
/data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/models/<id>/
```

### 15.5 哪些模型能装、哪些不能（重要）

| 类别 | 能装？ | 原因 |
|---|---|---|
| **经典 VITS v1**（`G_*.pth` + config，22.05 kHz，hop 256，`inter_channels` 192） | ✅ | 就是端上现在跑的结构；`xya` / `HK416` / `Tong` 三只旧原型实测通过 |
| 经典 VITS 但 **44.1/48 kHz**（如 `dataset_44k` 训的） | ❌ | 端上 PCM/WAV 与 mel2wav 档位都按 22050/hop256 写死；工具会直接拒绝（`端上只支持 22.05 kHz`） |
| 经典 VITS 但 **改过结构**（不同 `upsample_rates`/`gin_channels`/`inter_channels` 192≠） | ⚠️ 视情况 | 工具用模型自己的 config 实例化，导出没问题；但端上 ArkTS 里 `192` 通道、4 个 mel2wav 档位是常量，改结构需要同步改 `NativeVits.ets` |
| **GPT-SoVITS v2 / v2Pro**（`VITS标准模型\*`、`community_models\*`、`models_out\*`：`*_e*_s*.pth` + `*-e*.ckpt`，32 kHz） | ❌ | 需要 **BERT(651 MB) + 自回归 GPT + s1 语义 token + s2 VITS 声码器**，两阶段串行自回归；端上既没内存也没这些算子（`NonZero/GatherND` 只是冰山一角），32 kHz 声码器也不在档位里。这类模型只能在桌面端（`<PROJECT_ROOT>\app`）用 |
| GPT-SoVITS 的 **s2（SoVITS）权重单独拿来** | ❌ | s2 只为「给定语义 token + 参考音」服务，没有 s1 GPT 就没有 token；且是 v2 结构（32 kHz），不是经典 VITS |
| 任何**没有 22.05k 采样率 / 无 `add_blank` 信息**的包 | ⚠️ | 工具的 `--dir` 会读 config 的 `data.sampling_rate/add_blank`；config 与权重不符时用 `vits.loader` 的「以权重为准」逻辑兜底 |
| 端上**任意文本** | ❌ 未做 | 没有 G2P（同 §14.7.1）：端上只会念模型包里带的示范句（`prompts`）；要让别人的模型念任意句子，得在 PC 上用该模型的 cleaner 先算 `ids + dur` 再放进包里（`--dir` 模式已经自动算好一条日/中各一句） |

> 结论口径：**「别人的模型」在端上的可行范围 = 经典 VITS 家族（22.05 kHz）**。
> 这不是我们偷懒，是端上运行时（MindSpore Lite CPU + 静态 shape + 无 G2P）的能力边界。

### 15.6 剩余限制

1. **没有端上 G2P**：模型卡切换后念的是包里的示范句（日/中各一条）。任意文本仍需
   PC 侧先算 ids+dur（或后续接拼音/假名 G2P 后改用 `dur` 头）。
2. **包体积**：四档 mel2wav 全带 ≈ 197 MB zip / 220 MB 解压。短句为主可以
   `--tiers 128,256`（≈124 MB）；也可以只带一档，但超过该档帧数的句子会**直接报错**
   （`该模型最大只有 mel2wav TN…`，不是静默截断）。
3. ~~**导入没有进度条/取消**~~ → **已补（§18.4）**：导入弹窗显示「读取 / 解压 / 校验」三阶段 +
   百分比（解压按 staging 目录实际字节/zip×1.18 估算）+「取消导入」，取消会清空 staging。
4. ~~**没有「删除模型」入口**~~ → **已补（§18.5）**：导入模型卡右上角「删除」，二次确认
   （模型名 + 占用空间），删除 `<filesDir>/models/<id>/` 并刷新；删的是当前选中模型时自动切回内置。
5. **校验只到文件层**：只查 `model.json/text2mel.ms/mel2wav.t*.ms` 是否存在，
   不验证 `.ms` 能否被 MS Lite 加载——坏 `.ms` 会在点「生成语音」时报错（日志有 `loadModel failed`）。
6. **切模型有 ~1.3 s 重新加载**（text2mel 30 MB + 命中档 mel2wav 47 MB），已做 LRU 缓存 2 档。
7. **一次只有一个 mel2wav 档常驻 2 个**（`TIER_CACHE_MAX=2`）；切到第 3 档会挤掉最旧的。

### 15.7 复现命令

```powershell
$py   = '<PROJECT_ROOT>\vits-upgrade\.venv\Scripts\python.exe'
$hdc  = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
$t    = '<DEVICE_SN>'
$dl   = '/storage/media/100/local/files/Docs/Download'

# 1) 打两个包（各约 197 MB，转换 30 s 左右）
& $py tools\make_ondevice_model.py build --model xya --id xya --display "xya · 星野爱"
& $py tools\make_ondevice_model.py build --model Tong --id tong --display "Tong · 导入版"

# 2) 推到设备 Download（hdc file send 有权限；shell 没有）
& $hdc -t $t file send <BUILD_DIR>\out\packs\xya.zip  "$dl/xya.zip"
& $hdc -t $t file send <BUILD_DIR>\out\packs\tong.zip "$dl/tong.zip"

# 3) App 里：模型区「导入模型」→ 浏览 → 下载 → 勾 xya.zip → 完成
& $hdc -t $t shell "aa force-stop com.vitsstudio.ondvice"
& $hdc -t $t shell "aa start -a EntryAbility -b com.vitsstudio.ondvice"

# 4) 验证（列表/切换/合成）
& $hdc -t $t shell "hilog -x -T VitsOnDevice"        # [import] OK / SYNTH OK model=xya
& $hdc -t $t file recv /data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/vits_native.wav xya.wav

# 5) 错误路径
& $py -c "import zipfile;z=zipfile.ZipFile(r'<BUILD_DIR>\out\packs\broken_nojson.zip','w');z.writestr('broken_nojson/text2mel.ms',b'x');z.close()"
& $hdc -t $t file send <BUILD_DIR>\out\packs\broken_nojson.zip "$dl/broken_nojson.zip"
#   → 导入后弹「包里没有 model.json（不是端上模型包）」
```

### 15.8 产物与证据

| 产物 | 路径 |
|---|---|
| 打包工具 | `tools/make_ondevice_model.py`（+ 复用 `tools/export_text2mel_static.py`、`tools/rewrite_pow_to_mul.py`） |
| 模型包 | `<BUILD_DIR>\out\packs\xya.zip`（196.8 MB）、`tong.zip`（196.9 MB） |
| 坏包（测试用） | `out\packs\broken_nojson.zip`、`broken_missing_ms.zip` |
| 导入 UI（picker 三步） | `docs/evidence/imported_01_picker_recent.jpeg`、`02_browse`、`03_download` |
| 导入后列表（2 卡 / 3 卡） | `imported_04_xya_imported.jpeg`、`imported_06_tong_coexist.jpeg`、`imported_11_cold_restart.jpeg` |
| 合成结果截图 | `imported_05_xya_ja_synth.jpeg`（2.82 s）、`imported_10_xya_zh_synth.jpeg`（2.87 s）、`imported_07_tong_imported_synth.jpeg`（2.67 s） |
| 覆盖安装 | `imported_12_tong_overwrite.jpeg` |
| 错误提示 | `imported_08_err_no_model_json.jpeg`、`imported_09_err_missing_files.jpeg` |
| 最终合并构建（含 `g2p` 子任务加的「清空」按钮） | `imported_14_final_merged_build.jpeg` |
| 真机 WAV | `docs/evidence/xya_ja.wav`（2.821 s）、`xya_zh.wav`（2.868 s）、`tong_imported_ja.wav`（2.670 s） |
| WAV 统计 | `docs/evidence/wav_stats.json`（samples/秒/帧/peak/RMS/有声窗占比） |
| 声谱对照（三行） | `docs/evidence/spectro_imported_models.png` |
| hilog | `docs/evidence/hilog_import_evidence.txt`（时间线）、`hilog_import_switch.txt`（最后缓冲区原文） |

WAV 时长按字节核对：`124460 B → (124460-44)/2/22050 = 2.821 s`、
`126508 B → 2.868 s`、`117804 B → 2.670 s`；三段的 20 ms 能量窗口有声占比 58–63%，
峰值 0.166/0.208/0.253（不是静音、没有削波）。
`tong_imported_ja.wav` 的 230 帧 / 2.670 s 与 **§14.2 内置 Tong 的 teacher 值完全一致**
——说明打包工具导出的图和内置那份在数值上等价。

> **共享构建目录**：`<BUILD_DIR>\app` 同时被 `g2p` 子任务（端上 G2P）改动。
> 本节的验收截图分别来自 04:19 那版（纯导入功能）与 04:28 的**合并版**
> （`Index.ets` 里多了 `g2p` 加的「清空」按钮，导入功能不变）。
> `docs/evidence/imported_14_final_merged_build.jpeg` 是合并版真机截图
> （xya 2.82 s）。`NativeVits.synthesize()` 现在的签名是
> `(ctx, ids, dur, speed, lang)` —— 接 G2P 时把 ids/dur 换成文本算出来的即可。

### 15.9 与 §16（端上 G2P）的合流：音素表不一致必须回退到包内句

> 背景：`g2p` 子任务把「文本框 → 端上 G2P → ids+dur」接进了 `doGenerate()`（见 §16）。
> 合流后我发现一个**会静默出错**的问题：端上 G2P 的词表是从 **Tong 的 `cjke_cleaners2`
> （68 符号）** 蒸馏的，它输出的 id 是**那张表的下标**（实测 100 句里最大 id = **67**）。
> 而导入的 `xya` / `hk416` 是 `zh_ja_mixture_cleaners`（**52 符号**），id 52–67 直接越过
> 它们的 embedding 行数——MindSpore Lite 不会报错，只会读越界内存，**产出「听着像语音但内容不对」的音频**。

**修法（最小改动，不动 §16 的任何逻辑）**

| 文件 | 改动 |
|---|---|
| `OnDeviceModel.ets` | `VitsModelInfo` 新增 `symbols: string[]`（从 `model.json.symbols` 解析；内置 Tong 留空但用 `builtin` 标记） |
| `G2p.ets` | 新增 `symbols(): string[]`，暴露 G2P 自己的音素表 |
| `Index.ets` | `prepareSpeech()` 里先 `g2pMatches(m)`：内置模型=true；导入模型要求 `symbols` 与 G2P 表**逐字节相同**才走 G2P，否则回退到 `model.json.prompts`（包内示范句），并 `hilog` + 详情面板写
`[g2p] 跳过：… 音素表 52 符号 ≠ 端上 G2P 的 68 符号`、toast「该模型音素表与端上 G2P 不同，改用包内示范句」，历史记录加 **·包内句** 标记 |

**真机复验（2026-11-26 04:50，同一台 HOP-AL10，App 04:49 构建）**

| 模型 | 音素表 | 说话内容 | 走的路径 | 结果 |
|---|---|---|---|---|
| `xya`（导入） | **52** | 指挥官，今天的天气真不错。 | **包内句**（G2P 跳过） | `SYNTH OK model=xya tokens=137 mel=247 tier=T512 sec=2.868` ← 修复前同句是 `tokens=137 mel=166 sec=1.927`（Tong 表 id 灌进 52 符号模型，越界） |
| `Tong · 导入版` | 68 | 同上 | **G2P** | `G2P lang=zh chars=13 tokens=137` → `mel=166 sec=1.927`（与内置一致） |
| `Tong · 内置` | 68 | 同上 | **G2P** | `G2P lang=zh chars=13 tokens=137` → `mel=166 sec=1.927` |

证据：`docs/evidence/imported_16_xya_g2p_guard.jpeg`（历史里带 `·包内句`）、
`imported_17_tong_imported_g2p.jpeg`、`hilog_g2p_guard.txt`；
扫描日志同时打出每个模型的音素表大小：`[model] xya … symbols=52` /
`tong … symbols=68` / `hk416 … symbols=52`。

**给后来者的规则**：端上 G2P 只对「音素表 = Tong 68 符号」的模型成立。
想让 G2P 念**别人的模型**，要么用该模型的 cleaner 在 PC 侧另导一套 `symbols/dur` 词表
（`tools/g2p_export.py` 那套流程），要么继续用包内示范句 + `--dir` 打包时已经算好的 `dur`。

---

## 16. 任务 5 交付：端上 G2P —— 文本框内容真正决定合成（2026-11-26 04:4x）

> 真机 HOP-AL10 `<DEVICE_SN>`，内置 Tong（68 符号 / `add_blank=true`）。
> 本节所有数字都是 2026-11-26 04:30–04:37 在真机上实测，不是桌面估算。

### 16.1 结果一览

| 指标 | 之前（§14/§15） | 现在（§16） |
|---|---|---|
| 合成内容 | 内置 / 模型包的示范句 | **文本框任意文本** |
| 中文音素一致性（vs 桌面 `chinese_to_ipa`） | — | **0.45%**（25 / 5552 字符，19/50 句有差异） |
| 日语音素一致性（vs 桌面 `japanese_to_ipa2`） | — | **0.76%**（37 / 4899 字符，17/50 句有差异，比较前去掉重音箭头/文节空格/清化 `*`） |
| 端上 ArkTS vs Python 参考实现 | — | **100/100 句逐字符相同**（Node 直接运行同一份 `G2pCore.ets`） |
| 真机 3 连发（不同语言/不同句子） | 示范句 | ja 59 token → 150 帧 / 1.741 s；zh 159 → 200 帧 / 2.322 s；ja 37 → 103 帧 / 1.196 s；全部出声、无崩溃 |
| 真机 mel 帧数 vs 桌面 ONNX（noise_scale_w=0） | — | 真机实际合成了 5 句，**5/5 < 10%**（-1.96%、+2.74%、+1.98%、-0.75%、-8.94%）；离线再评估 7 句候选，2 句短句超（-12.20%、+21.98%，见 §16.5） |
| G2P 词表加载（真机，一次） | — | **475 ms**（jieba 49.8 万键 / 4.5 万词组 / 4.1 万字 / 125 假名项） |
| 端到端耗时（中文 16 字） | — | t2m 147–151 ms + m2w 1.53–1.56 s ≈ 1.8 s（T256） |
| 连续 11 次生成内存 | — | RSS 878→926 MB 锯齿，GC 后回落 899 MB，VmHWM 910 MB；重启后 3 连发 783 MB，无线性增长 |

### 16.2 新增/改动文件

| 文件 | 作用 |
|---|---|
| `app/.../ets/vits/G2pCore.ets` | **纯计算**（无 `@ohos` 依赖）：jieba DAG+DP、pypinyin 字/词组表、bopomofo→IPA、日文假名表、sokuon/hatsuon、add_blank、时长 LUT+回归 |
| `app/.../ets/vits/G2p.ets` | ArkTS 包装：rawfile 读 7 个 JSON、懒加载、`speech(text, lang, speed)` → `{phonemes, ids, dur, tokens, truncated}`；`dur` **不按 speed 预缩放**（图内只乘一次 `length_scale`） |
| `app/.../resources/rawfile/g2p/*.json` | `zh_char`(0.75 MB)、`zh_phrase`(1.89 MB)、`zh_jieba`(6.91 MB)、`ja_kana`、`symbols`(68 + `jieba_total`)、`dur_zh`/`dur_ja` |
| `app/.../ets/pages/Index.ets` | `doGenerate()` 改走 `prepareSpeech()`；语言 chip 不再强行换示范句；新增「清空」按钮、「G2P 自检」（只跑 G2P 不出声）；初始文本框为空 |
| `tools/g2p_export.py` | 导出上面 5 张表（无 BOM；symbols 与 `finetune_speaker.json` 逐字符校验） |
| `tools/g2p_ref.py` | 端上算法的 Python 镜像（逐行可对照），一致性比较的"参考实现" |
| `tools/g2p_consistency.py` | 生成 50+50 语料（`tools/g2p_corpus.json`）并算桌面/参考差异 |
| `tools/g2p_node.mjs` | Node 24 直接运行 `G2pCore.ets`（复制成 `.ts`，不改一行），与 Python 参考逐句对比 |
| `tools/g2p_report.py` | 合并 Node 输出与桌面结果 → `docs/evidence/g2p_consistency.{json,md}` |
| `tools/dur_build.py` | 用 teacher `dp` 在**端上 G2P 产出的 id 序列**上统计时长，拟合"逐音素 LUT + 句级 ridge" |
| `tools/compare_frames.py` | 同一文本：端上时长 → 帧数 vs 桌面 `Tong.text2mel.onnx`（`noise_scale_w=0`）→ 帧数 |
| `tools/make_evidence.py` | WAV 统计 + 三段声谱图（`spectro_g2p.png`） |

### 16.3 中文管线（对齐 `cjke_cleaners2` 的 `[ZH]` 分支）

```
文本 → number_to_chinese（cn2an.an2cn low，ported）
     → 、；：→，→ jieba.lcut（DAG + 最大概率路径，**未移植 finalseg HMM**）
     → 每个词：pypinyin 词组最长匹配 → 字表 → bopomofo（逐项补 ˉ）
     → 词间插入空格（仅含汉字时）
     → latin_to_bopomofo（26 条字母读音）
     → bopomofo_to_ipa（62 条有序替换）
     → i([aoe])→j / u([aoəe])→w / [sɹ]`⁼ʰ?+[→↓↑ ]|$ → ɹ` / s⁼ʰ?+[→↓↑ ]|$ → ɹ
     → cjke 尾部：去尾空格 + 末尾补 '.'
```

要点：

- **数字**：`cn2an` 的 low 模式已 1:1 移植（`2024年10月1日` → `二零二四年十月一日`）；
  多位小数/前导零/负号边界与 `an2cn` 一致（>16 位不崩，原版抛异常）。
- **多音字**：用 pypinyin 的词组表（45,471 条，长匹配 10 字）覆盖 `重庆/银行/行长/音乐` 等，
  单字表 41,497 条兜底；和桌面 `jieba + lazy_pinyin` 的差别只剩分词空格（见 §16.6）。
- **拼音→音素**：直接复用 `text/mandarin.py` 的规则与顺序（bopomofo→IPA 表 + 4 条正则），
  实测 200 句"同一分词下"与桌面**逐字符相同**；差异全部来自"未做 HMM"。
- 未做 HMM 的代价：jieba 对连续单字且不在词表里的串（如"驻点/麾下"这类 OOV）会用
  BMES-HMM 合并；端上按单字切开 → 音素串只多/少一个词间空格。50 句里 25 字符（0.45%）。

### 16.4 日语管线（假名 → IPA，风格对齐 `japanese.py`）

```
假名（片/平）→ 假名表最长匹配（125 项：五十音 + 拗音 + 外来音）
  + っ→Q、ー→前一个元音、ん→N、を→o、は/へ→ 词首 ha/he、非词首 wa/e（"前一个也是助词"→词首）
  → Q+[kg/td/ʧ/s/pb] → k#/t#/s/p#；N+[pbm/tdn/ʧj/kg] → m/n/n^/ŋ
  → _romaji_to_ipa2 的 12 条有序替换（u→ɯ、ʧ→tʃ、j→dʑ、y→j、ni→n^i、hi→çi、f→ɸ、r→ɾ …）
  → cjke 尾部（去尾空格 + 补 '.'）
```

- 假名表里 `し→ʃ i`、`ち→ʧ i`、`じ→j i`，与 `japanese_to_romaji_with_accent` 的
  `sh→ʃ / ch→ʧ` 等价；其余转写由 `_romaji_to_ipa2` 完成。
- **不能读汉字**：遇到 `[\u4e00-\u9fff]` 直接报错「日语模式只支持假名」（不再合成一段只有标点的静音）；
  片假名会先转平假名。
- 与 pyopenjtalk 的差异（50 句归一化后 0.76%）：① 助词 は/へ 在无分词时可能判错；
  ② pyopenjtalk 的清化 `U/I→ɯ*/i*` 是词典级的，端上不做（比较时去掉 `*`）；
  ③ 重音 ↑↓ 与文节空格端上不产生（助词/音高信息丢失）；④ おう/えい 的长音需要写成「ー」，
  写「おう」会读成两个元音。

### 16.5 时长：逐音素 LUT + 句级回归（没有上下文时长模型）

`dur_build.py` 用真模型 `dp(noise_scale=0)` 在 **端上 G2P 实际会产出的 id 序列**上跑 teacher：
中文 150 句 / 日文 53 句训练，52 / 18 句留出。两层：

1. **逐 token 均值表**（blank 按上下文分 4 类：词内 / 句首 / 句尾 / 标点两侧；非 blank 按 id）——音素串的"形状"；
2. **句级 ridge**（特征 = 各 id 计数 + 4 个 blank 类计数 + 截距，λ=10 中文 / 50 日文）预测该句总帧数，
   再把 1 的表按比例缩放到这个总数（每 token 时长保持非负、因子 clamp 0.4–3.0）。

留出集误差（|预测帧-教师帧|/教师帧）：

| 语言 | mean | median | p90 | ≤10% | ≤15% |
|---|---|---|---|---|---|
| 中文 | 9.2% | 7.2% | 20.2% | 71% | — |
| 日文 | 10.6% | 5.7% | 26.8% | 67% | — |

**误差范围**：长句（>150 token）多在 1–3%；**短句（<60 token）最差，可到 20%+**——
因为句首 blank 的教师时长方差很大（1–52 帧），查表只能取均值。
这也是 §16.7 备注里两句离线候选超 10% 的原因；接真·上下文时长头（`Tong.dur_head` 那条路）可消掉。

### 16.6 一致性验收（50 中文 + 50 日语）

语料：`dataset_tong` 随机抽 50+50 句；中文去空格（模拟真实输入），日语用
`pyopenjtalk.g2p(kana=True)` 转成用户会输入的平假名（去空格）。
桌面参考：中文 `chinese_to_ipa`（`cjke_cleaners2` 的 `[ZH]` 分支）、日语 `japanese_to_ipa2`。
端上：`G2pCore.ets`（Node 直接运行；真机同一份文件）。

| 语言 | 句数 | 字符不一致 | 不一致率 | 有差异句数 |
|---|---|---|---|---|
| 中文 | 50 | 25 / 5552 | **0.45%** | 19 |
| 日语 | 50 | 37 / 4899 | **0.76%** | 17 |

- 端上 vs 桌面 Python 参考（同表同算法）：**100/100 句音素串逐字符相同，id 序列也相同**；
  时长和最大差 0.05 token（JSON 保留 1 位小数）。
- 差异样本（完整列表见 `docs/evidence/g2p_consistency.md`）：
  - zh：`驻点`、`麾下`、`南鱼座` 这类 OOV 词，端上多一个词间空格（HMM 未移植）；
  - ja：`は` 作词首（`を始めます`）、`ん` 被文节空格隔开导致的同化差异（归一化后已极少）。
- 日语比较口径：去掉 `↑↓`（重音）、空格（文节）、`*`（清化标记）后再比字符串——
  这些是音位变体/韵律标注，不改变音素序列；未去掉时是 5.3%（几乎全是清化 `*`）。

### 16.7 真机端到端（2026-11-26 04:30–04:37，内置 Tong，T_NATIVE=4 线程）

| # | 语言 | 输入（文本框） | tokens | 真机 mel 帧 | 桌面 ONNX 帧 | 差 | 音频 |
|---|---|---|---|---|---|---|---|
| 1 | ja | これからたんさくにでかけます。 | 59 | 150 | 146 | +2.74% | 1.741 s（76,844 B） |
| 2 | zh | 今天的风有点大，我们早点回去吧。 | 159 | 200 | 204 | -1.96% | 2.322 s（102,444 B） |
| 3 | ja | すこしやすみましょう。 | 37 | 103 | 101 | +1.98% | 1.196 s（52,780 B） |
| 4 | ja | きょうはとてもいいひですね。 | 47 | 133 | 134 | -0.75% | 1.544 s（68,140 B） |
| 5 | zh | 请把窗户关上，外面下雨了。 | 121 | 163 | 179 | -8.94% | 1.892 s（83,500 B） |

> 1–3 是**同一进程、连续不同语言**（04:45:02 / 04:45:29 / 04:45:51），4–5 是上一版
> （04:32，G2P 逻辑未变，只多了日语汉字拦截）。**5 句全部 <10%**。
> 另有 2 句离线候选没上真机（短句误差大，如实记录）：`系统已经启动，请稍等片刻。`
> 127 token → 预测 171 vs ONNX 195（-12.20%）；`おかえりなさい、こまんだー。`
> 43 token → 预测 133 vs ONNX 109（+21.98%）。
- 真机 mel 帧与离线 `dur_sum` 逐句对齐（200 vs 200.3、163 vs 163.7、150 vs 150.8、103 vs 103.6），
  说明端上时长表与 Python 参考是同一份；WAV 字节按 `(bytes-44)/2/22050` 与 hilog 秒数完全一致。
- 关键 hilog：

```
04:45:02 G2P lang=ja chars=15 tokens=59 trunc=false phonemes=koɾekaɾataNsakɯn^idekakemasɯ.
04:45:04 SYNTH OK tokens=59 mel=150 tier=T256 samples=38400 sec=1.741 t2m=151ms m2w=1499ms RTF=0.947
04:45:29 G2P lang=zh chars=16 tokens=159 trunc=false phonemes=tʃ⁼in→tʰjɛn→ t⁼ə fəŋ→ joʊ↓↑t⁼jɛn↓↑ t⁼a↓, wo↓↑mən ts⁼ɑʊ↓↑t⁼jɛn↓↑ xweɪ↑tʃʰɥ↓ p⁼a.
04:45:31 SYNTH OK tokens=159 mel=200 tier=T256 samples=51200 sec=2.322 t2m=143ms m2w=1484ms RTF=0.701
04:45:51 G2P lang=ja chars=11 tokens=37 trunc=false phonemes=sɯkoʃijasɯmimaʃoɯ.
04:45:53 SYNTH OK tokens=37 mel=103 tier=T128 samples=26368 sec=1.196 t2m=136ms m2w=732ms RTF=0.726
```

- 端上「G2P 自检」（不推理）也能复现同一串：`G2PST lang=zh tokens=159 frames=200.3 phonemes=…`。
- **语速联动（本次修掉的 bug）**：`dur` 一开始被 ArkTS 按 `1/speed` 预缩放了一次、
  图里又乘了一次 `length_scale`，导致滑块是「平方」效果。已改为 `G2p.speech()` 输出**未缩放**
  的 dur，`length_scale` 只由 text2mel 图乘一次。真机复测：同一句 speed=1.00 → 150 帧；
  speed=1.20（length_scale=0.833）→ **125 帧**（150.8/1.2=125.7），符合线性。
- 截图：输入是中文/日语任意句子（不是预设句）、语言 chip 正确、生成后「渲染/音频/22050 Hz」、
  历史三条分别是日语/中文/日语的不同句子。
- 记忆：连续 11 次生成 RSS 878→926 MB 锯齿（GC 后 899 MB），VmHWM 910 MB，无崩溃；
  重启后 3 连发 783 MB。每次生成约 4–7 MB 临时 Float32Array（m_p/logs_p/mask/z/audio），GC 会回收。
- **合流保护（import 子任务补，见 §15.9）**：G2P 的 id 是 Tong 68 符号表的下标，导入模型若是别的表
  （xya/hk416 = 52 符号）会读越界 embedding 而且 MS Lite 不报错。现在 `prepareSpeech()` 先过
  `g2pMatches(m)`（内置直接 true；导入模型要求 `model.json.symbols` 与 G2P 表逐字节相同），
  不匹配就回退包内示范句 + toast/hilog。实测：内置 Tong / 导入版 Tong 走 G2P
  （`model=tong tokens=137 mel=166`），xya 回退（`mel=247 / 2.868 s`，历史带 `·包内句`）。

### 16.8 证据文件

| 证据 | 路径 |
|---|---|
| 一致性报告（JSON + Markdown + 差异样本） | `docs/evidence/g2p_consistency.json`、`g2p_consistency.md` |
| 50+50 语料（桌面参考 + 端上 id） | `tools/g2p_corpus.json` |
| 端上 ArkTS（Node 同源运行）输出 | `tools/g2p_arkts_out.json` |
| 真机 3 连发截图（历史三条不同句子） | `docs/evidence/g2p_history3.jpeg` |
| 生成后截图（中文输入 + 播放卡 + 历史） | `docs/evidence/g2p_zh_generated.jpeg` |
| 日语生成后截图 | `docs/evidence/g2p_ja_generated.jpeg` |
| WAV 统计（采样/秒/帧/peak/RMS） | `docs/evidence/g2p_wav_stats.json` |
| 三段声谱图（标签含帧数对比） | `docs/evidence/spectro_g2p.png` |
| 真机 WAV | `docs/evidence/g2p_ja2.wav`（1.741 s）、`g2p_zh1_final.wav`（2.322 s）、`g2p_ja3.wav`（1.196 s）、`g2p_zh2.wav`（1.892 s） |
| hilog 关键行 / 全文 | `docs/evidence/hilog_g2p_keylines.txt`、`hilog_g2p_final.txt`、`hilog_vits_runs.txt`（3 连发逐次抓取） |
| 帧数对比（桌面 ONNX） | `models/g2p/frame_compare.json`（构建侧） |

### 16.9 复现命令

```powershell
$py  = '<PROJECT_ROOT>\vits-upgrade\.venv\Scripts\python.exe'
$bld = '<BUILD_DIR>'
$env:PYTHONIOENCODING='utf-8'

# 1) 导出 5 张表（zh_char/zh_phrase/zh_jieba/ja_kana/symbols）到 rawfile + models/g2p
& $py $bld\tools\g2p_export.py
# 2) 用 teacher dp 拟合时长（缓存 models/g2p/dur_dev_records_*.json，重跑很快）
& $py $bld\tools\dur_build.py
# 3) 50+50 语料 + 桌面参考
& $py $bld\tools\g2p_consistency.py
# 4) 端上 ArkTS（同一份 .ets）在 Node 跑
$d = "$bld\tmp\g2pnode"; New-Item -ItemType Directory -Force $d | Out-Null
Copy-Item "$bld\app\entry\src\main\ets\vits\G2pCore.ets" "$d\G2pCore.ts" -Force
Copy-Item "$bld\tools\g2p_node.mjs" "$d\g2p_node.mjs" -Force
Set-Content "$d\package.json" '{"type":"module"}' -Encoding ascii
& node "$d\g2p_node.mjs" "$bld\tools\g2p_corpus.json" `
    "$bld\app\entry\src\main\resources\rawfile\g2p" "$bld\tools\g2p_arkts_out.json"
# 5) 报告 + 帧数对比 + 声谱
& $py $bld\tools\g2p_report.py
& $py $bld\tools\compare_frames.py
& '<USER>\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe' $bld\tools\make_evidence.py
# 6) 构建/装机（先清 intermediates\res）
Remove-Item -Recurse -Force $bld\app\entry\build\default\intermediates\res
$env:DEVECO_SDK_HOME='C:\Program Files\Huawei\DevEco Studio\sdk'
$env:PATH='C:\Program Files\Huawei\DevEco Studio\tools\node;'+$env:PATH
Set-Location $bld\app
& 'C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat' --mode module `
    -p product=default -p buildMode=debug assembleHap --no-daemon
```

真机输入用 `uitest`：

```powershell
$hdc = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
& $hdc -t <DEVICE_SN> shell "uitest uiInput click 1050 1036"     # 清空
& $hdc -t <DEVICE_SN> shell "uitest uiInput click 600 830"       # 聚焦输入框
& $hdc -t <DEVICE_SN> shell "uitest uiInput text '今天的风有点大，我们早点回去吧。'"
& $hdc -t <DEVICE_SN> shell "uitest uiInput keyEvent Back"       # 收起键盘
& $hdc -t <DEVICE_SN> shell "uitest uiInput click 632 1297"      # 生成语音
& $hdc -t <DEVICE_SN> file recv /data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/vits_native.wav out.wav
```

> 坑：输入框聚焦后软键盘会盖住按钮，先 `keyEvent Back` 收键盘再点「生成语音」；
> 语言 chip 在文本框非空时不会覆盖用户输入（只在空/未改过示范句时填默认句）。

### 16.10 剩余限制

1. ~~**日语只支持假名**~~ → **§17 已解决**：汉字走端上词典（38.2 万词条 + 4419 单字，
   最长匹配 + 汉字锚点纠错）→ 假名 → 本节的假名管线；50 句与桌面音素差异 1.53%。
   仍然保留：助词 は/へ 的位置启发式；词表外字符（非常用汉字/全角字母）跳过而不报错。
2. **日语韵律标注缺失**：训练输入里的 ↑↓ 重音与文节空格端上不产生；模型仍能合成，但语调是"平的"。
3. **中文未移植 finalseg HMM**：OOV 连续单字会被多插一个空格（0.45% 字符差异），不影响可懂度。
4. **时长短句误差大**（§16.5）：<60 token 的句子可能超 10%（离线候选实测 -12.2% / +22.0%，
   真机 5 句里最短 37 token 是 +1.98%；更短且无停顿的句子风险最高）；
   长句通常 <5%。要彻底解决得接上下文时长头（`Tong.dur_head`/蒸馏 `Conv1d` 头）。
5. **文本上限**：`text2mel` 固定 `T=512`，`ids > 511` 会截断到 510（`trunc=true` 有日志）；
   UI 的 500 字上限对中文约 250 token、对日语约 500 token，长文需要分段（未做）。
6. **符号表绑定 Tong**：G2P 的 id 按 Tong 的 68 符号表算；导入模型若符号表不同（如 xya/hk416 的
   52 符号），会读越界 embedding 且 **MindSpore Lite 不报错**（出「像语音但内容不对」的音频）。
   已加合流保护（§15.9）：`prepareSpeech()` 里的 `g2pMatches(m)` 只对 68 符号逐字节相同的模型启用 G2P，
   否则自动回退包内示范句并 toast/hilog 提示；内置 Tong 和导入版 Tong（68 符号）照旧走 G2P。
  合流后的最终 HAP（04:49）上复验：内置 Tong 同一句仍是 `G2P lang=zh tokens=159 mel=200 sec=2.322`，
  `hilog_g2p_guard_build.txt`。
   要让 xya/hk416 也用 G2P，得给它们单独导 symbols + 词表（未做）。
7. **英语 chip** 仍无 G2P/模型，保持原样（无示范句时提示）。


---

## 17. 任务 6 交付：端上日语汉字 G2P（2026-11-26 05:1x）

> 一句话：**文本框输入含汉字的日语句（如「今日はとてもいい天気ですね」）→ 端上 ArkTS
> 词典最长匹配转假名 → 音素 → 合成；50 句与桌面 `japanese_to_ipa2` 音素差异 1.53%。**
> 纯端上、无网络、无服务；只动 `G2p.ets` / `G2pCore.ets` / `rawfile/g2p/**` / `tools/g2p_*` / 文档。

### 17.1 结果一览

| 验收项 | 结果 | 说明 |
|---|---|---|
| 词典体积 | **12.33 MB**（≤15 MB） | `ja_kanji.json` 12.25 MB（382,407 词条）+ `ja_kanji_solo.json` 0.07 MB（4,419 单字） |
| 常用汉字覆盖 | **2136 / 2136**（Jōyō 100%） | 另含词典单字 4,419 个；Jōyō 里 173 个词典无单字条目的用 pyopenjtalk 补 |
| 200 字读音正确率 | **195 / 200 = 97.5%**（≥95%） | 剩下 5 个全是桌面 `hi→çi` 韵律伪差异（读音本身 200/200 与桌面一致；错误样本见报告） |
| 50 句一致性（vs 桌面） | **67 / 4384 字符 = 1.53%**（<3%） | 22/50 句有 1–7 字符差异，差异样本见报告 |
| 端上 ArkTS vs Python 参考 | **50/50 句逐字符相同，id 序列也相同** | Node 24 直接跑同一份 `G2pCore.ets` |
| 假名序列（归一化 は/へ、长音、片假名） | 19 / 2407 = **0.79%** | 与 §16 同口径的补充指标 |
| 加载/内存（真机） | 基础表 475 ms（§16）+ **日文汉字 723–749 ms**（懒加载，1.52–1.58×）；PSS **167,283 → 244,199 kB = 1.46×** | 均 ≤ 现有词表 2 倍；汉字表只在首次日语请求时加载，同进程只加载一次 |
| 真机端到端 3 句 | ✅ **3/3 出声**，mel 148/188/179 vs 桌面 149/185/176（-0.67% / +1.62% / +1.70%） | 全 T256，1.718 / 2.183 / 2.078 s，无崩溃（ui2 构建 17:14 HAP 246 MB） |
| 修改边界 | 只改 G2p*.ets / rawfile/g2p / tools/g2p_* / docs | **未改** `Index.ets`、`OnDeviceModel.ets`、`NativeVits.ets` |

### 17.2 新增/改动文件

| 文件 | 作用 |
|---|---|
| `app/.../ets/vits/G2pCore.ets` | 纯计算：`jaKanjiToKana()`（最长匹配 + 汉字锚点纠错）、`soloKanjiReading()`、`applyJaKanji()`；`jaRomaji()` 新增词典读音标记（标记内 は/へ 按字面读） |
| `app/.../ets/vits/G2p.ets` | 懒加载 `ja_kanji.json`/`ja_kanji_solo.json`（首次 `lang=ja`），日志 `[g2p] ja_kanji loaded in Xms`；接口签名不变 |
| `app/.../resources/rawfile/g2p/ja_kanji.json` | 词/汉字 → 平假名读音（12.25 MB） |
| `app/.../resources/rawfile/g2p/ja_kanji_solo.json` | 单字 → 首选读音（整句只有一个汉字时用，0.07 MB） |
| `tools/g2p_kanji_build.py` | 从 pyopenjtalk 的 `sys.dic`（naist-jdic，103 MB）解析 trie/token/feature，生成上面两张表；`--check` 只统计不落盘 |
| `tools/g2p_joyo.txt` | 常用汉字表 2136 字（源自 kanjidic2 的 grade 1–8；构建时检查覆盖） |
| `tools/g2p_kanji_eval.py` | 验收：50 句语料 + 200 字抽样 + 桌面参考 → `docs/evidence/g2p_kanji_report.{json,md}` |
| `tools/g2p_kanji_node.mjs` | Node 24 跑同一份 `G2pCore.ets`（含汉字表），产物 `tools/g2p_kanji_arkts_out.json` |
| `tools/g2p_ref.py` | Python 镜像同步：`ja_kanji_to_kana` / `solo_kanji_reading` / `ja_kanji_solo` 表，逐行可对照 ArkTS |
| 证据 | `docs/evidence/g2p_kanji_report.json`、`g2p_kanji_report.md`；`models/g2p/ja_kanji_meta.json`（构建元信息）；`models/g2p/kanji_device_plan.json`（真机 3 句预期） |

> `buildTables()` 的 7 参数签名**保持不变**（旧 `g2p_node.mjs` 仍可跑 kana/中文）；
> 汉字表用独立的 `applyJaKanji(tables, kanjiJson, soloJson)` 附加，所以旧调用不传也不会崩。

### 17.3 词典来源与构建（为什么不下载 JMdict）

直接用**桌面 cleaner 自己用的那本词典**（pyopenjtalk 内置的 naist-jdic/open_jtalk `sys.dic`，
103 MB 二进制），而不是再下载 JMdict 另做一套读音——这样读音天然与 `japanese_to_ipa2` 同源。

`sys.dic` = MeCab 0.996 二进制格式（脚本里先 `magic ^ 0xef718f77 == filesize` 校验）：

```
72 B 头 | darts trie（8 B unit：i32 base, u32 check）| token 数组（16 B）| feature CSV 池
trie 遍历：p = state + byte + 1，check[p] == state 为子边；终结点 value = -base-1，
           token_start = value >> 8，token_count = value & 0xff
feature  = naist-jdic 12 段：pos,pos1,pos2,pos3,ctype,cform,orig,read,pron,accent,chain,…
取 pron（第 9 段）：长音已是 ー、助词已是 ワ/エ，正好喂给现有假名管线
```

选词规则（`tools/g2p_kanji_build.py`）：

1. 只保留**含汉字**、长度 ≤8 的 surface（假名输入本来就不需要表）；
2. 多字词：词成本 `wcost ≤ 10000`（频率代理，越低越常用）；同 surface 多读音取**成本最低**的
   （= 最高频读音，第 3 条约束）；
3. 单字：词典里所有单字条目都保留（成本无关），作为**单字兜底**；
4. 常用汉字（`g2p_joyo.txt`）里词典没有条目的 173 字，用 pyopenjtalk 对这个字单独输入时的读音补齐
   （走它的 Unihan 兜底）→ 覆盖 2136/2136；
5. `ja_kanji_solo.json` 额外存一份「整句只有一个汉字时」的首选读音（= 桌面 `japanese_to_ipa2(字)`
   的读音），因为孤立单字和句中回退的合理读法不同（见 17.5）。

> 许可：读音数据派生自 pyopenjtalk 附带的 **naist-jdic（BSD-3）**/ open_jtalk；只分发派生出的
> 「词→假名」表，不分发原词典。`g2p_joyo.txt` 的 grade 信息来自 kanjidic2（EDRDG，CC BY-SA）。
> 构建脚本只依赖桌面 venv 里的 `pyopenjtalk`，端上不新增任何依赖。

### 17.4 分词：最长匹配 + 汉字锚点纠错（KALM）

`G2pCore.jaKanjiToKana()`：从每个位置向前试最长词（≤8），命中就替换成「标记+读音+标记」；
没命中就原样输出（假名保留，未登录汉字由后续 `jaRomaji` 跳过，**不报错**）。
满足约束「最长匹配（人名/复合词优先）+ 单字兜底」。

日语词典里有一堆**跨词边界的假词条**，纯最长匹配会被它们骗：
`さい少`（「ください」+「少」）、`な種`（「な」+「種族」）、`お気`（「お」+「気遣い」）。
所以加了一条「**汉字锚点**」规则：如果最长匹配从假名开头，而窗口内更靠后的汉字能匹配到
**伸得更远**的词，就放弃这个假名开头的匹配，从汉字重新匹配。

```
傲慢な種族ですね  纯最长匹配: 傲慢 | な種(なたね) | 族(ぞく)   ← 错
                  KALM:     傲慢 | な | 種族(しゅぞく)          ← 对
お気遣いありがとう  纯最长匹配: お気(おき) | 遣い(つかい)        ← 错
                  KALM:     お | 気遣い(きずかい)               ← 对
お金がありません    两种都是 お金(おかね)                        ← 词表里带假名开头的词没丢
```

实测：72 句全量，纯最长匹配 1.63% → 汉字锚点 **1.44%**；50 句验收集（seed 抽样）1.53%（见 17.6）。

### 17.5 多读音与单字

- 一个 surface 多个读音 → 取 `wcost` 最低（高频优先）；无法判定也不报错，直接给首选读音。
- **句中单字兜底**用词典最高频读音：`間(あいだ)`、`者(しゃ)`、`戦(せん)` 这些在句子里是对的
  （拿 pyopenjtalk 的「孤立单字」读音反而会读成 ま/もの/いくさ）。
- **整句只有一个汉字**（标点忽略）时用 `ja_kanji_solo.json` 里的「孤立首选读音」，即桌面
  `japanese_to_ipa2(字)` 的读音（如 金→きん、値→あたい、間→ま）——这是验收 200 字的口径。
- 词典外汉字：整字跳过（不崩、不报错），整句都没音素时 UI 才提示（Index.ets 的自适应探测已覆盖）。

### 17.6 一致性验收（`docs/evidence/g2p_kanji_report.md`）

语料：`dataset_tong` 日文转写，保留汉字、去空格（模拟用户输入），seed 20261126 抽 50 句；
桌面参考 `text/japanese.py:japanese_to_ipa2`；比较口径同 §16（去掉 `↑↓`、文节空格、清化 `*`）。

| 指标 | 值 |
|---|---|
| 字符不一致 | **67 / 4384 = 1.53%**（22/50 句有差异；72 句全量 1.44%） |
| ArkTS vs Python 参考 | **50/50 句音素串逐字符相同，id 序列也相同** |
| 假名序列（归一化 は/へ、长音、片假名） | 19 / 2407 = 0.79% |
| 200 常用字（Jōyō 抽样） | **195/200 = 97.5%**；ArkTS vs Python 参考 200/200；读音本身 200/200 与桌面一致 |
| 独立校验（kanjidic2 音训读集合） | 180/200 = 90%（未过的多是长音/送假名归一化误差与姓名读音，如 績→いさお） |

剩余 1.53% 的构成（都是已知的「端上没有韵律/文节信息」）：

1. **ん 的同化跨文节**：`突然|消えない` 桌面 `N`、端上 `ŋ`（我们不知道文节边界）；
2. **假名部分的 おう/えい 长音**：输入本身的 `ありがとう`（假名）读成 `toɯ`，桌面是 `too`
   （§16.4 已知；汉字词走词典读音带 `ー`，不受影响）；
3. **桌面 `hi→çi` 的韵律伪差异**：桌面在 `h` 和 `i` 之间插了重音箭头，`('hi','çi')` 正则没命中；
   端上产生 `çi`（例：非/人/荷/陽 这 5 个字）；
4. 少量同形异读：`驚いた` 被词表选成 きょーい（词典里 `驚い` 有名词/动词两个条目，取最低成本是名词）。

### 17.7 加载与内存（真机已测）

- 汉字表**懒加载**：`G2p.load()` 仍只读原来 7 张表（真机 475 ms），首次 `lang='ja'` 时才读
  `ja_kanji.json` + `ja_kanji_solo.json` 并 `applyJaKanji()`；日志 `[g2p] ja_kanji loaded in Xms`。
- **真机加载**（ui2 17:14 构建，HAP 246 MB，`<DEVICE_SN>`）：
  `[g2p] ja_kanji loaded in 749ms`（3 连发那次）/ `723ms`（内存采样那次）；
  723–749 / 475 = **1.52–1.58×**，在「≤ 现有词表 2 倍」内；同进程只加载一次。
- **真机内存**（`hidumper --mem <pid>` 的 `Total Pss`，同进程冷启前后）：
  - P0（冷启就绪、未做任何日语请求，GC 稳定后）：**167,283 kB**（VmRSS 243,956 / VmHWM 329,740）
  - P1（点一次「G2P 自检」触发 `ja_kanji loaded` 后）：**244,199 kB**（VmRSS 324,812 / VmHWM 384,880）
  - **P1/P0 = 1.46×（PSS）/ 1.33×（VmRSS），绝对增量 +76,916 kB ≈ 75 MB**（382,407 词条 +
    4,419 单字 + 字符串），**≤ 2×**。
  - 口径备注：boot 刚完成瞬间 P0 曾采到 229,705 kB（ArkTS heap 未回收），滚一下界面后 GC 回落到
    167,283 kB；用 229,705 作 P0 则倍率 1.06×。**1.46× 是更保守的字典增量口径**，两种都 < 2×。
  - 采样时 `dumpsys meminfo` 在这台机不可用（`/proc/*/smaps_rollup` 也读不到），所以用 hidumper。
- Node 24 同源实测（对照）：基础表 263–270 ms、汉字表 300–309 ms；heap 63.3 → 107.9 MB（1.70×），
  RSS 123.1 → 187.1 MB（1.52×）。
- `jaKanjiMax` 在加载时用 `Object.keys` 扫一遍（结果 8），不保留 keys 数组。

### 17.8 真机端到端（✅ 2026-11-26 17:15，HOP-AL10 `<DEVICE_SN>`）

> 构建：ui2 用 17:12:36 的 `G2p.ets` 同步到 `<BUILD_DIR>` 后打的 HAP
> （246 MB / 234.7 MiB，17:14:18，含两个新 rawfile）。3 句均非包内示范句，同进程连续合成，
> 内置 Tong + mel2wav T256 档。

| # | 输入 | tokens | 端上 mel | 桌面帧 | 差 | tier | sec | WAV 字节 |
|---|---|---|---|---|---|---|---|---|
| 1 | 今日はとてもいい天気ですね | 53 | **148** | 149 | **-0.67%** | T256 | 1.718 | 75,820 |
| 2 | この漢字の読み方を教えてください | 73 | **188** | 185 | **+1.62%** | T256 | 2.183 | 96,300 |
| 3 | 週末は家族と買い物に行きます | 73 | **179** | 176 | **+1.70%** | T256 | 2.078 | 91,692 |

三句全部出声、无崩溃；WAV 秒数按 `(bytes-44)/2/22050` 与 hilog 一致
（75,820 B → 1.718 s；96,300 B → 2.183 s；91,692 B → 2.078 s）。帧数偏差 3/3 < 2%（< 10% 要求）。

关键 hilog（同进程，三句）：

```
17:15:03.256 [g2p] ja_kanji loaded in 749ms: words=382407 solo=4419 maxlen=8
17:15:03.257 G2P lang=ja chars=13 tokens=53 trunc=false phonemes=kjoowatotemoiiteŋkidesɯne.
17:15:05.446 SYNTH OK model=Tong tokens=53  mel=148 tier=T256 samples=37888 sec=1.718 t2m=138ms m2w=1752ms RTF=1.100
17:15:21.019 G2P lang=ja chars=16 tokens=73 trunc=false phonemes=konokan^dʑinojomikataooʃietekɯdasai.
17:15:22.811 SYNTH OK model=Tong tokens=73  mel=188 tier=T256 samples=48128 sec=2.183 t2m=142ms m2w=1580ms RTF=0.789
17:15:38.514 G2P lang=ja chars=14 tokens=73 trunc=false phonemes=ʃɯɯmatsɯwakazokɯtokaimonon^iikimasɯ.
17:15:40.285 SYNTH OK model=Tong tokens=73  mel=179 tier=T256 samples=45824 sec=2.078 t2m=142ms m2w=1561ms RTF=0.819
```

证据：

| 证据 | 路径 |
|---|---|
| 真机 WAV（3 句） | `docs/evidence/ui2/device_kanji1.wav`、`device_kanji2.wav`、`device_kanji3.wav` |
| 真机端到端报告（结果 + hilog + WAV 核对） | `docs/evidence/g2p_kanji_device.md` |
| 真机截图（第三句完成：播放卡「渲染 1.70s · 音频 2.08s · 22050 Hz」+ 历史三条日语） | `docs/evidence/ui2/device_01_kanji_done.jpeg` |
| 构建 HAP | `<BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap`（246 MB，17:14:18） |
| 3 句预期 / 实测（桌面 ONNX + 真机数据） | `models/g2p/kanji_device_plan.json`、`models/g2p/kanji_device_result.json` |

> 合流验证：**同一文本在旧构建（未合入汉字表）上会命中「日语模式读不了汉字」的提示**；
> 新构建上自适应探测（`g2p.phonemes('漢字','ja')` 非空）自动翻转成可用，
> 三句都是汉字输入且直接走 G2P，没有再报错。Index.ets 无需改动。

### 17.9 如何扩表 / 局限

**扩表（改词频阈值）**：`tools/g2p_kanji_build.py` 顶部 `MAX_WCOST = 10000`、`MAX_LEN = 8`。
调大 `MAX_WCOST` 覆盖更多低频词/人名（体积随之涨，12.25 MB → 15 MB 上限还有 ~2.7 MB 余量），
然后：

```powershell
$py = '<PROJECT_ROOT>\vits-upgrade\.venv\Scripts\python.exe'
& $py <PROJECT_ROOT>\harmony-ondevice\tools\g2p_kanji_build.py   # 生成并复制到两份 app + models/g2p
```

**加词（人名/专有名词优先）**：在 `ja_kanji.json` 里加 `"表面":"よみ"` 即可（脚本会覆盖，建议改脚本
或另加一张用户表）；同 surface 只能有一个读音，人名优先就把其它词条删掉/降成本。

**换来源（JMdict/UniDic）**：`best_readings()` 只依赖「surface + 最低成本 + pron」，换成 JMdict 导出
的 `(word, reading, freq)` 表即可，KALM 和端上代码不用动。

**局限**（都是「没有韵律/文节模型」的必然结果，不是 bug）：

1. 仍不产生 `↑↓` 重音与文节空格（模型语调平，同 §16.4）；
2. 词表外汉字会被跳过（不报错），全角字母/数字仍不支持拼读；
3. 同形异读（驚い きょーい / 一日 ひとイチ）只在部分上下文正确；`面白い` 这类词在表里就正常；
4. 单字兜底读音是词频最优，不是上下文最优（真正的上下文读音要接 pyopenjtalk 的重音/文节模型，
   端上不现实）。

### 17.10 复现命令

```powershell
$py = '<PROJECT_ROOT>\vits-upgrade\.venv\Scripts\python.exe'
$node = 'C:\Program Files\Huawei\DevEco Studio\tools\node\node.exe'

# 1) 构建词典（读 pyopenjtalk 的 sys.dic；写到两份 app 的 rawfile + models/g2p）
& $py <PROJECT_ROOT>\harmony-ondevice\tools\g2p_kanji_build.py

# 2) 50 句 + 200 字语料与 Python 参考
& $py <BUILD_DIR>\tools\g2p_kanji_eval.py corpus

# 3) 同一份 G2pCore.ets 在 Node 上跑（复制成 .ts，不改一行）
$d = '<BUILD_DIR>\tmp\g2pkanji'; New-Item -ItemType Directory -Force $d | Out-Null
Copy-Item <BUILD_DIR>\app\entry\src\main\ets\vits\G2pCore.ets "$d\G2pCore.ts" -Force
Copy-Item <BUILD_DIR>\tools\g2p_kanji_node.mjs "$d\g2p_kanji_node.mjs" -Force
Set-Content "$d\package.json" '{"type":"module"}' -Encoding ascii
& $node "$d\g2p_kanji_node.mjs" `
    <BUILD_DIR>\app\entry\src\main\resources\rawfile\g2p `
    <BUILD_DIR>\tools\g2p_kanji_corpus.json `
    <BUILD_DIR>\tools\g2p_kanji_arkts_out.json

# 4) 报告（docs/evidence/g2p_kanji_report.{json,md}）
& $py <BUILD_DIR>\tools\g2p_kanji_eval.py report
```

> 构建/装机仍按 §2；**改动只涉及 G2p.ets / G2pCore.ets / rawfile/g2p 两个新 JSON**，
> Index.ets 里的日语汉字拦截已经是自适应探测（`g2p.phonemes('漢字','ja')` 非空即通过），无需接线。

---

## 18. 任务 7 交付：UI 对齐桌面端 + 删除已导入模型 + 导入进度/取消（2026-11-26 17:3x）

> 真机 HOP-AL10 `<DEVICE_SN>`（API 26 / arm64）+ 模拟器 `Pura X Max`（x86_64 / API 26），
> **同一份 HAP**：`entry-default-signed.hap` 246 MB / 234.7 MiB，17:14:18（含 §17 的 `ja_kanji.json`）。
> 一句话：端上界面按桌面 `app/web/{style.css,index.html,app.js}` 的产品级 UI 逐条复刻
> （同一套深色令牌、卡片化模型区、输入区、播放卡、历史），补上**删除已导入模型**与
> **导入三阶段进度 + 取消**；`RESULT=OK` / `t2mel_ms` 这类工程术语全部折叠进「详情」。

### 18.1 结果一览

| 事项 | 状态 | 证据 |
|---|---|---|
| 深色令牌（bg/panel/panel2/line/text/muted/accent 渐变/ok/danger）与桌面一致 | ✅ 两端 | §18.3、截图 `device_00_main.jpeg`、`emulator_23_cold_start.jpeg` |
| 模型卡：名字 / 来源(内置·导入) / 语言 / 符号数 / 就绪·缺文件；选中 accent 描边 + 外发光 | ✅ 两端 | `device_05_xya_selected.jpeg`（xya 卡「导入 / 52 符号 / 就绪」+ 210 MB） |
| 未就绪卡置灰 + 点出原因 | ✅ 模拟器 | `emulator_29_noprompt_imported.jpeg`、`emulator_30_notready_dialog.jpeg` |
| 输入区：多行 + `n/500`（超限红字禁用）+ 语言 chips（跟随模型可手选）+ 语速 0.6–1.6 两位小数 | ✅ 两端 | `device_18_setup.jpeg`（中文 chip + 1.00 + 13/500）、`emulator_43_over_limit.jpeg`（540/500 红字 + 按钮置灰） |
| 主按钮渐变「生成语音」/ 忙碌「生成中…」+ 顶部状态点变黄 + 禁点 | ✅ 两端 | `emulator_24_generating.jpeg`、`emulator_04_busy.jpeg` |
| 播放卡：`渲染 x.xxs · 音频 x.xxs · 22050 Hz` + 播放/暂停 + 保存 WAV | ✅ 两端 | `device_19_done.jpeg`、`device_20/21` 保存流程 |
| 历史最近 8 条（模型 + 文本前 40 字 + 时间 + 语言），点击回填；空态文案 | ✅ 两端 | `device_23_history5.jpeg`（6/8）、`emulator_27_history_refill.jpeg` |
| Toast 统一（成功/失败两种配色，2.6 s 自动收） | ✅ 两端 | `emulator_37_kanji_guard.jpeg`（红）、`emulator_16_deleted.jpeg`（普通） |
| 删除已导入模型（二次确认 → 删目录 → 刷新 → 自动切回内置） | ✅ 两端 | `device_04_delete_confirm.jpeg`、`device_07_after_delete_synth.jpeg` |
| 内置模型不可删（不显示删除入口 + 代码兜底抛错） | ✅ 两端 | 内置卡无「删除」；`deleteModel()` 首行 `if (m.builtin) throw` |
| 导入进度三阶段 + 取消 | ✅ 两端 | `dimport_04.jpeg`（真机 73%）`burst_04.jpeg`（模拟器 54%） |
| 导入完成自动选中新模型；未就绪包不抢选中并 toast 原因 | ✅ 两端 | `emulator_32_reimport_unready.jpeg`、hilog §G4 |
| 冷启恢复上次选中的（**可用**）模型 | ✅ 两端 | `emulator_23_cold_start.jpeg`、`device_11_scroll_detail.jpeg` |
| 连续操作不崩（真机 5 连发 + 导入/删除/保存/G2P 自检同一 PID） | ✅ 真机 | §18.6，PID 35404 全程不变 |

### 18.2 改动文件（只动这两份 + 新增证据目录）

| 文件 | 改动 |
|---|---|
| `app/entry/src/main/ets/pages/Index.ets` | **整体重写**（877 → 1672 行）：桌面级布局/组件、Toast/信息/删除确认/导入进度四个自绘弹层、历史对象化、播放/暂停与保存 WAV、`ui_state.json` 冷启恢复、`jaKanjiReady()` 自适应探测、未就绪/无示例句处理 |
| `app/entry/src/main/ets/vits/OnDeviceModel.ets` | 576 → 756 行：新增 `ImportTask`/`ImportProgress`/`IMPORT_CANCELLED`/`DeleteResult`/`formatBytes()`/`deleteModel()`；`importModelZip(ctx, uri, task?)` 支持三阶段回调与取消（拷贝分块、解压轮询 staging 字节、校验/写入阶段），失败与取消都清理 staging |
| `docs/evidence/ui2/**` | 新增：两端截图 40+ 张、4 个真机 WAV、`hilog_ui2_quotes.txt` |
| **未改** | `G2p.ets` / `G2pCore.ets` / `rawfile/g2p/**`（§17 的 kanji 工作，只做了「工作区 17:12:36 版本 → `<BUILD_DIR>`」的同步）、`NativeVits.ets`、`cpp/**`、`hvigor` 配置 |

同步状态（2026-11-26 17:25 核对，两份 SHA256 完全相同）：

```
Index.ets        1672 行  7E917A303D9E
OnDeviceModel.ets 756 行  A0BD75E1650F
G2p.ets           185 行  FA2595112364
G2pCore.ets      1049 行  1EB9489D26A0
NativeVits.ets    655 行  6F3C1FAD2CDC
```

### 18.3 UI 规范（端上 ↔ 桌面 CSS 映射）

| 桌面（`app/web/style.css`） | 端上（`Index.ets`） | 取值 |
|---|---|---|
| `--bg` | `BG` | `#0b0d12`（页面底色 + 160° 渐变 `#1b2340 → bg`） |
| `--panel` / `--panel-2` | `PANEL` / `PANEL2` | `#141821` / `#1a1f2b` |
| `--line` | `LINE` | `#252c3b` |
| `--text` / `--muted` | `TEXT` / `MUTED` / `DIM` | `#e8ecf4` / `#8b95a8` / `#4a5162`（占位/次要） |
| `--accent` → `--accent-2` | `ACCENT_A` → `ACCENT_B` | 主按钮/播放键/进度条 `linear-gradient(135deg, #6c8cff, #a06bff)` |
| `--ok` / `--danger` | `OK` / `DANGER` / `WARN` | `#3ddc97` / `#ff6b7a` / `#ffb020`（忙碌状态点） |
| `.dot` / `.dot.ok` / `.dot.busy` | 顶部 `●` + shadow 发光 | 就绪绿、生成/导入中黄 |
| `.model-card.active`（accent 边 + inset 1px + 外发光） | `.border({1, ACCENT_A})` + `.shadow({radius:16, '#446c8cff'})` | 选中卡 |
| `.model-card.disabled`（opacity .5 + grayscale） | `.opacity(0.55)` | 未就绪卡 |
| `.tag` / `.tag.ok` | `tagBox(text,color)`：`TAG_BG #10151f` + 1px `LINE` + 6 圆角 + 9.5 号字 | 内置/导入/符号数/就绪 |
| `.composer` / `.player-card` / `.history` | 同色 `PANEL` + 1px `LINE` + 14 圆角 + 12 内边距 | 三块主面板 |
| `textarea:focus`（accent 边 + 3px 光晕） | `.border({1, textFocus ? ACCENT_A : LINE})`（`onFocus/onBlur`） | 聚焦态 |
| `.chip` / `.chip.active` | `chip()`：`CHIP_ON #232f56` + accent 边 | 语言 chips（en 恒灰 `DIM`） |
| `.counter`（超限红） | `13/500`，超 500 变 `DANGER` + 加粗 + 按钮禁用 | 字数 |
| `.primary`（渐变 + `box-shadow 0 10px 24px`） | `Button` 渐变 + `.shadow({radius:18, '#556c8cff'})`，禁用 `.opacity(0.55)` | 生成语音 |
| `.toast` / `.toast.err` | 自绘 toast：`PANEL2` / `#2a1620` + `DANGER` 边 + 12.5 号字，`.hitTestBehavior(None)` 不挡点击 | 所有提示统一走 `toast(msg, isErr)` |
| `.modal-card` | 自绘弹层：`#b305070c` 遮罩 + `PANEL` 卡 86% 宽 + 16 圆角 + 深阴影 | 删除/导入/信息三种弹层 |
| `.history-item`（左文本右 meta，hover accent 边） | 两行：文本（40 字省略）+ 「模型 · 语言 · 语速× · 时间」 | 点击回填 |

**文案口径（用户可见面）**：只出现「就绪 / 生成中 / 导入中 / 播放中 / 合成完成 / 渲染 x.xxs · 音频
x.xxs · 22050 Hz / 删除模型 / 占用空间 210 MB / 包里没有 model.json」这类产品语言；
`t2mel_ms`、`m_p/logs_p`、`RTF`、`RESULT=OK`、`tier=T256`、`mel=200` 全部只在「详情 ▼」里
（`this.detail` 日志面板 + 原生自检/分档基准按钮），默认收起。

### 18.4 导入进度 + 取消（`OnDeviceModel.importModelZip`）

```
点「导入模型」→ DocumentViewPicker（只列 .zip）
   ↓ 选中后 runImport()：立刻弹「导入模型」进度层（importOn=true，挡住其余交互）
ImportTask（{ cancelled, onProgress }）→ importModelZip(ctx, uri, task)
   ├─ 阶段 0 读取：8 MB 分块拷贝，逐块报「读取 128.0 MB / 196.8 MB」，百分比 2→38
   ├─ 阶段 1 解压：zlib.decompressFile（无回调）→ 400 ms 轮询 staging 目录实际字节，
   │             百分比 42→82（`解压中 63.7 MB / 约 222 MB`，总量按 zip×1.18 估算）
   └─ 阶段 2 校验/落盘：校验 model.json + text2mel.ms + mel2wav.t*.ms → rename/拷贝到
                 `filesDir/models/<id>/` → 86→100
每个阶段边界 + 每个 8 MB 分块都检查 task.cancelled；取消/失败统一 rmrf(staging)+删 zip
```

- 取消语义：点「取消导入」→ `task.cancel()` → 文案切「正在取消，请稍候…」；已进入
  `zlib.decompressFile` 时会在解压返回后立刻生效（该 API 没有中断入口），**不会**留下半个包。
- 完成：`reloadModels()` → 若新模型 `ok` 则**自动选中**并 toast「已导入 x；若未就绪
  （缺 `.ms` 或包内没有 `prompts`）则保持原选中，红 toast「已导入 x，但包里没有示范句（prompts），暂不可用」。
- 真机上 197 MB 包：拷贝 ≈0.4 s + 解压/校验 ≈1.5 s（`burst_*` 逐帧可见 42%→73%）。

### 18.5 删除已导入模型（`Index.askDelete/doDelete` + `OnDeviceModel.deleteModel`）

```
模型卡右上角「删除」（仅 !builtin 渲染；内置卡没有这个入口）
   ↓ askDelete(id)：填 delId/delName/delSize=formatBytes(m.bytes)，弹确认层
确认层：标题「删除模型」+ 模型名 + 「导入 / 占用空间 210 MB」+ 红字不可恢复说明 + 取消/删除
   ↓ doDelete()：
   1) native.activate(BUILTIN_SPEC)   ← 先 destroy 全部 MindSpore Lite 图，
                                         否则 .ms 可能仍被映射，unlink 会失败
   2) deleteModel(ctx, m)：校验 dir 在 filesDir/models/ 下 → 统计文件数/字节 → 逐个 unlink
                           → rmdir；任何一步失败抛「删除失败：<原因>（文件可能仍被推理栈占用，
                           请重启 App 后再试）」
   3) reloadModels()（keepId 逻辑：被删的是当前模型 → 自动回落内置）
   4) toast「已删除「x」；若删的是当前模型追加「，已切回内置模型」」，写回 ui_state.json
```

- 失败提示：`删除失败` 信息弹层原样显示 OS 错误（权限/未被占用时是 `ENOENT`/`EBUSY` 之类），
  不吞异常（`rmrf` 那种「只记日志」的路径没有用在删除上）。
- 边界：删**非选中**模型不动选中项；删**选中**模型 → 内置并立即可以合成（真机验证见 §18.6）；
  同名再导入会覆盖（`overlapped=true`）；未就绪包也能删（卡片同样有删除入口）。

### 18.6 验收（真机 + 模拟器，全部实跑）

**真机（HOP-AL10，HAP 17:14，进程起始 17:19 冷启 PID 35404）**

| 步骤 | 结果 | hilog / 证据 |
|---|---|---|
| 冷启恢复 | 首屏 4 卡（内置 + tong/hk416/xya），xya 自动选中、可合成 | `device_11_scroll_detail.jpeg` |
| 导入 xya（覆盖已有同名） | 卡片「导入 / 52 符号 / 就绪 / ja-zh / T4 档 / 210 MB」，自动选中 | `[models] imported=3`、`选择模型 xya · 星野爱`、`[toast] 已导入`；`device_05_xya_selected.jpeg`、`dimport_04.jpeg`（进度 73%） |
| 删除 xya（当前选中） | 确认层显示「xya · 星野爱 / 导入 / 占用空间 210 MB」→ 删除后 3 卡、内置选中 | `[delete] OK id=xya files=9 bytes=220620861`、`[toast] 已删除「xya · 星野爱」，已切回内置模型`；`device_04_delete_confirm.jpeg`、`device_07_after_delete_synth.jpeg` |
| 删除后立刻合成 | `SYNTH OK model=Tong tokens=73 mel=179 tier=T256 sec=2.078 t2m=152ms m2w=1988ms` | 播放卡「渲染 2.14s · 音频 2.08s · 22050 Hz」 |
| 保存 WAV | 系统保存选择器 → `Download/vits_20261126_172048.wav` 87,596 B = 1.985 s | `[toast] WAV 已保存`、`保存 WAV -> file://docs/storage/Users/currentUser/Download/…`；`device_20_save_picker.jpeg`、`device_21_saved.jpeg` |
| 连续 5 次生成 | 5/5 SYNTH OK，PID 不变、无 appfreeze | 17:21:12/17/21/26/31（mel=171 sec=1.985 各次）；`device_23_history5.jpeg`（历史 6/8） |
| 日语汉字输入（§17 回归） | 3 句 148/188/179 帧全部出声 | 见 §17.8（同一 HAP） |
| 详情面板 / G2P 自检 | 正常，`ja_kanji loaded in 723ms` | `device_12_detail_open.jpeg`、`device_13_g2p_selftest.jpeg` |

**模拟器（Pura X Max，x86_64）**——推理慢 6–9 倍（m2w 9.6–25.6 s），流程/UI 与真机一致：

| 步骤 | 结果 | 证据 |
|---|---|---|
| 导入 xya（197 MB） | 2.2 s 完成，210 MB / 9 文件，自动选中 | `burst_02/04.jpeg`（读取→解压 42%→54%）、`burst_06.jpeg` |
| 取消导入 | `导入已取消` + toast；`files/import` 清空、`models/xya` 时间戳未变 | `emulator_34/35.jpeg`、hilog §G2 |
| 坏包（无 model.json） | 弹「导入失败 / 包里没有 model.json（不是端上模型包）」 | `emulator_33_import_fail.jpeg` |
| 未就绪包（有 model.json/ms、无 prompts） | 卡片置灰红「未就绪」；点击弹「模型不可用 / 缺少：prompts（示范句）」；不抢选中；冷启不恢复它 | `emulator_29/30/31.jpeg`、hilog §G4 |
| 删除当前选中 xya | 列表消失 → 切回内置 → 再合成 `mel=200 sec=2.322` | `emulator_16_deleted.jpeg`、`emulator_17_after_delete_synth.jpeg` |
| 删除非选中卡（点「删除」不冒泡成选中） | 确认层弹出时内置仍是选中项 | `emulator_22_delete_nonactive.jpeg`（hilog 无「选择模型」） |
| 历史点击回填 | 文本/语言/语速回填 + toast「已回填到输入框」 | `emulator_27_history_refill.jpeg` |
| 500 字上限 | 输入 540 字 → 计数器红字 `540/500`、主按钮置灰不可点 | `emulator_43_over_limit.jpeg` |
| 日语汉字未合入时的自适应提示 | 同一构建前（kanji 未合）文案「生成失败：日语模式暂时读不了汉字…」 | `emulator_37_kanji_guard.jpeg`（合入后即不再触发，见 §17.8） |

**一致性回归**：同一句中文 16 字，两端 G2P 都是 159 token，真机/模拟器 mel=200、2.322 s
（与 §16.7 一致）；`g2pMatches()` 守卫原样保留 —— xya（52 符号）仍走包内示范句
（`[g2p] 跳过：xya · 星野爱 音素表 52 符号 ≠ 端上 G2P 的 68 符号`，2.868 s），
导入版 Tong（68 符号）走 G2P。

### 18.7 截图 / 证据清单（`docs/evidence/ui2/`）

| 用途 | 文件 |
|---|---|
| 主界面（真机，4 卡 + 输入区 + 播放卡） | `device_00_main.jpeg`、`device_18_setup.jpeg` |
| 主界面（模拟器，冷启 + 2 卡） | `emulator_23_cold_start.jpeg`、`emulator_41_final_build.jpeg`（最终 17:14 构建） |
| 模型卡选中态（导入 / 52 符号 / 就绪） | `device_05_xya_selected.jpeg`、`emulator_14_two_models.jpeg` |
| 删除确认弹窗（真机） | `device_04_delete_confirm.jpeg`、`device_06_delete_confirm.jpeg` |
| 删除确认弹窗（模拟器）+ 删除结果 toast | `emulator_15_delete_confirm.jpeg`、`emulator_16_deleted.jpeg` |
| 删除后合成（渲染/音频时长） | `device_07_after_delete_synth.jpeg`、`emulator_17_after_delete_synth.jpeg` |
| 导入进度（真机 73%） | `dimport_04.jpeg` |
| 导入进度（模拟器 42%/54%） | `burst_02.jpeg`、`burst_04.jpeg` |
| 导入完成自动选中 | `burst_06.jpeg`、`dimport_05.jpeg` |
| 导入失败弹窗 | `emulator_33_import_fail.jpeg` |
| 未就绪卡 + 原因弹窗 | `emulator_29_noprompt_imported.jpeg`、`emulator_30_notready_dialog.jpeg` |
| 取消导入 | `emulator_34_cancelling.jpeg`、`emulator_35_cancelled.jpeg` |
| 忙碌态（生成中… + 黄点） | `emulator_24_generating.jpeg`、`emulator_04_busy.jpeg` |
| 生成完成（渲染/音频/采样率） | `device_19_done.jpeg`、`emulator_25_done.jpeg` |
| 历史列表 + 点击回填 | `device_23_history5.jpeg`、`emulator_26_history.jpeg`、`emulator_27_history_refill.jpeg` |
| 保存 WAV（选择器 / 已保存） | `device_20_save_picker.jpeg`、`device_21_saved.jpeg` |
| 详情面板（工程信息折叠） | `device_12_detail_open.jpeg`、`device_13_g2p_selftest.jpeg`、`emulator_42_final_g2p_selftest.jpeg` |
| 500 字超限（红字 + 禁用） | `emulator_43_over_limit.jpeg` |
| 最终构建的干净主界面（模拟器） | `emulator_44_clean.jpeg` |
| 日语汉字回归（§17） | `device_01_kanji_done.jpeg` |
| 保存 WAV 产物 | `device_saved_172048.wav`（1.985 s）、`device_kanji1..3.wav`、`emulator_zh_2.322s.wav` |
| hilog 原文摘录 | `hilog_ui2_quotes.txt` |

### 18.8 剩余限制

1. **历史不落盘**：只在内存里保留最近 8 条（桌面是 `localStorage`）。冷启后历史清空；
   持久化的只有「上次选中的可用模型」（`filesDir/ui_state.json`，17 字节）。
2. **播放卡不记住上次音频**：冷启后 `lastWav` 为空，需重新生成（WAV 文件本身还在
   `filesDir/vits_native.wav`，只是没有恢复 UI 引用）。
3. **未就绪态只能从「缺 prompts」触发**：导入校验会拦住缺 `.ms` 的包，所以「缺文件」红标
   在正常导入路径下看不到（代码路径保留，手改沙箱目录才会出现）。
4. **解压阶段的百分比是估算**（zip×1.18），不是 zip 中央目录里的真实解压后大小；
   读取阶段是精确字节。
5. **取消只在阶段边界/拷贝分块生效**：`zlib.decompressFile` 是原子调用，解压中途点取消要等它
   返回（真机 <2 s，模拟器 ~2 s）。
6. **删除是真删**（桌面是移到 `_removed\` 可手工恢复），端上没有回收站/撤销。
7. **保存 WAV 走系统保存选择器**：默认落「我的手机 / Download」，文件名 `vits_<时间戳>.wav`；
   用户取消时只 toast「已取消保存」，不影响 `filesDir` 里那份。
8. **语言 chips 可用性**：内置/68 符号模型 zh·ja 都可用（G2P）；导入的 52 符号模型只有
   `prompts` 里的语言可用，en 恒灰（无英语 G2P/模型）。
9. **详情里的原生自检 / 分档基准**仍是工程入口（会写 WAV、跑所有档位），普通用户默认收起。
10. **模拟器渲染耗时不可作性能参考**（x86_64 上 m2w 慢 6–9 倍，渲染 10–26 s）；真机 1.68–2.14 s。

### 18.9 复现命令

```powershell
$hdc = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
$t   = '<DEVICE_SN>'          # 真机；模拟器用 127.0.0.1:5555
$hap = '<BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap'

# 构建（改过 rawfile 先删 intermediates\res，否则报 Failed to delete …\rawfile\models\*.ms）
Remove-Item -Recurse -Force '<BUILD_DIR>\app\entry\build\default\intermediates\res' -ErrorAction SilentlyContinue
$env:DEVECO_SDK_HOME='C:\Program Files\Huawei\DevEco Studio\sdk'
$env:PATH='C:\Program Files\Huawei\DevEco Studio\tools\node;'+$env:PATH
Set-Location '<BUILD_DIR>\app'
& 'C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat' --mode module `
    -p product=default -p buildMode=debug assembleHap --no-daemon

# 装机 + 冷启
& $hdc -t $t install -r $hap
& $hdc -t $t shell "aa force-stop com.vitsstudio.ondvice; aa start -a EntryAbility -b com.vitsstudio.ondvice"

# UI 自动化（坐标按 1264×1848 屏、本布局实测）
& $hdc -t $t shell "uitest uiInput click 629 943"        # 聚焦输入框
& $hdc -t $t shell "uitest uiInput text '今天的风有点大，我们早点回去吧。'"
& $hdc -t $t shell "uitest uiInput keyEvent Back"        # 收键盘（键盘没开时按 Back 会退出前台！）
& $hdc -t $t shell "uitest uiInput click 291 1154"       # 中文 chip
& $hdc -t $t shell "uitest uiInput click 630 1398"       # 生成语音
& $hdc -t $t shell "uitest uiInput click 1098 420"       # 第二张卡的「删除」（勿点最右 80 px，会触发系统侧滑返回）
& $hdc -t $t shell "uitest uiInput click 881 1134"       # 确认层「删除」
& $hdc -t $t shell "snapshot_display -f /data/local/tmp/x.jpeg"
& $hdc -t $t file recv /data/local/tmp/x.jpeg .\x.jpeg

# 导入需要先把 zip 放进设备「下载」（hdc file send 由 hdcd 执行，不受 shell SELinux 限制）
& $hdc -t $t file send <BUILD_DIR>\out\packs\xya.zip /storage/media/100/local/files/Docs/Download/xya.zip
# App：导入模型 → 浏览 → 下载 → xya.zip → 完成（进度层 dimport/burst 截图即此路径）

# 日志 / WAV 取证
& $hdc -t $t shell "hilog -x -T VitsOnDevice"
& $hdc -t $t file recv /data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/vits_native.wav .\out.wav
```

---

## 19. 任务 9 交付：通用端上 G2P —— 双前端 + 符号表解耦（2026-11-26 18:5x）

> 真机 HOP-AL10 `<DEVICE_SN>`；HAP 246,195,786 B（18:26 构建）。
> 设计说明（表格/规则/降级口径）：**`docs/G2P_MULTI.md`**；验收证据：
> **`docs/evidence/g2p19/`**（`REPORT.md` + 截图 + hilog + 43 个 WAV）。
> 桌面口径仍然是 `vits-upgrade/text/cleaners.py`。

### 19.1 结果一览

| 指标 | §16/§17（之前） | §19（现在） |
|---|---|---|
| 能念任意文本的模型 | 只有 Tong 系（68 符号 `cjke_cleaners2`） | **任何 classic-VITS 包**，只要 cleaner 已知 |
| 52 符号 romaji 包（HK416/xya） | 守卫直接回退包内句 | **走 G2P**，真机任意中日文出声 |
| 一致性（vs 桌面 cleaner，30+30 句/模型） | Tong zh 0.45% / ja 1.53% | **Tong zh 0.560% / ja 0.531%；HK416·xya zh 0.562% / ja 1.281%** |
| id 映射 | 固定 68 表下标（52 符号包会**越界**） | 用**模型自己的 symbols**（贪心最长匹配），缺符号**丢弃+记日志**、绝不越界 |
| 时长 | 只有 Tong 的一张（id 索引） | 包内 `g2p_dur_{zh,ja}.json`（**符号索引**，用该模型自己的 teacher 拟合），缺失回退内置 |
| 守卫 | `g2pMatches` 要求符号表**逐字节相同** | `g2pGuard`：cleaner 已知 + 音素可映射（丢弃 ≤30%），原因具体到 cleaner 名/丢弃比 |
| 真机 18 条（3 模型 × 3 中 + 3 日） | — | **18/18 出声、无崩溃**；mel 帧 10/18 <10%（日语 8/9，中文 2/9） |

### 19.2 改动文件

| 文件 | 改动 |
|---|---|
| `app/.../vits/G2pCore.ets` | **核心**：`SymTab/symTab/mapPhonemes`（符号表解耦）、`FE_IPA/FE_ROMAJI`+`frontendFor/frontendFromSymbols`、`BOPOMOFO_TO_ROMAJI`+`zhRomajiPhonemes`、`jaRomajiPhonemes`、`jaDevoice`（去浊 I/U）、`jaNormalize`（片假名 ハ/ヘ≠助词）、`DurTable/durFromJson`（符号索引时长表，兼容旧 id 格式）、`tokenDurations` 加 `@n/@logn/@invn/@n2/@bfirst/@blast/@b_first/@b_last` 派生特征 |
| `app/.../vits/G2p.ets` | `G2pTarget{id,symbols,frontend,durZh,durJa}` + `builtinTarget()`；`speech(text,lang,speed,target)`（**4 参**）返回 `kept/dropped/lost`；按 `modelId:lang` 缓存符号表/时长表；`mapStats()` 给守卫做轻量探针（不加载 12 MB 汉字表） |
| `app/.../vits/OnDeviceModel.ets` | `VitsModelInfo` 新增 `cleaner` / `g2pDurZh` / `g2pDurJa`（读 `model.json` + 包内 `g2p_dur_*.json`），扫描日志打印它们 |
| `app/.../pages/Index.ets` | `g2pMatches()` → **`g2pGuard(m,lang)`**（+`targetOf`、`guardCache`、`G2P_DROP_MAX=0.30`）；`prepareSpeech()` 用 target 走 G2P，回退时给具体原因；`langEnabled`/`doG2pSelfTest`/`jaKanjiReady` 跟进。**（`doGenerate()`/导入/删除/历史一行未动）** |
| `app/.../resources/rawfile/g2p/dur_zh.json`、`dur_ja.json` | 换成**符号索引**格式（由打包器用 Tong 自己的 teacher 重拟合；旧 id 格式仍能读） |
| `tools/make_ondevice_model.py` | 写 `model.json.cleaner` = config `text_cleaners[0]`；`fit_g2p_dur()`：用**该模型自己的 dp** 在「端上 feed 的 id 序列」上拟合符号索引时长表 → `g2p_dur_{zh,ja}.json`；`inspect` 打印 cleaner/时长表 |
| `tools/g2p_gen_corpus2.py` / `g2p_report2.py` / `g2p_eval.mjs` | 跨模型一致性语料 + 报告（Node 直跑 `G2pCore.ets`） |
| `tools/g2p_pack_node.mjs` / `g2p_frames2.py` / `g2p_dur_eval.py` | 用真包的 `symbols/cleaner/g2p_dur` 跑端上流水线 → 帧数/时长对比 |
| `tools/g2p_dur_study.py` / `g2p_dur_exp.py` / `g2p_dur_tune.py` | 时长模型选型实验（结论：线性 count 特征已到天花板，±7% 均值） |
| `tools/make_degraded_pack.py` / `install_builtin_dur.py` / `g2p_make_dur_corpus.py` / `g2p19_report.py` / `dev.ps1` | 降级包构造 / 内置时长表安装 / 拟合语料 / 验收汇总 / 真机自动化助手 |

### 19.3 设计（详见 `docs/G2P_MULTI.md`）

```
文本 ──(cleaner)──> 前端 ──> 音素串 ──(模型自己的 symbols)──> ids ──(add_blank)──> dur ──> text2mel
        \_ cjke_cleaners2        → ipa（不变）
        \_ zh_ja_mixture_cleaners → romaji（新增：bopomofo→罗马字；日语不做 IPA 改写，Q/N 原样）
        \_ 其它 / 缺失(按符号数推断) → 守卫回退包内示范句
```

* **映射**：`mapPhonemes()` 贪心最长匹配目标表（单/多字符符号都支持）；缺的音素丢弃、
  计数、`lost` 记字符，**每模型每语言只打一行**：
  `[g2p] 降级：tongromaji 的 68 符号表里没有 ʦ —— 丢弃 3/69 个音素（4.3%），其余照常合成`。
* **去浊 I/U 必须做**：pyopenjtalk 把「无声辅音之间/句末」的 i·u 标成 `I`/`U`，
  IPA 分支变 `i*`/`ɯ*`、罗马字分支保留大写；两种都是 68/52 表里的**独立符号**。
  端上规则「前一个 ∈ ksthpʃʧʦf 且（后一个 ∈ 同类 ∪ {Q} 或句末/标点）」把
  HK416/xya 日语不一致率从 **4.30% 压到 1.281%**，Tong 也从 0.885% → 0.531%。
* **守卫**（`Index.g2pGuard`）：`frontendFor(cleaner)` 为空 → `该模型 cleaner=xxx 暂不支持`；
  `kept==0` → `音素表对不上（0/N 可映射）`；`dropped/(kept+dropped)>30%` →
  `符号缺失后仍占比过高（N% 音素被丢弃）`；否则走 G2P（≤30% 就丢弃出声并记日志）。
  探针句不加载汉字表；结果按 `(id,symbols,cleaner,lang)` 缓存；toast 与详情面板同一句话。
* **时长**：`base = LUT[symbol] | blank[b<ctx>] | fallback`，`factor = clamp(pred/Σbase,0.4,3)`
  使 `Σdur == pred`（`pred` = 符号计数 + 句子级派生特征的 ridge）。打包器按**语言**做
  5 折×5 次重复 CV 在 3 套特征/8 个 λ 里选（zh 常选 `counts`，ja 常选 `length`）。

### 19.4 一致性验收（`tools/g2p_report2.py`，30+30 句/模型）

| 模型 | cleaner | 前端 | 符号 | 语言 | 字符不一致 | 不一致句 |
|---|---|---|---|---|---|---|
| Tong | `cjke_cleaners2` | ipa | 68 | zh | **0.560%** (14/2498) | 10/30 |
| Tong | `cjke_cleaners2` | ipa | 68 | ja | **0.531%** (6/1130) | 2/30 |
| HK416 | `zh_ja_mixture_cleaners` | romaji | 52 | zh | **0.562%** (14/2493) | 10/30 |
| HK416 | `zh_ja_mixture_cleaners` | romaji | 52 | ja | **1.281%** (14/1093) | 9/30 |
| xya | 同上 | romaji | 52 | zh | **0.562%** | 10/30 |
| xya | 同上 | romaji | 52 | ja | **1.281%** | 9/30 |

日语比较前做与 §17 相同的归一化（去 `↑↓`/文节空格/清化 `*`）。残余差异 = jieba 无 HMM 的
词间空格（中文，全部落在空格位）+ 重音短语边界处的误去浊（日语 6 字符）。

### 19.5 真机端到端（3 模型 × 3 中文 + 3 日语，含汉字、非包内句）

`mel` 取自 hilog，桌面参照 = 同一 id 序列下该模型 `dp(noise_scale_w=0)` 的帧数；
**设备实测 mel 与 G2P 预测 `Σdur` 逐条完全相等**（管线自洽）。

| 模型 | 语言 | token | 真机 mel | 桌面帧 | 差 | 模型 | 语言 | token | 真机 mel | 桌面帧 | 差 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tong | zh1 | 137 | 159 | 178 | -10.67% | HK416 | zh1 | 139 | 201 | 288 | -30.21% |
| Tong | zh2 | 133 | 164 | 148 | +10.81% | HK416 | zh2 | 133 | 205 | 193 | +6.22% |
| Tong | zh3 | 141 | 159 | 157 | +1.27% | HK416 | zh3 | 141 | 195 | 175 | +11.43% |
| Tong | ja1 | 53 | 143 | 149 | -4.03% | HK416 | ja1 | 53 | 148 | 151 | -1.99% |
| Tong | ja2 | 87 | 211 | 211 | +0.00% | HK416 | ja2 | 81 | 223 | 238 | -6.30% |
| Tong | ja3 | 91 | 225 | 210 | +7.14% | HK416 | ja3 | 83 | 231 | 235 | -1.70% |
| xya | zh1 | 139 | 192 | 243 | -20.99% | xya | ja1 | 53 | 188 | 153 | +22.88% |
| xya | zh2 | 133 | 187 | 165 | +13.33% | xya | ja2 | 81 | 244 | 252 | -3.17% |
| xya | zh3 | 141 | 200 | 181 | +10.50% | xya | ja3 | 83 | 279 | 274 | +1.82% |

**18/18 出声、无崩溃；10/18 <10%**（日语 8/9、平均 |Δ| 5.4%；中文 2/9、平均 12.8%）。
中文时长是弱项（60 句留出集上 <10% 也只有 70-80%），见 §19.8。

### 19.6 降级验收（真实模型，`.ms` 与符号表原封不动，只改 `model.json`）

| 包 | 构造 | 真机结果 |
|---|---|---|
| `tongromaji.zip` | Tong(68 IPA) + `cleaner=zh_ja_mixture_cleaners` | `[g2p] 降级：… 没有 ʦ —— 丢弃 3/69 个音素（4.3%）` → **出声 1.950 s** |
| `hk416ipa.zip` | HK416(52) + `cleaner=cjke_cleaners2` + **无** `g2p_dur_*` | `丢弃 4/68（5.9%）` → 出声 1.800 s（同时验证时长表缺失→内置兜底） |
| `unknowncleaner.zip` | Tong + `cleaner=korean_cleaners` | `[g2p] 跳过：… 该模型 cleaner=korean_cleaners 暂不支持` + toast → 回退包内示范句出声 2.125 s |

### 19.7 产物

| 文件 | 大小 |
|---|---|
| `<BUILD_DIR>\out\packs\hk416.zip` | **196,863,800 B（196.9 MB）**，4 档 + `cleaner` + `g2p_dur_zh/ja` |
| `<BUILD_DIR>\out\packs\xya.zip` | **196,840,036 B（196.8 MB）** |
| `<BUILD_DIR>\out\packs\tong.zip` | 110,328,051 B（2 档；同时是内置时长表来源） |
| 降级/守卫测试包 | `tongromaji.zip` 110,328,175 B、`hk416ipa.zip` 196,862,395 B、`unknowncleaner.zip` 110,326,709 B |

包内新增 `g2p_dur_zh.json` / `g2p_dur_ja.json` 各约 **1 KB**（包体积基本不变）。

### 19.8 剩余限制

1. **重音与文节空格缺失**：端上没有 accent 模型，日语产出里没有 `↑↓` 和文节空格
   （桌面有）。中文的 `→↑↓` 是**声调**，两边都有、不能丢。
2. **时长模型是线性近似**：60 句留出集上平均 |Δ| 5.3–10.9%、单句 <10% 的比例 47–87%
   （中文明显弱于日语）。真机 18 条里 10 条 <10%。试过的改进（bigram 特征、log 目标、
   加权最小二乘、加大语料）收益都不超过 1-2 个百分点 —— 这是该特征空间的天花板，
   不是 bug；要再准只能把 `dp` 头搬上端（图里已经有 enc_p，但静态图把 dur 当输入）。
3. **片假名/助词**：只按拼写区分片假名 ハ/ヘ（读 ha/he）与平假名 は/へ（可为助词 wa/e）；を→o 固定。
4. **日语长音**：用户打假名 `きょう` → 端上 `kyou`，桌面 pyopenjtalk 读 `kyoo`
   （走汉字词典 `きょー` 时两边一致）。
5. **英语/数字**：中文按 `latin_to_bopomofo` 逐字母读（与桌面一致）；日语里的英文字母/
   全角字母被丢弃（桌面 pyopenjtalk 会念成外来语音节）。
6. **`符号缺失后仍占比过高` 分支只做过 Node 侧验证**：真机上构造不出「丢 >30% 还能用」的
   现实包（52 符号表与 IPA 的重叠比预想大，只丢 5.9%），所以该分支在设备上没触发过。
7. **时长表用桌面 cleaner 的 id 序列拟合**（不是端上 G2P 产出的序列，两者音素串差 0.5-1.3%），
   差异落在符号分布上，实测影响 <1%。

### 19.9 复现命令

```powershell
$py   = '<PROJECT_ROOT>\vits-upgrade\.venv\Scripts\python.exe'
$hdc  = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
$t    = '<DEVICE_SN>'

# 1) 打三个包（各自带 cleaner + 符号索引时长表）
cd <BUILD_DIR>\tools
& $py make_ondevice_model.py build --model HK416 --id hk416 --display "HK416 · 战术人形"
& $py make_ondevice_model.py build --model xya   --id xya   --display "xya · 星野爱"
& $py make_ondevice_model.py build --model Tong  --id tong  --tiers 128,256
& $py make_ondevice_model.py inspect <BUILD_DIR>\out\packs\hk416.zip

# 2) 内置 Tong 的时长表（符号索引）从 tong 包安装到两份 app 的 rawfile
& $py install_builtin_dur.py <BUILD_DIR>\out\packs\tong\_work\tong

# 3) 一致性（Node 直跑同一份 G2pCore.ets，生成 docs/evidence/g2p_models_report.md）
& $py g2p_gen_corpus2.py ; & $py g2p_report2.py
#    设备侧要重跑前，先同步 G2pCore.ets -> tools\G2pCore.ts（否则会用到旧副本，时长偏 -60%）

# 4) 帧数/时长对比（离线）
& $py g2p_frames2.py                       # 验收 6 句 × 3 模型
& $py g2p_dur_eval.py HK416 <BUILD_DIR>\out\packs\hk416\_work\hk416   # 60 句留出集

# 5) 降级/守卫测试包
& $py make_degraded_pack.py <BUILD_DIR>\out\packs\tong\_work\tong `
     <BUILD_DIR>\out\packs\tongromaji.zip --id tongromaji --cleaner zh_ja_mixture_cleaners

# 6) 构建 + 装机（改过 rawfile 先删 intermediates\res）
Remove-Item -Recurse -Force <BUILD_DIR>\app\entry\build\default\intermediates\res -EA 0
$env:DEVECO_SDK_HOME='C:\Program Files\Huawei\DevEco Studio\sdk'
$env:PATH='C:\Program Files\Huawei\DevEco Studio\tools\node;'+$env:PATH
Set-Location <BUILD_DIR>\app
& 'C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat' --mode module `
    -p product=default -p buildMode=debug assembleHap --no-daemon
& $hdc -t $t install -r <BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap

# 7) 真机（工具函数见 tools/dev.ps1：Tap/Shot/LogDump/WavRecv）
. <BUILD_DIR>\tools\dev.ps1
PushFile <BUILD_DIR>\out\packs\hk416.zip     # App: 导入模型 → 浏览 → 下载 → 选 zip → 完成
Tap 1012 308; Tap 248 1399; Tap 400 1100; Tap 1119 1578
Tap 315 472; Tap 334 1140; Tap 1044 1140; Tap 630 943
TypeText '指挥官，我们需要立刻转移阵地。'; KeyBack; Tap 630 1398
LogDump a ; WavRecv a ; Shot a                  # → docs/evidence/g2p19/

# 8) 汇总表（把 hilog 与桌面帧合成一张表）
& $py g2p19_report.py <BUILD_DIR>\evidence\g2p19 `
     <BUILD_DIR>\models\g2p\frames2.json <BUILD_DIR>\evidence\g2p19
```

> ⚠️ 两个坑（都踩过）：**① `tools\G2pCore.ts` 是 `.ets` 的手工副本**，改了 `.ets` 忘了同步就会
> 用旧核心跑离线评估（表现：所有模型时长整体 ×0.4，撞 `factor` 下限）；
> **② 真机 `utils` 里 `Back` 在「键盘/选择器都没开」时会退出 App**，脚本里别拿 Back 当万能返回。

---

## 20. 任务 8 交付：端上 ONNX Runtime（直接吃 `.onnx`，不必再转 `.ms`）— 2026-11-26 18:0x

> 真机 HOP-AL10 `<DEVICE_SN>`，arm64-v8a，API 26，**ONNX Runtime 1.16.3 for OHOS**。
> 结论：**ORT 在真机上加载 `.onnx` 并跑通 text2mel + mel2wav**；同一输入与 MS Lite 的
> `m_p` 最大差 **5.5e-6**（<1e-4），同进程双引擎共存、互不影响。
> ONNX 包可用 `make_ondevice_model.py --onnx-pack` 直接产出，PC 侧**零转换**。

### 20.1 ORT 版本与来源（arm64-v8a / x86_64）

| 项 | 值 |
|---|---|
| 来源 | HuggingFace [`csukuangfj2/onnxruntime-libs`](https://huggingface.co/csukuangfj/onnxruntime-libs)（sherpa-onnx 作者维护，专门出 OHOS 包） |
| arm64 包 | `onnxruntime-ohos-arm64-v8a-1.16.3.zip`（4,558,637 B）→ `lib/libonnxruntime.so` **12,930,856 B** |
| x86_64 包 | `onnxruntime-ohos-x86_64-1.16.3.zip`（5,224,708 B）→ `lib/libonnxruntime.so` 15,011,792 B |
| 版本 | `VERSION_NUMBER` = 1.16.3；`GIT_COMMIT_ID` = `2ac381c55397dffff327cc6efecf6f95a70f90a1` |
| 头文件 | 同包 `include/` 12 个（`onnxruntime_c_api.h` 等），**必须与库同版本成对使用** |
| 运行时依赖 | 仅 `libc++_shared.so` + `libc.so`（设备 `/system/lib64` 自带），**零 glibc 依赖** |

> ⚠️ **不要用 Linux aarch64 的 `libonnxruntime.so`**：它 `NEEDED` `libdl.so.2` / `libm.so.6` /
> `ld-linux-aarch64.so.1` 等 glibc 库，鸿蒙全缺，加载即失败。判定：
> `llvm-readelf -d libonnxruntime.so | grep NEEDED`，只允许出现 `libc++_shared.so` / `libc.so`。

落地位置（已在工作区源 `harmony-ondevice/app`）：

```
entry/libs/arm64-v8a/libonnxruntime.so                     # 12.9 MB，随 HAP 打包
entry/libs/x86_64/libonnxruntime.so                        # 15.0 MB（模拟器/备用）
entry/src/main/cpp/third_party/onnxruntime/include/...     # 头文件
entry/src/main/cpp/third_party/onnxruntime/{VERSION_NUMBER,LICENSE}
```

HAP 内实际路径：`libs/arm64-v8a/libonnxruntime.so`（hvigor 自动把 `entry/libs/<abi>/*.so`
打进 HAP，和 `libvitsms.so` 同目录，加载器按 NEEDED 直接找到，不需要 rpath）。

### 20.2 NAPI 模块 `libortms.so`（`cpp/ortms.cpp`）

| API | 返回 | 说明 |
|---|---|---|
| `init(ctx?, threadNum?)` | `{ok, threadNum, abi, lib, version, engine}` | 建 `Ort::Env`，线程数默认 4 |
| `loadModel(path)` | `{ok, modelId, loadMs, path, inputs[], outputs[], msg}` | 同步；**动态轴报 `-1`** |
| `run(modelId, feed, returnData?)` | `Promise<{ok, predictMs, threadPid, outputs[], msg}>` | 与 vitsms 同构 |
| `destroy(modelId?)` | `{ok, destroyed}` | |
| `version()` | `"ortms/1 napi + onnxruntime/1.16.3"` | |

- `feed` 与 `libvitsms` 完全同构：`{name?, shape?, dtype?, data?, fill?}`；`dtype` 支持
  float32/int32/int64/float64/uint8/bool，桥内按 **ONNX 张量类型**转换（图里 `x` 是 int64，
  JS 喂 int32 也能用）。
- **动态轴**：图里 `-1` 的轴必须由 `feed.shape` 给出（例：mel2wav 的 `z_p:[1,192,T]`、
  `y_mask:[1,1,T]`）；静态轴忽略 `shape`。
- 输出统计与 vitsms 相同（`min/max/mean/absMax/shapeText/first[8]`），
  `returnData=true` 时附 `data: Float32Array`，便于端上逐元素比对。
- **线程模型**：`run()` 的 `napi_async_work` execute 里再起一条 `std::thread` 跑
  `Ort::Session::Run`，JS 只等 Promise（沿用 §10/§11 的结论，Kit predict 死锁不复发）。
- 体积：`libortms.so` **245,536 B**（Release/strip 后）/ HAP 内 359,344 B（hvigor 未 strip）。

### 20.3 端上接入：`OrtEngine.ets` + 双引擎切换

新增 `entry/src/main/ets/vits/OrtEngine.ets`（自包含整条链路）：

- `OrtEngine.hasOnnx(dir)`：目录里有 `text2mel.onnx` 且（`mel2wav.onnx` 或 `mel2wav.t*.onnx`）
  → 该模型走 ORT；否则走原 `.ms`。
- `OrtEngine.tiersIn(dir)`：`[0]` = 动态图；否则静态档列表。
- `synthesize(ctx, modelId, dir, sid, ids, dur, speed, lang): Promise<OrtSynthResult>`：
  `ids/dur → text2mel.onnx → z → mel2wav(.onnx | .tN.onnx) → WAV`，返回字段与
  `NativeTestResult` **1:1**（多 `engine` / `durationMs`）。
- mel2wav 选图：有动态 `mel2wav.onnx` 就用（T = 真实帧数，**不分档、不补零**）；
  否则按 `ceil(mel*1.04)` 选最小静态档，超长落到最大档。

**NativeVits.ets 接线（chunk 负责，最小改动）**：

1. `import { OrtEngine } from './OrtEngine';`、`import type { OrtSynthResult } from './OrtEngine';`
2. 成员：`private ort: OrtEngine = new OrtEngine();`
3. `init()` 末尾：`this.ort.init(ctx, threadNum);`（返回 false 不影响 `.ms`）
4. `unloadAll()` / `activate()` 里加：`this.ort.destroyAll();`
5. `synthesize()` 开头分流（其余逻辑不动）：

```ts
if (OrtEngine.hasOnnx(this.spec.dir)) {
  const r: OrtSynthResult = await this.ort.synthesize(ctx, this.spec.id, this.spec.dir,
    this.spec.sid, ids, dur, speed, lang);
  return { ok: r.ok, abi: r.abi, modelId: r.modelId, t2mLoadMs: r.t2mLoadMs,
    m2wLoadMs: r.m2wLoadMs, t2mMs: r.t2mMs, m2wMs: r.m2wMs, threadPid: r.threadPid,
    t2mInputs: r.t2mInputs, m2wInputs: r.m2wInputs, melFrames: r.melFrames, tier: r.tier,
    tierFrames: r.tierFrames, summary: r.summary, audioSamples: r.audioSamples,
    seconds: r.seconds, peak: r.peak, wavPath: r.wavPath, rtf: r.rtf };
}
```

6. `entry/oh-package.json5` 加一行（已在工作区源改好）：
   `"libortms.so": "file:./src/main/cpp/types/libortms"`，然后 `ohpm install --all`。

**OnDeviceModel.ets（导入识别，import/ui2 负责）**：ONNX 包里没有 `.ms`，现有
`tiersIn / requiredMissing` 会判「缺文件」：

- `tiersIn(dir)`：`fs.accessSync(dir + '/text2mel.onnx')` 为真 → ORT 包；有 `mel2wav.onnx`
  返回 `[]`（动态），否则收集 `mel2wav.t*.onnx`（正则同 `.ms`，后缀换 `.onnx`）。
- `requiredMissing`：ORT 包要求 `text2mel.onnx` + `mel2wav.onnx`/`mel2wav.t*.onnx`。
- `VitsModelInfo` 建议加 `engine: string`（`model.json.engine`，缺省 `mslite`），卡片显示；
  `tierFor()` 对动态图（`tiers=[0]`）返回 0，UI 不必显示档位。

### 20.4 ONNX 包格式（`--onnx-pack`）

`tools/make_ondevice_model.py build ... --onnx-pack`：**跳过 converter_lite**，包里直接放 ONNX。

```
<id>/
  text2mel.onnx            # dur 作为运行时输入的静态图（x/x_lengths/length_scale/dur）
  mel2wav.onnx             # 推荐：动态 T_mel，任意长度、不用分档
  # 或 mel2wav.t128.onnx / t256 / t512 / t1024（源目录只有静态档时）
  model.json               # engine:"ort"；tiers:[]（动态）或 [128,256…]；onnx{text2mel,mel2wav}
  g2p_dur_ja.json / _zh.json   # 源目录带就一起打包（§19 时长表）
  dur_ja.json / dur_zh.json    # 示范句
  README.txt
```

- 两种输入都支持：`--model/--dir`（torch 侧现导出再打 ONNX 包）与 `--onnx <目录>`（已有 ONNX 零转换）。
  - torch 路径实测（`--model Tong --onnx-pack`）：导出 text2mel 25.6 MB + mel2wav 92.7 MB，
    torch-vs-ORT 自检 `mel 230/230、m_p max|d|=2.98e-6`，包 110.2 MB，含
    `g2p_dur_ja/zh` 与两句 prompts。
  - `--onnx` 路径实测：用 `Tong.text2mel.fixed.onnx` + `Tong.mel2wav.onnx` + `meta.json`，
    同样 110.2 MB。
- `inspect` 已按 `engine` 分支检查必需文件；`.ms` 包行为不变（回归通过：`tong.zip` → `engine=mslite`）。
- `model.json` 关键字段：`engine:"ort"`、`tiers:[]`（动态）或档位列表、
  `onnx:{text2mel:"text2mel.onnx", mel2wav:"mel2wav.onnx"}`、`ort:{min_version:"1.16.3",lib:"libonnxruntime.so"}`。
- 体积：`tong_ort.zip` **110.2 MB**（text2mel 25.6 MB + mel2wav 92.7 MB），与 fp16 `.ms`
  两档包（110.3 MB）相当，但**支持任意长度**且 PC 侧零转换。
- 实测（PC）：`inspect` → `engine=ort tiers=[] 必需文件缺失：无`；解包后桌面 ORT 跑同输入，
  `m_p=-3.7087/2.1038/0.000006`、230 帧 —— **与真机 ORT 完全一致**。

### 20.5 真机数值与性能（同一句：tong_ja 81 token / 230 帧 / 2.670 s，threadNum=4）

| 指标 | MS Lite（`.ms`） | ORT（`.onnx`） |
|---|---|---|
| text2mel 载入 | **36 ms** | 173 ms（再次 202 ms） |
| text2mel 推理 | **122 ms**（123/122/111） | 143 ms（199/143/113） |
| mel2wav 载入 | **190 ms**（T256） | 248 ms（动态图） |
| mel2wav 推理 | 1838 ms（1838/1690，T256 静态） | **1786 ms**（E2E，T=230 动态；单测 1702–1875） |
| 端到端（设备内） | ≈1.96 s | ≈1.98 s（t2m 189 + m2w 1786） |
| RTF | 0.73 | 0.74 |
| `m_p` min/max/mean | -3.7087 / 2.1038 / 0.000006 | **同左** |
| `y_lengths` | 230 | 230 |

- 数值一致性（同进程、同一 feed）：`m_p max|Δ| = 5.484e-6`、`logs_p = 1.222e-6`、
  帧数 230 = 230 → **PASS（<1e-4）**。
- mel2wav（同一 z/y_mask：ORT 动态 T=230 vs MS 静态 T256）：音频 **SNR 57.1 dB**、
  `max|Δ| = 2.458e-3`（MS 那份是 fp16，差异即量化噪声）。
- 双引擎共存：同进程先 ORT 再 MS Lite（`ms init ok=true`，`destroy` 正常），互不影响。

### 20.6 证据

| 类型 | 路径 |
|---|---|
| 真机自检截图（全部数字一屏） | `docs/evidence/ort/orttest_device.jpeg` |
| 真机 hilog 全文 | `docs/evidence/ort/hilog_orttest.txt` |
| ONNX 包样本 | `<BUILD_DIR>\out\packs\tong_ort.zip` |
| 桌面复验脚本 | `<BUILD_DIR>\tools\verify_onnx_pack.py` |

### 20.7 复现命令

```powershell
$py = '<PROJECT_ROOT>\vits-upgrade\.venv\Scripts\python.exe'
$hdc = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'

# 1) 打 ONNX 包（已有 ONNX 目录：text2mel.onnx + mel2wav.onnx + meta.json）
& $py tools\make_ondevice_model.py build --onnx <BUILD_DIR>\onnxpack-src `
    --meta <BUILD_DIR>\onnxpack-src\meta.json --onnx-pack --id tong_ort --speaker "Tong ONNX"
& $py tools\make_ondevice_model.py inspect <BUILD_DIR>\out\packs\tong_ort.zip

# 2) 构建（工作副本 <BUILD_DIR>\app，ASCII 路径；与 §2 相同）
$env:DEVECO_SDK_HOME='C:\Program Files\Huawei\DevEco Studio\sdk'
$env:NODE_HOME='C:\Program Files\Huawei\DevEco Studio\tools\node'; $env:PATH="$env:NODE_HOME;"+$env:PATH
Set-Location <BUILD_DIR>\app
& 'C:\Program Files\Huawei\DevEco Studio\tools\ohpm\bin\ohpm.bat' install --all
& 'C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat' --mode module `
    -p product=default -p buildMode=debug assembleHap --no-daemon

# 3) 装机 + 跑自检（临时 OrtTestAbility，仅验收用）
& $hdc install -r <BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap
& $hdc shell "aa start -a OrtTestAbility -b com.vitsstudio.ondvice"
& $hdc shell "hilog -x" | Select-String "orttest|native-ort|\[ort\]"
```

### 20.8 剩余限制 / 卡点

1. **shell 里跑不了原生测试二进制（环境限制，非 ORT 问题）**：把 `ortprobe`（链
   `libonnxruntime.so` 的最小 ELF）推到 `/data/local/tmp/ort/` 后 `exec` 被拒
   （`Permission denied`；同目录 shell 脚本可执行，`data_local_tmp` 不允许 shell 域执行 ELF）。
   因此所有 ORT 验证都走 App（`OrtTestAbility`）——这也更接近真实链路。下一步若要 shell 级
   压测，只能打包成 App 内的 native 可执行或借 `aa test`。
2. **首跑载入比 MS Lite 慢**：ORT session 173 ms vs MS 36 ms；t2m 推理 143 vs 122 ms。
   收益在「零转换 + 任意模型 + 动态长度」，不是绝对速度；要最快仍可继续用 `.ms`。
3. **ONNX 体积没优化**：包 ≈ fp16 `.ms`（都 ~110 MB）。后续可用 ORT 的
   `onnxruntime.transformers.optimizer` / 量化把 `mel2wav.onnx` 压到 ~45 MB。
4. **x86_64 模拟器未实测**：`libs/x86_64/libonnxruntime.so` 已随 HAP 打包（15.0 MB），
   按 §6 的模拟器目标本轮没排期。
5. **导入链路还差 OnDeviceModel 识别**：见 §20.3 末尾，ONNX 包现在会被判「缺 text2mel.ms」；
   合并那几行后 zip 导入即可用。真机验证走的是直接喂目录的自检 Ability，不走导入 UI。
6. **两个 `.so` 必须同进 HAP**：`libortms.so` 依赖 `libonnxruntime.so`；
   `CMakeLists.txt` 在缺库时直接 `FATAL_ERROR`，防止漏打包。若只想要 `.ms`，删掉
   `ortms` target 与 `entry/libs` 即可（vitsms 不依赖 ORT）。

---

## 21. 任务 10 交付：无限长度文本合成（分段推理 + 拼接）—— 2026-11-26 19:0x

> 一句话：**文本框任意长文本（上限 5000 字）→ 端上自动分段 → 逐段 t2m+m2w → 段间 150 ms 静音
> → 流式拼成一个 WAV**；模型只加载一次，UI 有「第 i/N 段」进度 + 取消；某段失败重试一次，
> 仍失败就拼接已完成部分并弹「第 N 段失败」。
> 真机 HOP-AL10 `<DEVICE_SN>`（API 26 / arm64 / 16 GB），内置 Tong（68 符号，
> `dur_*.json` 用 §19 定稿的 18:26 版）。

### 21.1 结果一览

| 事项 | 状态 | 证据 |
|---|---|---|
| 切分器（ArkTS 纯函数，Node 可直跑） | ✅ **54/54 断言** | §21.2、`tools/text_splitter_test.mjs` |
| 每段规模上限（token ≤ 510 / mel 帧 ≤ 1024） | ✅ 最坏 **389 token / 446 帧** | §21.3 |
| 短文本回归（1 句） | ✅ 与改动前基线一致：同一份树 `tokens=159 mel=200 samples=51200` → WAV **102,444 B**（与 §16.7/§18.6 一字节不差）；§19 换时长表后同句 `mel=184` / 94,252 B | §21.5 |
| 长文本 300 字中文 | ✅ | §21.5 |
| 长文本 1000 字中文 | ✅ | §21.5 |
| 长文本 300 字日语 | ✅ | §21.5 |
| 取消（长文中点取消） | ✅ | §21.6 |
| 内存（1000 字 PSS 峰值 < 单段 2×） | ✅ | §21.6 |
| 连续 3 次长文不崩 | ✅ | §21.6 |
| 失败降级（重试 1 次 → 拼接已完成部分 →「第 N 段失败」） | ✅ 代码/链路已实现，**未强制制造失败**（见 §21.7） | §21.4 |

### 21.2 切分规则（`vits/TextSplitter.ets`，纯函数）

**为什么必须切**：text2mel 是静态图 `x[1,512]` → 最多 **511 token**（`add_blank` 后
token ≈ 2×音素+1，音素上限 ≈ 255）；输出 mel 轴固定 `T_MEL=1024`，mel2wav 最大档也是 T1024。
超长文本会**静默截断**（§16.10 第 5 条：`ids > 511` 被截到 510，后半句直接不念）。

**切分优先级**（产品要求 → 实现）：

| 优先级 | 依据 | 实现（`TextSplitter.ets`） |
|---|---|---|
| 1 | 句末 `。！？!?…` + 换行 | `sentenceSpans()`：切在句末符号**之后**，吞掉连写符号（`……`/`！！`）与收尾引号 `」』）】》”’`；`.` 只在两侧不是数字/字母时算句末 |
| 2 | 次级 `，、；：,;:` 与空格 | `clauseSpans()`：**只在整句仍超预算时**才细分句；`12:30` 这类数字里的冒号不算断点 |
| 3 | 长度硬切 | `chooseCut()`：按每字音素成本累加到预算，再按 4 条规则修切点 |

**硬切点的 4 条避让规则**（`chooseCut()`，按顺序执行）：

1. **优先自然断点**：预算窗口后 25% 内有分句符/空格就切那里，避免切出很短的段；
2. **数字中间不切**：切点两侧同时是「数字/小数点/千分位/%/年/月/日/点/分/秒」→ 退回数字串
   起点（起点也不允许时前进到数字串末尾）；
3. **拉丁单词中间不切**：同上，按 `[A-Za-z]` 判定；
4. **日语助词/小假名前不切**：段首不能是 `はがをにでとのへもやかねよねぞさ`、小假名
   `ぁぃぅぇぉゃゅょっゎー`、后置标点；最多退到「预算的 50%」，不会把段退没。
   中文同理避免 `，、。！？…）」』】》”’` 开头。

**单段预算** `phonemeBudget(lang, maxFrames)` = `min(200, floor(maxFrames / (2 × framesPerToken)))`：

| 语言 | 每字音素（保守上界） | frames/token（实测） | 460 帧预算 | 折算字数 |
|---|---|---|---|---|
| 中文 | 汉字 5（声母+⁼/ˉ+介音+韵母+声调箭头）、数字按位 5、拉丁 3、标点 1 | 1.13 | **182 音素** | ≈36 字 |
| 日语 | 假名 2、汉字 3、小假名/ー 0.5、数字按位 5 | 2.31 | **88 音素** | ≈40 字 |

- `maxFrames = min(460, 该模型最大 mel2wav 档 / 1.04)`（`Index.segFrameCap()`）：四档模型 → **460**
  （落 T512，不会掉到 T1024）；只有 T128/T256 的导入模型 → **246**（落 T256）。
- 语速 < 1 时预算再乘 `speed`（每音素帧数按 1/speed 放大），否则慢速会让每段都触发二次切分。
- **200 是产品给的硬上限**；460 帧上限是本实现的补充——日语 200 音素会到 1000+ 帧（超 T1024），
  所以日语实际预算 88 音素。中文 182 音素 ≈ 401 token，仍在 511 以内。

**二次校验（绝不静默截断）**：切分器的音素数只是估算，`Index.addChunkSpeech()` 拿到 G2P 结果后
用**真实** `Σdur / speed` 再判一次：若 `G2pSpeech.truncated`（`G2p.speech()` 内部把 ids 截到 510）
或 `ceil(Σdur/speed)+1 > segFrameCap` → `bisectChunk()` 二分重算（最多 4 层）。
所以估算不准只会多切一刀，不会截断。

> 注意：`dur` 进图后是 `w = dur × x_mask × length_scale` 直接 `cumsum`，**没有逐 token 取整**，
> 所以帧数按 `ceil(Σdur/speed)` 预测；一开始我写成「逐 token ceil」（高估近一倍），
> 导致每段都被误判超限、289 字被切成 19 段 —— 真机日志暴露后已修，见 §21.5 的对照。

**边界用例**（`tools/text_splitter_test.mjs` A 组 54 项，全过）：

| 用例 | 期望 / 实测 |
|---|---|
| 空文本 / 纯空白 | 0 段 |
| 单句短文本 | **1 段且 `chunk.text === 原文`**（逐字节，单段回归的前提） |
| 多句但没超预算 | 1 段且与原文一致（原子段重新贪心合并） |
| 刚好等于预算 / 每句超一字 | 1 段 / 每句 1 段（4 段） |
| 1000 字无标点 | 26 段，每段估算 ≤ 预算，覆盖无丢字 |
| `2024年10月1日，气温25.5度，共有12345人参加。`×12 | 切点不落数字/日期中间（zh/ja 各测） |
| 英文长句 ×12 | 切点不落单词中间 |
| 日语长文（助词密集） | 没有段以助词/小假名开头 |
| `bisectChunk()` | 两半都严格短于输入（递归收敛）；单字不炸 |

### 21.3 G2P 之后的真实规模（离线，端上同一份 G2P 表）

`tools/text_splitter_plan.mjs`：

| 用例 | 字数 | 段数 | token 范围 | mel 帧 max | 总帧 | 语音 | s/字 | 帧/token |
|---|---|---|---|---|---|---|---|---|
| 短句中文（1 句） | 16 | 1 | 159 | 184 | 184 | 2.14 s | 0.134 | 1.16 |
| 300 字中文 | 289 | 10 | 203–349 | 396 | 3250 | 37.7 s | 0.130 | 1.13 |
| 1000 字中文 | 993 | 33 | 203–389 | 446 | 11159 | 129.6 s | 0.130 | 1.12 |
| 265 字中文（无标点） | 265 | 8 | 2854 总 / 405 max | 455 | 3184 | 37.0 s | 0.140 | 1.12 |
| 910 字中文（无标点） | 910 | 26 | 9824 总 / 413 max | 455 | 10920 | 126.8 s | 0.139 | 1.11 |
| 300 字日语 | 285 | 8 | 93–173 | 418 | 2471 | 28.7 s | 0.101 | 2.31 |

对照：**不切分**时同一段文本是 2891 / 9953 / 1063 token —— 端上只会念前 510 个 token（约前 50 字）。

**帧预算候选扫描**（用 §14.4 真机档位耗时估算渲染时间）：

| 目标帧 | 289 字中文 | 993 字中文 | 285 字日语 | 说明 |
|---|---|---|---|---|
| 246（T256） | 20 段 / 38.6 s | 72 段 / 139.7 s | 15 段 / 30.9 s | 段多、每段小，总时间没省 |
| **460（T512）** | **10 段 / 41.8 s** | **33 段 / 137.9 s** | **8 段 / 31.2 s** | **采用**（段数最少，更好听） |
| 900（T1024） | 10 段 / 41.8 s | 33 段 / 137.9 s | 4 段 / 29.3 s | 日语会落 T1024（单段 8 s，取消粒度差） |

结论：档位量化下「段多段少」总耗时几乎一样（~138 s / 1000 字），所以选**段数最少**的 460 帧；
取消粒度 = 一段（T512 实测 4.0 s）。

### 21.4 实现细节

| 文件 | 改动 |
|---|---|
| `app/.../ets/vits/TextSplitter.ets`（**新增**，639 行） | 纯函数切分器：`splitText / bisectChunk / estimatePhonemes / phonemeBudget / describeSplit` + 语言画像；**无 `@ohos` 依赖**，Node 24 可直接跑（`tools/text_splitter_test.mjs`） |
| `app/.../ets/vits/NativeVits.ets`（692 → 1035 行） | 新增 `synthesizeLong()`（逐段推理 + 段间 150 ms 静音 + **流式**写 WAV + 失败重试 1 次 + 取消 + 进度回调）、`LongTask / LongProgress / LongResult / SpeechSegment`、`wavHeader() / pcm16() / poke()`；`writeWav()` 改为共用同一套 WAV 头与 PCM 量化（**输出逐字节不变**） |
| `app/.../ets/pages/Index.ets`（1902 → 2211 行） | `doGenerate()` 增加「分段 → 逐段」分支（**单段仍走原 `prepareSpeech()` + `synthesize()`**）、`prepareChunkedSpeech() / addChunkSpeech() / runLongGenerate() / cancelLong() / segFrameCap()`、`longProgress()` 进度卡（第 i/N 段 + 进度条 + 取消）、`MAX_CHARS 500 → 5000` |
| **未改** | `G2p.ets` / `G2pCore.ets` / `rawfile/g2p/**` / `cpp/**` / `OnDeviceModel.ets` / 原生 `vitsms.so` |

**WAV 写法（流式，内存 O(1)）**：

```
openSync(TRUNC) → 先写 44 字节占位头
逐段： [第 2 段起先 append 3308 样本（150 ms）静音] + append 本段 PCM16
结束： 回到 offset 0 回填 RIFF/data 长度 → closeSync → statSync 校验 size == 44 + 样本×2
取消： closeSync → unlinkSync（不留半成品，UI 同步清空 lastWav）
失败： 保留已完成部分（头已回填），UI 弹「第 N 段失败 + 已拼接前 k/N 段」
```

峰值内存 = **一段**的中间张量（`m_p/logs_p/y_mask` 各 192×1024 f32 ≈ 786 KB，`z`+`zPad` ≈ 1.2 MB，
该段音频 ≤ 512×256 f32 ≈ 0.5 MB）；**已算音频不驻留内存**（直接写文件）。

**单段回归（与旧实现逐字节）**：
1. `segs.length === 1` 时 `doGenerate()` **原封不动**走 `prepareSpeech()` + `native.synthesize()`；
2. `writeWav()` 改成 `wavHeader() + pcm16()` 后与旧 `DataView.setInt16` 的量化**逐字节一致**
   （Node 侧 40 万字节 0 差异；负 ×0x8000 / 正 ×0x7fff，含 ±1.0、±1.5、0.5 边界）；
3. 唯一无法复现的是采样噪声 `eps`（`Math.random()`，改动前就是随机的），所以本项目「逐字节一致」
   的验收口径是 **ids / dur / token / mel 帧 / 档位 / 样本数 / WAV 字节数一致**。

### 21.5 真机验收：短文本回归 + 长文本

> 环境：HOP-AL10 `<DEVICE_SN>`（API 26 / arm64 / 16 GB），内置 Tong（68 符号，
> `dur_*.json` = §19 定稿的 18:26 版），HAP 246,311,842 B（18:41:08 构建），`NATIVE_THREADS=4`，
> 语速 1.00，**同一进程 PID 65340**。

| 用例 | 字数 | 段数 | 语音时长 | WAV | 渲染 | 档位 | s/字 |
|---|---|---|---|---|---|---|---|
| 短文本（1 句，回归） | 16 | 1 | 2.136 s | 94,252 B | 1.99 s | T256 | 0.134 |
| 300 字中文 | 289 | 10 | 37.69 s | 1,721,540 B / 39.036 s | 37.38 s | T256×1 T512×9 | 0.130 |
| 1000 字中文 | 993 | 33 | 129.35 s | 5,915,948 B / 134.147 s | 162.25 s | T256×3 T512×30 | 0.130 |
| 300 字日语 | 285 | 8 | 28.62 s | 1,308,436 B / 29.669 s | 34.43 s | T256×1 T512×7 | 0.100 |

关键 hilog：

```
18:41:50 SYNTH OK model=Tong tokens=159 mel=184 tier=T256 samples=47104 sec=2.136 peak=0.1997 t2m=134ms m2w=1639ms RTF=0.830
18:43:05 [long] LONG OK model=Tong segments=10 done=10 audio=37.69s total=39.04s t2m=1412ms m2w=34762ms tiers=T256×1 T512×9 peak=0.241 render=37.38s
18:44:12 [long] LONG OK model=Tong segments=8  done=8  audio=28.62s total=29.67s t2m=1243ms m2w=32334ms tiers=T256×1 T512×7 peak=0.319 render=34.43s
18:48:35 [long] LONG OK model=Tong segments=33 done=33 audio=129.35s total=134.15s t2m=5382ms m2w=152976ms tiers=T256×3 T512×30 peak=0.267 render=162.25s
```

**与离线预测逐项对照**：

| 用例 | 离线预测（段 / 帧 / 秒） | 真机实测（段 / 秒） | 差 |
|---|---|---|---|
| 短文本 | 1 / 184 / 2.14 | 1 / 2.136（`mel=184`） | −0.2% |
| 300 字中文 | 10 / 3250 / 39.1 | 10 / 39.036 | −0.3% |
| 1000 字中文 | 33 / 11159 / 134.3 | 33 / 134.147 | −0.1% |
| 300 字日语 | 8 / 2471 / 29.7 | 8 / 29.669 | −0.1% |

**短文本回归（两层证据）**：

1. **同一份树**（17:56 版时长表）上，旧构建 §16.7/§18.6 的 16 字中文基线是
   `tokens=159 mel=200 samples=51200 sec=2.322` → WAV 102,444 B；打上本补丁后**逐项相同**
   （18:00/18:03 两次实测 `tokens=159 mel=200 tier=T256 samples=51200 sec=2.322` → **102,444 B**，
   一字节不差）。
2. §19 换成新 `dur_*.json` 后，同一句变成 `mel=184 / 94,252 B` —— 这是**时长表**的变化
   （g2p2 用 Node 直跑同一份 `G2pCore.ets` 独立预测也是 159 token / **184 帧**），与本次改动无关：
   段数=1 时 `doGenerate()` 走的仍是原来的 `prepareSpeech()` + `NativeVits.synthesize()`
   （diff 里只有 `sp` → `segs[0]` 的变量改名），`writeWav()` 的 WAV 头与 PCM 量化与旧实现
   **逐字节等价**（离线 40 万字节 0 差异）。

**WAV 结构核对**（`tools/wav_check.py`）：

| 文件 | 字节 | 时长 | 段间静音块 | peak | RMS | 削波 |
|---|---|---|---|---|---|---|
| `short.wav` | 94,252 | 2.136 s | 0（单段不加静音） | 0.200 | 0.051 | 0 |
| `zh300.wav` | 1,721,540 | 39.036 s | **9 × 150.0 ms** | 0.241 | 0.043 | 0 |
| `zh1000.wav` | 5,915,948 | 134.147 s | **32 × 150.0 ms**（其中 1 块 150.1） | 0.267 | 0.043 | 0 |
| `ja300.wav` | 1,308,436 | 29.669 s | **7 × 150.0 ms** | 0.319 | 0.054 | 0 |

- 静音块数 = 段数 − 1（10 段 → 9 块、33 段 → 32 块、8 段 → 7 块）→ 拼接位置精确；
- 有 1 块是 150.1 ms：该段最后一个合成样本恰好是 0，零样本与静音连成一片（不是异常）；
- `zh1000.wav` 的**首/末样本都非零**（0.000 s / 134.147 s）→ 没有头尾丢帧；
- 无削波（0 个样本触顶），peak ≤ 0.32；RMS 0.043–0.054，与单句（0.051）同量级 → 不是静音。

**关于「时长 ≈ 字数 × 0.15–0.25 s」这条验收口径**：本节实测 **0.130 s/字（中文）/ 0.100 s/字（日语）**，
比这条经验区间略低，原因是**模型自身的语速**，不是分段压短了：
- 同一模型、**不分段**的单句基线是 `16 字 / 2.322 s = 0.145 s/字`（§16.7）→ 长文 0.130 与之同量级；
- 日语 285 字全是假名（一个假名 ≈ 1 mora ≈ 0.1 s），而 §17.8 的 0.132 s/字 是**汉字多**的句子
  （1 个汉字 → 2–3 个假名），所以「按字」的速率天然不同；
- 更稳的横向指标是**每 token 帧数**：中文 1.12–1.13（§16.7 单句 1.26）、日语 2.31（§17.8 单句 2.5–2.8），
  同一数量级，且离线预测与真机**逐项吻合到 0.3%**（见上表），说明没有丢段/截断。
- 反过来验证「没截断」的最硬证据：993 字的总帧数 11159 与离线逐段求和 11158.6 一致，
  且 `zh1000.wav` 末尾样本非零。

**截图**（`docs/evidence/long/`）：
- 长文进行中：`zh1000_02_running.jpeg` —— `第 2/33 段 · 声码器 T512`、`已完成 1 段 · 3.7 s`、
  `共 33 段 · 段间静音 150 ms`、`取消生成`、按钮 `生成中 2/33`、计数 `993/5000`；
- 长文完成：`zh1000_03_done.jpeg` —— `渲染 162.25s · 音频 134.15s · 22050 Hz`、`播放中…`、历史 5/8；
- 300 字中文进度：`progress_zh300_2of10.jpeg`（`第 2/10 段`）；
- 类型/日语文案：`short_01_typed.jpeg`、`ja300_01_typed.jpeg`。

### 21.6 真机验收：取消 / 内存 / 连续 3 次

**取消**（993 字段，跑到第 2 段时点「取消生成」）：

```
[long] 收到取消请求（当前段算完后停止）
[long] CANCELLED model=Tong after=2/33 段 partialDeleted=true cancelLatency=4076ms total=12160ms
```

- `cancelLatency = 4076 ms` = 正在跑的那一段 T512 的剩余时间（原生 `vitsms.run()` 不可中断）；
- 半成品 WAV 已删掉（`ls` → `No such file or directory`），UI 清空 `lastWav` 并 toast
  「已取消生成（已完成的音频已释放）」；
- 取消后**立刻**再生成同一句 16 字：`SYNTH OK tokens=159 mel=184 sec=2.136`、WAV 94,252 B
  → 不卡死、可再次生成（截图 `cancel_05_after_cancel_regen.jpeg`）。
- 截图：`cancel_03_before_cancel.jpeg`（第 2/33 段 + 取消按钮）、`cancel_04_cancelled.jpeg`。

**连续 3 次长文**（289 字，同一进程 PID 16504）：

| # | 字数 | WAV | 渲染 | PSS 峰值 | 结果 |
|---|---|---|---|---|---|
| 1 | 289 | 1,721,540 B / 39.036 s | 44.5 s | 856,527 kB | `segments=10 done=10` |
| 2 | 289 | 1,721,540 B / 39.036 s | 46.5 s | 817,192 kB | `segments=10 done=10` |
| 3 | 289 | 1,721,540 B / 39.036 s | 46.7 s | 828,293 kB | `segments=10 done=10` |

→ PID 全程不变、无崩溃、PSS 不随次数增长（856 → 817 → 828 MB，属 GC 锯齿）；
三份 WAV 字节数完全相同（时长只由 `dur` 决定，采样噪声只改波形不改长度）。

**内存（都是冷启后的第一次合成，`hidumper --mem <pid>` 的 Pss Total）**：

| 用例 | 空载 PSS | 合成峰值 PSS | WAV |
|---|---|---|---|
| 单段（16 字，1 段） | 234,281 kB | **499,368 kB** | 94,252 B |
| 1000 字（993 字，33 段） | 237,147 kB | **815,793 kB** | 5,915,948 B |
| **比值** | 1.01× | **1.63×（< 2×，达标）** | — |

两点说明：
1. 两个用例都是**冷启进程里的第一次合成**（`aa force-stop` → 启动 → 只跑这一次），
   所以对比不受「进程用久了 ArkTS GC 偷懒」的影响；
2. 结构上峰值不应该随时长增长：拼接是**流式写文件**，已完成的音频不进内存；每段的中间张量
   （m_p/logs_p/y_mask/z ≈ 3.6 MB）随 `runSegment()` 返回即释放。33 段比 1 段多出来的
   ~316 MB 全部是 ArkTS 对大 TypedArray 的懒回收（33 × ~3.6 MB ≈ 120 MB + 心跳噪声），
   不是「把音频攒在内存里」。


### 21.7 剩余限制

1. **取消只能在段边界生效**：单次 `vitsms.run()` 在原生线程里跑、无法中断，所以点取消后要等
   当前段算完（T512 实测 ≈ 4 s、T256 ≈ 1.8 s）。要更细的粒度得在 `vitsms.cpp` 里加
   `OH_AI_ModelPredict` 中断/分块，超出本次范围（也超出了我改 `cpp/**` 的边界）。
2. **时长取决于 `dur_*.json`**：本节所有 s/字 都是 §19 定稿表（18:26 版）的结果；换表会整体缩放。
   短句（<60 token）本身还有 ±20% 的误差（§16.5），与分段无关。
3. **分段会引入轻微「重启感」**：每段都是独立 t2m，段首 blank 与段末标点都重新生成，
   所以段间 150 ms 静音 + 段首停顿会比整句一次合成略长（289 字实测 37.7 s vs 不分段无法测）。
   想更连贯：把 `MAX_SEG_FRAMES` 调大到 900（落 T1024）可把 300 字日语压到 4 段。
4. **失败降级未强制制造**：`重试 1 次 → 拼接已完成部分 → 弹「第 N 段失败」` 的代码链路已实现并
   在正常路径上跑通（重试成功路径会自动记 `[long] 第 i/N 段重试`），但没在真机上人为造失败。
   要验：把某个 `mel2wav.t*.ms` 改成 0 字节（导入模型包）→ 点生成 → 会看到
   `第 i/N 段失败（第 1/2 次）` → `LONG PARTIAL ... reason=...` → 弹窗「部分合成完成」。
5. **模型档位越少、段越碎**：只带 T128/T256 的导入模型（如 `hk416`）单段上限 246 帧，
   300 字中文会切到 ~20 段；能跑，只是 t2m 次数多（每段 140 ms，可忽略）。
6. **一次只能合成一份**：`vits_native.wav` 是固定路径，长文合成会覆盖上一次的音频；
   取消会把该文件删掉（UI 同步清空，不会留下指路到不存在的文件）。
7. **输入上限 5000 字**（`MAX_CHARS`，原 500）：按本机速度 1000 字 ≈ 140 s 渲染，
   5000 字 ≈ 12 min；超长建议先分段多次合成（或后续做后台任务 + 断点续算）。
8. **进度只有「段」粒度**：段内（t2m/m2w）没有细粒度百分比；`LongProgress.frames/tierFrames`
   已经给出来了，要更细可以在 `vitsms.cpp` 加回调。

### 21.8 复现命令

```powershell
$py   = '<USER>\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe'
$node = 'C:\Program Files\Huawei\DevEco Studio\tools\node\node.exe'
$hdc  = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
$app  = '<BUILD_DIR>\app'      # 构建副本（ASCII 路径）
$t    = '<DEVICE_SN>'

# 1) 落盘（已完成；脚本对「已经打过补丁 / 被别人改过锚点」的树会直接报错退出，这是刻意设计）
#    tools/long_text_patch.py 与 tmp 里那份同源
& $py <PROJECT_ROOT>\harmony-ondevice\tools\long_text_patch.py apply $app

# 2) 构建（改过 rawfile 必删 intermediates\res，见 §18.9）
Remove-Item -Recurse -Force "$app\entry\build\default\intermediates\res" -ErrorAction SilentlyContinue
$env:DEVECO_SDK_HOME='C:\Program Files\Huawei\DevEco Studio\sdk'
$env:PATH='C:\Program Files\Huawei\DevEco Studio\tools\node;'+$env:PATH
Set-Location $app
& 'C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat' --mode module `
    -p product=default -p buildMode=debug assembleHap --no-daemon

# 3) 装机 + 验收（坐标全部由 uitest dumpLayout 现算，不写死）
& $hdc -t $t install -r "$app\entry\build\default\outputs\default\entry-default-signed.hap"
powershell -NoProfile -ExecutionPolicy Bypass -File <BUILD_DIR>\tmp\chunk\accept.ps1 -Step short
powershell -NoProfile -ExecutionPolicy Bypass -File <BUILD_DIR>\tmp\chunk\accept.ps1 -Step zh300
powershell -NoProfile -ExecutionPolicy Bypass -File <BUILD_DIR>\tmp\chunk\accept.ps1 -Step zh1000
powershell -NoProfile -ExecutionPolicy Bypass -File <BUILD_DIR>\tmp\chunk\accept.ps1 -Step ja300
powershell -NoProfile -ExecutionPolicy Bypass -File <BUILD_DIR>\tmp\chunk\accept.ps1 -Step cancel
powershell -NoProfile -ExecutionPolicy Bypass -File <BUILD_DIR>\tmp\chunk\accept.ps1 -Step stress
powershell -NoProfile -ExecutionPolicy Bypass -File <BUILD_DIR>\tmp\chunk\accept.ps1 -Step logs

# 4) 离线单测 / 规模校验（同一份 .ets，Node 24 直跑）
$d='<BUILD_DIR>\tmp\chunk'
Copy-Item "$app\entry\src\main\ets\vits\TextSplitter.ets" "$d\TextSplitter.ts" -Force
Copy-Item "$app\entry\src\main\ets\vits\G2pCore.ets"     "$d\G2pCore.ts" -Force
Set-Content "$d\package.json" '{"type":"module"}' -Encoding ascii
Set-Location $d
& $node .\text_splitter_test.mjs "$app\entry\src\main\resources\rawfile\g2p" .\split_report.json
& $node .\text_splitter_plan.mjs "$app\entry\src\main\resources\rawfile\g2p" .\accept_plan.json
```

---

## 22. 任务 11 交付：时长预测头（dp）上端 —— 中文时长偏 12.8% → 0% — 2026-11-26 19:3x

> 真机 HOP-AL10 `<DEVICE_SN>`；HAP **278,851,819 B**（19:26 构建，§19 是 246,195,786）。
> 完整报告 + 证据：**`docs/evidence/dur22/REPORT.md`**（表格 / 35 张截图 / 25 条 hilog / 21 个 WAV）。

### 22.1 结果一览

| 指标 | §19（G2P/LUT 线性时长） | §22（端上 `dur.ms`） |
|---|---|---|
| 中文 <10% 句数 | **2/9**（平均 \|Δ\| 12.8%） | **9/9**（平均 \|Δ\| 0.00%） |
| 日语 <10% 句数 | 8/9（平均 5.4%） | **9/9**（平均 0.00%） |
| 设备 mel vs 桌面 `dp(noise=0)` | 逐条不同 | **18/18 帧数相等** |
| 逐 token（设备 vs 主机 dur.onnx） | — | **1902/1902 = 100%** |
| 主机等价（12k token/模型） | — | **100.000%**，`max|Δlogw|` ≤ 1.6e-04，`Σdur` 差 0 帧 |
| 旧包（无 `dur.ms`） | 可用 | **仍可用**（回退 LUT，真机验证） |
| 单句净增延迟 | 0 | **≈ +146 ms**（136–157 ms） |
| 包体积 | — | **+32.5 MB / 包**（fp32；fp16 版 16.4 MB 未采用） |

**「几百 KB / <50 ms」两个前提不成立**，原因见 22.3：`id → 时长` 必须带 `enc_p`（6.4 M 参数）。

### 22.2 改动文件

| 文件 | 改动 |
|---|---|
| `tools/export_dur_model.py` | **新增**。`StaticDurationPredictor`（enc_p + dp reverse@z=0）+ 静态化样条 + `export/verify/probe/audit` 四个子命令；导出时断言 torch vs `dp(noise=0)` |
| `tools/make_ondevice_model.py` | `export_dur()` / `convert_all(dur_onnx=...)`（`--infer=true`）/ `files["dur.ms"]` / `model.json` 的 `dur_model`、`dur_t`、`profile+="+durmodel"` / `--no-dur` / `inspect` 打印；`_unlink_soft()`（Windows 偶发占用） |
| `tools/dur_onnx_eval.py` | **新增**。同一 id 序列上「§19 LUT / 新 dur.onnx / 桌面 dp」三方对比（18 句） |
| `tools/dur22_report.py` | **新增**。hilog + 参考帧 → `device_table.{md,json}`；含逐 token 比对与耗时汇总 |
| `tools/dev22.ps1` / `tools/run22.ps1` | **新增**。`uitest dumpLayout` 现算坐标的点击/取证助手 + 单例跑法 |
| `app/.../vits/NativeVits.ets` | **只加时长段**：`durPath/loadDurModel/runDurModel/logChunks/effectiveDur`（+6 字段、`unloadAll` 清理）；`runText2Mel` 多一个 `ctx` 形参并在内部用 `effectiveDur` 替换 `dur` 输入；`SYNTH OK` 行加 `dur=model:NNNf/MMms|lut`。**`synthesize/synthesizeLong/runSegment/benchTiers` 的其它逻辑、`TextSplitter.ets`、`Index.ets`、`G2p*.ets`、`cpp/**` 一行未动** |
| `app/.../rawfile/models/Tong.dur.ms` | **新增** 32,525,304 B（内置 Tong） |

### 22.3 设计：为什么「只导 cond + 线性头」是错的

本模型的 `dp` 是 `StochasticDurationPredictor`（`vits/models.py:16`），**没有**线性头输出
logw 的通路；`reverse=True, noise_scale=0` 时它是

```
cond = proj(convs(pre(h) + cond(g)))          # flow 的条件（192 ch）
z    = 0  →  EA⁻¹ → Flip → CF4⁻¹ → … → CF1⁻¹   # 样条 flow 仍然生效（作用在 0 上）
logw = z[0]
```

丢掉 flow ⇒ `logw ≡ 0` ⇒ 每 token 1 帧：Tong zh1 178→137 帧（−23%）、ja2 248→107 帧（−57%）
（`export_dur_model.py probe`）。所以导的是整条确定性路径；`enc_p` 必须在图里，因为端上
只有 id。

三处动态形状/坏 kernel 全部静态化（这是 `--infer=true` 能过的关键）：

1. `unconstrained_rational_quadratic_spline` 的布尔索引 → `inside*y + (1-inside)*x`，
   并先把输入 clamp 到 `[-5+1e-6, 5-1e-6]`（域外结果本来就被丢弃，避免 NaN 渗透）；
2. `gather(-1, bin_idx)` 取 bin 参数 → onehot × params 再 `ReduceSum`；
3. `masked_fill` 的 `Where`（6 个，`--infer=true` 在 `/encoder/attn_layers.0/Where` 报
   `NNACL where op failed ret 137`，即 §14.7.5 的老坑）→ `cond*X + (1-cond)*Y`；
   另复用 `rewrite_pow_to_mul.py` 干掉 6 个 `Pow(,2)`。

导出图：`x int32[1,512] + x_lengths int32[1] → logw f32[1,512]`；`NonZero/GatherND/Where/
Range/RandomNormalLike` 全 0；`sid` 烘成常量（`emb_g[sid]`）。**输入是 int32 而不是
int64**：与 `text2mel.ms` 一致，`libvitsms` 直接吃 `Int32Array`。

```powershell
& $py tools\export_dur_model.py export --model Tong --out models\Tong.dur.onnx
& $conv --fmk=ONNX --modelFile=models\Tong.dur.onnx --outputFile=out\ms\Tong.dur `
    --infer=true --inputShape="x:1,512;x_lengths:1"          # → CONVERT RESULT SUCCESS:0
```

| 模型 | dur.onnx | dur.ms（发布） | fp16 备选 |
|---|---|---|---|
| Tong | 27,883,430 B | **32,525,304 B** | 16,394,792 B |
| HK416 | 27,871,142 B | **32,513,016 B** | — |
| xya | 27,871,142 B | **32,513,016 B** | — |

### 22.4 数值等价（主机，验收项 1）

`export_dur_model.py verify`（5 中 + 5 日验收句 + 70 句训练集转录，按模型自己的
cleaner 出 id、`add_blank`）：

| 模型 | token | 逐 token `ceil` 相同 | `max|Δlogw|` | `max|Σdur−Σref|` |
|---|---|---|---|
| Tong | 12,206 | **100.000%** | 1.60e-04 | **0 帧** |
| HK416 | 11,806 | **100.000%** | 4.84e-05 | **0 帧** |
| xya | 11,806 | **100.000%** | 1.62e-05 | **0 帧** |

### 22.5 真机 18 句（验收项 2）

`mel` = hilog `SYNTH OK`；桌面 = 同一 id 序列下 `dp(noise_scale_w=0)`；
「改进前」= §19 同句的 LUT 偏差。**18/18 帧数完全相等**（`|Δ|=0.00%`），
`mel` 与 dur 模型总帧数逐条相等。典型变化：xya zh1 192→**243** 帧（2.229→2.821 s）、
HK416 zh1 201→**288** 帧（2.334→3.344 s）——中文不再「念快了」。

| 模型 | 语言 | token | 真机 mel | 桌面帧 | 改进后 | 改进前 | dur ms |
|---|---|---|---|---|---|---|---|
| Tong | zh1/zh2/zh3 | 137/133/141 | 178/148/157 | 178/148/157 | **0.00%×3** | −10.66/+11.15/+1.38% | 147/142/143 |
| Tong | ja1/ja2/ja3 | 53/87/91 | 149/211/210 | 149/211/210 | **0.00%×3** | −3.90/+0.45/+7.30% | 143/147/147 |
| HK416 | zh1/zh2/zh3 | 139/133/141 | 288/193/175 | 288/193/175 | **0.00%×3** | −30.17/+6.53/+11.87% | 157/142/146 |
| HK416 | ja1/ja2/ja3 | 53/81/83 | 151/238/235 | 151/238/235 | **0.00%×3** | −1.61/−5.93/−1.50% | 142/147/146 |
| xya | zh1/zh2/zh3 | 139/133/141 | 243/165/181 | 243/165/181 | **0.00%×3** | −20.97/+13.59/+10.64% | 152/150/136 |
| xya | ja1/ja2/ja3 | 53/81/83 | 153/252/274 | 153/252/274 | **0.00%×3** | +23.12/−3.09/+2.11% | 144/146/143 |

**中文 2/9 → 9/9、日语 8/9 → 9/9；18/18 出声、无崩溃。**
逐 token：设备 `[dur] frames ...` 向量 vs 主机 `dur.onnx` **1902/1902 = 100%**
（`.ms` 转换没有引入整数翻转）。

### 22.6 回退（验收项 3）与性能（验收项 4 未达成）

真机用 §19 的老包 `tongromaji`（无 `dur.ms`）：

```
[dur] 包内没有 dur.ms（model=tongromaji）→ 时长回退 G2P/LUT
[napi] text2mel model=tongromaji tokens=133 ... dur=lut
[napi] SYNTH OK model=tongromaji tokens=133 mel=168 tier=T256 sec=1.950 ... dur=lut
```

性能：加载 38–41 ms、推理 **136–157 ms（中位 146 ms，T=512 / 4 线程）**，
单句端到端 +≈146 ms（≈+7%）。主机 ORT 同口径 44.5 ms，与 §14 的 text2mel
（140–152 ms 同尺度）互相印证 —— **dur.ms 里是完整 `enc_p`，不是小头**。
改进路线见 22.8。

### 22.7 产物

| 文件 | 大小 |
|---|---|
| `out/packs/tong.zip` / `hk416.zip` / `xya.zip` | 135,948,417 / 222,428,776 / 222,412,242 B（各比 §19 大 25.6 MB） |
| 包内新增 `dur.ms` + `model.json` 的 `dur_model/dur_t/profile` | 32.5 MB / 每包 |
| rawfile `models/Tong.dur.ms`（内置） | 32,525,304 B |
| HAP | 278,851,819 B |

```json
"dur_model": "dur.ms", "dur_t": 512, "profile": "t2m:t512+dur;m2w:...+durmodel"
```

**逐文件 sha256 比对（新包 vs §19 旧包）**：三个包的 `text2mel.ms`、全部 `mel2wav.t*.ms`、
`g2p_dur_{zh,ja}.json`、`dur_{zh,ja}.json` **逐字节相同**，只多 `dur.ms`，
`model.json`/`README.txt` 因新字段而变 ⇒ 本轮唯一变量就是时长来源。

### 22.8 剩余限制

1. **+32.5 MB / 包、+146 ms / 句**。fp16 版（16.4 MB）能产出但没发布：`ceil(exp())`
   会把权重舍入放大成整帧翻转，而验收口径是逐 token 100%。int8 同理，要先做桶边界余量统计。
2. **最优解是「把 dp 融进 text2mel」**（未实施）：`StaticText2Mel` 里直接用
   `StaticDurationPredictor` 的内部时长替换 `dur` 输入 ⇒ **+0 MB / +0 ms**，
   端上也不再需要 G2P 时长表。代价：重导 3 个模型的 text2mel（本文的 Where/Pow 重写
   已经让 `--infer=true` 能过）+ 改 App 的 `dur` 输入契约（分段器用的是 G2P 预算，
   不依赖该输入，但要用 `synthesizeLong` 的实测回归验一遍）。
3. **dur 分档（T128/T256/T512）** 能把短句压到 40–75 ms，但每档 +32 MB，不划算。
4. **`sid` 烘进图**：同一包内切说话人（`--sid 1/2`）要重出 `dur.ms`；text2mel 的
   `sid` 仍是运行时输入。
5. **只复现确定性时长**（`noise_scale_w=0`）；模型自己的随机期望（+3–6%）不复现，同 §14 口径。
6. **分段器的帧预算仍用 G2P LUT**（±10%），只有真正跑 dur 的那一段才准；§21 的
   `setFrameCap` + 二分回退能兜住。
7. **`--onnx-pack`（engine=ort）包不含 `dur.ms`**：ORT 路径仍走 G2P/LUT 时长。
8. 设备侧逐 token 100% 是在 18 句 / 1902 token 上成立的；主机 12k token 上同样 100%，
   但桶边界翻转到目前只是「没观察到」。

### 22.9 复现命令

```powershell
$py   = '<PROJECT_ROOT>\vits-upgrade\.venv\Scripts\python.exe'
$conv = '<BUILD_DIR>\tools\mslite\converter-2.5.0\converter\converter_lite.exe'
$hdc  = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
Set-Location <BUILD_DIR>

# 1) 导出 + 主机等价（torch / ORT / dp(noise=0)）+ 为什么不能丢 flow
& $py tools\export_dur_model.py export --model Tong --out models\Tong.dur.onnx
& $py tools\export_dur_model.py verify --model Tong --onnx models\Tong.dur.onnx
& $py tools\export_dur_model.py probe  --model Tong

# 2) 打三个包（每个自动含 dur.ms，转换 --infer=true）
Set-Location <BUILD_DIR>\tools
& $py make_ondevice_model.py build --model Tong  --id tong  --tiers 128,256
& $py make_ondevice_model.py build --model HK416 --id hk416 --display "HK416 · 战术人形"
& $py make_ondevice_model.py build --model xya   --id xya   --display "xya · 星野爱"
& $py make_ondevice_model.py inspect <BUILD_DIR>\out\packs\xya.zip     # 打印 dur_model

# 3) 内置 Tong 的 dur.ms 进 rawfile
Copy-Item <BUILD_DIR>\out\packs\tong\_work\tong\dur.ms `
  <BUILD_DIR>\app\entry\src\main\resources\rawfile\models\Tong.dur.ms -Force

# 4) 离线（同一 id 序列：LUT / dur.onnx / dp）+ 报告
& $py dur_onnx_eval.py
& $py dur22_report.py <BUILD_DIR>\evidence\dur22 `
    <BUILD_DIR>\models\g2p\dur_onnx_eval.json <BUILD_DIR>\evidence\dur22

# 5) 构建 / 装机（改过 rawfile 先删 intermediates\res）
Remove-Item -Recurse -Force <BUILD_DIR>\app\entry\build\default\intermediates\res -EA 0
$env:DEVECO_SDK_HOME='C:\Program Files\Huawei\DevEco Studio\sdk'
$env:PATH='C:\Program Files\Huawei\DevEco Studio\tools\node;'+$env:PATH
Set-Location <BUILD_DIR>\app
& 'C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat' --mode module `
    -p product=default -p buildMode=debug assembleHap --no-daemon
& $hdc -t <DEVICE_SN> install -r `
    <BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap

# 6) 真机单例（坐标用 uitest dumpLayout 现算；见 tools/dev22.ps1）
Set-Location <BUILD_DIR>\tools
. .\dev22.ps1
& .\run22.ps1 -tag d01_tong_zh1 -lang zh -text '指挥官，我们需要立刻转移阵地。' -cardX 366 -cardY 421
```

---

## 23. 任务 12 交付：ORT 分支并入主构建 + 真机三验收 — 2026-11-26 19:3x
- 改动（只用 §2/§3 的最小接线）：`NativeVits.ets` L6-7（import）/ L250（`ort` 成员）/ L320（`init`）/ L365+L375（`unloadAll`+`activate`）/ L730-742（`synthesize` 按 `hasOnnx` 分流）；`OnDeviceModel.ets` L398-433（`tiersIn` 认 `text2mel.onnx`/`mel2wav*.onnx`）、L446-472（`requiredMissing` 按包类型分支）、L50-51/539/581（`engine` 字段）。`.ms` 路径、`synthesizeLong`/`tierFor`/dur 时长头/G2P 一行未动。
- 构建：`<BUILD_DIR>\app`（先 `ohpm install --all` 生成 `entry/oh_modules/libortms.so`，ORT 源文件从 `harmony-ondevice/app` 同步过来）；HAP **307,823,177 B**（19:34:48，hvigor 8.2 s），含 `libs/{arm64-v8a,x86_64}/libonnxruntime.so` + `libortms.so`，HAP 内 0 个 `.onnx`。
- ① 内置 Tong `指挥官，我们需要立刻转移阵地。` 137 token → `mel=178`＝桌面 178.0（Δ0 帧）、45568 样本 / 2.067 s / peak 0.2240，`dur=model:178f/140ms`。
- ② `tong_ort.zip` 导入：`[import] OK id=tong_ort`、`[model] tong_ort engine=ort tiers=[] missing=[]`；合成 `mel=161 tier=dyn`、41216 样本 / 1.869 s / peak 0.1948（t2m 158 + m2w 1143 ms，RTF 0.696）；同权重同 G2P 表、无 `dur.ms` 的 `.ms` 包同句 `mel=161` / 41216 样本 ⇒ **Δ0 帧**。
- ③ 307 字中文 → `CHUNK planned=10 chunks=10`，`[long] LONG OK segments=10 done=10 audio=46.43s total=47.78s tiers=T512×9 T1024×1 peak=0.291 render=46.04s`，WAV 2,107,076 B（9×150 ms 静音对得上）。
- 限制：a) ORT 包内无 `dur.ms`，故 ORT(161) 与内置带 dur.ms(178) 差 17 帧＝时长来源差异（§22.8-7），非接线问题；b) 若启动时已选中 ORT 包，`boot()` 的 `loadText2Mel` 会打一条「预热失败」（之后合成正常，OR T 自带 lazy init）。
- 证据：`<BUILD_DIR>\evidence\ort23\`（`a1_tong_zh_ms` / `b1_tong_ort_zh` / `g1_tonglut_ms3` / `c1_long_307b` 的 hilog+wav，`f1_boot` 含 `[ort] init ok=true ... onnxruntime/1.16.3`，及截图）。
