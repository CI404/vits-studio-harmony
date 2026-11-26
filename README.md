# VITS Studio · 鸿蒙端（端上离线推理）

**在 HarmonyOS 设备上离线跑经典 VITS（22.05 kHz）语音合成**：ArkTS UI + NAPI(C++) 原生推理 +
端上 G2P（中文 / 日文），不需要 PC、不需要联网。

> 这是父仓库 `vits-studio` 的子模块。总览、模型放哪里、许可说明见父仓库 README 与 `NOTICE.md`。
> **本仓库不含任何模型权重（`*.ms` / `*.onnx` / `*.npz` / `*.npy`）与签名材料。**

| | |
|---|---|
| 包名 | `com.vitsstudio.ondvice` · 应用名「VITS 端上」 |
| 目标 | HarmonyOS 5.0.0(12) / 真机实测 HOP-AL10，**API 26**，arm64-v8a |
| 推理后端 | ① MindSpore Lite NDK（`.ms`，主路径）② ONNX Runtime for OHOS（`.onnx`，可选） |
| 已跑通 | 真机离线合成（`SYNTH OK`）、模型导入/切换/删除、长文本分句、端上中日 G2P |

---

## 导入模型包格式

端上通过系统文件选择器导入 **zip 包**，支持 `.ms`（MindSpore Lite）与 `.onnx`（ONNX Runtime）两类；目录结构、`model.json` 字段表、常见失败原因见 **[docs/IMPORT_FORMAT.md](docs/IMPORT_FORMAT.md)**。

---

## 下载（Release）

不想自己构建？直接下构建好的 HAP：

**[Release v0.1.0 · 端上模型与推理运行时（无签名构建）](https://github.com/CI404/vits-studio-harmony/releases/tag/v0.1.0)**

| 文件 | 大小 | 放哪里 / 怎么用 |
|---|---|---|
| `entry-default-unsigned.hap` | 293.22 MB | **主产物**。先用自己的证书签名（DevEco 自动签名，或你自己的 `.p12/.cer/.p7b`），再 `hdc install -r <已签名>.hap` |
| `ja_kanji.json` | 11.69 MB | 可选。放 `app/entry/src/main/resources/rawfile/g2p/`；**HAP 内已自带**，只有从源码自建又不想跑 `tools/g2p_kanji_build.py` 时才需要 |
| `libonnxruntime-arm64-v8a.so` | 12.33 MB | 可选。重命名为 `libonnxruntime.so` 放 `app/entry/libs/arm64-v8a/`（真机） |
| `libonnxruntime-x86_64.so` | 14.32 MB | 可选。重命名为 `libonnxruntime.so` 放 `app/entry/libs/x86_64/`（模拟器） |

```powershell
# 1) 先签名（DevEco：Project Structure → Signing Configs 配好，或 Build → Generate Signed HAP）
#    没有证书时用 DevEco「自动签名」，需登录华为账号（免费）
# 2) 安装到设备
$hdc = '<DevEco SDK>\default\openharmony\toolchains\hdc.exe'
& $hdc list targets
& $hdc install -r .\entry-default-signed.hap
& $hdc shell hilog | Select-String "SYNTH OK"     # 合成成功标志
```

- 设备要求：HarmonyOS **5.0.0(12) / API 26+**，**arm64-v8a** 真机（实测 HOP-AL10 / 16 GB）。
- **为什么必须先签名**：该 HAP 的 `META-INF/` 下没有任何 `*.RSA / *.EC / *.SF / *.MF` 签名块，设备会拒装；
  签名凭据永远是你自己的，仓库和 Release 都不含签名材料。
- HAP 内已含演示模型 `Tong.*.ms`（版权归原作者，**仅个人研究用途**，不得商用或二次分发）与中日 G2P 词典，
  签名装好后即可离线合成；自行替换模型的做法见 §5。
- 四个资产的 SHA256 与逐项说明见 Release 页面。

---

## 1. 为什么端上不用 GPT-SoVITS

这是本项目最重要的一个结论，详见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：

| 方案 | 端上可行性 | 原因 |
|---|---|---|
| **经典 VITS（22.05 kHz）** | ✅ 已实测跑通 | 纯前馈：`text2mel` + `mel2wav` 两个图，无 BERT |
| GPT-SoVITS v2Pro（桌面端用的那套） | ❌ 不现实 | ① s2 需要 `chinese-roberta-wwm-ext-large`（651 MB）的 BERT 特征；② s1 是**自回归 GPT**，端上要跑几十步解码；③ 还要 hubert 提参考音；④ 三件套 > 1 GB |

所以：**桌面端跑 GPT-SoVITS，端上跑经典 VITS**。两边是两套不同的端上模型格式，但共享同一批角色。

---

## 2. 架构

```text
鸿蒙 App（ArkTS）
├── pages/Index.ets           主界面：模型卡片 / 语言 / 文本 / 生成 / 历史 / 导入
├── ets/vits/
│   ├── VitsEngine.ets        调度：先本地 → 再局域网 HTTP 回退
│   ├── NativeVits.ets        NAPI(libvitsms) 调用：MindSpore Lite 推理
│   ├── OrtEngine.ets         NAPI(libortms) 调用：ONNX Runtime 推理
│   ├── OnDeviceModel.ets     端上模型包：解析 model.json / 校验 / 安装 / 删除
│   ├── G2p.ets / G2pCore.ets 端上文本前端（中 / 日 → 音素 ID）
│   └── TextSplitter.ets      长文本分句（按符号表与长度）
└── cpp/
    ├── vitsms.cpp            MindSpore Lite：加载 .ms、跑 text2mel / dur / mel2wav 分档
    ├── ortms.cpp             ONNX Runtime：同上，走 .onnx
    ├── CMakeLists.txt        两个独立 .so（ORT 出问题不会拖垮 mslite 路径）
    └── third_party/onnxruntime/include   ORT 公开头文件 + LICENSE（仅头文件）
```

**分档 mel2wav**：`mel2wav.t128/t256/t512/t1024.ms` 是同一张图按最大帧数固定 shape 的四个版本。
运行时按预估帧数选最小够用的一档，避免动态 shape 带来的重编译与内存浪费。

**时长**：端上没有可靠的 duration predictor，改为把 **teacher 逐 token 时长**作为运行时输入
（`dur.ms` 或 LUT），换来稳定不发散；代价是语速不可自由调节（见 `docs/HANDOFF.md` §14.3）。

---

## 3. 目录结构

```text
vits-studio-harmony/
├── app/                                  DevEco Studio 工程根
│   ├── AppScope/app.json5                包名 / 版本 / 图标
│   ├── build-profile.json5               构建配置（**签名占位符，需你自己配**）
│   ├── hvigor/hvigor-config.json5        hvigor 配置
│   ├── oh-package.json5
│   └── entry/
│       ├── src/main/ets/                 ArkTS 源码（UI / 引擎 / G2P / 分句）
│       ├── src/main/cpp/                 NAPI 原生实现 + CMake
│       ├── src/main/resources/
│       │   ├── base/                     图标 / 字符串 / 颜色 / 页面路由
│       │   └── rawfile/
│       │       ├── g2p/                  端上 G2P 词典（zh_char / zh_jieba / zh_phrase / ja_kana / ja_kanji_solo / symbols / dur_*）
│       │       ├── models/               ← 端上模型 .ms（**不入库**）
│       │       └── test_ids.json         预生成音素 ID（对拍与回归用）
│       └── libs/<abi>/libonnxruntime.so  ← ORT 原生库（**不入库**）
├── tools/                                打包 / 导出 / G2P / 验收脚本（见父仓库 docs/TOOLS_INDEX.md）
├── docs/                                 ARCHITECTURE / DEPLOY / EMULATOR / G2P_MULTI /
│                                         HANDOFF / REGRESSION / NPU_PROBE
├── README.md
├── LICENSE
└── NOTICE.md
```

---

## 4. 构建与安装

### 4.1 前提

| 依赖 | 说明 |
|---|---|
| **DevEco Studio** | 5.0 及以上（自带 hvigor / node / hdc）；SDK 需含 **MindSpore Lite NDK** 与 OpenHarmony toolchains |
| **ASCII 路径** | hvigor **不接受中文路径**。请把 `app/` 复制到纯 ASCII 目录（如 `<BUILD_DIR>\app`）后再构建 |
| **`libonnxruntime.so`** | 放 `entry/libs/arm64-v8a/`（真机）与 `entry/libs/x86_64/`（模拟器）。用 OHOS 预编译版（ORT 1.16.3，社区构建如 `csukuangfj2/onnxruntime-libs`），头文件已在本仓库 `cpp/third_party/onnxruntime/include` |
| **端上模型包** | 见 §5；不放进 `rawfile/models/` 也能用「导入模型」装进沙箱 |
| **签名** | 仓库**不含**任何 `.p12/.cer/.p7b`；用 DevEco 的自动签名或你自己的证书 |

### 4.2 构建 HAP

```powershell
# 1) 复制到 ASCII 路径（示例）
robocopy .\app "<BUILD_DIR>\app" /MIR /XD .hvigor .cxx build oh_modules

# 2) 构建（脚本会设好 DEVECO_SDK_HOME / NODE_HOME 并调 hvigor）
powershell -ExecutionPolicy Bypass -File .\tools\build.ps1

# 产物
#   <BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap
```

`tools\build.ps1` 里的路径按自己机器改（DevEco 安装位置、`$project`）。
改过 `rawfile/` 之后建议先删 `entry/build/default/intermediates/res` 再构建，否则资源可能不刷新。

### 4.3 装到设备

```powershell
$hdc = '<DevEco SDK>\default\openharmony\toolchains\hdc.exe'
& $hdc list targets
& $hdc install -r .\entry-default-signed.hap
& $hdc shell hilog | Select-String "SYNTH OK"     # 合成成功标志
```

模拟器与真机的完整步骤、常见报错见 [`docs/EMULATOR.md`](docs/EMULATOR.md) 与 [`docs/DEPLOY.md`](docs/DEPLOY.md)。

### 4.4 桌面先验证（不需要鸿蒙设备）

开发时用过一条「先在本机 Chrome 用 ONNX Runtime Web(WASM) 跑通同一份推理代码，再搬进 ArkWeb」的捷径：

```powershell
# 需要一个 web/ 目录（本仓库未收录，原因见下）
python .\tools\serve.py 8765
# 浏览器打开 http://127.0.0.1:8765/index.html?model=<id>&key=<key>
```

`tools/serve.py` 只是**静态服务器 + `/save` 回传**，它服务的 `web/` 目录（`index.html` +
`vits-core.js` + `ort/*.wasm` 11 MB + `models/*.onnx` 约 245 MB）**未包含在本仓库**：
体积远超预算，且那些 ONNX 属于模型权重（见 `NOTICE.md`）。
若需要复现桌面对拍，请自己准备 `web/`（`index.html`、`vits-core.js` 可从 `docs/ARCHITECTURE.md` §3
描述的结构与 `app/entry/src/main/ets/vits/*.ets` 里的调用顺序重建，ONNX 用 §5 的导出流程生成）。

---

## 5. 端上模型包（最重要的运维概念）

**一个角色 = 一个 zip**，解压后就是一个模型目录。App 里「导入模型」→ 文件选择器 → 选中 zip → 自动校验 → 完成。
**不需要重新编译 App**。

```text
<model_pack>/
├── model.json              清单：id / 名称 / 符号表 / 分档 / 必需文件 / dur 方式
├── text2mel.ms             （或 .onnx）
├── dur.ms                  teacher 时长（或 LUT 表）
├── mel2wav.t128.ms  t256.ms  t512.ms  t1024.ms
└── g2p/*.json              可选，缺省用 App 内置词典
```

生成方式（在 PC 上，需要 `vits-upgrade` 那套环境）：

```powershell
# A. 从 registry 里的模型名（推荐；会自洽校验 config + 权重）
python .\tools\make_ondevice_model.py --registry-name <model_id> --out .\packs

# B. 从任意「经典 VITS 目录」（config + G_*.pth）
python .\tools\make_ondevice_model.py --vits-dir <dir> --out .\packs

# C. 从已导出的 ONNX（text2mel 必须是「dur 作为输入」那一版）
python .\tools\make_ondevice_model.py --onnx-dir <dir> --out .\packs

# 只带 128 / 256 两档（包从约 197 MB 降到约 124 MB）
python .\tools\make_ondevice_model.py ... --tiers 128,256

# 离线检查一个包（不需要设备）
python .\tools\make_ondevice_model.py --inspect .\packs\<id>.zip
```

推出到设备（`hdc shell` 没有写权限，必须 `file send`）：

```powershell
& $hdc file send .\packs\<id>.zip /data/local/tmp/<id>.zip
# 然后在 App 里：模型区「导入模型」→ 浏览 → 下载 → 勾 <id>.zip → 完成
```

### 哪些模型能装

| 能装 | 不能装 |
|---|---|
| 经典 VITS（22.05 kHz，`config.json` + `G_*.pth` 的 MoeGoe/旧 VITS 目录） | GPT-SoVITS 系列（v1/v2/v2Pro/v2ProPlus） |
| 已按本项目导出的 `text2mel` + `mel2wav` ONNX | 任意第三方 ONNX（符号表 / 张量名不匹配） |

---

## 6. 已验证能力（真机 HOP-AL10 / API 26 / 16 GB）

| 项 | 结果 |
|---|---|
| 离线合成 | ✅ hilog `SYNTH OK`；冷启动到出声约数秒 |
| 端上 G2P 中文 | ✅ 与桌面对齐率 **99.55%**，真机不一致率 **0.45%** |
| 端上 G2P 日文 | ✅ 与桌面对齐率 **99.24%**，真机不一致率 **0.76%** |
| 模型导入 / 切换 / 删除 / 重装 | ✅ 全部有回归记录 |
| 长文本分句（数百字） | ✅ |
| 时长头 / 分档 mel2wav / 降级容错 | ✅ |
| ONNX Runtime 路径（`.onnx`） | ✅ 可作为 `.ms` 的替代 |
| **NPU 加速** | ❌ **证伪**：MindSpore Lite NNRT delegate、NNRt 直连两条路线都拿不到硬件，见 `docs/NPU_PROBE.md` |

---

## 7. 限制

1. **不含模型**：`rawfile/models/` 为空，`entry/libs/*/libonnxruntime.so` 也没有 —— 按 §4.1 / §5 自行放置。
2. **不含签名材料**：`app/build-profile.json5` 里的签名字段是 `<SIGNING_MATERIAL>` 占位符。
3. **日文汉字词典未入库**：`rawfile/g2p/ja_kanji.json`（11.7 MB）由 `tools/g2p_kanji_build.py` 生成
   （需要 MeCab/IPADIC 词源）。缺它时日文退化为**假名可用、汉字受限**（App 会打
   `ja_kanji load failed (kana only)`）；`ja_kanji_solo.json` 已在库中。
4. **英文 G2P 未实现**（中文 / 日文可用）。
5. **语速不可自由调节**：时长来自 teacher 逐 token 时长，属于取舍不是 bug。
6. **int8 动态量化在 ORT Web(WASM) 上不可用**（缺 `ConvInteger` 内核）；量化请走静态 QDQ 或 fp16。
7. 工程路径不能含中文（hvigor 限制）；`tools/*.ps1` 为了同样原因全部写成 ASCII。
8. `tools/*.ps1` 与部分脚本里的 `<DEVICE_SN>` / `<BUILD_DIR>` / `<USER>` 是脱敏占位符，跑之前替换。
9. 本仓库的 `docs/evidence/`（截图 / 录音 / hilog）**没有发布**。

---

## 8. 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 端上可行性论证、实测 RTF、为什么不用 GPT-SoVITS |
| [`docs/HANDOFF.md`](docs/HANDOFF.md) | 交接总表 §0–§23：NAPI、静态重导出、add_blank、G2P、导入/删除、长文本、时长头、ORT |
| [`docs/HANDOFF_NATIVE.md`](docs/HANDOFF_NATIVE.md) | NAPI 原生推理路径细节 |
| [`docs/HANDOFF_ORT.md`](docs/HANDOFF_ORT.md) | ONNX Runtime 路径细节 |
| [`docs/G2P_MULTI.md`](docs/G2P_MULTI.md) | 通用端上 G2P：IPA 与罗马字双前端、符号表解耦、守卫 |
| [`docs/REGRESSION.md`](docs/REGRESSION.md) | 全量回归报告（逐项 PASS/FAIL + 复现命令） |
| [`docs/EMULATOR.md`](docs/EMULATOR.md) | 模拟器 / 真机部署与验证 |
| [`docs/DEPLOY.md`](docs/DEPLOY.md) | 首次部署：签名、构建、安装、权限 |
| [`docs/NPU_PROBE.md`](docs/NPU_PROBE.md) | NPU 加速探测：三条路线的完整证伪过程与数据 |

---

## 9. 许可

代码 MIT（见 [`LICENSE`](LICENSE)）。模型权重、训练数据与角色音色不属于本仓库，权利归各自所有者，
**仅个人研究用途**，不得商用或二次分发。详见 [`NOTICE.md`](NOTICE.md)。
