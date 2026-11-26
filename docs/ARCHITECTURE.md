# VITS 端上推理 · 架构与可行性

> 独立项目：**不依赖、不修改** `<OTHER_PROJECT>`、`<OTHER_PROJECT>` 及其签名材料。
> 目标：让鸿蒙设备**离线**跑 VITS 合成，不经过 PC。

## 1. 实测数据（本机 Chrome headless，ONNX Runtime Web + WASM，单线程）

| 指标 | Tong fp32 | 说明 |
|---|---|---|
| 模型体积 | text2mel 27.1 MB + mel2wav 88.4 MB = **115.5 MB** | 22.05 kHz 经典 VITS |
| 会话加载 | **940 ms** | 域名首帧，可进程内缓存 |
| text2mel | **49 ms** | 40 tokens → 106 mel 帧 |
| mel2wav | **1448 ms** | 106 帧 → 1.23 s 音频 |
| 端到端 | **2.44 s** | 音频 1.23 s |
| **RTF** | **1.18** | 单线程 WASM，x86 桌面 |

int8 动态量化版 **在 ORT Web(WASM) 上不可用**：
`Could not find an implementation for ConvInteger node` —— JS/WASM EP 没有 `ConvInteger` 内核。
端上若想量化，需要用**静态 QDQ**（带校准数据）或 fp16，不能直接用 `quantize_dynamic` 产物。

### 推到设备的估算

设备：**HUAWEI HOP-AL10，arm64，16 GB RAM，API 26，9 核**。

- 内存：权重 ~115 MB（fp32）+ 激活峰值估计 300–600 MB → 16 GB 完全够；
- 算力：ARM 大核与桌面 x86 单核大致同档或略低（WASM 无 SIMD 多线程时降 1.5–2×），
  预计 **RTF 1.8–2.5** → 3 秒语音约 6–8 秒算完；
- 结论：**离线可用**，属于「按一下等一下」的交互，不适合实时对话流式。

## 2. 为什么用经典 VITS，而不是现在的 GPT-SoVITS v1.2.0

| 方案 | 端上可行性 | 原因 |
|---|---|---|
| **经典 VITS（22.05 kHz）** | ✅ 已实测跑通 | 纯前馈：text2mel + mel2wav，两个 ONNX 图，无需 BERT |
| GPT-SoVITS v2Pro（当前交付模型） | ❌ 不建议 | ① s2 需要 `chinese-roberta-wwm-ext-large`（651 MB）的 BERT 特征做输入；② s1 是**自回归 GPT**，端上要跑几十步解码，且 v2Pro 没有现成 ONNX 导出；③ 还需 hubert 提取参考音；④ 三件套合计 >1 GB，解码循环在 JS 里极慢 |

> 若一定要端上跑 GPT-SoVITS，唯一现实路径是**把 BERT 换成小模型再重训**，属于新训练项目，不在本次范围。

## 3. 端上结构（ArkWeb + WASM）

```text
鸿蒙 APP（ArkTS）
  └─ Web 组件（ArkWeb ≥ Chromium，支持 WASM/SIMD）
       ├─ index.html + vits-core.js      ← 与桌面验证页同一份代码
       ├─ ort/ort.wasm.min.js + .wasm    ← ONNX Runtime Web 1.22（11 MB）
       ├─ models/*.onnx                  ← 每个角色 115 MB（fp32）
       └─ test_ids.json / g2p 表          ← 文本前端
```

为什么用 ArkWeb 而不是 NAPI 原生 ORT：
1. 不需要交叉编译 ONNX Runtime（OpenHarmony 没有官方预编译包，自建要 NDK+CMake，风险高）；
2. Web 组件就是 Chromium，桌面上验证过的**同一份 JS 直接可用**，回归成本最低；
3. 缺点：比原生慢 2–3 倍；若后续要提速度，再换 NAPI（`ohos_onnxruntime` 社区库或自编）。

## 4. 还没解决的部分：文本 → 音素

端上合成需要把用户输入变成 68 个符号的音素 ID。现状与计划：

| 部分 | 状态 | 方案 |
|---|---|---|
| 音素 ID 生成（桌面） | ✅ 已有 | `vits-upgrade/text` 包（pypinyin + 中日规则） |
| 端上 G2P（中文） | ✅ **已实现（真机验收）** | pypinyin 导出「汉字→拼音」字典 + 声母韵母→IPA；与桌面对齐率 **99.55%**，真机不一致率 **0.45%**（差异为未移植 jieba 词间空格） |
| 端上 G2P（日文） | ✅ **已实现（真机验收）** | 假名→IPA 规则表（50 音 + 拗音 + 长音）；对齐率 **99.24%**，真机不一致率 **0.76%**（差异为助词 は/へ、ん 同化与重音标记） |
| 端上 G2P（英文） | ⏳ 低优先 | 可选词典，当前不支持 |

G2P 已完成：验证页可直接输入任意中/日文本；预生成的 `test_ids.json` 仍保留，用于 ONNX 链路对拍与回归。
详见 `docs/evidence/g2p_consistency.md` 与 `docs/HANDOFF.md` §16。

## 5. 风险与对策

| 风险 | 说明 | 对策 |
|---|---|---|
| ArkWeb 的 rawfile 取大文件 | 115 MB 模型放 rawfile，首次读取较慢 | 首次启动拷到沙箱 `filesDir` 再加载；或按角色分包 |
| WASM 多线程 | 需 `crossOriginIsolated`，ArkWeb 内对 COOP/COEP 支持不确定 | 先单线程；实测够用再优化 |
| 量化不可用 | ORT Web 无 `ConvInteger` | 走静态 QDQ 或保持 fp32 |
| 音频播放 | 22.05 kHz PCM16 WAV | AVPlayer 支持；或改写成 48k 重采样后再播 |
| 包体 | 三个角色 345 MB | 按需下载/单角色打包，或后续压成 fp16（约一半） |

## 6. 可执行路线

1. **P0（已完成，桌面验证）**：WASM 端上推理链路跑通，RTF 1.18 / int8 不可用的结论；
2. **P1**：端上 G2P（中文优先）+ 单角色模型，打包 HAP 装到设备实测 RTF；
3. **P2**：性能优化（fp16 / 多线程 / 必要时 NAPI 原生 ORT）；
4. **P3（可选）**：把 UI 做成和 `VITS Studio.exe` 一致的三角色选择界面。
