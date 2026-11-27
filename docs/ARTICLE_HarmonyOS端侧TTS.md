# 为鸿蒙生态补一块砖：端侧语音合成全链路实践

## 从 MindSpore Lite 死锁到 RTF 0.62

> 一个把经典 VITS 语音合成完整跑在鸿蒙手机上的工程记录。
> 设备：HUAWEI HOP-AL10 / HarmonyOS 7.0（API 26）/ Kirin 9030 Pro / 16 GB
> 代码：<https://github.com/CI404/vits-studio-harmony>（MIT，模型权重不入库）

---
## 目录

- **0.** 为什么值得写
- **1.** 最终效果
- **2.** 架构
- **3.** 坑 1：ArkTS Kit 的 `Model.predict()` 会死锁
- **4.** 坑 2：`add_blank` 是隐形杀手
- **5.** 坑 3：动态 shape 与 `NonZero/GatherND`
- **6.** 坑 4：固定 1024 帧 = 94% 空算
- **7.** 坑 5：符号表越界是静默错误
- **8.** 端上 G2P：比推理更难补的部分
- **9.** 坑 6：时长精度——把 dp 头搬上端
- **10.** 坑 7：NPU —— 我们测了什么、没测到什么
- **11.** 工程化：模型包与双引擎
- **12.** 踩坑清单（可直接抄）
- **13.** 数据汇总
- **14.** 结语

---

## 0. 为什么值得写

HarmonyOS 生态里图像、LLM 的端侧推理已经有不少实践，**但语音合成（TTS）几乎是空白**：

- 官方 AI 框架（MindSpore Lite Kit / NNRt）文档主要面向 CV 与分类模型；
- VITS 这类声码器图很大（本文模型 `mel2wav` 单图 88 MB、约 170.8 GFLOP），
  直接照搬 Android 的 TFLite/ONNX 方案会踩一串鸿蒙特有的坑；
- 中文/日语的前端（G2P）在端上几乎没有现成实现。

本文把踩过的 8 个坑按「现象 → 根因 → 解法」写清楚，附全部实测数据。

---

## 1. 最终效果

| 指标 | 数值 |
|---|---|
| 模型加载 | 242 ms（两张图：text2mel + mel2wav） |
| 文本 → 梅尔 | 140–171 ms |
| 梅尔 → 波形（T256 档） | 1.64–1.76 s / 2.67 s 音频 |
| **端到端 RTF** | **0.62–0.67** |
| 长文本 | 993 字 → 33 段 → 129.35 s 语音，内存 +0.6% |
| 包体积 | 无模型 50.6 MB / 含单角色模型 293 MB |

对比起点：第一次跑通时 RTF 是 **13.06**（固定 1024 帧档位空算 94%），优化后降了 20 倍。

---

## 2. 架构

```
ArkTS UI
   │  文本
   ▼
G2P（纯 ArkTS：中/日音素化 + 汉字词典）      ← 坑 5
   │  音素 id（add_blank 形态）
   ▼
NAPI（libvitsms.so / libortms.so）            ← 坑 1
   │  张量
   ▼
MindSpore Lite NDK  ── text2mel.ms ──► m_p / logs_p / y_mask
   │                                    │ 采样：z = m_p + exp(logs_p)·ε·0.667
   │                                    ▼
   └──────────────────────────── mel2wav.t{128,256,512,1024}.ms → PCM
                                             ← 坑 4（分档）
```

两条推理路径可共存：`.ms`（MindSpore Lite，默认）与 `.onnx`（ONNX Runtime，免转换）。

---

## 3. 坑 1：ArkTS Kit 的 `Model.predict()` 会死锁

### 现象

```ts
const outputs = await model.predict(inputs);   // 永不返回
```

系统判定应用冻结：

```
THREAD_BLOCK_6S  appfreeze-com.vitsstudio.ondvice
```

CPU 占用 **0%**——不是慢，是死锁。真机与模拟器一致，静态 shape 与动态 shape 模型都复现。

### 根因

ArkTS 侧 Kit 的 `predict` 在内部线程模型与 NAPI 回调之间存在阻塞，
调用发生在 UI 线程时直接卡死事件循环。

### 解法：下沉到 NAPI，自己在子线程跑

```cpp
// 伪代码：napi_async_work 里再起一条 std::thread
napi_create_async_work(env, nullptr, resourceName,
  [](napi_env, void* data) {
      auto* d = static_cast<Work*>(data);
      std::thread t([d]{
          d->session.Run(...);      // 真正的推理
          d->done = true;
      });
      t.detach();
      // work 线程只等待完成信号，不阻塞 JS 线程
  }, ...);
```

要点：

- 推理放在**独立 pthread**，JS 线程只等 Promise；
- 用 SDK 自带的 `libmindspore_lite_ndk.so`（C API），而不是 ArkTS Kit；
- 真机日志里能区分线程：`[napi] ... 线程=390180083856`（不是 JS 线程）。

> 补充：**一个 .so 只能注册一个 NAPI 模块**。我们把 MindSpore Lite 与 ONNX Runtime
> 拆成 `libvitsms.so` / `libortms.so` 两个库，互不拖累。

---

## 4. 坑 2：`add_blank` 是隐形杀手

### 现象

同一句日语，合成出来只有 **0.685 秒**，听起来像被截断。

### 根因

训练配置里 `data.add_blank = true`：模型的输入不是音素序列本身，
而是**音素与 0 交替**的序列：

```
N 个音素  →  2N + 1 个 token
40 音素   →  81 token
```

我们最初喂的是 40 个裸 id，属于**分布外输入**，模型只能吐出约一半长度。

### 实测对比

| 输入形态 | mel 帧数 | 音频时长 |
|---|---|---|
| 40 id（裸音素） | 126 | 1.463 s |
| **81 token（含 0）** | **230** | **2.670 s** |

### 判据

```
token 数 = 2 × 音素数 + 1
```

遇到「音频偏短」先检查这个，能省几小时。

---

## 5. 坑 3：动态 shape 与 `NonZero/GatherND`

### 现象

```text
ERROR InferShape fail!  node: /dp/flows.7/GatherND
ERROR RunGraph failed : -1
```

转换器在预推理阶段就失败；跳过预推理后加载也会崩。

### 根因

VITS 的随机时长预测器（`StochasticDurationPredictor`）内部是**单调分段样条**，
其实现包含数据相关 shape 的算子：`NonZero`、`GatherND`、`ScatterND`、`GatherElements`。
MS Lite 的 CPU 后端**不支持数据相关 shape**，整图无法构建。

### 解法：静态重导出

1. 摘掉整个 `/dp/**`（21 个 `NonZero`、15 个 `GatherND`、30 个 `ScatterND` 全在里面）；
2. 把时长改成**运行时输入** `dur[1,512]`：
   `w = dur * x_mask * length_scale`；
3. 对齐展开改成静态 mask 算术（`cumsum + broadcast compare + matmul`）；
4. 样条里的布尔索引改 `onehot` 选 bin；
5. `masked_fill` 的 6 个 `Where` 改 `cond*X + (1-cond)*Y`；
6. `Pow(x, 2)` 改 `Mul(x, x)`（转换器没有 `Pow` 的 CPU 内核）。

### 等价性验证

teacher 输入、`noise_scale_w=0` 下：

```
m_p / logs_p / y_mask   max|Δ| = 0.000e+00      ← 逐位相同
mel 帧数 109 = 109
```

转换后端上 `.ms` 与桌面 ONNX Runtime 的 `m_p` min/max/mean 完全一致。

> 注意：**不能「只导 cond + 线性头」**。本模型的 `dp` 是随机样条版，
> 没有直接输出 `logw` 的线性头；`noise_scale=0` 时样条仍作用在 0 上。
> 丢掉 flow ⇒ `logw ≡ 0` ⇒ 每个音素 1 帧（实测日语 −57%）。

---

## 6. 坑 4：固定 1024 帧 = 94% 空算

### 现象

可以合成，但 `mel2wav` 要 **8.77 秒**，RTF 13。

### 根因

静态图必须固定 `T_mel = 1024`，而一句话通常只有 60–250 帧，
**剩下的帧算的是垃圾**（mask 外能量 RMS 0.44）。

### 解法：分档 + 按需选档

导出 4 个档位，运行时按 `y_lengths` 选最小够用档：

| 档位 | 真机 `mel2wav` 耗时 |
|---|---|
| T128 | 777 ms |
| T256 | 1838 ms |
| T512 | 4034 ms |
| T1024 | 8244 ms |

T128 与 T256 在重叠区间的输出 **SNR 60.8 dB**（几乎无差异），可安全降档。

效果：**RTF 13.06 → 0.62**。

---

## 7. 坑 5：符号表越界是静默错误

### 现象

导入另一个模型后能出声，但「念的内容不对」——不是噪音，是像语音但词不对。

### 根因

端上 G2P 产出的是 **68 符号表**的 id（最大 67），
而导入的模型是 **52 符号表**。直接喂进去会**越界读 embedding**，
MS Lite **不报错**，只读越界内存：

| | 帧数 | 音频 |
|---|---|---|
| 越界（错的） | 166 | 1.927 s |
| 正确 | 247 | 2.868 s |

### 解法

1. G2P 只产出**音素串**，id 映射用**模型自己的 `symbols`** 做贪心最长匹配；
2. 模型没有的音素**丢弃并计数**，绝不越界；
3. 加守卫：cleaner 已知 **且** 丢弃比例 ≤30% 才走 G2P，否则回退到包内示范句并提示。

---

## 8. 端上 G2P：比推理更难补的部分

### 双前端

不同模型训练时的文本前端不同，音素**语系**也不同：

| cleaner | 音素风格 | 示例 |
|---|---|---|
| `cjke_cleaners2` | IPA | `ko↑nn^itʃiwa` |
| `zh_ja_mixture_cleaners` | 罗马字 | `ko N n i ch i w a` |

只换符号表是错的，必须**两套前端**并存，按 `model.json.cleaner` 分发。

### 日语汉字

直接解析桌面 cleaner 用的 `open_jtalk` 词典（`sys.dic`）生成压缩词表：

- 38.2 万词条 + 4419 单字兜底，**12.33 MB**
- Jōyō 汉字 **2136/2136** 覆盖，200 字读音正确率 **97.5%**
- 最长匹配 + 「汉字锚点」纠错，修掉跨词假词条（`さい少` 之类）

### 实测一致性（50 句 vs 桌面 Python 前端）

| 语言 | 字符不一致率 |
|---|---|
| 中文 | **0.45%** |
| 日语 | **0.76%** |

---

## 9. 坑 6：时长精度——把 dp 头搬上端

### 现象

用「按语言统计的线性时长表」时，中文误差平均 **12.8%**，只有 2/9 句 <10%。

### 解法

把 `dp` 的**确定性路径**整体导出成 `dur.ms`：
输入 `x[1,512] + x_lengths` → 输出 `logw[1,512]`，端上先跑它得到每音素帧数。

> 代价是真实的：必须含 `enc_p`（6.4 M 参数），
> 所以 `dur.ms` 有 **32.5 MB**、耗时 **136–157 ms/句**。
> 「几百 KB / <50 ms」是不可能的。

### 效果

| 指标 | 线性表 | `dur.ms` |
|---|---|---|
| 中文 <10% 句数 | 2/9（12.8%） | **9/9（0.00%）** |
| 日语 <10% 句数 | 8/9 | **9/9（0.00%）** |
| 设备 vs 桌面 `dp(noise=0)` | 逐条不同 | **18/18 帧数完全相等** |

---

## 10. 坑 7：NPU —— 我们测了什么、没测到什么

> 先纠正一个常见误判：**第三方应用并非拿不到 NPU**。HarmonyOS 通过 MindSpore Lite Kit、
> Neural Network Runtime Kit（NNRt）、CANN Kit 三个公开 Kit 向应用开放 NPU 能力，
> 个人开发者实名后即可使用，不需要企业资质或白名单申请。
> 我们自己的日志里就有 `init hiai foundation success` 与
> `HIAI_Foundation_IsNpuSupport: "support NPU"`——权限从来不是障碍，图才是。

### 10.1 测过：整图卸载（所有算子交给 NPU）

把图按 DDK 的口味改写后（`Split→Slice`、负 stride 的 flip 改 1×1 Conv、fp32、
conv 外层用 Reshape 而不用 `ExpandDims`），NPU 构建成功：

```text
ModelBuildFromFile: 0
NNRT vs CPU 数值: SNR 96.55 dB, corr 0.9999999994
相邻跳变、频带能量一致，听感无差异
```

但更慢：

| 候选 | CPU | NNRT | 加速比 |
|---|---|---|---|
| T256 整图 | 1991 ms | **2695 ms** | **0.739×** |
| T8（最小档） | 79 ms | 12 ms | 6.58×，但**输出是噪声**（SNR −13.79 dB） |

结构性原因：模型约 **170.8 GFLOP**，其中 decoder 占 **97.9%**、`/flow/*` 只占 **2.1%**。
能被 NPU 高效执行的耦合层本来就不是瓶颈；再加上冷启动多 2.0 s 的 DDK 编译。

### 10.2 没测到：NPU + CPU 异构（官方推荐形态）

官方文档的写法是**同时加入 NNRt 与 CPU 两个设备**，让 NPU 不支持的算子自动回退：

```cpp
OH_AI_CreateNNRTDeviceInfoByType(OH_AI_NNRTDEVICE_ACCELERATOR);  // NPU 优先
OH_AI_ContextAddDeviceInfo(ctx, nnrt_device_info);
OH_AI_DeviceInfoCreate(OH_AI_DEVICETYPE_CPU);                    // 回退 CPU
OH_AI_ContextAddDeviceInfo(ctx, cpu_device_info);
```

我们第一次尝试**只加了 NNRt**，于是 `Split`、`ExpandDims`、fp16 输入这些
DDK 不接受的部分直接导致构建失败：

```text
HIAI_DDK_MSG: "the source op [/flow/flows.6/Split] must has only one output"
NNRt_HiAIAdapter: BuildImpl from lite graph failed
```

这**不是 NPU 不可用**，而是没有回退去处。异构配置下，这些算子会落到 CPU，
decoder 的大量 Conv 仍可能上 NPU——是一个**可以预期的加速场景，但我们尚未完成有效测量**。

### 10.3 结论（准确版）

| 判断 | 状态 |
|---|---|
| 第三方应用能否使用 NPU | **能**（三个公开 Kit，个人实名即可，无白名单） |
| 整图卸载到 NPU | 测过：比 CPU 慢 35%，小尺寸还有精度风险 |
| NPU + CPU 异构（部分卸载） | **未完成验证，值得复测** |
| 现阶段的工程建议 | CPU 路径 RTF 0.62 已可用；NPU 先复测异构再下结论 |

> 教训：不要用「一次失败的配置」去否定整条硬件通路。我们最初正是只加 NNRt、
> 看到构建失败就写下「NPU 不可用」，这是错的。

## 11. 工程化：模型包与双引擎

### 「目录即模型」

```text
<id>.zip
├─ model.json          # id/speaker/language/symbols/tiers/add_blank/cleaner
├─ text2mel.ms
├─ mel2wav.t{128,256,512,1024}.ms
├─ dur.ms              # 可选，时长头
└─ g2p_dur_{ja,zh}.json
```

或 ONNX 包（免转换）：

```text
├─ text2mel.onnx + mel2wav.onnx（动态）
```

导入走系统文件选择器，解压到 `filesDir/models/<id>/`，可删除、可切换。

### 上传受限的绕法

`hdc shell`（uid 2000）写不进设备 `Download/`，但 **`hdc file send` 由 hdcd 执行可以写**；
App 全程仍走 picker，无旁路。

---

## 12. 踩坑清单（可直接抄）

| 坑 | 判据 / 解法 |
|---|---|
| `predict()` 死锁 | 改 NAPI + 独立线程 |
| 音频偏短 | 检查 `add_blank`，token = 2N+1 |
| `NonZero/GatherND` 不支持 | 摘掉随机时长预测器，时长改输入 |
| `Pow` 无内核 | 重写为 `Mul` |
| 转换卡在预推理 | `--inputShape` 固定形状 |
| int8 量化不可用（ORT Web） | 缺 `ConvInteger`，改用 fp32/fp16 |
| 符号表不匹配 | 用模型自己的 symbols + 丢弃计数 + 守卫 |
| 声码器空算 | 分档，按 `y_lengths` 选最小档 |
| NPU 只加 NNRt 会构建失败 | 必须同时加 CPU 设备做异构回退 |
| 华为设备不认 OpenHarmony 证书 | 必须 AGC 签发；调试 profile 绑 UDID |

---

## 13. 数据汇总

| 项目 | 数值 |
|---|---|
| 设备 | HOP-AL10 / API 26 / Kirin 9030 Pro / 16 GB |
| 模型 | 经典 VITS，22.05 kHz，hop 256 |
| 图大小 | text2mel 28.6 MB / mel2wav 45–49 MB（分档） |
| 首次加载 | 242 ms |
| `text2mel` | 140–171 ms |
| `mel2wav`（T256） | 1.64–1.76 s |
| RTF | **0.62–0.67** |
| G2P 一致性 | 中文 0.45% / 日语 0.76% |
| 时长精度 | 0.00%（`dur.ms`） |
| NPU | 整图卸载 0.739× CPU；NPU+CPU 异构待测 |

---

## 14. 结语

端侧 TTS 在鸿蒙上不是「能不能跑」的问题，而是**一串框架细节**：

- 运行时（死锁、线程、NAPI 拆分）
- 图（数据相关 shape、算子缺失、静态化）
- 前端（双音素体系、汉字词典）
- 数值（时长头必须含 `enc_p`）
- 硬件（NPU 要看 FLOP 结构，不是看有没有）

本项目把这些都跑通并开源了。如果你也在做鸿蒙端侧语音，欢迎直接复用或提 Issue。

- 代码：<https://github.com/CI404/vits-studio-harmony>
- 文档：`docs/HANDOFF.md`（§0–§23 完整技术档案）、`docs/IMPORT_FORMAT.md`
- 桌面端同名工具：<https://github.com/CI404/vits-studio-desktop>

> 模型权重与角色音色不在仓库内，权利归各自所有者；本文仅记录工程方法与实测数据。
