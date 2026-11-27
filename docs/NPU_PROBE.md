# 鸿蒙（麒麟）设备 NPU 加速 VITS 推理 —— 探测结论

> **【2026-11-28 更正】** 本文档早期的「第三方应用无法使用 NPU」结论**不准确**。
> HarmonyOS 通过 MindSpore Lite Kit、NNRt、CANN Kit 三个公开 Kit 向所有应用开放 NPU，
> 个人开发者实名后即可使用，无需企业资质或白名单。我们日志中的
> `init hiai foundation success`、`HIAI_Foundation_IsNpuSupport: "support NPU"`
> 即为证据。真正的障碍是**图**（多输出 Split、负 stride、fp16）与**性能结构**
> （decoder 占 97.9% GFLOP），不是权限。
>
> 另需注意：本文的 NPU 测量均为「整图卸载」配置；官方推荐的是
> **NNRt + CPU 双设备异构**（不支持的算子回退 CPU），该配置我们**尚未完成有效测量**。
> 详见文末 §11 与 `docs/ARTICLE_HarmonyOS端侧TTS.md` 第 10 节。


> 任务性质：**可行性探测**（不是接入）。所有结论来自真机实测，可复现、可证伪。
> 探测工程：`D:\vits_npu\app`（从 `D:\vits_ondvice\app` 复制，未改动 `D:\vits_ondvice\app` / `D:\vits_ort\app`）。
> 探测日期：2026-11-26 18:06–18:08（Asia/Shanghai）。

---

## 0. 结论速览

| 路线 | 结论 | 卡在哪一层 | 关键证据 |
|---|---|---|---|
| **1. MindSpore Lite NNRT/NPU delegate** | ❌ **不可用（原始 `.ms`）；改写模型能跑但更慢 → 见 §11** | 原始图卡在 HiAI DDK IR 构建（`Split` 多输出算子不被接受）；按 §11 改写后可 `status=0` 真机出数，但 **0.74× CPU**（慢 35%）+ 小尺寸静默算错；legacy `kirin_npu` target 仍被 NDK 裁掉 | 原始：`status=-1`、`failed to serialize IR model`、`the source op[/flow/flows.N/Split] must has only one output`；§11 改写后：`status=0`、`loadMs=1996`、`predictMs 2695 vs CPU 1991`（0.739×）、T=8 时 `SNR=−13.79 dB / corr=0.0026` |
| **2. NNRt 直连 API** | ⚠️ **部分可用（只能"看见"，用不了）** | 设备确实枚举出 NPU，但 ①第三方/调试 HAP 被 SELinux 拒绝访问 `nnrt_device_service`，硬件 backend 注册失败；②SDK 无 ArkTS NNRt 绑定；③NNRt 只提供算子级建图 API，不能加载 `.ms` | `OH_NNDevice_GetAllDevicesID` 返回 1 个 `accelerator`：`NPU_ohos.boot.hardware.Kirin9030Pro_v2_0`；同时 `avc: denied { get } for service=nnrt_device_service ... scontext=o:r:debug_hap:s0`、`[BackendManager] RegisterBackend failed` |
| **3. 设备能力旁证** | ✅ **NPU 存在且对系统可见** | —（这是"设备有 NPU"的正面证据，不是"我们能用"的证据） | NNRt 设备名 `NPU_ohos.boot.hardware.Kirin9030Pro_v2_0` + `HIAI_F`；HiAI DDK 初始化成功（`init hiai foundation success.`，`DDK pipe is HCL.`，`version is 109.636.120.010`） |

**一句话总结：手机上有麒麟 9030 Pro 的 NPU，系统里 NNRt/HiAI DDK 也在跑；但第三方 HAP 拿不到 `nnrt_device_service`，原始 `Tong.mel2wav.t256.ms` 也过不了 HiAI DDK 的图序列化（4 个多输出 `Split`）。按 §11 把图改写（Split→Slice、flip→Conv、fp32、conv 包 Reshape）后 NNRT 确实在真机上跑通了（`status=0`、数值 SNR 96.55 dB），但**比 4 线程 CPU 慢 35%**（2.69 s vs 1.99 s）、冷启动多 2.0 s 编译、T=8 小尺寸还会静默算错——所以仍然不能接入。**

---

## 1. 环境与实测对象

| 项 | 值 |
|---|---|
| 真机 | `6HT0226609000702`，HUAWEI HOP-AL10（`const.product.model`） |
| 系统 | HarmonyOS `HOP-AL10 7.0.0.111(SP12C00E111R4P4)`，API `26` |
| hardwareversion | `HL1DTHM`（`const.product.hardwareversion`） |
| ABI | `arm64-v8a` |
| SoC / NPU | 由 NNRt 设备名旁证：**Kirin 9030 Pro**（`NPU_ohos.boot.hardware.Kirin9030Pro_v2_0`） |
| 模拟器对照 | ❌ 未做：`127.0.0.1:5555` 当时为 `Offline`；且其 x86_64 架构下 NNRt/NPU 必然不可用，无对照价值 |
| hdc | `C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe` |
| 推理库 | `libvitsms.so`（NAPI）→ `libmindspore_lite_ndk.so`（SDK sysroot 提供，打包进 HAP） |
| 被测模型 | `Tong.mel2wav.t256.ms`（47,133,864 B，静态 `T_mel=256`，输出 65,536 samples ≈ 2.97 s @22.05 kHz） |
| 探测工程 | `D:\vits_npu\app`，构建 `entry-default-signed.hap`（246,290,620 B），`hdc install -r` 成功 |

**探测代码（都是新增文件/新增函数，未改 `G2p*.ets`、`Index.ets`、`NativeVits.ets`）**

- `entry/src/main/cpp/npu_probe.cpp`：`npuEnvProbe()` —— 设备目标探测 + NNRt `dlopen` 枚举 + MindSpore Lite NNRT 设备枚举。
- `entry/src/main/cpp/vitsms.cpp`：新增 `loadModelEx(path, opts)`（`target = cpu | gpu | kirin_npu | nnrt`，可指定 `nnrtName/nnrtType/perfMode/priority`），生产路径 `loadModel()` 原样未动。
- `entry/src/main/ets/vits/NpuProbe.ets`：探测编排、CPU/NPU 同输入对比、指标计算、WAV 落盘。
- `entry/src/main/ets/entryability/EntryAbility.ets`：UI 起来 2 s 后触发一次探测。

**一次启动的耗时结构**：`init` → `npuEnvProbe` → CPU 基线（load 140 ms + 3 次 predict）→ NNRT 尝试 #1 → NNRT 尝试 #2 → `kirin_npu` target 支持性检查 → 对比/落盘。整轮 `done in 5874ms`。

---

## 2. 路线 1：MindSpore Lite 的 NNRT/NPU delegate ❌

### 2.1 能枚举出什么

`npuEnvProbe()` 报告（原文，`npu_probe_report.txt` 第 3 行）：

```json
{
  "deviceInfoCreate": [
    {"type":0,"name":"cpu","created":true},
    {"type":1,"name":"gpu","created":true},
    {"type":2,"name":"kirin_npu","created":true},
    {"type":60,"name":"nnrt","created":true}
  ],
  "nnrtLib": "libneural_network_runtime.so",
  "nnrtError": "",
  "nnrtDevices": [
    {"id":13101848991229883632,"name":"NPU_ohos.boot.hardware.Kirin9030Pro_v2_0","type":3,"typeName":"accelerator"}
  ],
  "msliteNnrtDevices": [
    {"id":13101848991229883632,"name":"NPU_ohos.boot.hardware.Kirin9030Pro_v2_0","type":3},
    {"id":8987859593747354028,"name":"HIAI_F","type":3}
  ]
}
```

要点：

1. `OH_AI_DeviceInfoCreate()` 对 **cpu/gpu/kirin_npu/nnrt 四种类型都返回非空**——所以"能创建 DeviceInfo"**不等于"该 target 被支持"**，真正的门槛在 `Context` 校验（见 `IsValid# NPU is not supported.`）。API 设计上容易误判，记录在此。
2. `libneural_network_runtime.so` 在设备上**存在且可 dlopen**，`OH_NNDevice_GetAllDevicesID` 返回 `rc=0, count=1`，类型 `3 = OH_NN_ACCELERATOR`。设备名里的 `ohos.boot.hardware` 值为 `Kirin9030Pro`。
3. MindSpore Lite 自己的 NNRt 设备表里能看到 **2 个** accelerator：真正的 NPU 和 `HIAI_F`（华为 HiAI Foundation 虚拟设备）。

### 2.2 尝试 #1：`target=nnrt`，按类型选 ACCELERATOR（即真正的 `NPU_...Kirin9030Pro`）

结果（`npu_probe_report.txt`）：

```
NPU#1 nnrt/accelerator load ok=false loadMs=207 device=nnrt deviceId=13101848991229883632 perf=3 prio=2 status=4294967295 msg=ModelBuildFromFile failed status=-1
```

`status = 4294967295 = 0xFFFFFFFF = OH_AI_STATUS_LITE_ERROR`。hilog 原文（同一进程 `com.vitsstudio.ondvice`，pid 24402）：

```
18:08:40.784 W .../MS_LITE: [nnrt_delegate.cc:171] CheckNPUPrefix# strncmp: 13101848991229883632 failed, device_name: NPU_ohos.boot.hardware.Kirin9030Pro_v2_0
18:08:40.784 W .../MS_LITE: [nnrt_delegate.cc:765] InitNNCompilation# hiai_foundation is not nullptr, current device name prefix is not HIAI_F.
18:08:40.786 E .../NNRt: [NNCompiler] RestoreFromCacheFile failed, path is empty.
18:08:40.786 I .../HIAI_DDK_MSG: model_manager_impl.cpp CreateModelManager(530)::"DDK pipe is HCL."
18:08:40.786 I .../HIAI_DDK_MSG: hiai_foundation_dl_helper.c HIAI_Foundation_Init(53)::"init hiai foundation success."
18:08:40.786 I .../HIAI_DDK_MSG: hiai_plugin_version.c HIAI_MR_GetVersion(104)::"version is 109.636.120.010"
18:08:40.905 E .../HIAI_DDK_MSG: operator_impl.cpp SetInput(50)::"the source op[/flow/flows.6/Split] must has only one output"
18:08:40.908 E .../HIAI_DDK_MSG: operator_impl.cpp SetInput(50)::"the source op[/flow/flows.4/Split] must has only one output"
18:08:40.910 E .../HIAI_DDK_MSG: operator_impl.cpp SetInput(50)::"the source op[/flow/flows.2/Split] must has only one output"
18:08:40.912 E .../HIAI_DDK_MSG: operator_impl.cpp SetInput(50)::"the source op[/flow/flows.0/Split] must has only one output"
18:08:40.930 E .../HIAI_DDK_MSG: node_spec.cpp IsInputFullyLinked(170)::"Node /flow/flows.6/pre/Conv_unsqueeze_0 ExpandDims 0 not link input."
18:08:40.933 E .../HIAI_DDK_MSG: graph_impl.cpp SetInputs(47)::"Build Graph failed."
18:08:40.934 E .../NNRt_HiAIAdapter: [nodict]BuildImpl from lite graph failed, failed to serialize IR model.
18:08:40.948 E .../NNRt_HiAIAdapter: [nodict]Build from lite graph failed.
18:08:40.956 E .../NNRt: OH_NNCompilation_Build failed, fail to build compilation.
18:08:40.956 E .../MS_LITE: [nnrt_delegate.cc:772] InitNNCompilation# Build NNCompilation failed, ret: 1
18:08:40.957 E .../MS_LITE: [scheduler.cc:542] ReplaceDelegateKernels# Delegate prepare kernels failed.
18:08:40.962 E .../MS_LITE: [model_c.cc:259] OH_AI_ModelBuildFromFile# Built ms model from file failed, ret: Common error code.
```

**判读：失败发生在"把 MindIR 图序列化成 HiAI DDK IR"这一步，且原因是可定位的算子形态问题**——mel2wav 的 flow 模块里有 4 个 `Split`（`/flow/flows.{0,2,4,6}/Split`），HiAI DDK 的 `SetInput` 要求"上游算子只能有一个输出"，`Split` 多输出直接不合法，导致下游 `ExpandDims` 输入未连接，整图 `Build Graph failed`。

> 注意：这条 log 里 `hiai_foundation` 初始化是**成功**的（`init hiai foundation success.`、`DDK pipe is HCL.`、plugin 版本 `109.636.120.010`），说明**NPU DDK 通道本身是通的**，不是权限或驱动缺失；卡住的是图的可序列化性。

### 2.3 尝试 #2：`target=nnrt`，按名字选 `HIAI_F`

MindSpore Lite 自己提示"`hiai_foundation` 非空时要求设备名前缀是 `HIAI_F`"，所以用枚举到的第二个设备名精确重试（这是本路线第 2 次、也是最后一次加载尝试）：

```
NPU#2 nnrt/HIAI_F load ok=false loadMs=27 device=nnrt deviceId=8987859593747354028 perf=3 prio=2 status=4294967295 msg=ModelBuildFromFile failed status=-1
```

```
18:08:40.963 W .../MS_LITE: [cache_session.cc:286] IsKirinNPUWithOnlineInference# strncmp: 8987859593747354028 failed, device_name: HIAI_F
18:08:40.986 W .../MS_LITE: [nnrt_delegate.cc:171] CheckNPUPrefix# strncmp: 8987859593747354028 failed, device_name: HIAI_F
18:08:40.986 E .../MS_LITE: [nnrt_delegate.cc:237] BuildOfflineModel# not third party model
18:08:40.986 E .../MS_LITE: [scheduler.cc:542] ReplaceDelegateKernels# Delegate prepare kernels failed.
18:08:40.990 E .../MS_LITE: [model_c.cc:259] OH_AI_ModelBuildFromFile# Built ms model from file failed, ret: Common error code.
```

**判读：`HIAI_F` 走的是"离线模型"分支（`BuildOfflineModel`），只接受华为 DDK 预编译的第三方模型（`.om` 一类），不认我们的 MindIR `.ms`**——`not third party model` 是明确拒绝。这也解释了为什么它比 #1 快得多（27 ms，直接拒）。

### 2.4 附带：legacy `kirin_npu` target（能力检查，非模型实验）

```
CAP kirin_npu/target-support load ok=false loadMs=0 status=4294967294 msg=ModelBuildFromFile failed status=-2
```

```
18:08:40.990 E .../MS_LITE: [inner_context.cc:213] IsValid# NPU is not supported.
18:08:40.990 E .../MS_LITE: [inner_context.cc:116] Init# Context is not valid
18:08:40.990 E .../MS_LITE: [model_c.cc:259] OH_AI_ModelBuildFromFile# Built ms model from file failed, ret: NULL pointer returned.
```

`status = -2 = OH_AI_STATUS_LITE_NULLPTR`。**结论：随 SDK 分发的 `libmindspore_lite_ndk.so` 这个 build 里，`OH_AI_DEVICETYPE_KIRIN_NPU` 不被支持**（`IsValid` 直接判死，0 ms，连 session 都没建）。这一条与模型无关，是库本身的能力边界。

### 2.5 本路线结论

❌ **不可用**。（§11 的改写复测把图跑通了，但 0.74× CPU、T=8 静默算错，结论不变。）三层原因按"离成功由近及远"排列：

1. **算子形态**：mel2wav 图里 4 个多输出 `Split` 使 HiAI DDK IR 构建失败（`must has only one output`）。这是唯一"有可能被改掉"的一层。
2. **`HIAI_F` 只吃离线模型**：`BuildOfflineModel# not third party model`。
3. **NDK 不支持 NPU target**：`IsValid# NPU is not supported.`（与模型无关的硬边界）。

**尝试次数**：本路线共 2 次模型加载（`nnrt/accelerator`、`nnrt/HIAI_F`），符合"每条路最多 2 次"的约束；`kirin_npu` 只做了 0 ms 的 target 支持性检查、未跑模型。

**判据（可证伪）**：若这些 log 中任意一条不成立——例如 `ModelBuildFromFile` 返回 0 且 predict 正常出 65,536 samples——结论就要翻成"可用"。目前它是明确失败的，不是超时或权限误报。

---

## 3. 路线 2：NNRt 直连 API ⚠️

### 3.1 SDK 侧有什么、没有什么

| 检查 | 结果 |
|---|---|
| `sdk\default\openharmony\ets\api\@ohos.ai.nnrt.d.ts` | ❌ 不存在 |
| `sdk\...\ets\api\*NeuralNetwork*` / `*nnrt*` | ❌ 不存在 |
| `sdk\...\ets\kits\@kit.NeuralNetworkRuntimeKit.d.ts` | ❌ 不存在（`ets-loader\kit_configs` 里也没有） |
| `@ohos.ai.*` 全部 JS API | 只有 `@ohos.ai.mindSporeLite.d.ts` |
| `@kit.MindSporeLiteKit.d.ts` 里的 NNRt 能力 | ✅ 有 `getAllNNRTDeviceDescriptions()` + `Context.target=['nnrt']` + `NNRTDevice{deviceID,performanceMode,priority}` |
| 原生头文件 | ✅ `native\sysroot\usr\include\neural_network_runtime\{neural_network_runtime,neural_network_core,neural_network_runtime_type}.h` |
| 原生库 | ✅ `native\sysroot\usr\lib\aarch64-linux-ohos\lib{neural_network_runtime,neural_network_core}.so` |
| `hms` 高层 AI Kit | ✅ 有（OCR/TTS/objectDetection/subjectSegmentation…），但**没有一个接受自定义模型** |

**结论：NNRt 只有 C API（NDK），没有 ArkTS 直连绑定。** ArkTS 侧只能通过 MindSpore Lite Kit 间接用到 NNRt（枚举设备 / 让 MSLite 走 nnrt target），不能拿 NNRt 去跑自己的模型。

### 3.2 设备侧：NNRt 能"看见" NPU，但拿不到硬件

`npuEnvProbe()` 里 `dlopen("libneural_network_runtime.so")` **成功**，`OH_NNDevice_GetAllDevicesID` 返回 1 个 accelerator 设备（见 §2.1）。但同一时刻 hilog 里是：

```
18:08:35.163 E C05A03/hdf_devmgr/Selinux: avc: denied { get } for service=nnrt_device_service sid=o:r:debug_hap:s0:x108,x335,x512,x868,x1024 scontext=o:r:debug_hap:s0:x108,x335,x512,x868,x1024 tcontext=u:object_r:hdf_socslt_service:s0 tclass=hdf_devmgr_class permissive=0
18:08:35.163 E C02510/hdf_devmgr/devsvc_manager_stub: [selinux] o:r:debug_hap:s0:... 24402 haven't "get service" permission to nnrt_device_service
18:08:35.163 E C02510/.../hdi_servmgr_client: get hdi service nnrt_device_service failed, -19
18:08:35.163 E C02101/.../NNRt: [BackendManager] RegisterBackend failed, fail to create backend.
```

（上述几条在每次 NNRt 初始化时重复出现 3 次。）

**判读：**

- 设备列表是**元数据**，SELinux 不拦；真正的硬件访问要绑 `nnrt_device_service`（HDF 服务，`hdf_socslt_service` 域），第三方 `debug_hap` 没有 `get` 权限，`-19 = ENODEV`。
- 这不是"没插 NPU"，而是"OS 不给这个域的进程用 NPU 服务"。对 release 签名的 `normal_hap` 只会更严，不是换成 release 就能解。
- 旁证：HMS 自己的 `hiaiserver`（pid 1131）在正常跑 IGS/eyeGaze 等 NPU 任务，说明 NPU 对系统侧是可用的——权限边界在应用域。

### 3.3 NNRt 的 API 形态本身也不适合直接接 VITS

`OH_NNModel` 是**算子级建图器**（`OH_NNModel_AddOperation` 逐个 op 搭图，`OH_NNCompilation_Construct` + `OH_NNCompilation_Build` 编译），**没有"加载 `.ms` / `.onnx`"的入口**。要用这条路，等于用 C API 重搭 VITS mel2wav 的整张图（本模型约 973 个节点、1970 个 tensor，见 `nnrt_delegate.cc:1287/1297` 的 FreeLiteGraph 日志），工程上不现实；且即使搭出来，也会撞上 §3.2 的 SELinux 拒绝。

### 3.4 本路线结论

⚠️ **部分可用**：设备/运行时层面 NPU 可见可枚举（`accelerator`，Kirin9030Pro），但

1. 第三方 HAP 无 `nnrt_device_service` 权限 → 硬件 backend 注册失败；
2. SDK 无 ArkTS 绑定，只有 C API；
3. NNRt 只支持算子级建图，不支持加载 `.ms`。

→ **对"把现有 `.ms` 跑上 NPU"这个目标，等价于不可用。**

---

## 4. 路线 3：设备能力旁证 ✅

| 证据 | 值/原文 |
|---|---|
| SoC（来自 NNRt 设备名） | `Kirin9030Pro`（`NPU_ohos.boot.hardware.Kirin9030Pro_v2_0`） |
| NNRt 设备数 | `OH_NNDevice_GetAllDevicesID rc=0 count=1`，`type=3 accelerator` |
| MSLite NNRt 设备数 | 2：真 NPU + `HIAI_F`（`OH_AI_GetAllNNRTDeviceDescs num=2`） |
| HiAI DDK | `HIAI_Foundation_Init::"init hiai foundation success."`、`"DDK pipe is HCL."`、`hiai_plugin_version: 109.636.120.010` |
| HiAI HDI 服务（vendor，passthrough） | `libhiai_hcl_service_2.1.z.so`、`libhiai_single_op_service_2.0.z.so`、`libhiai_kernel_executor_service_2.0.z.so`（能打开，部分 release 符号缺失，属正常降级） |
| SystemAbility | `hidumper -ls` 中有 `AIEngine`、`IntellVoiceService`；`hiaiserver` 进程（pid 1131）在正常跑 NPU 任务 |
| `const.product.hardwareversion` | `HL1DTHM` |
| `OH_AI_GetAllNNRTDeviceDescs` 内部日志 | `NNRTDeviceDesc sorted, 1npu devices found, 1other devices found.` |

> 说明：`/system/lib64`、`/proc/cpuinfo`、`/vendor/lib64` 等路径在 `hdc shell`（shell 域）下是 `Permission denied`，无法用 shell 直接列 NPU 驱动文件；所以改为"应用内 dlopen + NNRt 枚举 + hilog"取证，这也是更贴近真实可用性的证据。未尝试绕权限（不硬来）。

**结论：设备**有** NPU（Kirin 9030 Pro，通过 NNRt/HiAI DDK 暴露给系统），且 DDK 版本可用。**"设备有 NPU" 成立，"我们的 App 能用它跑 VITS" 不成立。**

---

## 5. CPU 基线（同一探测程序、同一输入，供未来对比）

同一份 `Tong.mel2wav.t256.ms`、同一组输入（`z_p` 192×256 高斯噪声 + `y_mask` 前 200 帧为 1 + `sid=0`）、4 线程（生产配置）：

| 项 | 值 |
|---|---|
| 模型 load | 140 ms（文件已在 page cache） |
| predict #0/#1/#2 | 1621 / 1879 / 1918 ms，**median 1879 ms** |
| 输出 | 65,536 samples ≈ 2.97 s @22.05 kHz → **RTF ≈ 0.63**（仅 mel2wav，不含 text2mel） |
| 输出统计 | min −0.99341 / max 0.99912 / mean 0.001335 / RMS 0.20222 / peak 0.99912 / 非有限值 0 |
| 落盘 | `npu_cpu.wav`（16-bit PCM，已拉回 `D:\vits_npu\pull\npu_cpu.wav`） |

因为 NPU 从未产出数据，**"CPU vs NPU 的数值差 / SNR / 咔哒 / 频谱"没有对比对象**，不编造；`NpuProbe` 里已备好对比逻辑（`maxAbsDiff / meanAbsDiff / SNR / 相关系数 / 相邻样本最大跳变`），一旦某条路能出数据会直接打 `DIFF ...` 行与 `npu_npu.wav`。

---

## 6. 接入建议

### 6.1 现在要不要接 NPU？

**不要。** 当前无任何可用路径，强行"接入"只能得到启动变慢 + 构建失败日志（两次 delegate 构建分别 +207 ms / +27 ms，且失败后还得回落到 CPU）。

**继续用现有 CPU 路径**（`NativeVits` + `libvitsms.so`，4 线程，t256 档 ≈ 1.88 s / 2.97 s 音频）。想再挤性能，优先选已验证过的方向：更小 tier（t128，已有档位）、4→6 线程实测、text2mel/mel2wav 与播放重叠、以及 `ort` 那边的 CPU EP 对比。

### 6.2 如果以后仍想啃 NPU，按性价比排序

1. **改模型导出，避开多输出 `Split`（唯一的"低成本高相关"实验）** —— **已由 §11 完成，结论：能跑通但不可用（0.74× CPU + 2.0 s 冷启动编译 + T=8 静默算错），不建议继续。**
   把 `/flow/flows.{0,2,4,6}/Split` 换成 `Slice/StridedSlice` + 必要的 `Unsqueeze`（或给每个 `Split` 输出后插一个恒等/reshape 节点，让上游"只有一个输出"），重新导出 `.ms`，再用本次探测程序跑一次（`loadModelEx(path, {target:'nnrt', nnrtType:3, perfMode:3, priority:2})`，代码已就绪）。
   - 预期收益：未知。mel2wav 是卷积为主、1.88 s 处理 2.97 s 音频，若 DDK 全图接受，2–3× 是有可能的，但没有数据支撑，属乐观估计。
   - 风险：DDK 算子支持面未知；即使 `Split` 修好，下一个不支持的算子随时会让 `Build Graph failed`；每轮验证都要重导模型 + 重装 HAP。
   - 判定线：`ModelBuildFromFile` 返回 0，且 `predictMs` 明显低于 1.88 s、`DIFF` 行有值。

2. **HIAI_F + 离线 DDK 模型**  
   `BuildOfflineModel# not third party model` 说明 `HIAI_F` 只吃华为 DDK 预编译模型（需 HiAI DDK 工具链与相应授权/签名），且我们的运行库被裁剪过 NPU target。**不建议**作为近期路线，成本远高于收益。

3. **直接 NNRt 建图**  
   需重搭 973 节点图 + 拿 `nnrt_device_service` 权限（第三方应用域内无解）。**放弃**。

### 6.3 给 `ort` 路线的提醒

HarmonyOS 上没有 Android NNAPI 等价物；onnxruntime 也没有 HarmonyOS 的 NNRt EP。ORT 想用 NPU 同样要落到上面的 NNRt/DDK 路径，**同样会被 `nnrt_device_service` 权限和图算子两道关卡挡住**，不要期待 "ORT + NNAPI 等价物" 能绕过去。

---

## 7. 复现步骤

```powershell
# 1) 构建（ASCII 路径，勿用中文目录）
$env:DEVECO_SDK_HOME='C:\Program Files\Huawei\DevEco Studio\sdk'
$env:NODE_HOME='C:\Program Files\Huawei\DevEco Studio\tools\node'
$env:PATH="$env:NODE_HOME;C:\Program Files\Huawei\DevEco Studio\tools\ohpm\bin;"+$env:PATH
cd D:\vits_npu\app
& 'C:\Program Files\Huawei\DevEco Studio\tools\ohpm\bin\ohpm.bat' install --all
& 'C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat' --mode module -p product=default -p buildMode=debug assembleHap --no-daemon

# 2) 安装 + 启动（启动后 2 s 自动跑一次探测）
$hdc='C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
& $hdc -t 6HT0226609000702 install -r D:\vits_npu\app\entry\build\default\outputs\default\entry-default-signed.hap
& $hdc -t 6HT0226609000702 shell hilog -r
& $hdc -t 6HT0226609000702 shell aa start -a EntryAbility -b com.vitsstudio.ondvice

# 3) 取结果（约 10 s 后）
& $hdc -t 6HT0226609000702 shell "cat /data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/npu_probe_report.txt"
& $hdc -t 6HT0226609000702 file recv /data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/npu_probe_report.txt D:\vits_npu\pull\npu_probe_report.txt
& $hdc -t 6HT0226609000702 file recv /data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/npu_cpu.wav            D:\vits_npu\pull\npu_cpu.wav
& $hdc -t 6HT0226609000702 shell hilog | findstr VitsNpu
```

**注意：** 探测包与主工程共用 bundle `com.vitsstudio.ondvice`（签名 profile 绑定了该 bundle，无法换名）。装探测包会覆盖设备上同 bundle 的其它构建版本；本次探测结束后设备上留下的就是探测构建，任何一方再 `install -r` 自己的 HAP 即可恢复。

---

## 8. 证据与产物

| 文件 | 内容 |
|---|---|
| `D:\vits_npu\pull\npu_probe_report.txt` | 设备端落盘的完整探测报告（第一轮 1687 B / 第二轮 1961 B；含 ENV/CPU/NPU#1/NPU#2/CAP/统计） |
| `D:\vits_npu\pull\npu_cpu.wav` | CPU 基线音频（65,536 samples，22.05 kHz，16-bit PCM） |
| `D:\vits_npu\app\entry\src\main\cpp\npu_probe.cpp` | 能力探测实现（`npuEnvProbe()`） |
| `D:\vits_npu\app\entry\src\main\cpp\vitsms.cpp` | `loadModelEx()`（target 可选）+ 模块注册 |
| `D:\vits_npu\app\entry\src\main\ets\vits\NpuProbe.ets` | 探测编排 + CPU/NPU 对比 + WAV/报告落盘 |
| 本文 hilog 摘录 | 均来自 `hdc shell hilog` 实流，tag `VitsNpu` / `MS_LITE` / `NNRt` / `HIAI_DDK_MSG` / `Selinux` |

---

## 9. 局限与未验证项（诚实清单）

1. **只测了 `Tong.mel2wav.t256.ms`**（mel2wav 是主要耗时、且是最可能受益于 NPU 的卷积模块）。`text2mel` 未测——它的 attention/spline 算子只会更难上 NPU，不改变结论。
2. **模拟器对照缺位**：`127.0.0.1:5555` 当时 `Offline`；且 x86_64 模拟器上 NNRt/NPU 必然不可用，对照信息量为零。
3. **未拿到 DDK 预编译模型**做 `HIAI_F` 的"离线模型"实验（缺工具链/授权），因此不能断言"换成离线模型一定不行"；但这条路的工程成本远超 VITS 项目收益。
4. **未重导模型验证 `Split` 假设**——这需要回到训练侧改导出（把 `Split` 换 `Slice`/插恒等节点），不在本次"只探测"的范围内。**已由 §11 完成：改写后能跑通，但 0.74× CPU + T=8 算错，故原结论不变。**
5. 输入是合成高斯噪声（保证 CPU/NPU 同输入可比），不是真实语音；若将来 NPU 能出结果，应换成真实 `z` 再比一次听感/频谱。
6. `loadMs=140 ms` 是 page cache 命中后的值，不代表冷启动首载耗时。

---

## 10. 后记：Split→Slice 重导出复测（18:16 起，`npu2` 进行中，非本任务产出）

本任务收工后，另一个 agent（`npu2`，任务"NPU 复测：Split 改写重导出"）在本探测工程基础上继续做 §6.2.1 的实验。**截至 18:16 的设备端日志/报告，失败点已经从"图序列化"下移了一层**，要点如下（最终结论以 `npu2` 的复测报告为准）：

1. **Split→Slice 改写有效**：DDK 不再报 `the source op[.../Split] must has only one output`，而是出现 `HIAI_DDK_MSG: model_builder_impl.cpp BuildModel(42)::"build model success."` —— IR 序列化与编译通过。
2. **新失败点在 executor init**：`CPUCL: binary_common.cpp ReshapeUpdate(490)::param["input0Type_"] is not equals to["input1Type_"]` → `Op[name:/flow/flows.6/enc/Add_1, type:Add] Init error` → `model_manager_impl.cpp Init(167)::"ModelManagerInit PrepareModelManager failed"` → `HIAIExecutorImpl::LoadModel failed` → `OH_AI_ModelBuildFromFile status=-1`。
3. **`AI_NPUCL ... not supported in npucl store` 背后的 4 类根因**（`npu2` 抓的原文）：
   - `strided_slice_desc.cc InitWeightsValue(190)::strides(4294967295) should be greater than 0` —— `/flow/flows.{1,3,5,7}/Slice` 是 step=-1 的整通道 flip，NPU 不支持负 stride；
   - `expanddims_check_support.cc CheckExpandDimsSupport(43)::not support permuteCase!` —— MSLite 在 5 个 conv 前插入的 `Conv_unsqueeze_0 ExpandDims`；
   - `expand_dims_op_define.cpp CheckSupport(37)::"input0 dtype should be one of [DT_FLOAT,DT_INT32,DT_UINT8,DT_BOOL], but now it is 1"` —— dtype 1 = **fp16**，CPU 回退核不接受 fp16；
   - `convolution_check_support.cc ConvCheckSupport(342)::check elem support scope fail`（含 ConvTranspose 同样报错）—— 46 个 conv / 3 个 ConvTranspose 被拒，且与形状强相关：`T≤2048` 的 conv 全过、`T=16384/65536` 全被拒（疑似时间轴尺寸上限）。
4. **改写数值等价**：设备端 `DIFF cpu_orig-vs-cpu_slice maxAbs=0.00000000 corr=1.00000000`，主机 onnxruntime 亦 bit-identical（`Tong.mel2wav.t256.slice.ms`，47,137,080 B）。
5. **下一轮计划**（`npu2`，单次装机一次跑完）：**B** = fp32（去 fp16）+ Split→Slice + flip→1×1 Conv 置换矩阵（数学 bit-exact）@ T=256；**D** = 同 B 但 `T_mel=8`（所有 conv 的 T≤2048，落在 DDK 已接受的形状族）。若 D 能 build ok，将首次拿到 NNRT 的真实 predict 数字；若 B 只剩 T=16384/65536 这一层，结论将变成"**必须做时间轴分块（tiling）才能上 NPU**"。

**对 §0 结论的影响**：目前仍为 ❌——没有跑出任何 NPU 推理结果。但失败层的定位已从"图不可序列化"推进到"executor 算子/形状约束"，结论的可证伪判据不变：`ModelBuildFromFile` 返回 0 且 `predictMs` 明显低于 CPU 的 ~1.8 s。



---

## 11. 复测：把多输出 `Split` 改写后重导出 —— NNRT 真机**跑通了**，但比 CPU 慢 35%

> 执行：`npu2`，2026-11-26 18:12–19:07（Asia/Shanghai），真机 `6HT0226609000702`（HUAWEI HOP-AL10 / Kirin 9030 Pro / API 26）。
> 有界实验：**改写 3 轮**、装机 2 次（18:16 / 19:05），第 3 轮即判定，不再继续。
> 本文是 §10 的正式复测结果，**取代 §10 里"进行中/下一轮计划"的表述**；§0–§9 原文未改（§11 落定后，§0 / §2.5 / §6.2.1 / §9.4 各加了一句指向 §11 的注记，结论未变）。

### 11.0 判定（按本任务的判定线）

| 判定条件 | 实测 | 结论 |
|---|---|---|
| `ModelBuildFromFile` 返回 0 | **`status=0`**，`NPU[F] load ok=true loadMs=1996`，且 hilog `model_builder_impl.cpp BuildModel(42)::"build model success."` | ✅ 达成（**这是本任务最大的进展**：从"根本跑不起来"到"能建、能算、出数"） |
| `predictMs` 明显 < 1879 ms（如 < 1200 ms） | **2695 ms**（median，3 次），同机同输入 CPU 基线 **1991 ms** → **0.74×** | ❌ **未达成（反而慢 35%）** |
| 数值等价 | NNRT vs 同模型 CPU：`maxAbs=3.06e-05 / meanAbs=1.63e-06 / SNR=96.55 dB / corr=0.9999999994` | ✅ 数值可信（T=256 档） |

**结论：`Split` 改写确实解开了"图不可序列化"这一层，NPU 也真的建起来并算出了正确结果；但每帧 2.97 s 音频要 2.69 s（RTF 0.91），比 4 线程 CPU 的 1.99 s（RTF 0.67）还慢。按判定线 → 失败。**

---

### 11.1 定位：图里到底有几个 `Split`

源模型 `D:\VITS更新计划\harmony-ondevice\web\models\Tong.mel2wav.onnx`（与 `vits-upgrade/onnx/` 同一份，`pytorch 2.15.0` 导出，opset 17，`ir_version 8`，1031 nodes / 246 initializers；输入 `z_p[1,192,T] y_mask[1,1,T] sid[1]`，输出 `audio[1,1,65536] @ T=256`）。

**全部 `Split` 共 4 个，全部是 2 输出、`axis=1`、size `[96,96]`：**

| 节点 | 输入 | 输出 | 用途 |
|---|---|---|---|
| `/flow/flows.6/Split` | `/flow/flows.7/Slice_output_0` | `Split_output_0`→`/flow/flows.6/pre/Conv`、`/flow/flows.6/Concat`；`Split_output_1`→`/flow/flows.6/Sub` | VITS `ResidualCouplingBlock` 的 `torch.chunk(x, 2, dim=1)` |
| `/flow/flows.4/Split` | `/flow/flows.5/Slice_output_0` | 同上结构（`.4`） | 同上 |
| `/flow/flows.2/Split` | `/flow/flows.3/Slice_output_0` | 同上结构（`.2`） | 同上 |
| `/flow/flows.0/Split` | `/flow/flows.1/Slice_output_0` | 同上结构（`.0`） | 同上 |

- split 尺寸来自同一个 `Constant` 节点 `onnx::Split_869`（`int64[2] = [96, 96]`，`axis=1` attrs）。4 个 `Split` 的输入都是 `[1,192,T]`，所以都是 192→96+96。
- 语义：`x0`（前 96 通道）走 `conv_pre` + 条件层，`x1` 走 `Sub/Mul/Exp` 的反向仿射，最后 `Concat(x0, x1)` 回到 192。被 DDK 拒绝的正是这个"一个算子两个输出"的形态。
- **顺带定位到第二个坑**：`/flow/flows.{1,3,5,7}/Slice` 不是普通切片——`Slice(x, starts=[-1], ends=[INT64_MIN], axes=[1], steps=[-1])`，即在通道轴上做**整段 flip**（`steps=-1`）。这是第 1 轮修好 `Split` 后立刻撞上的下一个 DDK 报错。

---

### 11.2 三轮改写（每轮一个 `.ms`，每轮真机各 1 次）

| 轮 | 改写内容 | `.ms`（`D:\vits_npu\work\msout\`） | 大小 | 真机结果 |
|---|---|---|---|---|
| **1** | `Split` → 8 个单输出 `Slice`（等价于 torch 的切片），其余不动 | `mel2wav.t256.slice.ms` | 47,137,080 B | DDK **不再报** `Split must has only one output` → `build model success`；但卡在 executor init：`CPUCL: ReshapeUpdate(490)::param["input0Type_"] is not equals to["input1Type_"]` → `Op[/flow/flows.6/enc/Add_1, type:Add] Init error` → `status=-1` |
| **2** | + **fp32 重导**（去掉 `--fp16=on`）+ `flip Slice` → **1×1 Conv 置换矩阵**（数学上 bit-exact） | `mel2wav.t256.nnrt.ms` / `mel2wav.t8.nnrt.ms` | 94,582,832 / 93,440,048 B | **`load ok=true status=0`，真机出数**（见 11.4 的 B / E） |
| **3** | + 把被 `ExpandDims` 卡住的 5 个 conv 用**显式 `Reshape` 包成 4-D**（`[1,C,T]→[1,C,1,T]→Conv→[1,Cout,T]`），不给 converter 插 `ExpandDims` 的机会 | `mel2wav.t256.resh.ms` / `mel2wav.t8.resh.ms` | 94,583,584 / 93,440,800 B | **F：整图零算子被拒**（无 `PreGraphSplit`/无 CPU 子图），`status=0`；**E（T=8）：仍剩 1 个 `ExpandDims` 被拒**，但 `status=0` |

转换命令与线上档位一致（`converter_lite.exe` 2.5.0）：
`--fmk=ONNX --modelFile=… --outputFile=… --infer=true --inputShape=z_p:1,192,<T>;y_mask:1,1,<T>;sid:1`
（第 1 轮额外带 `--fp16=on`，与现有 `Tong.mel2wav.t{128,256,512}.ms` 同参；第 2/3 轮去掉该参数 = fp32。）

**改写脚本**（可复跑）：`D:\vits_npu\work\rewrite_for_nnrt.py <src.onnx> <dst.onnx> [--split-to-slice] [--flip-to-conv] [--reshape-conv a,b,c]`。

---

### 11.3 等价性验证（`max|Δ|`）

用 **onnxruntime CPU EP** 跑原图与改写图，输入是**设备侧生成器（`NpuProbe.buildFeeds()` 的 LCG）的逐位复刻**，所以主机参考与设备端是同一组数：

| 对比 | T | `max|Δ|` | `mean|Δ|` | 说明 |
|---|---|---|---|---|
| 原图 vs `t256.slice`（Split→Slice） | 256 | **0.000e+00** | 0.000e+00 | **bit-identical** |
| 原图 vs `t256.nnrt`（+flip→Conv） | 256 | **0.000e+00** | 0.000e+00 | **bit-identical**（置换 conv 只乘一个 1，累加 191 个 0） |
| 原图 vs `t256.nnrt`（+flip→Conv） | 8 | **0.000e+00** | 0.000e+00 | **bit-identical** |
| 原图 vs `t256.resh`（+Reshape 包 conv） | 256 | 9.313e-08 | 1.294e-08 | fp32 卷积累加顺序差异，SNR≈140 dB |

设备侧（真机，同一 `z_p/y_mask`）：

| 对比 | 结果 |
|---|---|
| 原模型 `Tong.mel2wav.t256.ms`(fp16) CPU vs 改写模型 (fp32) CPU | `maxAbs=2.979e-03 meanAbs=8.446e-05 SNR=60.99 dB corr=0.99999960` —— 这是 **fp16→fp32** 的量化差，不是改写误差（改写图在主机上是 bit-identical） |
| 改写模型 **NNRT** vs 同模型 **CPU** | `maxAbs=3.062e-05 meanAbs=1.626e-06 SNR=96.55 dB corr=1.00000000 stepA=1.18784 stepB=1.18784` |
| 同一对 WAV 拉到主机比（`npu3_F-t256-resh_{cpu,npu}.wav`） | `SNR=89.18 dB`，`maxAbs=3.05e-05`，**相邻样本最大跳变完全相同**（1.18784），四段频带能量一致（0–500 Hz 2.3613e5 vs 2.3616e5；6–11 kHz 347.7 vs 347.6）→ **无咔哒、无失真、听感不可分辨** |

---

### 11.4 真机 NNRT 结果

设备当前档位：`Tong.mel2wav.t256`（65,536 samples = **2.972 s** @22.05 kHz），4 线程，`target='nnrt'`, `nnrtType=3(ACCELERATOR)`, `perfMode=3`, `priority=2`；3 次 predict 取 median。

| 候选 | `.ms` | 图改动 | CPU median | **NPU median** | 加速比 | NNRT load | `status` | 数值 |
|---|---|---|---|---|---|---|---|---|
| **F** | `t256.resh` (fp32) | Split→Slice + flip→Conv + 5 conv 包 Reshape | **1991 ms** (2056/1986/1991) | **2695 ms** (3726/2687/2695) | **0.739×** | 1996 ms | **0** | SNR 96.55 dB ✅ |
| **B** | `t256.nnrt` (fp32) | Split→Slice + flip→Conv | 2078 ms (2106/1961/2078) | 2693 ms (3000/2693/2675) | 0.772× | 1217 ms | **0** | SNR 96.55 dB ✅ |
| **E** | `t8.resh` (fp32) | 同 F，但 `T_mel=8`（0.093 s 音频，所有 conv 的 T≤2048） | 79 ms (130/79/72) | **12 ms** (13/11/12) | **6.583×** | 1239 ms | **0** | **数值错误**：`maxAbs=0.8399 SNR=−13.79 dB corr=0.0026`，WAV 高频能量暴涨（6–11 kHz 1372 vs 1.13）、相邻跳变 0.60 vs 0.049 → **是噪声不是音频** ❌ |

同机 CPU 对照（本次会话，用于说明波动）：原 `t256.ms`(fp16) CPU `1682/2053/1997 ms`（median 1997）；历史基线 1766 / 1879 ms。**平台抖动约 ±10%，不足以改变 0.74× 的结论。**

**要点**

1. **判定线：build ✅ / 速度 ❌。** 2.69 s 不仅没到 1200 ms，还比 CPU 慢 35%；RTF 从 0.67 恶化到 0.91。
2. **慢不是因为"回退 CPU"**：F 的日志里**没有** `PreGraphSplit`、没有 `CPUGraphExecutor::Init`、没有任何 `CheckSupported … not supported in npucl store`——只有一次 `build model success.` 和 `HIAI_Foundation_IsNpuSupport::"support NPU"`，即整图都交给了 NPU，耗时仍是 2.69 s（与内部有 CPU 子图的 B 的 2.69 s 完全一致）。**卡的不是"能不能跑"，是"跑得不快"。**
3. **T=8 的 6.6× 是"NPU 真的更强"的唯一正面证据，但同一份 `.ms` 在 T=8 出的数是错的**（SNR −13.8 dB）。也就是说：这条 kernel 组合在小尺寸下"快而错"，在目标尺寸下"对而慢"。这一条足以否掉接入。
4. **load 2.0 s**（DDK 编译）vs CPU 90 ms：每次进程冷启动就多付 2 s，而收益是负的。

---

### 11.5 还差哪一层（算子/形状层面，逐层已定位）

第 1 轮修掉 `Split` 之后，DDK 一路暴露了 **4 类**拒绝原因，已全部定位到具体节点并修掉（这也是第 2/3 轮能 `status=0` 的原因）：

| # | DDK 报错原文 | 具体节点 | 修法 | 备注 |
|---|---|---|---|---|
| 1 | `strided_slice_desc.cc InitWeightsValue(190)::strides(4294967295) should be greater than 0` | `/flow/flows.{1,3,5,7}/Slice`（4 个，step=−1 整通道 flip） | flip → **1×1 Conv 置换矩阵**（bit-exact） | NPU 不支持负 stride |
| 2 | `expanddims_check_support.cc CheckExpandDimsSupport(43)::not support permuteCase!` | `/flow/flows.{0,2,4,6}/pre/Conv_unsqueeze_0`、`/dec/conv_pre/Conv_unsqueeze_0`（5 个，MSLite converter 给 conv1d 插的 unsqueeze，因上游是 Slice 而无法被融合掉） | 显式 `Reshape` 把 conv 输入/输出写成 4-D | 本 soc 只吃"不需要 permute"的 ExpandDims |
| 3 | `expand_dims_op_define.cpp CheckSupport(37)::"input0 dtype should be one of [DT_FLOAT,DT_INT32,DT_UINT8,DT_BOOL], but now it is 1"` | 全局（dtype 1 = **fp16**） | `.ms` 用 **fp32** 重导（去掉 `--fp16=on`） | **最关键的一条**：`--fp16=on` 会让 CPU 回退核直接 Init 失败（第 1 轮就是死在这里），也是"大尺寸 fp16 conv 被 `check elem support scope` 拒"的根因 |
| 4 | `convolution_check_support.cc ConvCheckSupport(342)::check elem support scope fail` / `conv_transpose_check_support.cc RunCheckSupport(224)::…` | 第 2 轮里 43 个 Conv + 3 个 ConvTranspose（`resblocks.3–11`、`ups.1–3`、`conv_post`） | fp32 后，**在"整图一次编译"路径下全部被接受**（F：零拒绝）；在"预分割"路径下仍会拒（B：43 个 → 落到 DDK 内部 CPU 子图） | 上一版把这条误判为"时间轴尺寸上限"，实为 **fp16 + 尺寸**联合触发；改 fp32 后 T=65536 的 conv 也能上 NPU |

**修完这 4 类之后，仍然挡在"能用"前面的是两层新东西（不是算子缺失）：**

1. **性能层（决定性）**：整图 NPU ≈ 2.69 s vs CPU ≈ 1.99 s。按算子统计，本模型总计算量约 **170.8 GFLOP**，其中 `/flow/*`（T=256）只占 **3.6 GFLOP / 2.1%**，decoder（T 一路到 65,536）占 **97.9%**。形状是 `[1,C,T]`、末端 `C` 只有 32，中间要 NCHW↔NHWC 变换，NPU 在这种"1×T 的一维卷积 + 超长 T"组合上利用率极低；CPU 反而能吃满 4 核且访存友好。**就算把 flow 全放 NPU（2.1%），上限也只有 ~2%。**
2. **正确性层（硬伤）**：T=8 整图 NPU 出数是错的（SNR −13.79 dB，`corr=0.0026`），说明该 DDK/kernel 组合在我们这种"1-D conv + 极小 T"形状上会算错。真接入的话，任何档位/长度变化都可能踩到静默错误。

**代价层**：每次冷启动多 2.0 s 编译（CPU 90 ms），且失败面（4 类改写 + 3 个新增脚本）远大于收益。

---

### 11.6 一句话建议

**不值得继续投入这条 NNRT delegate 路线。** `Split`/`flip`/`ExpandDims`/`fp16` 四个坑都能改掉、图也确实跑通了，但换来的是**比 CPU 慢 35%**（2.69 s vs 1.99 s，RTF 0.91 vs 0.67）＋ **2.0 s 冷启动编译**＋ **小尺寸静默算错**；而理论上限被 decoder 的 97.9% 计算量锁死。要继续榨 mel2wav 性能，回到已验证的方向（更小 tier、线程数、t2m/m2w 与播放重叠）性价比高一个数量级。

---

### 11.7 产物与证据（本轮新增）

| 文件 | 内容 |
|---|---|
| `D:\vits_npu\work\rewrite_for_nnrt.py` | 3 类改写的实现（Split→Slice / flip→Conv 置换 / conv 包 Reshape），可复跑 |
| `D:\vits_npu\work\verify_equiv.py`、`verify_t8.py` | 主机 onnxruntime 等价性验证（含设备 LCG 逐位复刻） |
| `D:\vits_npu\work\Tong.mel2wav.nnrt.onnx` / `.nnrt.resh.onnx` | 第 2 / 3 轮改写后的 ONNX（93,253,606 B / 96,303,218 B） |
| `D:\vits_npu\work\msout\mel2wav.t256.slice.ms` | 第 1 轮（fp16，Split→Slice）47,137,080 B |
| `D:\vits_npu\work\msout\mel2wav.t256.nnrt.ms` | 第 2 轮（fp32）94,582,832 B |
| `D:\vits_npu\work\msout\mel2wav.t8.nnrt.ms` | 第 2 轮（fp32，T=8）93,440,048 B |
| `D:\vits_npu\work\msout\mel2wav.t256.resh.ms` | **第 3 轮（fp32，最优）94,583,584 B** |
| `D:\vits_npu\work\msout\mel2wav.t8.resh.ms` | 第 3 轮（fp32，T=8）93,440,800 B |
| `D:\vits_npu\pull\npu_probe2_report.txt` | 第 1 轮设备端报告（2222 B） |
| `D:\vits_npu\pull\npu_probe3_report.txt` | **第 2/3 轮设备端报告（3879 B，含 F/B/E 全部数值与计时）** |
| `D:\vits_npu\pull\hilog_r2_split2slice.utf8.log` | 第 1 轮 hilog（7007 行，含 `build model success` + `Add_1` dtype 失败原文） |
| `D:\vits_npu\pull\hilog_r3_candidates.utf8.log` | **第 2/3 轮 hilog（7695 行，含 F 零拒绝、B 的 43 conv 拒绝清单、E 的数值失败）** |
| `D:\vits_npu\pull\npu3_*.wav` | 三个候选的 CPU/NPU 音频（F 的两个可直接对比听） |
| 探测工程 | `D:\vits_npu\app`（`NpuProbe.ets` = v3 多候选择；`loadModelEx` 未改） |

**装机说明**：本轮共 `hdc install -r` 两次（18:16、19:05），装的是 `D:\vits_npu\app` 的探测 HAP（bundle `com.vitsstudio.ondvice`，同 bundle 覆盖）。19:05 那次装完、跑完已 `aa force-stop`，设备上留的是探测构建，任何一方 `install -r` 自己的 HAP 即可恢复。第一次装机打断了 `g2p2` 的 §19 通用 G2P 验收（3 条数据被污染），已协调改到 19:00 后；本轮 G2P/时长相关结论**不来自这份副本**（该副本 `G2pCore.ets` 无 §19 的 `@n/@logn/@invn` 派生特征）。

**诚实边界**：只改写了 `mel2wav`（`text2mel` 没动，也没测）；输入是合成高斯噪声（沿用 §5 的同一 `z_p`，保证 CPU/NPU 可比），没换成真实语音重听；`perfMode=3/priority=2` 之外的模式（如 `perfMode=4 EXTREME`、`priority=3`）没试，理论上不会翻盘 35% 的差距；时间轴分块（tiling）方案没实现——按 11.5 的 FLOP 结构，分块能带来的是"部分 NPU 化"，而 E 的静默算错说明正确性风险仍在。

---

## 12. 与华为官方文档的对照（2026-11-27 补）

华为开发者联盟关于「在鸿蒙应用中调用 NPU 加速推理」的官方说明，要点与本项目实测的对照如下。

### 12.1 官方口径 vs 本项目实测

| 官方说法 | 本项目实测 | 是否一致 |
|---|---|---|
| 端侧推理必须 `.ms`，由 `converter_lite` 转换 | 完全相同：本项目所有端上模型都是 ONNX → `.ms` | ✅ |
| 需 NDK/JNI 底层集成，走 CANN Kit | 走的是 MindSpore Lite 的 NNRT delegate，底层同样落到 HiAI DDK（hilog 全是 `HIAI_DDK_MSG`） | ✅ |
| 模型格式：MindSpore Lite Runtime 加载 `.ms` | 一致 | ✅ |
| 量化建议 INT4 权重 + FP16 激活（面向 LLM） | 本项目试过 fp16：**DDK 执行器拒收**（要求 fp32），退回 fp32 后可用但慢；**int8 静态 QDQ 未尝试** | ⚠️ 有空白 |
| NPU 对 LLM 加速 1.5–3×，且「远不如 CNN 类模型显著」（即 CNN 收益更大） | 本项目模型正是 **CNN 主导**（decoder 占 97.9% FLOPs 且几乎全是 Conv/ConvTranspose），理论上应变现更大的加速，实测却是 **0.74×（慢 35%）** | ❌ **不一致** |
| 设备无 NPU 时自动回落 CPU | 一致：NNRt 枚举到 1 个 NPU 设备，编译失败时回落 CPU | ✅ |

### 12.2 为什么「CNN 该更快」却测出更慢

三次可能叠加，按贡献排序（详细数据见 §11）：

1. **测试尺寸太小**：本项目的 T 档位最小到 128（≈1.5 s 音频），NPU 的固定启动/调度开销占比被放大；`npu2` 在 T=8 时测到 6.58× 但**输出是噪声**，说明该 DDK 在小形状下不可靠。
2. **转置卷积占绝对大头**：VITS 声码器是 `ConvTranspose` 堆叠，这类算子在 NPU 上的实现往往不如 CPU+SIMD 高效，而它占总 FLOPs 的 97.9%——flow 部分即使加速到无穷大，整图也只有 ~2%。
3. **只能用 fp32**：DDK 拒绝 fp16 激活后，带宽压力全部落在 NPU 上，抵消了并行收益。

### 12.3 官方文档提到、但本项目未走的两条路

| 路径 | 说明 | 本项目为何没走 |
|---|---|---|
| **CANN Kit + `AiModelMngerClient.Process`**（HiAI Foundation 直连，JNI） | 比 MSLite delegate 更底层，可精细控制 | 属于 HMS AI Engine 体系，HarmonyOS NEXT 上是否完整提供未知；且与 `nnrt_device_service` 类似，存在 SELinux 域权限风险（本项目已实测 NNRt 服务绑定被 `avc: denied` 拦截） |
| **INT4/INT8 量化** | 官方建议 INT4 权重 + FP16 激活 | 面向 LLM 的方案；本项目是 CNN 声码器，需静态 QDQ + 校准集，未做 |

### 12.4 如果要再尝试，唯一值得的实验

**int8 静态 QDQ 的 `mel2wav` + 较大 T（1024）**：

- 理由：fp16 被拒、fp32 慢，int8 是唯一没试过的量化档；CNN 类模型 int8 收益通常最大；
- 成本：约 2–3 小时（校准数据集 + QDQ 转换 + 真机对比）；
- 判定线：`ModelBuildFromFile == 0` 且 predict < 1500 ms（CPU 基线 1991 ms）；
- 前置风险：T=8 静默算错的先例说明该 DDK 在特定形状下不可靠，**必须做多尺寸正确性抽检**（SNR / 相邻跳变）。

### 12.5 最终结论（不因官方文档而改变）

1. **第三方 HAP 能到达 NPU**：NNRt 枚举、`libhiai_*` dlopen、`ModelBuildFromFile=0`、数值 SNR 96.55 dB —— 这些都已证伪「应用无权碰 NPU」的担忧。
2. **但本项目不该走 NPU**：0.74× CPU、冷启动 +2 s、小尺寸静默算错，且理论上限被 decoder 结构锁死（flow 仅 2.1%）。
3. **端上继续走 CPU**：分档声码器 + 线程数已经做到 RTF 0.62；若要进一步提升，按官方建议走**端云协同**（重活上云），而不是端侧 NPU。

> 引用来源：华为开发者联盟《在鸿蒙应用开发中调用 NPU 加速大语言模型推理》相关说明（RAG Kit / CANN Kit 两条路径、量化建议与加速比预期）。
