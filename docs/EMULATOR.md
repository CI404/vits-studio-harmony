# 模拟器验证 + 动态模型加载（profile）说明

> **更新（2026-11-26 03:3x）：本文 §7 描述的 `predict()` 阻塞已被绕过。**
> 推理改走 NAPI（`libvitsms.so` + SDK 自带 `libmindspore_lite_ndk.so`，独立 pthread），
> 真机与模拟器都能跑通 text2mel+mel2wav，实测数据与取证见 **`docs/HANDOFF.md` §11/§12**。
> 下文 §7 的排查过程保留作为历史记录（Kit 的 `predict()` 仍然会卡，不要再用 Kit 跑推理）。

> 本文档对应当前 App（`com.vitsstudio.ondvice`，原生 MindSpore Lite **NDK/NAPI** 推理，无 WebView）。
> 推理已不再走 ArkTS Kit（`predict()` 会死锁），见 HANDOFF §11。
> **2026-11-26 04:2x 更新**：§4 的「文件选择器导入模型」已实现并真机验收（HANDOFF §15），
> 导入的是 `<id>.zip` 包，不再是散装 `.ms`。
> 结论先给：**模拟器能跑 App 本身**（UI、安装、启动、模型加载、张量枚举全部正常），
> 但**当前版本的 MindSpore Lite Kit 在 `predict()` 这一步会阻塞主线程**
> （`THREAD_BLOCK_6S` appfreeze），真机与模拟器表现一致。详见 §7。

## 1. 模拟器信息

| 项 | 值 |
|---|---|
| 实例名 | `Pura X Max` |
| 系统 | HarmonyOS 7.0.0(26.0.0) / OpenHarmony-7.0.0.105，API 26 |
| CPU ABI | **x86_64**（`hdc shell param get const.product.cpu.abilist` → `x86_64`） |
| 内存 | 8 GB |
| 实例目录 | `<USER>\AppData\Local\Huawei\Emulator\deployed\Pura X Max` |
| hdc target | `127.0.0.1:5555` |

### 启动 / 关闭

```powershell
$emu = 'C:\Program Files\Huawei\DevEco Studio\tools\emulator\Emulator.exe'
& $emu -license accept          # 首次需要
& $emu -start 'Pura X Max'      # 启动（约 60-90s 冷启动）
& $emu -list -details           # 查看实例与运行状态
& $emu -instance 'Pura X Max' -foldedState close   # 折叠为单屏（截图更好看）
& $emu -stop 'Pura X Max'       # 关闭
```

`hdc list targets -v` 出现 `127.0.0.1:5555  TCP  Connected` 即就绪。

### 构建 + 安装 + 启动

```powershell
$env:DEVECO_SDK_HOME = 'C:\Program Files\Huawei\DevEco Studio\sdk'
$env:NODE_HOME       = 'C:\Program Files\Huawei\DevEco Studio\tools\node'
$env:PATH = "C:\Program Files\Huawei\DevEco Studio\tools\node;" + $env:PATH
Set-Location '<BUILD_DIR>\app'      # 必须 ASCII 路径，hvigor 不认中文
& 'C:\Program Files\Huawei\DevEco Studio\tools\hvigor\bin\hvigorw.bat' `
    --mode module -p product=default -p buildMode=debug assembleHap --no-daemon

$hdc = 'C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe'
& $hdc -t 127.0.0.1:5555 install -r '<BUILD_DIR>\app\entry\build\default\outputs\default\entry-default-signed.hap'
& $hdc -t 127.0.0.1:5555 shell "aa start -a EntryAbility -b com.vitsstudio.ondvice"
```

> 坑：改动 `resources/rawfile` 后重新构建，若报 `Failed to delete ... rawfile\models\xxx.ms`，
> 先 `Remove-Item -Recurse -Force entry\build\default\intermediates\res` 再构建。

## 2. 哪些能在模拟器验证，哪些必须真机

| 能力 | 模拟器(x86_64) | 真机(HOP-AL10, arm64) |
|---|---|---|
| 安装 / 启动 / 深色 UI | ✅ 已验证 | ✅ 已验证 |
| rawfile 拷贝到沙箱（121 MB，几十 ms） | ✅ | ✅ |
| `loadModelFromFile` 加载 .ms | ✅ text2mel 177ms / mel2wav 242ms | ✅ 同量级 |
| `getInputs()` 张量枚举 | ✅ | ✅ |
| `model.predict()` 出数 | ❌ 阻塞（见 §7） | ❌ 同样阻塞 |
| 音频编码 / AVPlayer 播放 | 未走到（卡在 predict） | 未走到 |

**结论（对应交接文档里 A/B 二选一）**：选 **A 的限定版** ——
模拟器对 MindSpore Lite Kit 的支持是**完整可用**的（模型能加载、张量能枚举、无 ABI 报错），
不存在「模拟器不支持 MindSpore Lite」这种情况；当前卡点是 **Kit 的 `predict()` 在两种设备上都阻塞**，
属于运行时 API 问题，与模拟器无关。

## 3. 模拟器验证到的程度（替代验收）

- ✅ 深色产品 UI 全量渲染（模型卡片 / 输入框 / 语言 chips / 语速 / 渐变生成按钮 / 播放卡 / 历史）
- ✅ 安装、启动、无崩溃
- ✅ 模型从 rawfile 拷入沙箱并成功 `loadModelFromFile`
- ✅ 两个 `.ms` 的输入张量契约可读（见 §6）
- ❌ 合成出声 —— 卡在 `predict()`

## 4. 动态模型加载（运行时可换模型）

App 启动/点击「刷新模型」时会扫描沙箱目录：

```
<filesDir>/models/*.ms        +  同名 .json
```

`filesDir`（真机与模拟器同构）实际路径：

```
/data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/models/
```

（应用内看到的 `/data/storage/el2/base/haps/entry/files/models` 是同一目录的别名。）

每个模型配一个同名 json（缺省用内置值）：

```json
{"speaker":"Tong","language":"ja","output_sr":22050,"profile":"t2m:v1"}
```

字段含义：

| 字段 | 说明 |
|---|---|
| `speaker` | 显示名（模型卡片标题） |
| `language` | `ja` / `zh` / `en`，决定默认语言 chip |
| `output_sr` | 输出采样率，当前固定 22050 |
| `profile` | 固定 shape 档位标识，需与 .ms 转换时用的 T/T_mel 一致，如 `t2m:v1/t512` |

### ❗ push 模型的现实限制

应用沙箱目录属于 App uid（`20020065`，`drwxrwx---`），**`hdc` 以 shell(2000) 身份无法写入**：

```
hdc shell "mkdir -p /data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/models"
→ mkdir: Permission denied
```

最初设计的 `/data/local/tmp/vits_models` 中转目录也不行：
App 读 `/data/local/tmp` 被 SELinux 拒绝（日志 `no staging dir /data/local/tmp/vits_models`）。

**当前可用路径（2026-11-26 04:2x 已实现，见 HANDOFF §15）**：

1. **随包内置**：把 `.ms` + `.json` 放进 `entry/src/main/resources/rawfile/models/`，
   重新构建安装 —— 已验证可用（就是现在 Tong 两个模型的方式）。
2. **App 内「导入模型」通过文件选择器导入** —— ✅ **已实现并真机验收**：
   模型区右上角「导入模型」→ `picker.DocumentViewPicker`（只显示 `.zip`）→
   App 把文件拷进 `filesDir/import/` → `zlib.decompressFile` 解到 staging →
   校验 `model.json / text2mel.ms / mel2wav.t*.ms` → rename 到 `filesDir/models/<id>/` → 刷新列表。

   > **关键发现**：`hdc shell` 以 `uid=2000(shell)` 写 `/storage/media/100/local/files/Docs/Download/`
   > 会被 SELinux 拒（`Permission denied`），但 **`hdc file send` 由 hdcd 执行，不受这个限制**；
   > `hdc file recv` 同理。所以「把 zip 放进设备「下载」目录 → 用选择器选它」是可行的自动化路径：
   >
   > ```powershell
   > & $hdc -t <DEVICE_SN> file send xya.zip /storage/media/100/local/files/Docs/Download/xya.zip
   > # App 里：导入模型 → 浏览 → 下载 → 勾 xya.zip → 完成
   > ```
   >
   > 选择器返回的 URI 形如 `file://docs/storage/Users/currentUser/Download/xya.zip`。
   > `hdc file recv /data/app/el2/100/base/com.vitsstudio.ondvice/haps/entry/files/vits_native.wav`
   > 也能把合成结果拉出来取证。

   打包工具：`tools/make_ondevice_model.py`（`python make_ondevice_model.py build --model xya`）。

要自动化验证「push → 列表出现」，推荐实现方案 2 之后配合：

```powershell
# 把模型放到设备公共可写目录，再用文件选择器导入
& $hdc -t 127.0.0.1:5555 file send tong_v2.ms /data/local/tmp/tong_v2.ms
& $hdc -t 127.0.0.1:5555 file send tong_v2.json /data/local/tmp/tong_v2.json
```

## 5. 如何把一个新训练的模型放进 App（profile 流程）

### 5.1 为什么要 profile

MindSpore Lite 2.5.0 Windows 转换器对**动态维度**的 ONNX：
能转换，但 `--infer=true` 会跳过预推理（`x is dynamic shape and will not be pre-infer`），
运行时 `predict()` 直接阻塞。因此统一改成**固定最大 shape**：

| 图 | 输入 | 固定 shape |
|---|---|---|
| text2mel | `x` int64/int32 `[1,T]`、`x_lengths [1]`、`sid [1]`、`noise_scale_w scalar`、`length_scale scalar` | `T = 512` |
| mel2wav | `z_p [1,192,T_mel]`、`y_mask [1,1,T_mel]`、`sid [1]` | `T_mel = 1024` |

文本超长在 ArkTS 侧截断/分段；mel 帧按 `y_lengths` 截断音频（hop=256）。

### 5.2 转换命令（实测可跑通转换，pre-infer 状态见 §7）

**先做 Pow→Mul 改写**（必须，否则 `PowFusion` 内核缺失，转出来的 .ms 无输入）：
`tools/rewrite_pow_to_mul.py`（本仓库已提供）。

```powershell
$py  = '<python with onnx>'
$env:PATH = '<BUILD_DIR>\tools\mslite\converter-2.5.0\lib;' + $env:PATH
$conv = '<BUILD_DIR>\tools\mslite\converter-2.5.0\converter\converter_lite.exe'

# 1) 去掉 9 个 Pow(x,2)
& $py tools\rewrite_pow_to_mul.py Tong.text2mel.onnx Tong.text2mel.nopow.onnx

# 2) text2mel：T=512 固定
& $conv --fmk=ONNX --modelFile=Tong.text2mel.nopow.onnx `
        --outputFile=Tong.text2mel.t512 `
        --inputShape=x:1,512;x_lengths:1;sid:1;noise_scale_w:1;length_scale:1

# 3) mel2wav：T_mel=1024 固定（实测 --infer=true 通过）
& $conv --fmk=ONNX --modelFile=Tong.mel2wav.onnx `
        --outputFile=Tong.mel2wav.t1024 --infer=true `
        --inputShape=z_p:1,192,1024;y_mask:1,1,1024;sid:1
```

产物：

| 文件 | 大小 |
|---|---|
| `Tong.text2mel.t512.ms` | 28.2 MB |
| `Tong.mel2wav.t1024.ms` | 97.5 MB |

### 5.3 文件命名 + json + 放入位置

```
Tong_v2.text2mel.ms
Tong_v2.text2mel.json     {"speaker":"Tong","language":"ja","output_sr":22050,"profile":"t2m:t512"}
Tong_v2.mel2wav.ms
Tong_v2.mel2wav.json      {"speaker":"Tong","language":"ja","output_sr":22050,"profile":"m2w:tm1024"}
```

放入 `entry/src/main/resources/rawfile/models/` 后重新构建安装（当前唯一已验证通路）。

### 5.4 验证

```powershell
& $hdc -t 127.0.0.1:5555 shell "hilog -r"
& $hdc -t 127.0.0.1:5555 shell "aa start -a EntryAbility -b com.vitsstudio.ondvice"
# 点击「刷新模型」后看日志：
& $hdc -t 127.0.0.1:5555 shell "hilog -x | grep VitsOnDevice"
# 期望看到： MODELS dir=... count=N  /  MODEL xxx.ms :: {...}
```

## 6. 实机取证到的张量契约（MindSpore Lite 2.5.0 转换产物）

```
text2mel inputs:
  x            [1,-1]  dtype=34 (int32)   ← ONNX 里是 int64，转换器降为 int32
  x_lengths    [1]     dtype=34
  sid          [1]     dtype=34
  noise_scale_w []     dtype=43 (float32)  ← 0 维标量
  length_scale  []     dtype=43
mel2wav inputs:
  z_p     [1,192,-1]  dtype=43
  y_mask  [1,1,-1]    dtype=43
  sid     [1]         dtype=34
```

`model.resize(inputs, dims)` 返回 `true` 且生效（`[[1,40],[1],[1],[],[]]`）。

## 7. 已知卡点（必须知道）

### 7.1 `predict()` 阻塞主线程 —— 阻塞所有合成

现象：`await model.predict(inputs)` 永不返回，进程被系统判为
`THREAD_BLOCK_6S` appfreeze，CPU 0%（不是慢，是卡死）。

```
/data/log/faultlog/faultlogger/appfreeze-com.vitsstudio.ondvice-*.log
Reason: THREAD_BLOCK_6S
```

模拟器 x86_64 与真机 arm64 **表现一致**，静态 profile 模型与动态 shape 模型**都**会卡。

### 7.2 text2mel 的 duration predictor 无法被 MindSpore Lite 执行

用固定 shape 转换时 `--infer=true` 真正跑图，报：

```
[ERROR] InferShape fail!              node: /dp/flows.7/GatherND
[ERROR] RunGraph failed : -1
[ERROR] Predict] Run graph failed!    ret = Common error code.
```

`/dp/flows.*` 是 VITS 的随机时长预测器（rational-quadratic spline），
内部用 `NonZero` / `GatherND`，**shape 依赖数据**，MindSpore Lite CPU 后端不支持。
mel2wav 没有这类算子，`--infer=true` 通过。

### 7.3 已经排除的假设（省得重复试）

| 假设 | 做法 | 结果 |
|---|---|---|
| int64 输入不被支持 | 极小 int64 模型探测 | ✅ 正常（自动转 int32） |
| 0 维标量输入有问题 | ONNX 改 `[1]` 后转换 | ❌ 仍失败 |
| 动态维度 | `--inputShape` 全固定 | ❌ 仍失败 |
| 输出个数多 | 去掉 `y_lengths` 输出 | ❌ 仍失败 |
| Pad 空可选输入污染解析 | 53 个空输入全部补 Constant | 警告归零，但仍失败 |
| 多线程/亲和性 | 改 `threadNum:1` | ❌ 仍卡 |

**真正根因**：`Pow` → `PowFusion` 无内核（已用 Pow→Mul 修掉），
之后暴露出的 `/dp/flows GatherND` 动态 shape 才是硬卡点。

## 8. 建议的下一步（按优先级）

1. **把推理搬到 NAPI 原生层**：SDK 自带 `libmindspore_lite_ndk.so`（arm64/x86_64 都有）与
   `sysroot/usr/include/mindspore` 头文件，用 C++ C-API 直接 `MSTensorCreate` /
   `ModelPredict`，在子线程跑，绕开 ArkTS Kit 的 `predict()` 阻塞。
2. **text2mel 重新导出**：把随机时长预测器换成确定性版本（或把 dp 单独拆出去、
   用常量/查表时长），避开 `NonZero`/`GatherND`，才能进 MindSpore Lite。
3. 模型动态加载的「添加模型」文件选择器（§4 方案 2），把 push 真正打通。
