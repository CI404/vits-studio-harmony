# ORT 引擎接入说明（给 chunk / lead 合并用）

> 本文件是 §20 的**落地补丁说明**：ORT 引擎本体已经真机验证通过（见 §20.5/§20.6），
> 这里只列「还差哪几行接线」。所有改动文件见文末「交付清单」。

## 1. 文件级改动

| 文件 | 状态 | 说明 |
|---|---|---|
| `entry/src/main/cpp/ortms.cpp` | **新增** | NAPI 模块 `ortms`（`init/loadModel/run/destroy/version`） |
| `entry/src/main/cpp/CMakeLists.txt` | 改 | 新增 `ortms` target（`-lonnxruntime` + 头文件路径），缺库直接 `FATAL_ERROR` |
| `entry/src/main/cpp/third_party/onnxruntime/include/**` | **新增** | ORT 1.16.3 头文件（12 个，与库同版本） |
| `entry/src/main/cpp/third_party/onnxruntime/{VERSION_NUMBER,LICENSE}` | **新增** | 版本与许可证 |
| `entry/src/main/cpp/types/libortms/{index.d.ts,oh-package.json5}` | **新增** | ArkTS 类型包 |
| `entry/libs/arm64-v8a/libonnxruntime.so` | **新增** | OHOS arm64 ORT 1.16.3（12.9 MB，随 HAP 打包） |
| `entry/libs/x86_64/libonnxruntime.so` | **新增** | OHOS x86_64 ORT 1.16.3（15.0 MB） |
| `entry/src/main/ets/vits/OrtEngine.ets` | **新增** | ArkTS 侧引擎（整条链路，含动态/静态 mel 图选择） |
| `entry/oh-package.json5` | 改 1 行 | `"libortms.so": "file:./src/main/cpp/types/libortms"` |
| `tools/make_ondevice_model.py` | 改 | `--onnx-pack`（engine=ort 包）、`inspect` 按 engine 检查、`--onnx` 支持 `mel2wav.t*.onnx`、修 `g2p_dur` 从 ONNX 目录读取 |
| `entry/build-profile.json5` | 不动 | 现有 `abiFilters: ["arm64-v8a","x86_64"]` 已够；CMake 按 `${OHOS_ARCH}` 选 `libs/<abi>` |

合并后必须执行一次：`ohpm install --all`（生成 `entry/oh_modules/libortms.so`）。

## 2. NativeVits.ets：双引擎（chunk 负责）

> 原则：**模型里有 ONNX 才走 ORT，其余一律原 `.ms` 路径**；`libvitsms.so` 的 import 与行为不变。

```ts
// 1) 顶部
import { OrtEngine } from './OrtEngine';
import type { OrtSynthResult } from './OrtEngine';

// 2) class 成员
private ort: OrtEngine = new OrtEngine();

// 3) init() 末尾（OR失败不影响 .ms：返回值忽略，只用 .ms 时完全不碰 ORT）
this.ort.init(ctx, threadNum);

// 4) unloadAll() 与 activate() 里（切模型/删模型前释放 ORT session）
this.ort.destroyAll();

// 5) synthesize() 开头分流
if (OrtEngine.hasOnnx(this.spec.dir)) {
  const r: OrtSynthResult = await this.ort.synthesize(ctx, this.spec.id, this.spec.dir,
    this.spec.sid, ids, dur, speed, lang);
  const out: NativeTestResult = {
    ok: r.ok, abi: r.abi, modelId: r.modelId, t2mLoadMs: r.t2mLoadMs, m2wLoadMs: r.m2wLoadMs,
    t2mMs: r.t2mMs, m2wMs: r.m2wMs, threadPid: r.threadPid, t2mInputs: r.t2mInputs,
    m2wInputs: r.m2wInputs, melFrames: r.melFrames, tier: r.tier, tierFrames: r.tierFrames,
    summary: r.summary, audioSamples: r.audioSamples, seconds: r.seconds, peak: r.peak,
    wavPath: r.wavPath, rtf: r.rtf
  };
  return out;
}
```

`OrtEngine.synthesize` 的签名：

```ts
synthesize(ctx: common.UIAbilityContext, modelId: string, dir: string, sid: number,
           ids: number[], dur: Float32Array, speed: number, lang: string): Promise<OrtSynthResult>
```

- `dir` = 模型目录（导入包 `<filesDir>/models/<id>/`）；内置模型想走 ORT 时先把
  rawfile 里的 `models/*.onnx` 复制到沙箱再把目录传进来（`OrtEngine` 不管 rawfile）。
- `speed` 语义与现 `NativeVits.synthesize` 一致（`length_scale = 1/speed`）。
- `dur` 仍是 `Float32Array(T_TEXT=512)`，与 `.ms` 路径共用 `packDur`/`DUR_*`。
- 返回 `tier`：动态 mel 图为 `0`，静态档为 `128/256/512/1024`；`tierFrames` 同值。

## 3. OnDeviceModel.ets：识别 ONNX 包（import/ui2 负责）

当前 `tiersIn()` 只认 `mel2wav.t*.ms`，`requiredMissing()` 强制 `text2mel.ms`，所以
ONNX 包会显示「缺文件」。最小补丁：

```ts
// tiersIn(dir)：ORT 包
if (fs.accessSync(`${dir}/text2mel.onnx`)) {
  if (fs.accessSync(`${dir}/mel2wav.onnx`)) return [];      // 动态图：空数组 = 不分档
  const out: number[] = [];
  const names = fs.listFileSync(dir);
  for (const n of names) {
    if (n.startsWith('mel2wav.t') && n.endsWith('.onnx')) {
      const t = Number.parseInt(n.substring('mel2wav.t'.length, n.length - '.onnx'.length), 10);
      if (Number.isFinite(t) && t > 0) out.push(t);
    }
  }
  out.sort((a, b) => a - b);
  return out;
}

// requiredMissing(dir, tiers)：按包类型分支
const onnx = fs.accessSync(`${dir}/text2mel.onnx`);
if (onnx) {
  if (!fs.accessSync(`${dir}/mel2wav.onnx`) && tiers.length === 0) missing.push('mel2wav.onnx');
} else {
  if (!fs.accessSync(`${dir}/text2mel.ms`)) missing.push('text2mel.ms');
  if (tiers.length === 0) missing.push('mel2wav.t*.ms');
}
```

另外建议：`VitsModelInfo` 加 `engine: string`（`model.json.engine`，缺省 `'mslite'`），
卡片/详情显示 `ORT`，`tierFor()` 遇到 `tiers=[]` 直接返回 0（调用方 `ensureTier` 只在
`.ms` 路径用）。`importModelZip` 的校验复用 `requiredMissing`，改一处即可。

## 4. ONNX 包（`--onnx-pack`）

已实现并实测：

```powershell
# torch 侧：导出 -> 直接打 ONNX 包（不做 converter_lite）
& $py tools\make_ondevice_model.py build --model xya --id xya_ort --onnx-pack

# 已有 ONNX：零转换
& $py tools\make_ondevice_model.py build --onnx D:\path\to\onnx --meta meta.json `
    --onnx-pack --id xya_ort
```

包内：`text2mel.onnx` + `mel2wav.onnx`（或 `mel2wav.t<N>.onnx`）+ `model.json`
（`engine:"ort"`、`tiers:[]` 或档位、`onnx:{text2mel,mel2wav}`）+ `g2p_dur_*.json` + `dur_*.json`。

`--onnx` 目录要求：`text2mel.onnx` 必须是**「dur 作为运行时输入」**的静态图
（`x/x_lengths/length_scale/dur`，见 §12/§14.3）；`mel2wav.onnx` 动态轴最佳。
`meta.json`（或目录里的 `model.json`）提供 `symbols/cleaner/add_blank/prompts/output_sr/hop`；
有 `g2p_dur_{zh,ja}.json` 会一起打包。

## 5. 验收数据（真机，同句 81 token / 230 帧 / 2.670 s）

| 指标 | MS Lite | ORT |
|---|---|---|
| t2m load / run | 36 / 122 ms | 173 / 143 ms |
| m2w load / run | 190 / 1838 ms（T256） | 248 / 1786 ms（动态 T230） |
| RTF | 0.73 | 0.74 |
| `m_p` min/max/mean | -3.7087 / 2.1038 / 0.000006 | 同左 |
| 误差 | — | `max abs Δm_p = 5.484e-6`，帧数 230=230 |
| 音频一致性 | — | SNR 57.1 dB（对照 fp16 T256） |

## 6. 测试期临时文件（**不要合并**）

- `entry/src/main/ets/entryability/OrtTestAbility.ets`、`entry/src/main/ets/pages/OrtTest.ets`
- `module.json5` / `resources/base/profile/main_pages.json` 里的 `OrtTestAbility` 与 `pages/OrtTest` 条目
- `resources/rawfile/models/Tong.text2mel.onnx`、`Tong.mel2wav.onnx`（测试构建用，+112 MB；
  正式包不放，ORT 只服务导入的 ONNX 包）
