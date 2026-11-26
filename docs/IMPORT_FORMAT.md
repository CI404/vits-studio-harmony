# 端上模型包格式（导入规范）

鸿蒙端通过系统文件选择器导入 **zip 包**，解压到 `filesDir/models/<id>/`。
文件必须位于 zip **根目录**（不能多套一层文件夹），否则会报「缺少必需文件」。

支持两种包，**二选一，不能混**：

| 包类型 | 引擎 | 判断依据 | 是否需要 PC 转换 |
|---|---|---|---|
| `.ms` 包 | MindSpore Lite | 有 `text2mel.ms` | 需要（`converter_lite`） |
| `.onnx` 包 | ONNX Runtime | 有 `text2mel.onnx` | **不需要** |

---

## A. `.ms` 包（默认）

```
<任意名字>.zip
├─ model.json              ← 必需
├─ text2mel.ms             ← 必需（静态图，输入 x[1,512] / x_lengths / length_scale / dur[1,512]）
├─ mel2wav.t128.ms         ← 至少一个档位
├─ mel2wav.t256.ms           档位取值：128 / 256 / 512 / 1024
├─ mel2wav.t512.ms           运行时按 y_lengths 选最小够用档
├─ mel2wav.t1024.ms
├─ dur.ms                  ← 可选，时长预测头（精度提升明显，+32 MB）
├─ g2p_dur_ja.json         ← 可选，G2P 时长表（缺 dur.ms 时回退用）
├─ g2p_dur_zh.json         ← 可选
└─ README.txt              ← 可选
```

## B. `.onnx` 包（ORT）

```
├─ model.json              ← 必需，engine 必须为 "ort"，tiers 为 []
├─ text2mel.onnx           ← 必需
├─ mel2wav.onnx            ← 动态版（tiers 为空）
  或 mel2wav.t<N>.onnx     ← 静态档位版（至少一个）
```

> 只要检测到 `text2mel.onnx`，就按 ONNX 包校验，不再要求 `.ms`。

---

## `model.json` 字段

| 字段 | 必需 | 类型 | 说明 |
|---|---|---|---|
| `id` | ✅ | string | 模型 id，同时作为目录名（会做合法化：去非法字符） |
| `speaker` | ✅ | string | 界面显示名，如 `Tong · 瞳` |
| `language` | ✅ | string | `ja` / `zh`（决定语言 chips 默认值） |
| `output_sr` | ✅ | int | 输出采样率，经典 VITS 为 `22050` |
| `add_blank` | ✅ | bool | 音素之间是否插 0；本模型为 `true`（N 音素 → 2N+1 token） |
| `symbols` | ✅ | string[] | **模型自己的音素表**；G2P 输出按它映射 id，缺失符号会被丢弃并计数 |
| `tiers` | ✅ | int[] | 已包含的声码器档位，如 `[128,256,512,1024]`；ORT 动态版为 `[]` |
| `cleaner` | ⭕ | string | `cjke_cleaners2`（IPA）/ `zh_ja_mixture_cleaners`（罗马字）；缺失时按符号数推断（68→IPA、52→罗马字） |
| `dur_model` | ⭕ | string | 时长模型文件名，如 `dur.ms` |
| `prompts` | ⭕ | object | 包内示范句（G2P 不可用时回退）：`{"ja":{"ids":[...],"dur":[...]}, "zh":{...}}` |
| `profile` | ⭕ | string | 静态图 profile 备注，如 `t2m:512/m2w:1024` |

最小示例：

```json
{
  "id": "Tong",
  "speaker": "Tong · 瞳",
  "language": "ja",
  "output_sr": 22050,
  "add_blank": true,
  "symbols": ["_", ",", ".", "a", "i", "u", "e", "o", "N", "..."],
  "tiers": [128, 256, 512, 1024],
  "cleaner": "cjke_cleaners2",
  "dur_model": "dur.ms"
}
```

---

## 生成方式

**推荐：桌面端一键导出**

模型卡右上角 `⇪` → 选择档位（可多选）→ 生成 zip → 用 `hdc file send` 推到手机 `Download/`，再在 App 里导入。

**命令行**

```powershell
# 从训练产物打包（.ms 包）
python tools\make_ondevice_model.py build --model Tong --id Tong --tiers 128,256,512,1024

# 从经典 VITS 的 config.json + G_*.pth 打包
python tools\make_ondevice_model.py build --dir <模型目录> --id xya --tiers 128,256

# 直接出 ONNX 包（免 .ms 转换）
python tools\make_ondevice_model.py build --model Tong --id Tong --onnx-pack

# 自检
python tools\make_ondevice_model.py inspect <包.zip>
```

---

## 常见失败原因

| App 提示 | 原因 | 处理 |
|---|---|---|
| `包里没有 model.json` | 缺元信息文件 | 补 `model.json` |
| `缺少必需文件：text2mel.ms、mel2wav.t*.ms` | 缺主图 / 缺所有档位 / 文件被套了一层子目录 | 确保文件在 zip 根目录 |
| 导入成功但内容念错 | `symbols` 与端上 G2P 表不匹配 | 打包时写入正确的 `symbols`；界面会提示「回退包内示范句」 |
| 长句报「档位不足」 | 包内最大档位太小 | 增加更高档位（512/1024）或缩短单段 |
| ORT 包无时长头 | ONNX 包未带 `dur.ms` | 属预期差异；需要更高时长精度就用 `.ms` 包 |

---

## 体积参考

| 内容 | 大小 |
|---|---|
| `text2mel.ms` | ~28–30 MB |
| `mel2wav.t128/t256/t512/t1024.ms` | 各 ~45–48 MB |
| `dur.ms` | ~32 MB |
| 四档包合计 | ~197 MB（压缩后 ~187 MB） |
| ONNX 包（动态） | ~110 MB |
