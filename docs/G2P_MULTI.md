# §19 通用端上 G2P：双前端 + 符号表解耦

> 设备：HOP-AL10 `<DEVICE_SN>`。桌面口径：`vits-upgrade/text/cleaners.py`
> （`cjke_cleaners2` / `zh_ja_mixture_cleaners`），**唯一权威**。
> 端上实现：`app/entry/src/main/ets/vits/G2pCore.ets`（纯计算）+ `G2p.ets`（rawfile/资源包装）。

## 1. 为什么要改

§16/§17 的端上 G2P 只做一件事：把文本变成 **Tong 的 68 符号 IPA**，id 直接用固定表下标。
后果（§15.9）：导入的 `xya` / `HK416` 是 **52 符号 + `zh_ja_mixture_cleaners`（罗马字）**，
`g2pMatches` 一比对长度不等就整句回退包内示范句 —— **用户自己打的包永远念不了任意文本**。

§19 把两件事拆开：

| 层 | 职责 | 谁决定 |
|---|---|---|
| 前端（phonemes） | 文本 → 音素串 | 模型的 `cleaner`（`model.json.cleaner`，缺失时按符号数推断） |
| 映射（ids） | 音素串 → id 序列 | **模型自己的 `symbols`**（`model.json.symbols`），不是固定 68 表 |
| 时长（dur） | 每个 token 几帧 | 包内 `g2p_dur_<lang>.json`（按符号索引，用该模型自己的 teacher 拟合），缺失时用内置表 |

## 2. 前端

`G2pCore.frontendFor(cleaner)`：

| cleaner | 前端 | 音素风格 | 谁在用 |
|---|---|---|---|
| `cjke_cleaners2` | `ipa` | IPA（`ko↑nn^itʃiwa`） | Tong（内置 + 导入） |
| `zh_ja_mixture_cleaners` | `romaji` | 罗马字（`koNniʧiwa`） | HK416 / xya |
| 其它 | — | 不支持 → 守卫回退示范句 | — |

`model.json` 没有 `cleaner`（§19 之前打的包）时按符号表推断：
68 → `ipa`，52 → `romaji`，其它 ≥60 当 `ipa`、<60 当 `romaji`，并在日志里写
`[g2p] … model.json 没有 cleaner，按 N 符号推断为 X 前端`。

### 2.1 IPA 分支（不变）

```
[中文] cn2an 数字 → jieba(DAG+DP) → pypinyin 字/词组 bopomofo → latin_to_bopomofo
      → bopomofo_to_ipa(62 条) → i([aoe])→j / u([aoəe])→w / [sɹ]`⁼ʰ? → ɹ` / s⁼ʰ? → ɹ
[日语] 汉字词典 → 假名 → romaji token → 去浊(见 2.3) → sokuon(Q)/hatsuon(N)
      → _romaji_to_ipa2(12 条)
[尾部] 去尾空格 + 末字符不是 ,.!?-…~ 时补 '.'
```

### 2.2 罗马字分支（新增，逐条对齐 `text/cleaners.py`）

```
[中文] = chinese_to_romaji
  同一条 bopomofo 源 → bopomofo_to_romaji（ㄏ→h、ㄐ→ʧ⁼、ㄑ→ʧʰ、ㄓ→ʦ`⁼、ㄔ→ʦ`ʰ、
  ㄗ→ʦ⁼、ㄘ→ʦʰ、ㄝ→e、ㄞ→ai、ㄟ→ei、ㄠ→au、ㄡ→ou、ㄧㄢ→yeNN、ㄢ→aNN、ㄧㄣ→iNN、
  ㄣ→əNN、ㄤ→aNg、ㄧㄥ→iNg、ㄨㄥ→uNg、ㄩㄥ→yuNg、ㄥ→əNg；ㄩㄢ/ㄩㄣ 上游没有条目，
  所以是 ㄩ+ㄢ/ㄣ 分两次命中）
  → i([aoe])→y / u([aoəe])→w / [ʦsɹ]`⁼ʰ? → ɹ` / [ʦs]⁼ʰ? → ɹ / ɻ→ɹ`
  → 尾部（与 IPA 同一个 cleanerTail）
[日语] = japanese_to_romaji_with_accent(...).replace('ts','ʦ').replace('u','ɯ')
  同一条假名源 → romaji token → 去浊（I/U）→ **不做 sokuon/hatsuon、不做 IPA 改写**
  （所以 Q=っ、N=ん 原样保留：52 符号表里它们就是独立符号）→ ts→ʦ / u→ɯ / ...→… → 尾部
```

### 2.3 去浊（I/U）：两个前端都要，且**必须**做

pyopenjtalk 把「两个无声辅音之间的 i/u」标成 `I`/`U`，`text/japanese.py` 在 IPA 分支把它们
改写成 `i*`/`ɯ*`，在罗马字分支**原样保留大写**。`I`/`U`/`i*`/`ɯ*` 都是 68 与 52 两张表里的
独立符号，所以端上也要产出它们，否则 id 序列对不上、音色也不同。

端上规则（无 mecab 词/重音边界，只能说「无声辅音之间，或无声辅音之后到句末」）：

```
上一字符 ∈ {k s t h p ʃ ʧ ʦ f}  且  (下一字符 ∈ {k s t h p ʃ ʧ ʦ f Q} 或 下一字符不是 ASCII 字母/串尾)
    i → I，u → U
```

实测（`docs/evidence/g2p_models_report.*`）：HK416/xya 日语不一致率从 **4.30% → 1.28%**
（且 Tong IPA 从 0.885% → 0.531%），代价是对 `シタ/ワカリマシタヨ` 这类
「重音短语首/词界」位置会误标（6/1093 字符）。

另外补了一条拼写信息：**片假名 ハ/ヘ 永远读 `ha/he`**，只有平假名 は/へ 才可能是助词
`wa/e`（mecab 靠词典判，端上只能靠假名种类）。这条把 には/タイヘン 之类从
`niwa/taieN` 拉回 `niha/taiheN`。

## 3. 映射（符号表解耦）

```ts
export interface SymTab { symbols: string[]; index: Map<string, number>; maxLen: number }
mapPhonemes(ph, st) → { ids, kept, dropped, lost[] }
```

* **贪心最长匹配**：先试最长的符号（`maxLen` 由表里最长条目决定），命中就前进；
  这样单字符表（68/52）与含多字符符号的表都能用。
* **模型没有的音素 → 丢弃**，`dropped` 计数、`lost` 记去重后的字符，**一次日志**：
  `[g2p] 降级：hk416 的 52 符号表里没有 ʦ ʧ —— 丢弃 5/68 个音素（7.4%），其余照常合成`
* **不报错、不越界**：id 永远来自目标表的下标，天然不可能越界（这是 §15.9 事故的根治）。
* `add_blank` 不变：`ids` → `0 id 0 id … 0`（N 音素 → 2N+1 token）；仍截断到 511（偶数长度截到 510）。

## 4. 时长

每层都可退化：

| 优先级 | 来源 | 键 | 说明 |
|---|---|---|---|
| 1 | 包内 `g2p_dur_<lang>.json` | **音素符号** | 打包时用**该模型自己的** `dp(noise_scale_w=0)` 在「端上 feed 的 id 序列」上拟合 |
| 2 | 内置 `rawfile/g2p/dur_<lang>.json` | 音素符号 | 与 1 同格式，用 Tong 的 teacher 拟合（§19 起替换了旧的下标格式） |
| 3 | 都没有 | — | `fallback` = 全局平均（表里没有的符号也用它） |

模型：

```
base[k]  = LUT[symbol(ids[k])]  或  blank[b<上下文类>]  或  fallback
pred     = Σ_f count(f)·w[f] + intercept          # 特征见下
factor   = clamp(pred / Σ base, 0.4, 3.0)
dur[k]   = base[k] · factor                        # 和恰好等于 pred
```

特征（打包器与端上逐字节一致）：每个符号的计数、每个 blank 上下文类（`@b0..3`）的计数，
外加候选句子级特征 `@n / @logn / @invn / @n2 / @bfirst / @blast / @b_first / @b_last`；
打包器按**语言**做 5 折 CV 在 3 套候选里挑最好的一套（zh 常选纯 counts，ja 常选 length）。

blank 上下文类（0=两个真音素之间，1=后接标点，2=前接标点，3=两侧都是标点）按**符号**判断，
不再按固定 id，所以对任意符号表都成立。

## 5. 守卫（`Index.g2pGuard`）

```
cleaner 已知 且 音素能映射到该模型的 symbols
   ├─ 都不满足 → 回退包内示范句 + 具体原因
   └─ 满足      → 走 G2P（任意文本）
```

判据（探针句，zh「今天天气不错。」/ ja kana「きょうはいいてんきですね。」，**不加载 12 MB 汉字表**）：

1. `frontendFor(cleaner)` 为空 → `该模型 cleaner=xxx 暂不支持`
2. `kept == 0` → `音素表对不上（0/N 可映射）`
3. `dropped / (kept+dropped) > 30%` → `符号缺失后仍占比过高（N% 音素被丢弃）`
4. 否则 OK（丢弃比例 ≤30% 时按 §3 丢弃并出声，日志留证）

结果按 `(modelId, |symbols|, cleaner, lang)` 缓存；`toast` 与详情面板给的是同一句原因。
语言 chip 可用性也用同一个守卫（52 符号 romaji 模型现在 ja/zh 都亮）。

## 6. 打包侧

`tools/make_ondevice_model.py` 新增：

* `model.json.cleaner` = config `data.text_cleaners[0]`（`--onnx` 模式读 `--meta`）；
* `model.json.g2p_dur` = 实际写入的时长表语言列表；
* `g2p_dur_zh.json` / `g2p_dur_ja.json`：上面的符号索引时长表（几 KB）；
* README 说明端上会读 `cleaner/symbols/g2p_dur_*`。

`--onnx` 模式不跑模型，因此不发时长表（端上自动退到内置表）。

## 7. 已知限制

1. **重音缺失**：端上没有 accent 模型，产出里没有 `↑↓` 与文节空格（桌面有）。
   zh 的 `→↑↓` 是**声调**，两边都有、不能丢；ja 的重音只影响韵律。
2. **片假名/助词**：只有 は/へ 按拼写判断；を→o 固定。
3. **日语长音**：用户打 `きょう`（假名）时端上是 `kyou`，桌面 pyopenjtalk 读 `kyoo`
   （汉字走词典 `きょー` 时两边一致）。
4. **英语/数字**：zh 走 `latin_to_bopomofo`（桌面同样行为）；ja 里的英文字母/全角字母被丢弃
   （桌面 pyopenjtalk 会念成外来语音节）。
5. **jieba 无 HMM**：中文分词空格偶有差异（0.56%）。
6. **时长精度**：线性时长模型的固有误差 —— 60 句留出集上平均 |Δ| 5.3–10.9%，
   单句 <10% 的比例 47–87%（日语好于中文）；真机 18 条里 10 条 <10%。
   它只影响语速，不影响可懂度；再提高只能把 `dp` 头搬上端（静态图现在把 dur 当输入）。
