# NOTICE

代码：**MIT**（见 [`LICENSE`](LICENSE)）。

**模型权重与角色音色不属于本仓库。** 本仓库不含任何 `*.ms / *.onnx / *.pth / *.ckpt / *.npz / *.npy`
模型文件，也不含任何 `.p12 / .cer / .p7b / .csr` 签名材料。
由本工程加载的模型，其权利归各自所有者，本工程**仅用于个人研究与学习**。

- 不得商用；不得二次分发角色模型 / 音色包 / 合成音频；
- 不得用于冒充、欺诈或误导他人；
- 端上 G2P 词典由 pypinyin / jieba / opencc / MeCab(IPADIC) 等开源项目的产物派生，
  这些词典遵循各自上游许可；
- 本工程未包含任何第三方二进制库：`libonnxruntime.so` 需自行获取，
  仓库里只有 ONNX Runtime 的**公开头文件与 LICENSE**（`app/entry/src/main/cpp/third_party/onnxruntime/`），
  其许可见该目录下的 `LICENSE`。

完整声明见父仓库 `vits-studio/NOTICE.md`。
