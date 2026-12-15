# Transformer 英中翻译项目（WMT2018）

基于 *Attention Is All You Need* 的 Transformer 模型，在 WMT2018 英中平行语料上训练一个神经机器翻译系统，并用 beam search 解码、BLEU 评估。

## 一、总体流程

整体分为 **数据准备 → 分词器 → 模型 → 训练 → 推理** 五个阶段：

```
① 数据准备   data/ 下的脚本把原始语料整理成 json（每行 [英文, 中文]）
                 ↓
② 分词       tokenizer/tokenize.py 用 SentencePiece 训练中英 BPE 子词模型
                 ↓
③ 数据加载   tools/data_loader.py 读 json → 分词 → 加 BOS/EOS → padding → 构造 mask → Batch
                 ↓
④ 训练       train.py 调用 build_model 造模型、train_utils 计算损失与更新参数，
             每个 epoch 用 beam_decoder + BLEU 评估并保存最优权重
                 ↓
⑤ 推理       translate.py 加载训练好的权重，对单句做 beam search 翻译
```

- **训练主链路**：`config` 读参数 → `data_loader` 产出 Batch → `build_model` 前向 → `train_utils` 分块算 loss 并反传 → 循环 epoch → `beam_decoder` 评估 BLEU → 存权重到 `run/train/exp*/weights/`
- **推理主链路**：`translate.py` 加载权重与分词器 → 句子编码成 id → `beam_search` 逐词生成 → 中文分词器解码成句子

## 二、目录结构与各模块作用

| 文件 | 作用 |
|---|---|
| `config.py` | 全局配置中心。集中模型超参（d_model=512、8 头、6 层）、词表大小、特殊符号 id、训练/解码参数、数据路径与设备，所有模块统一从这里读取。 |
| `train.py` | 训练入口（总指挥）。编排完整训练循环：跑 epoch、算 loss、评估 BLEU、保存最优/最后权重；不包含具体算法实现。 |
| `translate.py` | 推理入口。加载训练好的权重，提供单句/交互式翻译（基于 beam search）。 |
| `beam_decoder.py` | 束搜索解码。维护 `Beam` 候选路径（分数、回溯指针），实现 `beam_search`：编码器只编码一次，逐词扩展候选，最后回溯出最优译文。 |
| `model/build_model.py` | 模型定义。Transformer 全部组件：Embeddings、PositionalEncoding、MultiHeadedAttention、LayerNorm、FFN、SublayerConnection、Encoder/Decoder 堆叠、Generator，以及工厂函数 `make_model`。 |
| `model/train_utils.py` | 训练工具。`NoamOpt` 实现 warmup + 衰减的学习率调度；`MultiGPULossCompute` 把词表投影分块计算以省显存，并收集梯度反传、更新参数。 |
| `tools/data_loader.py` | 数据管道。实现因果掩码 `subsequent_mask`、`Batch` 数据容器（三种 mask + 目标错位）、`MTDataset` 数据集（读 json、按长度排序减少 padding、`collate_fn` 组 batch）。 |
| `tools/tokenizer_utils.py` | 分词器加载工具。`chinese_tokenizer_load()` / `english_tokenizer_load()` 把训练好的 SentencePiece `.model` 加载成可调用对象。 |
| `tools/create_exp_folder.py` | 实验目录管理。每次训练自动创建 `exp / exp1 / exp2 ...` 目录及 `weights/` 子目录，避免多轮训练权重互相覆盖。 |
| `tokenizer/tokenize.py` | 分词器训练脚本（离线跑一次）。用 SentencePiece 训练中英 BPE 模型，生成 `chn.model/.vocab` 与 `eng.model/.vocab`，并把 `<pad>=0, <unk>=1, <bos>=2, <eos>=3` 的 id 固定下来。 |
| `data/get_corpus.py` | 从 `data/json/{train,dev,test}.json` 抽取中英句子，合并导出为 `corpus.ch` / `corpus.en` 纯文本语料。 |
| `data/analyze_corpus.py` | 统计语料信息：文件大小、行数、字符数、平均句长，并校验中英文行数是否对齐。 |
| `data/json_unicode_preview.py` | 小工具：预览 json 中 `\uXXXX` 转义还原后的中文内容，并打印数据结构。 |

其中 `tokenizer/chn.model`、`chn.vocab`、`eng.model`、`eng.vocab` 是已训练好的分词器模型，数据已前置处理，通常无需重新生成。

## 三、快速开始

```bash
# 训练
python train.py

# 单句翻译（交互式）
python translate.py
```

训练权重保存在 `run/train/exp*/weights/` 下；推理前需在 `config.py` 的 `test_model_path` 中指向要加载的权重文件。

## 四、依赖

Python 3.x、PyTorch、SentencePiece、sacrebleu、tqdm、numpy。有 CUDA 时自动使用 GPU（`config.device`），否则回退 CPU。
