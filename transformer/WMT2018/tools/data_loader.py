"""数据加载：把 JSON 平行语料转成带 mask 的 Batch，供模型训练/评估使用。

核心类：
    MTDataset   读取 json、按长度排序、分词、padding
    Batch       持有 src/trg 张量及三种 mask，并统计有效 token 数
"""
import json

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

import config
from tools.tokenizer_utils import chinese_tokenizer_load, english_tokenizer_load

DEVICE = config.device


def subsequent_mask(size):
    """生成因果掩码 (1, size, size)：位置 i 只能看到 <= i 的位置。

    上三角（不含对角线）置 False，用于解码器自注意力，防止看到未来词。
    """
    mask = np.triu(np.ones((1, size, size)), k=1).astype("uint8")
    return torch.from_numpy(mask) == 0


class Batch:
    """一个批次的数据容器：源/目标张量 + 对应 mask + 有效 token 数。"""

    def __init__(self, src_text, trg_text, src, trg=None, pad=0):
        """
        Args:
            src_text, trg_text: 原始文本列表，用于 BLEU 评估。
            src: (B, S_src) 源端 token id。
            trg: (B, S_trg) 目标端 token id；推理时可传 None。
            pad: padding 的 id。
        """
        self.src_text = src_text
        self.trg_text = trg_text

        self.src = src.to(DEVICE)
        # 源端 padding mask：(B, 1, S_src)，非 pad 处为 True
        self.src_mask = (self.src != pad).unsqueeze(-2)

        if trg is not None:
            trg = trg.to(DEVICE)
            # 解码器输入/标签错位一格：输入去掉末尾词，标签去掉首词(<bos>)
            self.trg = trg[:, :-1]
            self.trg_y = trg[:, 1:]
            # 目标 mask = padding mask & 因果 mask
            self.trg_mask = self.make_std_mask(self.trg, pad)
            # 标签中非 pad 的 token 总数，用于按 token 归一化 loss
            self.ntokens = (self.trg_y != pad).data.sum()

    @staticmethod
    def make_std_mask(tgt, pad):
        """目标 mask：同时屏蔽 padding 和未来位置，形状 (B, 1, S, S)。"""
        pad_mask = (tgt != pad).unsqueeze(-2)
        causal_mask = subsequent_mask(tgt.size(-1)).type_as(pad_mask)
        return pad_mask & causal_mask


class MTDataset(Dataset):
    """机器翻译数据集：加载中英平行语料，按句长排序以减少 padding。"""

    def __init__(self, data_path):
        self.out_en_sent, self.out_cn_sent = self.get_dataset(data_path, sort=True)
        self.sp_eng = english_tokenizer_load()
        self.sp_chn = chinese_tokenizer_load()
        # 特殊符号 id 直接复用英文分词器（中英文词表前 4 个符号一致）
        self.PAD = self.sp_eng.pad_id()
        self.BOS = self.sp_eng.bos_id()
        self.EOS = self.sp_eng.eos_id()

    @staticmethod
    def len_argsort(seq):
        """按句子长度升序排列，返回排序后的索引。"""
        return sorted(range(len(seq)), key=lambda i: len(seq[i]))

    def get_dataset(self, data_path, sort=False):
        """读取 json（每行一对 [英文, 中文]），可选按英文长度排序。"""
        with open(data_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

        out_en_sent = [pair[0] for pair in dataset]
        out_cn_sent = [pair[1] for pair in dataset]

        if sort:
            order = self.len_argsort(out_en_sent)
            out_en_sent = [out_en_sent[i] for i in order]
            out_cn_sent = [out_cn_sent[i] for i in order]
        return out_en_sent, out_cn_sent

    def __getitem__(self, idx):
        return [self.out_en_sent[idx], self.out_cn_sent[idx]]

    def __len__(self):
        return len(self.out_en_sent)

    def collate_fn(self, batch):
        """把一个批次的文本样本分词、加 BOS/EOS、padding，封装成 Batch。"""
        src_text = [x[0] for x in batch]
        tgt_text = [x[1] for x in batch]

        # 分词并补上句子首尾标记
        src_tokens = [[self.BOS] + self.sp_eng.EncodeAsIds(s) + [self.EOS] for s in src_text]
        tgt_tokens = [[self.BOS] + self.sp_chn.EncodeAsIds(s) + [self.EOS] for s in tgt_text]

        # 向右 padding 到批次内最长句
        batch_src = pad_sequence(
            [torch.LongTensor(t) for t in src_tokens], batch_first=True, padding_value=self.PAD
        )
        batch_tgt = pad_sequence(
            [torch.LongTensor(t) for t in tgt_tokens], batch_first=True, padding_value=self.PAD
        )
        return Batch(src_text, tgt_text, batch_src, batch_tgt, self.PAD)
