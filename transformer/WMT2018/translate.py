"""推理入口：加载训练好的权重，用 beam search 把英文翻译成中文。

提供两种用法：
    one_sentence_translate(sent)  翻译单句（供程序调用）
    translate_example()           命令行交互翻译
"""
import logging
import warnings

import numpy as np
import torch

import config
from beam_decoder import beam_search
from model.build_model import make_model
from tools.tokenizer_utils import chinese_tokenizer_load, english_tokenizer_load

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s - %(funcName)s:%(lineno)d",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def translate(src, model):
    """翻译一个批次：src (B, S_src) 的 token id → 中文译文列表。"""
    sp_chn = chinese_tokenizer_load()

    with torch.no_grad():
        # 加载最佳权重；map_location 保证 GPU/CPU 环境都能加载
        state = torch.load(config.test_model_path, map_location=config.device)
        model.load_state_dict(state)
        model.eval()

        # 源端 padding mask：(B, 1, S_src)
        src_mask = (src != config.padding_idx).unsqueeze(-2)

        # 束搜索 → 每句取分数最高的候选 → id 解码为中文
        hypotheses, _ = beam_search(
            model, src, src_mask,
            config.max_len, config.padding_idx,
            config.bos_idx, config.eos_idx, config.beam_size, config.device,
        )
        best_ids = [hyp[0] for hyp in hypotheses]
        return [sp_chn.decode_ids(ids) for ids in best_ids]


def one_sentence_translate(sent):
    """翻译单句英文，返回译文字符串。"""
    model = make_model(
        config.src_vocab_size, config.tgt_vocab_size,
        config.n_layers, config.d_model, config.d_ff, config.n_heads, config.dropout,
    )

    # 分词器只加载一次，复用它取 BOS/EOS 并编码
    sp_eng = english_tokenizer_load()
    bos, eos = sp_eng.bos_id(), sp_eng.eos_id()
    src_tokens = [[bos] + sp_eng.EncodeAsIds(sent) + [eos]]
    batch_input = torch.LongTensor(np.array(src_tokens)).to(config.device)

    return translate(batch_input, model)[0]


def translate_example():
    """命令行交互：循环读取英文句子并打印译文，输入空行退出。"""
    examples = [
        "The government has implemented various policies to improve the living standards of its citizens.",
    ]
    print("示例：", examples[0])

    while True:
        sent = input("请输入英文句子进行翻译（直接回车退出）：").strip()
        if not sent:
            break
        print("翻译结果：", one_sentence_translate(sent))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    translate_example()
