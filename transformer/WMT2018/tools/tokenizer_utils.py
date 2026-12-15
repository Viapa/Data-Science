"""SentencePiece 分词器加载工具。

中英文各训练了一个 SentencePiece 模型，放在 tokenizer/ 目录下。
本模块只负责把 .model 文件加载成可直接编码/解码的对象。
"""
import sentencepiece as spm


def _load(model_name):
    """通用加载器：加载 tokenizer/<model_name>.model，返回分词器对象。"""
    sp = spm.SentencePieceProcessor()
    sp.Load(f"./tokenizer/{model_name}.model")
    return sp


def chinese_tokenizer_load():
    """加载中文分词器（tokenizer/chn.model）。"""
    return _load("chn")


def english_tokenizer_load():
    """加载英文分词器（tokenizer/eng.model）。"""
    return _load("eng")
