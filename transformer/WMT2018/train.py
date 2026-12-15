"""
训练主入口 —— Transformer 中英机器翻译

本文件只负责"训练流程编排"，不重复实现模型结构、数据处理和损失计算：
    config                    超参数、路径、设备配置
    tools.data_loader         MTDataset（分词+padding）、Batch（构造 src/trg 及各类 mask）
    tools.tokenizer_utils     SentencePiece 分词器加载
    model.build_model            Transformer 结构及 make_model 工厂
    model.train_utils         Noam 优化器、MultiGPULossCompute（多卡损失计算 + 反向传播）
    beam_decoder              beam_search 自回归解码
    tools.create_exp_folder   为每次训练创建独立的实验 / 权重目录

一次训练的完整链路（见 run → train）：
    数据 → DataLoader → Batch → model.forward（得到隐藏状态）
         → LossCompute（内部 generator 投影到词表 + 算 loss + 反传更新）
         → 每轮末 evaluate（beam_search 生成译文 → BLEU 打分）
         → 按 BLEU 保存最佳 / 最后一轮权重
"""

import os
import logging
import warnings

import sacrebleu
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from beam_decoder import beam_search
from model.build_model import make_model
from model.train_utils import MultiGPULossCompute, get_std_opt
from tools.create_exp_folder import create_exp_folder
from tools.data_loader import MTDataset
from tools.tokenizer_utils import chinese_tokenizer_load

# 统一日志格式，各模块用 __name__ 命名，便于定位输出来源
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def run_epoch(data_loader, model, loss_compute, desc=""):
    """跑完一个 epoch 的全部 batch，返回按目标 token 数归一化的平均损失。

    Args:
        data_loader: DataLoader，每次产出一个 Batch。
        model: DataParallel 包装后的模型，训练和验证统一用它做前向。
        loss_compute: 可调用对象，内部完成"隐藏状态 → 词表 → loss"。
            训练时传带 optimizer 的实例（会反传 + 更新参数），
            验证 / 测试时传 opt=None 的实例（只算 loss）。
        desc: 进度条前缀，用于区分 train / dev / test。

    Returns:
        float: 该 epoch 每个目标 token 的平均 loss。
    """
    total_loss = 0.0
    total_tokens = 0

    for batch in tqdm(data_loader, desc=desc):
        # 模型前向只到解码器隐藏状态 (B, S_t, d_model)；
        # 投影到词表和计算 loss 由 loss_compute 内的 generator + criterion 完成。
        hidden = model(batch.src, batch.trg, batch.src_mask, batch.trg_mask)

        # loss_compute 返回"批量总 loss × normalize"，normalize 即有效 token 数。
        # 用 .item() 取标量，避免把 GPU tensor 带进累加器。
        loss = loss_compute(hidden, batch.trg_y, batch.ntokens)
        total_loss += loss.item()
        total_tokens += batch.ntokens.item()

    return total_loss / total_tokens


def evaluate(data_loader, model):
    """用 beam search 在给定数据集上生成译文，返回 sacrebleu 的语料级 BLEU。

    流程：src → beam_search 自回归生成 id 序列 → 每句取分数最高的候选
          → decode_ids 还原为中文 → 与真实译文一起送入 sacrebleu 打分。
    """
    sp_chn = chinese_tokenizer_load()
    references = []  # 真实译文，每句一个字符串
    hypotheses = []  # 模型译文，每句一个字符串

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="evaluate"):
            src = batch.src
            # 源端 padding mask：非 pad 位置为 True，形状 (B, 1, S_src)
            src_mask = (src != config.padding_idx).unsqueeze(-2)

            # all_hypotheses 形如 [[句1的 beam 候选], [句2的 beam 候选], ...]
            all_hypotheses, _ = beam_search(
                model, src, src_mask,
                config.max_len, config.padding_idx, config.bos_idx, config.eos_idx,
                config.beam_size, config.device,
            )
            # 每条源句只取分数最高的 1 条候选（索引 [0]）
            best_ids = [hyp[0] for hyp in all_hypotheses]
            hypotheses.extend(sp_chn.decode_ids(ids) for ids in best_ids)
            references.extend(batch.trg_text)

    # sacrebleu 要求 references 形如 [[ref1], [ref2], ...]：
    # 每句译文对应一个参考列表（这里每句只有 1 个参考译文）。
    bleu = sacrebleu.corpus_bleu(hypotheses, [references], tokenize="zh")
    return float(bleu.score)


def train(train_data, dev_data, model, model_par, criterion, optimizer):
    """逐 epoch 训练，并在每轮末依据验证集 BLEU 挑选 / 保存最佳权重。"""
    best_bleu = -float("inf")
    _, weights_folder = create_exp_folder()  # 第一个返回值（exp 目录）本函数用不到

    for epoch in range(1, config.epoch_num + 1):
        logger.info("第 %d/%d 轮：训练 + 验证", epoch, config.epoch_num)

        # ---- 训练：带 optimizer，内部完成反向传播与参数更新 ----
        # model.train() 对 DataParallel 的原模型生效，二者共享参数与状态
        model.train()
        train_loss = run_epoch(
            train_data, model_par,
            MultiGPULossCompute(model.generator, criterion, config.device_id, optimizer),
            desc="train",
        )

        # ---- 验证 loss：opt=None，只算 loss 不更新参数 ----
        model.eval()
        dev_loss = run_epoch(
            dev_data, model_par,
            MultiGPULossCompute(model.generator, criterion, config.device_id, None),
            desc="dev",
        )

        # ---- 验证 BLEU：beam search 生成译文并打分 ----
        bleu_score = evaluate(dev_data, model)
        logger.info(
            "Epoch %d | train_loss %.3f | dev_loss %.3f | BLEU %.2f",
            epoch, train_loss, dev_loss, bleu_score,
        )

        # ---- 保存最佳：BLEU 刷新时先删除旧 best，再存新的，避免文件堆积 ----
        if bleu_score > best_bleu:
            if best_bleu != -float("inf"):
                old_path = os.path.join(weights_folder, f"best_bleu_{best_bleu:.2f}.pth")
                if os.path.exists(old_path):
                    os.remove(old_path)
            best_path = os.path.join(weights_folder, f"best_bleu_{bleu_score:.2f}.pth")
            torch.save(model.state_dict(), best_path)
            best_bleu = bleu_score
            logger.info("已保存最佳模型：%s", best_path)

    # ---- 训练全部结束后额外存一份 last，便于断点续训 ----
    last_path = os.path.join(weights_folder, f"last_bleu_{bleu_score:.2f}.pth")
    torch.save(model.state_dict(), last_path)
    logger.info("已保存最后一轮模型：%s", last_path)


def test(data_loader, model, criterion):
    """加载已保存的权重，在测试集上报告 loss 与 BLEU。"""
    # map_location 保证权重能从 GPU / CPU 任一环境加载
    state = torch.load(config.model_path, map_location=config.device)
    model.load_state_dict(state)
    model_par = torch.nn.DataParallel(model)
    model.eval()

    test_loss = run_epoch(
        data_loader, model_par,
        MultiGPULossCompute(model.generator, criterion, config.device_id, None),
        desc="test",
    )
    bleu_score = evaluate(data_loader, model)
    logger.info("Test | loss %.3f | BLEU %.2f", test_loss, bleu_score)


def build_dataloader(data_path, shuffle):
    """按路径构建一个 DataLoader；collate_fn 用数据集实例方法完成分词与 mask 构造。"""
    dataset = MTDataset(data_path)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,  # 仅训练集打乱，提升泛化
        collate_fn=dataset.collate_fn,
    )


def run():
    """组装数据 / 模型 / 损失 / 优化器，然后启动训练。"""
    train_loader = build_dataloader(config.train_data_path, shuffle=True)
    dev_loader = build_dataloader(config.dev_data_path, shuffle=False)
    test_loader = build_dataloader(config.test_data_path, shuffle=False)

    # 工厂函数按 config 超参组装完整 Transformer（含 Xavier 初始化与设备搬运）
    model = make_model(
        config.src_vocab_size, config.tgt_vocab_size,
        config.n_layers, config.d_model, config.d_ff, config.n_heads, config.dropout,
    )
    model_par = torch.nn.DataParallel(model)  # 多 GPU 包装，与原 model 共享参数

    # reduction='sum' + ignore_index=padding：配合 ntokens 做"每 token 平均"归一化
    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=config.padding_idx, reduction="sum",
    )
    optimizer = get_std_opt(model)  # Noam（warmup + 衰减）包装 Adam

    train(train_loader, dev_loader, model, model_par, criterion, optimizer)
    test(test_loader, model, criterion)   # 需要测试时解开注释


if __name__ == "__main__":
    # 需在进程首次使用 CUDA 前限定可见 GPU；与 config.gpu_id / device_id 保持一致
    os.environ["CUDA_VISIBLE_DEVICES"] = config.gpu_id
    warnings.filterwarnings("ignore")
    run()
