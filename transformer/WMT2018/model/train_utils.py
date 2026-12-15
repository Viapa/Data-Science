"""训练工具：Noam 学习率调度 + 多 GPU 分块损失计算。

    get_std_opt          构造标准 Noam 优化器（Adam + warmup 衰减）
    NoamOpt              Noam 学习率调度器
    MultiGPULossCompute  多卡并行地把隐藏状态投影到词表、算 loss、反传更新
"""
import torch
import torch.nn as nn


class NoamOpt:
    """Noam 调度器：先线性预热 warmup 步，之后按 1/sqrt(step) 衰减。"""

    def __init__(self, model_size, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0          # 已更新的步数
        self.warmup = warmup    # 预热步数
        self.factor = factor    # 学习率整体缩放系数
        self.model_size = model_size  # 通常是 d_model
        self._rate = 0          # 当前学习率

    def step(self):
        """按当前步数调整学习率，并执行一次参数更新。"""
        self._step += 1
        rate = self.rate()
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self._rate = rate
        self.optimizer.step()

    def rate(self, step=None):
        """计算第 step 步的学习率。"""
        step = self._step if step is None else step
        return self.factor * (self.model_size ** -0.5) * min(
            step ** -0.5, step * self.warmup ** -1.5
        )


def get_std_opt(model):
    """为 Transformer 构造标准 Noam 优化器（betas/eps 取自论文）。"""
    base = torch.optim.Adam(model.parameters(), lr=0, betas=(0.9, 0.98), eps=1e-9)
    return NoamOpt(model.src_embed[0].d_model, 1, 10000, base)


class MultiGPULossCompute:
    """在多张 GPU 上计算损失并反传。

    为什么分块(chunk)：生成器把 d_model 投影到词表(vocab 维)，中间张量很大，
    一次性对整条序列计算会爆显存，所以沿序列维切成 chunk_size 一段段算。
    训练时(opt 非 None)额外把每段的梯度收集回主卡，完成一次参数更新。
    """

    def __init__(self, generator, criterion, devices, opt=None, chunk_size=5):
        """
        Args:
            generator: 输出端投影层（Linear + log_softmax）。
            criterion: 损失函数（此处为 CrossEntropyLoss）。
            devices: 参与计算的 GPU id 列表。
            opt: 优化器；传 None 表示只算 loss、不反传（验证/测试用）。
            chunk_size: 每次计算的序列长度切片大小。
        """
        self.generator = generator
        # 每张卡一份损失函数副本
        self.criterion = nn.parallel.replicate(criterion, devices=devices)
        self.opt = opt
        self.devices = devices
        self.chunk_size = chunk_size

    def __call__(self, out, targets, normalize):
        """
        Args:
            out: 模型输出的隐藏状态 (B, S, d_model)。
            targets: 目标 token id (B, S)。
            normalize: 归一化分母，即有效 token 数。
        Returns:
            批量总 loss（已经乘回 normalize，供外层再除以 token 数）。
        """
        total = 0.0
        need_grad = self.opt is not None

        # 生成器复制到各卡，输出与目标按 batch 维 scatter 到各卡
        generators = nn.parallel.replicate(self.generator, devices=self.devices)
        out_shards = nn.parallel.scatter(out, target_gpus=self.devices)
        target_shards = nn.parallel.scatter(targets, target_gpus=self.devices)
        # 保存每个 chunk 在各卡上对 out 的梯度，最后拼回主卡
        out_grads = [[] for _ in out_shards]

        seq_len = out_shards[0].size(1)
        for i in range(0, seq_len, self.chunk_size):
            # 截取当前 chunk；训练时打开梯度，验证时 detach 掉
            out_chunk = [
                shard[:, i:i + self.chunk_size].detach().requires_grad_(need_grad)
                for shard in out_shards
            ]

            # 并行投影到词表 → (B, chunk, vocab)
            probs = nn.parallel.parallel_apply(generators, out_chunk)
            # 摊平成 (B*chunk, vocab) 与 (B*chunk,) 以匹配 CrossEntropyLoss
            loss_inputs = [
                (p.contiguous().view(-1, p.size(-1)),
                 t[:, i:i + self.chunk_size].contiguous().view(-1))
                for p, t in zip(probs, target_shards)
            ]
            losses = nn.parallel.parallel_apply(self.criterion, loss_inputs)

            # 各卡 loss 汇总到主卡并归一化
            loss = nn.parallel.gather(losses, target_device=self.devices[0])
            loss = loss.sum() / normalize
            total += loss.detach()

            if need_grad:
                loss.backward()
                # 记录本 chunk 对每张卡 out 的梯度
                for j, shard_loss in enumerate(losses):
                    out_grads[j].append(out_chunk[j].grad.detach().clone())

        if need_grad:
            # 把每张卡各 chunk 的梯度沿序列维拼回，再 gather 到主卡，
            # 对原始 out 做一次反向传播，把梯度送到 Transformer 主干，最后更新参数
            out_grads = [torch.cat(grads, dim=1) for grads in out_grads]
            gathered_grad = nn.parallel.gather(out_grads, target_device=self.devices[0])
            out.backward(gradient=gathered_grad)
            self.opt.step()
            self.opt.optimizer.zero_grad()

        return total * normalize
