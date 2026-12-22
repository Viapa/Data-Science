"""
xnet.py — X-Network (DESCN 论文 Sec 3.3; Zhong et al., KDD 2022)
================================================================================
它是什么
--------
X-Network 是 X-Learner 的**端到端神经网络版**，也是 DESCN 去掉 ESN 部分后的
独立变体（论文原文：X-Network 可看作 DESCN 的变体，其中 ESN 部分被删除）。

它和 TARNet/CFRNet 不是一类东西：
    TARNet/CFRNet : 共享表示 + 双响应 head，τ = μ1 - μ0 是"副产品"
    X-Network     : 显式引入 PTE（pseudo treatment effect）网络 τ'，把两组
                    响应函数在 **logit 空间交叉**，让小样本组借另一组的信息

为什么能缓解样本不平衡（Lazada 治疗组仅 22%）
--------------------------------------------------------------------------------
干预组样本同时训练两个目标：
    L_TR  : 事实响应  μ1 = σ(h1(z))       与 y 的 BCE
    L_CR' : 交叉对照  μ0' = σ(h1(z) - τ') 与 y 的 BCE  ("干预组若未干预")
对照组样本同时训练两个目标：
    L_CR  : 事实响应  μ0 = σ(h0(z))       与 y 的 BCE
    L_TR' : 交叉干预  μ1' = σ(h0(z) + τ') 与 y 的 BCE  ("对照组若被干预")

于是 μ1 既吃 treatment 的 factual，又吃 control 的 cross；μ0 反之。
τ' 作为中间变量把两组响应"绑"在一起，等价于端到端地做 X-Learner 的
imputed treatment effect，但基学习器与效应网络联合优化，不受基模型上限约束。

在 logit 尺度做加减（而非概率尺度）的两个好处（论文明确说明）：
    1. h1 ± τ' 不受 [0,1] 截断约束，数值稳定；
    2. 当 μ 接近 0 或 1 时，logit 空间能放大微弱的 uplift 信号，更易学习。

交叉项权重 cross_weight（本项目扩展，非论文原始项）
--------------------------------------------------------------------------------
    total = factual_treat + factual_ctrl + cross_weight * (cross_ctrl + cross_treat)
    cross_weight=1.0（默认）为论文原始四项等权；调到 0 则退化为纯 TARNet
    （只保留事实响应、丢弃 PTE 交叉监督）。train 与 val 用同一权重口径。

推理时 ITE（与 TARNet / benchmark 其它模型同口径，概率尺度）
--------------------------------------------------------------------------------
    tau_hat(x) = σ(h1(z)) - σ(h0(z))
PTE 网络输出 τ'(z) 仅作诊断（predict_pte），不直接当 ITE —— 因为 τ' 是 logit
尺度的交叉强度，量纲与概率差不同，直接拿来排序会与全场口径不一致。

网络结构
--------------------------------------------------------------------------------
    X -> phi(X): 共享表示层（复用 tarnet.py 的 _SharedRepresentation）
          |-> h1(z) -> logit μ1   (TR head)
          |-> h0(z) -> logit μ0   (CR head)
          +-> hτ(z) -> τ'          (PTE head, logit 尺度, 默认 zero-init)

PTE head 最后一层默认 zero-init：训练初期 τ'≈0，μ1'≈μ1、μ0'≈μ0，
交叉项与事实项起点一致，避免随机大 τ' 破坏事实响应学习。

接口（与 tarnet / cfrnet / dragonnet 同构）
--------------------------------------------------------------------------------
    model = build_xnetwork("X-Network", n_features, ...)
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
    model.predict_pte(X) -> ndarray(tau_prime)   # 诊断用
诊断属性: history_(每轮 factual_t/c/cross_c/t/val), tau_train_, mean_tau_train_,
          pte_train_mean_, val_t_frac_, z_train_, device

依赖: numpy, torch；网络骨架复用 tarnet.py
参考实现: https://github.com/kailiang-zhong/DESCN  (x_learner_main.py / X-Network)
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .tarnet import _resolve_device, _SharedRepresentation, _OutcomeHead
except ImportError:  # pragma: no cover
    from tarnet import _resolve_device, _SharedRepresentation, _OutcomeHead


def _stratified_split(t: np.ndarray, val_fraction: float, seed: int):
    """按 treatment 分层切分：val 各组占比与整体一致，避免比例波动影响 val loss。"""
    rng = np.random.default_rng(seed)
    tr_parts, val_parts = [], []
    for g in (0, 1):
        idx = np.flatnonzero(t == g)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_fraction))
        val_parts.append(idx[:n_val])
        tr_parts.append(idx[n_val:])
    val_idx = np.concatenate(val_parts)
    tr_idx = np.concatenate(tr_parts)
    rng.shuffle(tr_idx)
    rng.shuffle(val_idx)
    return tr_idx, val_idx


class XNetwork:
    """
    X-Network：共享表示 + 三 head(μ1/μ0/PTE) + logit 交叉响应损失。

    参数
        n_features        : 输入特征维度（Lazada=83）
        representation_dim: 共享表示维度，默认 200
        head_dim          : 三个 head 的隐层维度，默认 200
        n_layers          : 共享表示层数，默认 2
        dropout           : 默认 0.1
        lr / weight_decay : Adam 参数，默认 3e-4 / 1e-4
        batch_size        : 默认 4096
        epochs            : 最大训练轮数，默认 500
        patience          : early stopping 耐心（监控 val total loss）
        val_fraction      : 分层抽出的验证比例，默认 0.1（绝不碰 test）
        grad_clip         : 梯度裁剪阈值，默认 5.0
        zero_init_pte     : PTE head 最后一层 zero-init，默认 True
        cross_weight      : 交叉响应项(cross_ctrl+cross_treat)的权重，默认 1.0
                            （论文等权口径）；0=退化为纯 TARNet；train/val 同口径
        pte_clip          : 推理 predict_pte 时 τ' 的裁剪绝对值，默认 5.0（仅诊断）
        use_gpu / device  : 设备
        seed              : 随机种子
        verbose           : 是否逐 epoch 打印
    """

    def __init__(
        self,
        n_features: int,
        *,
        representation_dim: int = 200,
        head_dim: int = 200,
        n_layers: int = 2,
        dropout: float = 0.1,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        batch_size: int = 4096,
        epochs: int = 500,
        patience: int = 50,
        val_fraction: float = 0.1,
        grad_clip: float = 5.0,
        zero_init_pte: bool = True,
        cross_weight: float = 1.0,
        pte_clip: float = 5.0,
        use_gpu: bool = True,
        device=None,
        seed: int = 42,
        verbose: bool = True,
    ):
        if not 0.0 <= val_fraction < 1.0:
            raise ValueError("val_fraction 必须在 [0,1)")
        self.n_features = int(n_features)
        self.representation_dim = int(representation_dim)
        self.head_dim = int(head_dim)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.val_fraction = float(val_fraction)
        self.grad_clip = float(grad_clip)
        self.zero_init_pte = bool(zero_init_pte)
        self.cross_weight = float(cross_weight)
        self.pte_clip = float(pte_clip)
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.device = torch.device(device if device is not None else _resolve_device(use_gpu))

        self.shared = None
        self.head1 = None   # TR: logit μ1
        self.head0 = None   # CR: logit μ0
        self.pte = None     # PTE: τ' (logit scale)
        self.mean_ = None
        self.std_ = None
        self.history_: list[dict] = []
        self.tau_train_ = None
        self.mean_tau_train_ = None
        self.pte_train_mean_ = None
        self.val_t_frac_ = None
        self.z_train_ = None

    # -------------------------------------------------------------------------
    # 初始化 / 标准化
    # -------------------------------------------------------------------------
    def _init_network(self):
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self.shared = _SharedRepresentation(
            self.n_features, self.representation_dim, self.n_layers, self.dropout
        ).to(self.device)
        self.head1 = _OutcomeHead(self.representation_dim, self.head_dim, self.dropout).to(self.device)
        self.head0 = _OutcomeHead(self.representation_dim, self.head_dim, self.dropout).to(self.device)
        self.pte = _OutcomeHead(self.representation_dim, self.head_dim, self.dropout).to(self.device)
        if self.zero_init_pte:
            # _OutcomeHead.net = [Linear, LN, ReLU, Dropout, Linear]；把最后一层 Linear 清零
            last_linear = [m for m in self.pte.net if isinstance(m, nn.Linear)][-1]
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)

    def _standardize_fit(self, X: np.ndarray):
        self.mean_ = torch.as_tensor(X.mean(axis=0), dtype=torch.float32, device=self.device)
        std = np.maximum(np.asarray(X.std(axis=0), dtype=np.float64), 1e-6)
        self.std_ = torch.as_tensor(std, dtype=torch.float32, device=self.device)

    def _to_tensor(self, X: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        return (x - self.mean_) / self.std_

    def _parameters(self):
        return (list(self.shared.parameters())
                + list(self.head1.parameters())
                + list(self.head0.parameters())
                + list(self.pte.parameters()))

    # -------------------------------------------------------------------------
    # 四项损失（训练集 batch 与验证集共用同一口径）
    # -------------------------------------------------------------------------
    @staticmethod
    def _four_losses(h1, h0, tau_p, y, t, cross_weight=1.0):
        """
        返回 (total, factual_treat, factual_ctrl, cross_ctrl, cross_treat)
            factual_treat : T=1 上 BCE(σ(h1), y)
            cross_ctrl    : T=1 上 BCE(σ(h1 - τ'), y)   干预组若未干预 -> μ0'
            factual_ctrl  : T=0 上 BCE(σ(h0), y)
            cross_treat   : T=0 上 BCE(σ(h0 + τ'), y)   对照组若被干预 -> μ1'
        每项在对应组内取均值。total = 事实两项 + cross_weight * 交叉两项：
        cross_weight=1.0 为论文等权；0 退化为纯 TARNet。
        返回的四项均为未加权的原始值（便于诊断对比），仅 total 受权重影响。
        组内为空时该项记 0（batch 极端情况），不影响梯度。
        """
        m1 = t == 1
        m0 = t == 0
        zero = torch.zeros((), dtype=h1.dtype, device=h1.device)

        factual_treat = (F.binary_cross_entropy_with_logits(h1[m1], y[m1])
                         if bool(m1.any()) else zero)
        cross_ctrl = (F.binary_cross_entropy_with_logits(h1[m1] - tau_p[m1], y[m1])
                      if bool(m1.any()) else zero)
        factual_ctrl = (F.binary_cross_entropy_with_logits(h0[m0], y[m0])
                        if bool(m0.any()) else zero)
        cross_treat = (F.binary_cross_entropy_with_logits(h0[m0] + tau_p[m0], y[m0])
                       if bool(m0.any()) else zero)
        total = (factual_treat + factual_ctrl
                 + cross_weight * (cross_ctrl + cross_treat))
        return total, factual_treat, factual_ctrl, cross_ctrl, cross_treat

    # -------------------------------------------------------------------------
    # fit
    # -------------------------------------------------------------------------
    def fit(self, X, y, t):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        t = np.asarray(t, dtype=np.float32).ravel()
        if X.ndim != 2 or X.shape[0] != y.shape[0] or y.shape[0] != t.shape[0]:
            raise ValueError("X/y/t 维度不一致")
        if X.shape[1] != self.n_features:
            raise ValueError(f"X 特征数 {X.shape[1]} != n_features {self.n_features}")
        if not np.isin(t, [0, 1]).all():
            raise ValueError("treatment 必须为 0/1")

        self._init_network()
        self._standardize_fit(X)

        x_all = self._to_tensor(X)
        y_all = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        t_all = torch.as_tensor(t, dtype=torch.float32, device=self.device)
        n = x_all.shape[0]

        # 分层切分（treatment 占比与整体一致）
        if self.val_fraction > 0 and n > 1000:
            tr_idx_np, val_idx_np = _stratified_split(t, self.val_fraction, self.seed)
            tr_idx = torch.as_tensor(tr_idx_np, dtype=torch.long, device=self.device)
            val_idx = torch.as_tensor(val_idx_np, dtype=torch.long, device=self.device)
            self.val_t_frac_ = float(t[val_idx_np].mean())
        else:
            all_idx = torch.arange(n, device=self.device)
            tr_idx, val_idx = all_idx, all_idx[:0]
            self.val_t_frac_ = float(t.mean())
        x_tr, y_tr, t_tr = x_all[tr_idx], y_all[tr_idx], t_all[tr_idx]

        opt = torch.optim.Adam(self._parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_loss, best_state, bad_epochs = float("inf"), None, 0
        self.history_ = []

        for epoch in range(1, self.epochs + 1):
            epoch_t0 = time.perf_counter()
            self.shared.train(); self.head1.train(); self.head0.train(); self.pte.train()
            perm = torch.randperm(x_tr.shape[0], device=self.device)
            acc = np.zeros(5, dtype=np.float64)  # total, ft, fc, cc, ct
            n_batch = 0
            for start in range(0, x_tr.shape[0], self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb, yb, tb = x_tr[idx], y_tr[idx], t_tr[idx]
                z = self.shared(xb)
                h1, h0, tp = self.head1(z), self.head0(z), self.pte(z)
                losses = self._four_losses(h1, h0, tp, yb, tb, self.cross_weight)
                loss = losses[0]

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._parameters(), self.grad_clip)
                opt.step()
                acc += np.array([float(v.detach()) for v in losses])
                n_batch += 1

            train_mean = acc / max(1, n_batch)

            # 验证：四项 total loss，同口径
            if val_idx.numel() > 0:
                self.shared.eval(); self.head1.eval(); self.head0.eval(); self.pte.eval()
                with torch.no_grad():
                    zv = self.shared(x_all[val_idx])
                    losses_v = self._four_losses(
                        self.head1(zv), self.head0(zv), self.pte(zv),
                        y_all[val_idx], t_all[val_idx], self.cross_weight)
                    val_loss = float(losses_v[0].detach())
            else:
                val_loss = float(train_mean[0])

            rec = dict(epoch=epoch, train_total=float(train_mean[0]),
                       factual_treat=float(train_mean[1]), factual_ctrl=float(train_mean[2]),
                       cross_ctrl=float(train_mean[3]), cross_treat=float(train_mean[4]),
                       val_total=val_loss)
            self.history_.append(rec)
            if self.verbose:
                elapsed = time.perf_counter() - epoch_t0
                marker = " *" if val_loss < best_loss - 1e-6 else ""
                print(f"    epoch {epoch:3d}/{self.epochs} "
                      f"FT={rec['factual_treat']:.5f} FC={rec['factual_ctrl']:.5f} "
                      f"CC={rec['cross_ctrl']:.5f} CT={rec['cross_treat']:.5f} "
                      f"val={val_loss:.5f} | {elapsed:5.1f}s{marker}", flush=True)

            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {
                    "shared": copy.deepcopy(self.shared.state_dict()),
                    "head1": copy.deepcopy(self.head1.state_dict()),
                    "head0": copy.deepcopy(self.head0.state_dict()),
                    "pte": copy.deepcopy(self.pte.state_dict()),
                }
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    if self.verbose:
                        print(f"    early stop at epoch {epoch} (best val={best_loss:.5f})", flush=True)
                    break

        if best_state is not None:
            self.shared.load_state_dict(best_state["shared"])
            self.head1.load_state_dict(best_state["head1"])
            self.head0.load_state_dict(best_state["head0"])
            self.pte.load_state_dict(best_state["pte"])

        self.tau_train_ = self.predict_uplift(X)
        self.mean_tau_train_ = float(self.tau_train_.mean())
        self.pte_train_mean_ = float(self.predict_pte(X).mean())

        # train 表示 & PTE 诊断（供 run 脚本使用，不参与训练）
        self.shared.eval(); self.pte.eval()
        with torch.no_grad():
            z_all = self.shared(self._to_tensor(X))
            self.z_train_ = z_all.cpu().numpy()
        return self

    # -------------------------------------------------------------------------
    # predict
    # -------------------------------------------------------------------------
    def predict_uplift(self, X) -> np.ndarray:
        """ITE = σ(h1) - σ(h0)（概率尺度，与 TARNet / benchmark 同口径）。"""
        if self.shared is None:
            raise RuntimeError("请先调用 fit")
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        out = np.empty(n, dtype=np.float64)
        chunk = 65536
        self.shared.eval(); self.head1.eval(); self.head0.eval()
        with torch.no_grad():
            for start in range(0, n, chunk):
                z = self.shared(self._to_tensor(X[start:start + chunk]))
                p1 = torch.sigmoid(self.head1(z)).cpu().numpy()
                p0 = torch.sigmoid(self.head0(z)).cpu().numpy()
                out[start:start + chunk] = p1 - p0
        return np.clip(out, -1.0, 1.0)

    def predict_pte(self, X) -> np.ndarray:
        """PTE τ'(x)（logit 尺度，诊断用；不作为 ITE）。"""
        if self.shared is None:
            raise RuntimeError("请先调用 fit")
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        out = np.empty(n, dtype=np.float64)
        chunk = 65536
        self.shared.eval(); self.pte.eval()
        with torch.no_grad():
            for start in range(0, n, chunk):
                z = self.shared(self._to_tensor(X[start:start + chunk]))
                out[start:start + chunk] = self.pte(z).cpu().numpy()
        return np.clip(out, -self.pte_clip, self.pte_clip)


# ==============================================================================
# 工厂 / 注册表
# ==============================================================================

XNET_MODELS = {"X-Network": dict()}


def build_xnetwork(name: str, n_features: int, *, use_gpu: bool = True,
                   seed: int = 42, verbose: bool = True,
                   cross_weight: float | None = None, **net_kwargs) -> XNetwork:
    """
    按名字构造 X-Network。name 目前仅 'X-Network'。
    cross_weight 显式传入时覆盖 net_kwargs（供命令行/消融）。
    """
    if cross_weight is not None:
        net_kwargs["cross_weight"] = float(cross_weight)
    if name not in XNET_MODELS:
        raise ValueError(f"未知模型: {name}，可选 {list(XNET_MODELS)}")
    return XNetwork(n_features=n_features, use_gpu=use_gpu, seed=seed,
                    verbose=verbose, **dict(XNET_MODELS[name]), **net_kwargs)
