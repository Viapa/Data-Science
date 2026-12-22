# -*- coding: utf-8 -*-
"""
M3TN — Multi-gate Mixture-of-Experts based Multi-valued Treatment Network
================================================================================
论文: Zexu Sun, Xu Chen. "M3TN: Multi-Gate Mixture-of-Experts Based
      Multi-Valued Treatment Network for Uplift Modeling", ICASSP 2024.
      arXiv:2401.14426

论文核心（K+1 值 treatment，t in {0,1,...,K}，本 benchmark 为二值 K=1）
--------------------------------------------------------------------------------
1) 特征表示模块 MMoE：N 个专家 MLP（ReLU），每个预测头一个线性门控 + softmax

    f_n(x) = MLP_n(x),  n = 1..N
    g_k(x) = softmax(W_{g_k} x),  W_{g_k} in R^{N x d}
    phi_k(x) = sum_{n=1}^{N} g_{k,n}(x) f_n(x),  k in {0,1,...,K}

2) 重参数化模块：共享 control 响应头 h_0 输出 mu_0，各 treatment 头 h_k
   直接输出显式 uplift tau^k（而非绝对响应），再相加得到 mu_k：

    mu_0(x)   = h_0(phi_0(x))
    tau^k(x)  = h_k(phi_k(x)),  k = 1..K
    mu_k(x)   = mu_0(x) + tau^k(x)

3) 目标函数（论文 Eq.3 的 factual 实现 + L2 正则）

    L = E[ 1[t=0]*(mu_0 - y)^2 + sum_{k=1}^{K} 1[t=k]*(mu_k - y)^2 ] + lambda*||Theta||_2^2

    论文 Eq.3 写成 sum_k L(mu_k, y(k)) 的潜在结果形式；实际每个样本只观测
    一个 treatment，故按真实 t 取 factual 项（无 IPW / MMD / cross-response）。
    注意：论文未使用 stop_gradient，mu_0 同时接收 control 与 treated 的梯度。
    但在 Lazada 强选择偏差（propensity AUC~0.935）+ 稀疏二值响应下，mu_0 可仅凭 X
    吸收绝大部分 T 效应，令 tau 梯度趋零并塌缩为常数；因此本实现默认开启
    stop_grad_mu0=True（与 EUEN 口径一致），置 False 可回退论文原始公式。

    逐元素损失 loss_type 支持三种口径（默认 'mse'=论文官方）：
      'mse'   : (mu_hat - y)^2
      'bce'   : BCEWithLogits(mu_hat, y)（mu_0 / tau 为 logit 空间）
      'huber' : F.huber_loss(mu_hat, y, delta=huber_delta)，默认 delta=0.5，
                截断大残差样本的梯度（参考 DeepDR 抗离群配置）

推理分数：tau_1(x) = h_1(phi_1(x))（显式 uplift，不做 sigmoid/clip）。

与论文/复现版的差异说明
--------------------------------------------------------------------------------
    - 原论文未公开具体网络宽度、lr、lambda、expert 数（仅说明用 Optuna 搜索），
      且无官方开源代码；本实现严格按论文公式还原结构，默认超参参考社区复现版
      (SZU-AdvTech-2024) 的搜索空间 [experts 3..8, rank 32/64/128, lr 1e-4..1e-2]
      选取，全部可由命令行覆盖。
    - 社区复现版在 expert 输出与门控上额外加 softmax/dropout/多层 gate，
      与论文 "expert = MLP with ReLU, gate = linear + softmax" 不符；此处以论文为准。
    - Adam(lr) + 显式 lambda*sum(W^2)（不混入 Adam weight_decay），与 benchmark
      中 EUEN/EEUEN 的 L2 口径一致。

依赖: numpy, torch
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _MLP(nn.Module):
    """通用 MLP：Linear + ReLU × L，最后一层线性输出。"""

    def __init__(self, in_dim: int, hidden_dims: List[int], out_dim: int) -> None:
        super().__init__()
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        layers: List[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class M3TNNet(nn.Module):
    """论文标准 M3TN：MMoE 表示层 + 显式 uplift 重参数化头。"""

    def __init__(
        self,
        n_features: int,
        n_treatments: int = 1,
        n_experts: int = 4,
        expert_hidden: int = 128,
        expert_out: int = 64,
        head_hidden: List[int] | None = None,
        gate_hidden: int = 0,
        l2_reg: float = 1e-4,
        huber_delta: float = 0.5,
    ) -> None:
        super().__init__()
        if n_treatments < 1 or n_experts < 1:
            raise ValueError("n_treatments 与 n_experts 必须 >= 1")
        if huber_delta <= 0:
            raise ValueError("huber_delta 必须 > 0")
        self.n_features = int(n_features)
        self.n_treatments = int(n_treatments)
        self.n_experts = int(n_experts)
        self.expert_hidden = int(expert_hidden)
        self.expert_out = int(expert_out)
        self.l2_reg = float(l2_reg)
        self.huber_delta = float(huber_delta)
        self.head_hidden = list(head_hidden) if head_hidden is not None else [64, 32]
        self.gate_hidden = int(gate_hidden)

        # N 个专家：MLP with ReLU（论文 3.2 节）
        self.experts = nn.ModuleList([
            _MLP(self.n_features, [self.expert_hidden], self.expert_out)
            for _ in range(self.n_experts)
        ])

        # K+1 个门控：官方为线性变换 + softmax；gate_hidden>0 为可选非线性消融
        self.gates = nn.ModuleList()
        for _ in range(self.n_treatments + 1):
            if self.gate_hidden > 0:
                self.gates.append(_MLP(
                    self.n_features, [self.gate_hidden], self.n_experts))
            else:
                self.gates.append(nn.Linear(self.n_features, self.n_experts))

        # 共享 control 头 h_0 + K 个 uplift 头 h_1..h_K
        self.h0 = _MLP(self.expert_out, self.head_hidden, 1)
        self.hk = nn.ModuleList([
            _MLP(self.expert_out, self.head_hidden, 1)
            for _ in range(self.n_treatments)
        ])
        self.stop_grad_mu0 = True

    def l2_penalty(self) -> torch.Tensor:
        """论文目标 lambda * ||Theta||_2^2：所有 Linear.weight，不含 bias。"""
        if self.l2_reg <= 0:
            p = next(self.parameters())
            return torch.zeros((), device=p.device, dtype=p.dtype)
        return self.l2_reg * sum(
            torch.sum(m.weight * m.weight)
            for m in self.modules() if isinstance(m, nn.Linear)
        )

    def forward(
        self, X: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (mu0, taus, gates, expert_stack)：
        mu0 (B,1), taus (B,K), gates (B,K+1,N), expert_stack (B,N,r)。
        """
        expert_stack = torch.stack([f(X) for f in self.experts], dim=1)  # (B,N,r)
        gates_list = [F.softmax(g(X), dim=1) for g in self.gates]        # (B,N)
        gates = torch.stack(gates_list, dim=1)                           # (B,K+1,N)

        phi0 = (gates[:, 0, :, None] * expert_stack).sum(dim=1)          # (B,r)
        mu0 = self.h0(phi0)

        taus = []
        for k in range(self.n_treatments):
            phik = (gates[:, k + 1, :, None] * expert_stack).sum(dim=1)  # (B,r)
            taus.append(self.hk[k](phik))
        taus_t = torch.cat(taus, dim=1)                                  # (B,K)
        return mu0, taus_t, gates, expert_stack

    def factual_loss(self, mu0: torch.Tensor, taus: torch.Tensor,
                     y: torch.Tensor, t: torch.Tensor,
                     loss_type: str = "mse") -> torch.Tensor:
        """factual 损失：t=0 用 mu0，t=k 用 mu0 + tau^k；支持 mse/bce/huber。"""
        mu0_use = mu0.detach() if self.stop_grad_mu0 else mu0
        y2 = y.reshape(-1, 1)
        t_long = t.reshape(-1, 1).to(dtype=torch.long)

        def _elem_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            if loss_type == "mse":
                return F.mse_loss(pred, target, reduction="none")
            if loss_type == "bce":
                return F.binary_cross_entropy_with_logits(pred, target, reduction="none")
            return F.huber_loss(pred, target, delta=self.huber_delta, reduction="none")

        is_ctrl = (t_long == 0).to(y2.dtype)
        total = is_ctrl * _elem_loss(mu0, y2)
        for k in range(self.n_treatments):
            mask = (t_long == k + 1).to(y2.dtype)
            muk = mu0_use + taus[:, k:k + 1]
            total = total + mask * _elem_loss(muk, y2)
        return torch.mean(total)


class M3TNModel:
    """M3TN 训练与预测封装（与 EuenModel / EEUENModel 同接口风格）。"""

    def __init__(
        self,
        n_features: int,
        n_treatments: int = 1,
        n_experts: int = 4,
        expert_hidden: int = 128,
        expert_out: int = 64,
        head_hidden: List[int] | None = None,
        gate_hidden: int = 0,
        l2_reg: float = 1e-4,
        loss_type: str = "mse",
        huber_delta: float = 0.5,
        stop_grad_mu0: bool = True,
        lr: float = 1e-3,
        batch_size: int = 5000,
        n_epochs: int = 50,
        seed: int = 42,
        use_gpu: bool = True,
        verbose: bool = True,
    ) -> None:
        if loss_type not in ("mse", "bce", "huber"):
            raise ValueError("loss_type 仅支持 'mse'（官方）/'bce'/'huber'（对照）")
        if huber_delta <= 0:
            raise ValueError("huber_delta 必须 > 0")

        self.seed = int(seed)
        self.device = torch.device(
            "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        # 必须在构造网络前设 seed，保证权重初始化可复现
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.net = M3TNNet(
            n_features=n_features, n_treatments=n_treatments,
            n_experts=n_experts, expert_hidden=expert_hidden,
            expert_out=expert_out, head_hidden=head_hidden,
            gate_hidden=gate_hidden, l2_reg=l2_reg,
            huber_delta=huber_delta,
        )
        self.net.stop_grad_mu0 = bool(stop_grad_mu0)
        self.net.to(self.device)

        self.loss_type = loss_type
        self.huber_delta = float(huber_delta)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.n_epochs = int(n_epochs)
        self.verbose = bool(verbose)
        self.history_: List[Dict[str, float]] = []
        self.tau_train_: np.ndarray | None = None
        self.mean_tau_train_: float = float("nan")

    def _tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=self.device)

    def _check_input(self, X, y=None, t=None):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.net.n_features:
            raise ValueError(f"X 维度异常: {X.shape}, n_features={self.net.n_features}")
        if t is not None:
            t = np.asarray(t, dtype=np.int64).ravel()
            if len(t) != len(X) or not np.isin(t, np.arange(self.net.n_treatments + 1)).all():
                raise ValueError("t 必须与 X 等长且取值在 0..n_treatments")
        if y is not None:
            y = np.asarray(y, dtype=np.float32).ravel()
            if len(y) != len(X):
                raise ValueError("y 必须与 X 等长")
        return X, y, t

    def fit(self, X, y, t) -> "M3TNModel":
        X, y, t = self._check_input(X, y=y, t=t)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        rng = np.random.default_rng(self.seed)

        x_all = self._tensor(X)
        y_all = self._tensor(y)
        t_all = torch.as_tensor(t, dtype=torch.float32, device=self.device)
        n = len(X)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.history_ = []

        for ep in range(1, self.n_epochs + 1):
            self.net.train()
            perm = rng.permutation(n)
            loss_sum = mse_sum = l2_sum = 0.0
            nb = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                opt.zero_grad(set_to_none=True)
                mu0, taus, _, _ = self.net(x_all[idx])
                data_loss = self.net.factual_loss(
                    mu0, taus, y_all[idx], t_all[idx], self.loss_type)
                l2 = self.net.l2_penalty()
                loss = data_loss + l2
                loss.backward()
                opt.step()
                loss_sum += float(loss.detach())
                mse_sum += float(data_loss.detach())
                l2_sum += float(l2.detach())
                nb += 1
            rec = dict(
                epoch=ep,
                loss=loss_sum / max(nb, 1),
                response=mse_sum / max(nb, 1),
                l2=l2_sum / max(nb, 1),
            )
            self.history_.append(rec)
            if self.verbose and (ep == 1 or ep % 5 == 0 or ep == self.n_epochs):
                print(f"    epoch {ep:3d}/{self.n_epochs} "
                      f"loss={rec['loss']:.5f} resp={rec['response']:.5f} "
                      f"l2={rec['l2']:.5f}")

        self.net.eval()
        self.tau_train_ = self.predict_uplift(X)
        self.mean_tau_train_ = float(np.mean(self.tau_train_))
        return self

    def _predict_tensors(self, X, chunk: int = 65536
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """分块返回 (mu0, tau_1, gates)，形状 (N,), (N,), (N,K+1,N_expert)。"""
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        mu_out = np.empty(n, dtype=np.float32)
        tau_out = np.empty(n, dtype=np.float32)
        gate_out = np.empty((n, self.net.n_treatments + 1, self.net.n_experts),
                            dtype=np.float32)
        self.net.eval()
        with torch.no_grad():
            for s in range(0, n, chunk):
                xb = self._tensor(X[s:s + chunk])
                mu0, taus, gates, _ = self.net(xb)
                mu_out[s:s + chunk] = mu0.cpu().numpy().ravel()
                tau_out[s:s + chunk] = taus[:, 0].cpu().numpy().ravel()
                gate_out[s:s + chunk] = gates.cpu().numpy()
        return mu_out, tau_out, gate_out

    def predict_uplift(self, X) -> np.ndarray:
        """二值 benchmark 主分数：tau_1(x) = h_1(phi_1(x))。"""
        _, tau1, _ = self._predict_tensors(X)
        return tau1.astype(np.float64)

    def predict_components(self, X) -> Dict[str, np.ndarray]:
        """返回 mu0 / tau / gates，便于诊断 MMoE 门控分化。"""
        mu0, tau1, gates = self._predict_tensors(X)
        return dict(
            mu0=mu0.astype(np.float64),
            tau=tau1.astype(np.float64),
            gate_ctrl=gates[:, 0, :].astype(np.float64),
            gate_treat=gates[:, 1, :].astype(np.float64),
        )
