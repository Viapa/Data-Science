# -*- coding: utf-8 -*-
"""
hum.py — HUM / HMUM 离线模块（arXiv:2511.18997, Kuaishou）在 Lazada 单 treatment 场景的适配实现
================================================================================
论文
----
    Chenhao Zhai, Chang Meng, Xueliang Wang, Shuchang Liu, Xiaolong Hu,
    Xuesong Wang, Shisong Tang, Xiaoqiang Feng, Xiu Li.
    "Heterogeneous Multi-treatment Uplift Modeling for Trade-off Optimization
    in Short-Video Recommendation", arXiv:2511.18997v2 (2025).

HMUM = HUM (Offline Hybrid Uplift Modeling) + DDM (Online Dynamic Decision-Making)。
本文件实现 HUM 部分；DDM 在 Lazada 单响应二值 label 上的退化见 run_hum.py 头部说明。

论文原式（K 个 treatment，单个响应 r，省略下标 r）
--------------------------------------------------------------------------------
    Eq.(1) 特征/干预嵌入:
        e_xi = E_x^T x_i ∈ R^{f_x × d},   e_ti = E_t^T t_i ∈ R^d
        （论文先对连续特征分桶离散化后 Embedding look-up）
    Eq.(2) Target Attention 特征选择（每个分支 k 一套参数 W^k, b^k）:
        w_i^k = Softmax(W^k · e_ti + b^k) ∈ R^{f_x}
        e_xi^k = Σ_{j=1}^{f_x} w_i^k(j) · e_xi,j ∈ R^d
    Eq.(3) 拼接:
        f_i^k = Concat(e_xi^k, e_ti) ∈ R^{2d}
    Eq.(4) 分支内 PLE / MMoE 式门控专家聚合:
        p_m^k = MLP_m^k(f_i^k),  m = 1..M
        g_i^k = Softmax(W_g^k · f_i^k + b_g^k)
        ŷ_i^{1,k} = h_t^k( Σ_m g_i^k(m) p_m^k )
        k=0（control 场景）下各分支独立产生 gate z_i^{0,k'} 与 ŷ_i^{0,k'}
    Eq.(5) 联合优化损失（MSE + 跨分支 control gate 的 KL 对齐）:
        L = (1/N) Σ_i Σ_{k'=1}^{K} [ (y_i^k − ŷ_i^{0,k'})²
                                    + D_KL(z_i^{0,k'} ‖ (1/K)Σ_{k'} z_i^{0,k'}) ]   (t_i=0)
          + (1/N) Σ_i (y_i^k − ŷ_i^{1,k})²                                          (t_i=k≠0)
        训练时对未观测分支做 mask；预测时迭代替换 t_i 得到各分支的两路潜在结果，
        control 最终估计 ŷ_i^{0,*} = (1/K) Σ_k ŷ_i^{0,k}（论文 Eq.6）。

Lazada 场景的 5 点适配（相对论文原式的差异，均可用开关回退）
--------------------------------------------------------------------------------
1. 多 treatment → 多"偏好分支"：
   论文 §5.2.2 在单 treatment 数据集（Lazada/Criteo）上明确将 K 个分支重解释为
   "different preference modeling branches under the same treatment"。
   由此产生一个训练问题：若严格按 Eq.(5) 只监督 factual 分支，K−1 个分支的
   treated 塔将完全无监督。默认 --branch-supervision all 让 K 个分支在同一
   treatment 标签上联合监督（每分支学到一种偏好视角），
   --branch-supervision factual 可切回严格 Eq.(5) mask 供对照。
2. 二值 outcome：
   论文用 MSE（连续观看时长/播放量），Lazada label∈{0,1} 且正例率 ~2%，
   默认改用 BCE（--outcome-loss bce），提供 mse 复现原式。
3. 强选择偏差去偏：
   train 倾向得分 AUC≈0.935、control 占 77.8%、naive ATE +0.0472 vs RCT ATE
   +0.00374。论文 HUM 无 IPS 加权。本实现提供独立的 PropensityLearner 与
   --ips-mode none|ips|ra-ips（默认 ra-ips），其中 RA-IPS 直接复用 CHAUN 的
   KKT 精确权重求解（gamma=1.2, sign=paper 为本项目已验证配置）。
   --ips-mode none 即还原论文原式。
4. 连续特征编码：
   论文离散化 + Embedding look-up；Lazada 83 维以连续计数特征为主，
   默认 --embed-mode linear（Eq.(1) 的连续矩阵形式 e_xi,j = x_j·w_j + b_j，
   保留数值顺序），提供 quant（等频分桶 + Embedding）复现论文离散化。
5. 推理分数：
   单 treatment 下 DDM 的多响应权重退化为常数 w_r=1，
   φ_i = δ_i = ŷ^{1,*}/ŷ^{0,*} − 1 与 τ̂_i = ŷ^{1,*} − ŷ^{0,*} 在 ŷ^{0,*}>0 时
   严格单调等价，排序指标完全一致。默认 --score-mode diff 输出 τ̂，
   提供 delta 输出论文 Eq.(7) 的相对 uplift 以便核对。

数值/工程约定
--------------------------------------------------------------------------------
- KL 方向严格按 D_KL(z^k ‖ z̄) = Σ_m z^k_m log(z^k_m / z̄_m)，
  以 F.kl_div(log(z̄), z^k, reduction='none').sum(-1) 实现。
- propensity 权重始终基于 p_hat.detach()，避免权重自指；
  L_prop + L_prop_reg 对 p_hat 保持梯度，prop_reg 防止 p→t 退化。
- 与 CHAUN / DESCN / M3TN 使用完全相同的 train/test 与标准化口径。
"""

from __future__ import annotations

import copy
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.chaun import CHAUNNet  # RA-IPS KKT 求解器复用（纯静态函数）


# ==============================================================================
# 1. 网络结构
# ==============================================================================

class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, n_layers: int,
                 out_dim: Optional[int] = None, activation=nn.ReLU):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(max(int(n_layers), 0)):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(activation())
            dim = hidden_dim
        layers.append(nn.Linear(dim, out_dim if out_dim is not None else hidden_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FeatureEncoder(nn.Module):
    """Eq.(1): 为每个非干预特征产出 d 维嵌入 e_xi,j，返回 (B, f_x, d)。

    embed_mode='linear' : e_xi,j = x_{i,j} · w_j + b_j（连续版 E_x^T x_i）
    embed_mode='quant'  : 先按 train 分位数分桶，再查 Embedding(f_x * n_bins, d)
    """

    def __init__(self, n_features: int, embed_dim: int,
                 embed_mode: str = "linear", n_bins: int = 16):
        super().__init__()
        self.n_features = int(n_features)
        self.embed_dim = int(embed_dim)
        self.embed_mode = embed_mode
        self.n_bins = int(n_bins)
        if embed_mode == "linear":
            self.w = nn.Parameter(torch.empty(n_features, embed_dim))
            self.b = nn.Parameter(torch.zeros(n_features, embed_dim))
            nn.init.xavier_uniform_(self.w)
        elif embed_mode == "quant":
            self.emb = nn.Embedding(n_features * n_bins, embed_dim)
            nn.init.xavier_uniform_(self.emb.weight)
            # 寄存器：bin_edges (f_x, n_bins-1)，fit 前由 train 分位数填入
            self.register_buffer(
                "bin_edges",
                torch.zeros(n_features, max(n_bins - 1, 1), dtype=torch.float32),
                persistent=True,
            )
            self.register_buffer(
                "feature_offset",
                torch.arange(n_features, dtype=torch.long).unsqueeze(1) * n_bins,
                persistent=False,
            )
        else:
            raise ValueError("embed_mode 仅支持 'linear' 或 'quant'")

    @torch.no_grad()
    def set_bin_edges(self, edges: np.ndarray) -> None:
        """edges: (f_x, n_bins-1) 的分位切点，来自 fit 集，test 只查表。"""
        arr = np.asarray(edges, dtype=np.float32)
        self.bin_edges.copy_(torch.from_numpy(arr).to(self.bin_edges.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.embed_mode == "linear":
            # (B, f_x, 1) * (1, f_x, d) + (1, f_x, d) -> (B, f_x, d)
            return x.unsqueeze(-1) * self.w.unsqueeze(0) + self.b.unsqueeze(0)
        # 等频分桶：count(edge < x) 等价 torch.bucketize(right=False)，
        # 且可对全部 f_x 个特征一次向量化（NaN 比较为 False -> 落入 0 号桶）。
        bins = (x.unsqueeze(-1) > self.bin_edges.unsqueeze(0)).sum(dim=-1)  # (B, f_x)
        idx = bins.clamp(0, self.n_bins - 1).long() + self.feature_offset
        return self.emb(idx)                       # (B, f_x, d)


class TargetAttention(nn.Module):
    """Eq.(2): 以 treatment 嵌入为 query，对 f_x 个特征嵌入做加权求和。

    mode='paper': w^k = Softmax(W^k e_t + b^k)              （样本无关的特征选择）
    mode='dot'  : w^k = Softmax((W_q^k e_t)·(W_k^k e_x)/√d + b^k)（样本相关）
    """

    def __init__(self, n_features: int, embed_dim: int, mode: str = "paper"):
        super().__init__()
        self.mode = mode
        self.n_features = int(n_features)
        self.d = int(embed_dim)
        if mode == "paper":
            # (d,) -> (f_x,)
            self.w = nn.Linear(embed_dim, n_features, bias=False)
            self.b = nn.Parameter(torch.zeros(n_features))
        elif mode == "dot":
            self.wq = nn.Linear(embed_dim, embed_dim, bias=False)
            self.wk = nn.Linear(embed_dim, embed_dim, bias=False)
            self.b = nn.Parameter(torch.zeros(n_features))
        else:
            raise ValueError("attn_mode 仅支持 'paper' 或 'dot'")

    def forward(self, e_x: torch.Tensor, e_t: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """e_x: (B, f_x, d), e_t: (B, d) -> (e_x^k: (B,d), w: (B,f_x))"""
        if self.mode == "paper":
            logits = self.w(e_t) + self.b                   # (B, f_x)
        else:
            q = self.wq(e_t).unsqueeze(1)                   # (B, 1, d)
            k = self.wk(e_x)                                # (B, f_x, d)
            logits = (q * k).sum(-1) / np.sqrt(self.d) + self.b
        w = F.softmax(logits, dim=-1)                       # (B, f_x)
        e_xk = (w.unsqueeze(-1) * e_x).sum(dim=1)           # (B, d)
        return e_xk, w


class HumBranch(nn.Module):
    """Eq.(3)-(4): 单分支 = target attention + M 专家门控 + treated/control 双塔。

    control 门控 z^{0,k} 与 treated 门控 g^{1,k} 分开，
    以便对 z^{0,k} 施加跨分支 KL 对齐（论文 Eq.5 的核心约束）。
    """

    def __init__(self, embed_dim: int, n_experts: int,
                 expert_dim: int, expert_layers: int, tower_layers: int):
        super().__init__()
        in_dim = 2 * embed_dim
        self.experts = nn.ModuleList([
            _MLP(in_dim, expert_dim, expert_layers) for _ in range(n_experts)
        ])
        self.gate_t = nn.Linear(in_dim, n_experts)
        self.gate_c = nn.Linear(in_dim, n_experts)
        self.tower_t = _MLP(expert_dim, expert_dim, tower_layers, out_dim=1)
        self.tower_c = _MLP(expert_dim, expert_dim, tower_layers, out_dim=1)

    def forward(self, f: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """f: (B, 2d) -> (logit_y1, logit_y0, gate_t, gate_c)"""
        experts = torch.stack([m(f) for m in self.experts], dim=1)  # (B, M, d_e)
        g_t = F.softmax(self.gate_t(f), dim=-1)                     # (B, M)
        g_c = F.softmax(self.gate_c(f), dim=-1)                     # (B, M) = z^{0,k}
        p_t = (g_t.unsqueeze(-1) * experts).sum(dim=1)
        p_c = (g_c.unsqueeze(-1) * experts).sum(dim=1)
        y1_logit = self.tower_t(p_t).squeeze(-1)                    # (B,)
        y0_logit = self.tower_c(p_c).squeeze(-1)                    # (B,)
        return y1_logit, y0_logit, g_t, g_c


class PropensityLearner(nn.Module):
    """Lazada 适配：独立倾向得分网络 e_hat(x)，供 IPS / RA-IPS 去偏。"""

    def __init__(self, n_features: int, hidden_dim: int, n_layers: int):
        super().__init__()
        self.net = _MLP(n_features, hidden_dim, n_layers, out_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x).squeeze(-1))


class HUMNet(nn.Module):
    """完整 HUM 前向：K 个偏好分支 + 可选倾向得分头。"""

    def __init__(self, n_features: int, *,
                 n_branches: int = 4, embed_dim: int = 32, n_experts: int = 4,
                 expert_dim: int = 64, expert_layers: int = 1,
                 tower_layers: int = 1,
                 embed_mode: str = "linear", n_bins: int = 16,
                 attn_mode: str = "paper",
                 prop_hidden: int = 64, prop_layers: int = 2):
        super().__init__()
        self.n_branches = int(n_branches)
        self.embed_dim = int(embed_dim)
        self.embed_mode = embed_mode
        self.attn_mode = attn_mode

        self.feature_encoder = FeatureEncoder(n_features, embed_dim, embed_mode, n_bins)
        self.t_emb = nn.Embedding(2, embed_dim)      # e_t = E_t^T t，t∈{0,1}
        nn.init.xavier_uniform_(self.t_emb.weight)
        self.attns = nn.ModuleList([
            TargetAttention(n_features, embed_dim, attn_mode)
            for _ in range(n_branches)
        ])
        self.branches = nn.ModuleList([
            HumBranch(embed_dim, n_experts, expert_dim, expert_layers, tower_layers)
            for _ in range(n_branches)
        ])
        self.prop = PropensityLearner(n_features, prop_hidden, prop_layers)

    @torch.no_grad()
    def set_bin_edges(self, edges: np.ndarray) -> None:
        if self.embed_mode == "quant":
            self.feature_encoder.set_bin_edges(edges)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        """单次 factual 前向；反事实由 predict_potentials 分别喂 t=0 / t=1 得到。

        Returns
            y1_logits / y0_logits : (B, K)
            gate_t / gate_c       : (B, K, M) ; gate_c 即论文 z^{0,k'}
            attn_w                : (B, K, f_x) ; p_hat (B,)
        """
        e_x = self.feature_encoder(x)                # (B, f_x, d)
        t_long = t.long().clamp(0, 1)
        e_t = self.t_emb(t_long)                     # (B, d)
        y1s, y0s, gts, gcs, aws = [], [], [], [], []
        for attn, br in zip(self.attns, self.branches):
            e_xk, w = attn(e_x, e_t)                 # Eq.(2)
            f_k = torch.cat([e_xk, e_t], dim=-1)     # Eq.(3)
            y1, y0, g_t, g_c = br(f_k)               # Eq.(4)
            y1s.append(y1); y0s.append(y0)
            gts.append(g_t); gcs.append(g_c); aws.append(w)
        return dict(
            y1_logits=torch.stack(y1s, dim=1),       # (B, K)
            y0_logits=torch.stack(y0s, dim=1),       # (B, K)
            gate_t=torch.stack(gts, dim=1),          # (B, K, M)
            gate_c=torch.stack(gcs, dim=1),          # (B, K, M)
            attn_w=torch.stack(aws, dim=1),          # (B, K, f_x)
            p_hat=self.prop(x),                      # (B,)
        )

    @staticmethod
    def ra_ips_weights(w_tilde, losses, gamma, lam, sign="paper", n_bisect=28):
        """复用 CHAUN 的 RA-IPS KKT 精确解（保持同一实现与口径）。"""
        return CHAUNNet.ra_ips_weights(
            w_tilde=w_tilde, losses=losses, gamma=gamma,
            lam=lam, sign=sign, n_bisect=n_bisect)

    def compute_losses(
        self, out: Dict[str, torch.Tensor], y: torch.Tensor, t: torch.Tensor, *,
        outcome_loss: str = "bce",
        ips_mode: str = "ra-ips",
        branch_supervision: str = "all",
        gamma: float = 1.2, ra_ips_lambda: float = 1.0,
        ra_ips_sign: str = "paper", ra_ips_bisect: int = 28,
        kl_weight: float = 1.0,
        y0_cons_weight: float = 0.0,
        alpha: float = 1.0, beta: float = 1.0,
        w_clip: float = 0.0,
        p_eps: float = 1e-6,
    ) -> Dict[str, torch.Tensor]:
        """HUM 总目标（Eq.5 + Lazada 去偏适配）。

        L = E[ w_hat · l_fact ] + λ_kl · D_KL(z^{0,k} ‖ mean_k z^{0,k})
            + w_y0 · Var_k(ŷ^{0,k}) + α · BCE(p,t) + β · L_prop_reg
        """
        if outcome_loss not in ("bce", "mse"):
            raise ValueError("outcome_loss 仅支持 'bce' 或 'mse'")
        if branch_supervision not in ("all", "factual"):
            raise ValueError("branch_supervision 仅支持 'all' 或 'factual'")

        y1 = torch.sigmoid(out["y1_logits"])          # (B, K)
        y0 = torch.sigmoid(out["y0_logits"])          # (B, K)
        y_b = y.unsqueeze(1).expand_as(y1)
        t_b = t.unsqueeze(1).expand_as(y1)
        if outcome_loss == "bce":
            l1 = F.binary_cross_entropy(y1.clamp(p_eps, 1 - p_eps), y_b, reduction="none")
            l0 = F.binary_cross_entropy(y0.clamp(p_eps, 1 - p_eps), y_b, reduction="none")
        else:  # 论文原式 MSE
            l1 = (y1 - y_b) ** 2
            l0 = (y0 - y_b) ** 2

        is_treat = t > 0.5
        is_ctrl = ~is_treat
        K = self.n_branches
        branch_idx = t.long().clamp(0, 1) - 1         # t=1 -> 分支 0（单 treatment 只有 1 种）

        # control 样本：监督所有 K 个分支的 ŷ^{0,k}（论文 Eq.5 第一行）
        l_ctrl = l0.mean(dim=1)                       # (B,)
        # treated 样本：all=所有分支都在同一 treatment 标签上监督；
        # factual=仅观测分支（单 treatment 时等价取第 0 分支）
        if branch_supervision == "all":
            l_treat = l1.mean(dim=1)
        else:
            l_treat = l1.gather(1, branch_idx.clamp(0, K - 1).unsqueeze(1)).squeeze(1)
        l_fact = torch.where(is_treat, l_treat, l_ctrl)

        # IPS / RA-IPS 权重：基于 p_hat.detach()，prop_reg 约束均值平衡
        p = out["p_hat"]
        p_det = p.clamp(p_eps, 1.0 - p_eps).detach()
        w_tilde = t / p_det + (1.0 - t) / (1.0 - p_det)
        if ips_mode == "none":
            w_hat = torch.ones_like(w_tilde)
        elif ips_mode == "ips":
            w_hat = w_tilde
        elif ips_mode == "ra-ips":
            w_hat = self.ra_ips_weights(
                w_tilde.detach(), l_fact.detach(), gamma,
                ra_ips_lambda, ra_ips_sign, ra_ips_bisect)
        else:
            raise ValueError("ips_mode 仅支持 'none' / 'ips' / 'ra-ips'")
        if w_clip > 0:
            w_hat = w_hat.clamp(max=float(w_clip))

        l_outcome = (w_hat * l_fact).mean()

        # Eq.(5) 跨分支 control gate KL 对齐：D_KL(z^{0,k} || mean_k z^{0,k})
        gate_c = out["gate_c"]                        # (B, K, M)
        z_bar = gate_c.mean(dim=1, keepdim=True).clamp(p_eps, 1.0)
        kl = F.kl_div(torch.log(z_bar), gate_c.clamp(p_eps, 1.0),
                      reduction="none").sum(dim=-1)   # (B, K)
        l_kl = kl[is_ctrl].mean() if is_ctrl.any() else kl.mean()

        # 可选 control 预测一致性（KL 的 output 级补充，默认关闭）
        y0_bar = y0.mean(dim=1, keepdim=True)
        l_y0_cons = ((y0 - y0_bar) ** 2).mean()

        l_prop = F.binary_cross_entropy(p.clamp(p_eps, 1 - p_eps), t)
        l_reg = (((t / p.clamp(p_eps, 1 - p_eps)).mean() - 1.0) ** 2
                 + (((1.0 - t) / (1.0 - p.clamp(p_eps, 1 - p_eps))).mean() - 1.0) ** 2)

        total = (l_outcome + kl_weight * l_kl
                 + y0_cons_weight * l_y0_cons
                 + alpha * l_prop + beta * l_reg)
        return dict(
            loss=total, outcome=l_outcome, kl=l_kl, y0_cons=l_y0_cons,
            prop=l_prop, prop_reg=l_reg,
            w_tilde_mean=w_tilde.detach().mean(),
            w_hat_mean=w_hat.detach().mean(),
            w_hat_excess=(w_hat - w_tilde).detach().mean(),
            y0_branch_std=(y0.std(dim=1).detach().mean()),
            gate_entropy=(-(gate_c * torch.log(gate_c.clamp(p_eps, 1.0)))
                          .sum(dim=-1).detach().mean()),
        )


# ==============================================================================
# 2. 训练与预测封装
# ==============================================================================

class HumModel:
    """与 ChaunModel 同风格的 fit / predict 封装，接入统一 benchmark。"""

    def __init__(self, n_features: int, *,
                 n_branches: int = 4, embed_dim: int = 32, n_experts: int = 4,
                 expert_dim: int = 64, expert_layers: int = 1, tower_layers: int = 1,
                 embed_mode: str = "linear", n_bins: int = 16,
                 attn_mode: str = "paper",
                 outcome_loss: str = "bce", ips_mode: str = "ra-ips",
                 branch_supervision: str = "all",
                 kl_weight: float = 1.0, y0_cons_weight: float = 0.0,
                 alpha: float = 1.0, beta: float = 1.0,
                 gamma: float = 1.2, ra_ips_lambda: float = 1.0,
                 ra_ips_sign: str = "paper", ra_ips_bisect: int = 28,
                 w_clip: float = 0.0, p_eps: float = 1e-6,
                 lr: float = 1e-3, weight_decay: float = 1e-4,
                 batch_size: int = 2048, n_epochs: int = 15,
                 patience: int = 5, lr_factor: float = 0.6, lr_patience: int = 2,
                 monitor: str = "qini", monitor_fn=None,
                 seed: int = 42, use_gpu: bool = True, verbose: bool = True):
        self.n_features = int(n_features)
        self.n_branches = int(n_branches)
        self.embed_mode = embed_mode
        self.ips_mode = ips_mode
        self.outcome_loss = outcome_loss
        self.branch_supervision = branch_supervision
        self.kl_weight = float(kl_weight)
        self.y0_cons_weight = float(y0_cons_weight)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.ra_ips_lambda = float(ra_ips_lambda)
        self.ra_ips_sign = ra_ips_sign
        self.ra_ips_bisect = int(ra_ips_bisect)
        self.w_clip = float(w_clip)
        self.p_eps = float(p_eps)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.n_epochs = int(n_epochs)
        self.patience = int(patience)
        self.lr_factor = float(lr_factor)
        self.lr_patience = int(lr_patience)
        self.monitor = monitor
        self.monitor_fn = monitor_fn
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.device = torch.device(
            "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")

        self.net = HUMNet(
            n_features, n_branches=n_branches, embed_dim=embed_dim,
            n_experts=n_experts, expert_dim=expert_dim,
            expert_layers=expert_layers, tower_layers=tower_layers,
            embed_mode=embed_mode, n_bins=n_bins, attn_mode=attn_mode,
        ).to(self.device)
        self.opt = torch.optim.Adam(
            self.net.parameters(), lr=self.lr, weight_decay=float(weight_decay))
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.opt, mode="max", factor=self.lr_factor, patience=self.lr_patience)

    @staticmethod
    def _compute_bin_edges(X: np.ndarray, n_bins: int) -> np.ndarray:
        """按 train 分位数计算每特征切点 (f_x, n_bins-1)，并去重避免空桶。"""
        qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
        edges = np.zeros((X.shape[1], n_bins - 1), dtype=np.float32)
        for j in range(X.shape[1]):
            e = np.quantile(X[:, j], qs)
            e = np.unique(e)                 # 去重后长度可能 < n_bins-1
            edges[j, :len(e)] = e
            if len(e) < n_bins - 1:
                edges[j, len(e):] = e[-1] if len(e) else 0.0
        return edges

    def _tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=self.device)

    def _check_input(self, X, y=None, t=None):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"X shape={X.shape} 与 n_features={self.n_features} 不符")
        if y is not None:
            y = np.asarray(y, dtype=np.float32).reshape(-1)
        if t is not None:
            t = np.asarray(t, dtype=np.float32).reshape(-1)
        return (X if y is None else (X, y, t))

    def _batch_losses(self, out, y_b, t_b) -> Dict[str, torch.Tensor]:
        return self.net.compute_losses(
            out, y_b, t_b,
            outcome_loss=self.outcome_loss, ips_mode=self.ips_mode,
            branch_supervision=self.branch_supervision,
            gamma=self.gamma, ra_ips_lambda=self.ra_ips_lambda,
            ra_ips_sign=self.ra_ips_sign, ra_ips_bisect=self.ra_ips_bisect,
            kl_weight=self.kl_weight, y0_cons_weight=self.y0_cons_weight,
            alpha=self.alpha, beta=self.beta, w_clip=self.w_clip,
            p_eps=self.p_eps,
        )

    def _evaluate_split(self, x_all, y_all, t_all, perm
                        ) -> tuple[Dict[str, float], np.ndarray]:
        self.net.eval()
        acc, nb = {}, 0
        tau = np.empty(len(x_all), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(x_all), 65536):
                idx = torch.as_tensor(perm[s:s + 65536],
                                      device=x_all.device, dtype=torch.long)
                out = self.net(x_all[idx], t_all[idx])
                ls = self._batch_losses(out, y_all[idx], t_all[idx])
                for k, v in ls.items():
                    acc[k] = acc.get(k, 0.0) + float(v.detach())
                nb += 1
                p0 = self.net(x_all[idx], torch.zeros_like(t_all[idx]))
                p1 = self.net(x_all[idx], torch.ones_like(t_all[idx]))
                y0 = torch.sigmoid(p0["y0_logits"]).mean(dim=1)
                y1 = torch.sigmoid(p1["y1_logits"]).mean(dim=1)
                tau[idx.cpu().numpy()] = (y1 - y0).cpu().numpy()
        return {k: v / max(nb, 1) for k, v in acc.items()}, tau

    def fit(self, X, y, t, X_val=None, y_val=None, t_val=None) -> "HumModel":
        X, y, t = self._check_input(X, y, t)
        has_val = X_val is not None
        if has_val:
            X_val, y_val, t_val = self._check_input(X_val, y_val, t_val)

        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        rng = np.random.default_rng(self.seed)

        if self.embed_mode == "quant":
            edges = self._compute_bin_edges(X, self.net.feature_encoder.n_bins)
            self.net.set_bin_edges(edges)

        x_all, y_all, t_all = self._tensor(X), self._tensor(y), self._tensor(t)
        n = len(X)
        if has_val:
            xv, yv, tv = self._tensor(X_val), self._tensor(y_val), self._tensor(t_val)
            val_perm = np.arange(len(X_val))

        self.history_ = []
        self.best_epoch_ = -1
        self.best_monitor_ = float("-inf")
        best_state = None
        bad_epochs = 0
        keys = ("loss", "outcome", "kl", "y0_cons", "prop", "prop_reg",
                "w_tilde_mean", "w_hat_mean", "w_hat_excess",
                "y0_branch_std", "gate_entropy")

        for ep in range(1, self.n_epochs + 1):
            self.net.train()
            perm = rng.permutation(n)
            acc = {k: 0.0 for k in keys}
            nb = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                self.opt.zero_grad(set_to_none=True)
                out = self.net(x_all[idx], t_all[idx])
                ls = self._batch_losses(out, y_all[idx], t_all[idx])
                ls["loss"].backward()
                self.opt.step()
                for k in keys:
                    acc[k] += float(ls[k].detach())
                nb += 1
            rec = dict(epoch=ep, **{k: v / max(nb, 1) for k, v in acc.items()})

            if has_val:
                val_stats, val_tau = self._evaluate_split(xv, yv, tv, val_perm)
                if self.monitor == "qini":
                    mon = float(self.monitor_fn(y_val, val_tau, t_val))
                else:
                    mon = -val_stats["loss"]
                rec["val_loss"] = val_stats["loss"]
                rec["val_qini"] = (mon if self.monitor == "qini" else float("nan"))
                rec["monitor"] = mon
                self.sched.step(mon)
                improved = mon > self.best_monitor_ + 1e-8
                if improved:
                    self.best_monitor_ = mon
                    self.best_epoch_ = ep
                    best_state = copy.deepcopy(self.net.state_dict())
                    bad_epochs = 0
                else:
                    bad_epochs += 1

            self.history_.append(rec)
            if self.verbose and (ep == 1 or ep % 5 == 0 or ep == self.n_epochs
                                 or (has_val and bad_epochs == 0)):
                extra = (f" val_loss={rec['val_loss']:.5f} "
                         f"val_Qini={rec['val_qini']:+.5f}" if has_val else "")
                print(f"    epoch {ep:3d}/{self.n_epochs} "
                      f"loss={rec['loss']:.5f} out={rec['outcome']:.5f} "
                      f"kl={rec['kl']:.5f} prop={rec['prop']:.5f} "
                      f"reg={rec['prop_reg']:.5f} lr={self.opt.param_groups[0]['lr']:.2e}"
                      f"{extra}")

            if has_val and self.patience > 0 and bad_epochs >= self.patience:
                if self.verbose:
                    print(f"    [early-stop] patience={self.patience} reached at "
                          f"epoch {ep}; best epoch={self.best_epoch_} "
                          f"monitor={self.best_monitor_:+.5f}")
                break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self.tau_train_ = self.predict_uplift(X)
        self.mean_tau_train_ = float(np.mean(self.tau_train_))
        return self

    def _predict_arrays(self, X, chunk: int = 65536) -> Dict[str, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        keys = ("mu0", "mu1", "tau", "delta", "p_hat", "y0_branch_std", "gate_entropy")
        out = {k: np.empty(n, dtype=np.float32) for k in keys}
        self.net.eval()
        with torch.no_grad():
            for s in range(0, n, chunk):
                xb = self._tensor(X[s:s + chunk])
                z0 = torch.zeros(len(xb), device=self.device)
                z1 = torch.ones(len(xb), device=self.device)
                o0 = self.net(xb, z0)
                o1 = self.net(xb, z1)
                mu0 = torch.sigmoid(o0["y0_logits"]).mean(dim=1)   # Eq.(6): ŷ^{0,*}
                mu1 = torch.sigmoid(o1["y1_logits"]).mean(dim=1)   # ŷ^{1,*}
                tau = mu1 - mu0
                delta = mu1 / mu0.clamp(1e-6) - 1.0                # Eq.(7) 相对 uplift
                vals = dict(
                    mu0=mu0, mu1=mu1, tau=tau, delta=delta,
                    p_hat=o0["p_hat"],
                    y0_branch_std=torch.sigmoid(o0["y0_logits"]).std(dim=1),
                    gate_entropy=(-(o0["gate_c"] * torch.log(o0["gate_c"].clamp(1e-6)))
                                  .sum(dim=-1).mean(dim=1)),
                )
                for k, v in vals.items():
                    out[k][s:s + len(xb)] = v.detach().cpu().numpy()
        return out

    def predict_uplift(self, X, score_mode: str = "diff") -> np.ndarray:
        """score_mode='diff' 输出 τ̂=ŷ¹*−ŷ⁰*；'delta' 输出论文相对 uplift ŷ¹*/ŷ⁰*−1。"""
        d = self._predict_arrays(X)
        return d["tau" if score_mode == "diff" else "delta"].astype(np.float64)

    def predict_components(self, X) -> Dict[str, np.ndarray]:
        return {k: v.astype(np.float64) for k, v in self._predict_arrays(X).items()}
