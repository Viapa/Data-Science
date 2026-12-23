# -*- coding: utf-8 -*-
"""
CHAUN — Cross-Head Attention Uplift Network with IPS / RA-IPS
================================================================================
论文: Haoran Zhang, Bin Tong, Chuanpu Li, Guan Wang, Yuxin Fu, Feng Zhou, Bo Zheng.
      "Cross-Head Attention Uplift Network with Inverse Propensity Score under
      Unobserved Confounding", arXiv:2606.27114 (2026).
      主实验数据集包含 CRITEO-UPLIFT、LAZADA 与某生产电商数据集。

标准实现（严格对齐论文 §4，二值 treatment t in {0,1}）
--------------------------------------------------------------------------------
三大模块：

1) Shared Feature Embedding（共享特征嵌入）
   连续特征先过 BatchNorm，再做保持维度的可学习 affine 投影，得到 x_rep；
   x_rep 同时作为 Propensity Learner 与 Outcome Learner 的输入。
   （论文对稀疏类别另有 embedding table；Lazada 83 列已全数值化，故该分支
     退化为 BN + affine，结构与公式不变。）

2) Propensity Learner（名义倾向得分）
   隐层 ReLU、输出 Sigmoid：
       p_hat(x) = Sigmoid( Linear( ReLU^{n}(x_rep) ) )   (论文 §4.1.2)

3) Outcome Learner（跨头注意力，CHAUN 核心）
   两条并行 MLP 分支得到 control/treatment 表示：
       x_rep^c = MLP_c(x_rep),   x_rep^t = MLP_t(x_rep)  in R^d
   各自线性投影出 q, k, v：
       (q^c, k^c, v^c) = Linear(x_rep^c), (q^t, k^t, v^t) = Linear(x_rep^t)
   交叉头注意力（2-way softmax，点积打分，无 1/sqrt(d) 缩放、无多头）：
       x_attn^c = [ exp(q^c k^c) v^c + exp(q^c k^t) v^t ]
                  / [ exp(q^c k^c) + exp(q^c k^t) ]
       x_attn^t = [ exp(q^t k^c) v^c + exp(q^t k^t) v^t ]
                  / [ exp(q^t k^c) + exp(q^t k^t) ]
   输出头（论文为二值响应，输出概率）：
       mu_0 = Sigmoid( Linear(x_attn^c) ),  mu_1 = Sigmoid( Linear(x_attn^t) )
       tau(x) = mu_1(x) - mu_0(x)

损失函数（论文 §4.1.4 / §4.2）
--------------------------------------------------------------------------------
逐样本 factual 损失 l_i = BCE(mu_{t_i}(x_i), y_i)，p_hat 梯度截断（detach）：

    L_IPS       = (1/N) sum_i [ t_i l_i / p_hat_i + (1-t_i) l_i / (1-p_hat_i) ]
    L_prop      = (1/N) sum_i BCE(p_hat_i, t_i)
    L_prop_reg  = ( mean_i[t_i/p_hat_i] - 1 )^2
                + ( mean_i[(1-t_i)/(1-p_hat_i)] - 1 )^2
    L_CHAUN     = L_IPS + alpha * L_prop + beta * L_prop_reg

L_prop_reg 来自论文命题 E[t/pi] = E[(1-t)/(1-pi)] = 1，用于防止
p_hat -> t 的退化解使 IPS 权重爆炸。

RA-IPS（论文 §4.2，Eq.12-13，针对未观测混杂）
--------------------------------------------------------------------------------
设真实倾向得分 pi(x,u) = Sigmoid(f(x) + g(u))，|g(u)| < log(Gamma)，
名义得分 p_tilde = Sigmoid(f(x))。名义权重与上下界：

    w_tilde_i = t_i/p_tilde_i + (1-t_i)/(1-p_tilde_i)
    a_i = 1 + (w_tilde_i - 1) / Gamma
    b_i = 1 + (w_tilde_i - 1) * Gamma

对抗问题（W in [a, b]）：

    hat_W = argmax_W  (1/N) sum_i w_i l_i  -  lambda * ( (1/N) sum_i (w_i - w_tilde_i) )^2
    L_RA-IPS = (1/N) sum_i hat_w_i l_i

实现说明（重要）：
  论文 Eq.13 印刷符号为 "+ lambda*(mean(w - w_tilde))^2" 置于 argmax 中；
  但在最大化下该凸二次项会奖励偏离名义权重，反而复现 RD-IPS「所有权重取上界
  b_i」的失败（论文 §4.2 与命题 3 明确要约束 mean(w - w_tilde) -> 0）。
  因此默认采用与论文文字/命题一致的符号 "-"（惩罚平均偏离）；可通过
  ra_ips_sign="paper" 复现印刷式（数学上等价于 w_hat = b）。
  由于目标关于 d_i = w_i - w_tilde_i 是凹二次 + 箱约束，可对标量
  c = 2*lambda*mean(d) 做一维二分精确求解 KKT 驻点：
      d_i(c) = b_i - w_tilde_i   if l_i > c
               a_i - w_tilde_i   otherwise
  无需对权重做启发式梯度上升，结果确定且严格满足 a_i <= w_i <= b_i。
  Gamma = 1 时 a_i = b_i = w_tilde_i，RA-IPS 精确退化为标准 IPS。

官方超参说明（论文 Table 2 仅给搜索范围，未给分数据集最优值）
--------------------------------------------------------------------------------
    d (hidden_dim)  in {64, 128, 256, 512}         默认 128
    n (n_layers)    in {1, 2, 3, 4}                 默认 2
    bs (batch_size) in {256, 512, 1024, 2048}       默认 1024
    lr              in {5e-3, 1e-3, 5e-4, 1e-4}     默认 1e-3
    alpha, beta, lambda in {10, 1, 0.1, 0.01}       默认均 1.0
    Adam weight_decay = 1e-4, max 50 epochs, early stopping patience = 10
    Gamma: 论文建议从较小值开始（Gamma=1 即 IPS），默认 1.1，由命令行覆盖
    p_eps=1e-6 仅为防 log(0)/除零的数值保护，不改变公式

可选稳健化开关（均默认关闭，保持论文原式；开启即偏离原文公式）
--------------------------------------------------------------------------------
    attn_scale: 跨头注意力打分缩放。论文为无缩放 dot-product，d=128 时 q·k 方差
        随 d 线性增长，softmax 易饱和成 0/1 硬路由。设 attn_scale=s>0 时：
            score = (s / sqrt(d)) * (q · k)
        s=1 即标准 Transformer 的 1/sqrt(d) 缩放；s=0 关闭（论文原式）。
    loss_cap: Capped IPS loss。对逐样本加权 factual 损失做上限截断：
            L_IPS = mean( min(w_hat_i * l_i, loss_cap) )
        用于剪掉 p_hat 极小导致的梯度炸弹，不改变 propensity 分支与 RA-IPS 求解；
        loss_cap=0 关闭（论文原式），典型取值 1.0 ~ 2.0。

依赖: numpy, torch
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. 网络组件
# ==============================================================================

class _MLP(nn.Module):
    """n 层隐层（宽度 hidden_dim, ReLU）+ 线性输出。"""

    def __init__(self, in_dim: int, hidden_dim: int, n_layers: int,
                 out_dim: int) -> None:
        super().__init__()
        if n_layers < 0:
            raise ValueError("n_layers 必须 >= 0")
        layers: List[nn.Module] = []
        dim = int(in_dim)
        for _ in range(int(n_layers)):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(nn.ReLU())
            dim = hidden_dim
        layers.append(nn.Linear(dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SharedFeatureEmbedding(nn.Module):
    """论文 §4.1.1：连续特征保持维度的可学习 affine + BatchNorm。"""

    def __init__(self, n_features: int, embed_dim: Optional[int] = None) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.embed_dim = int(embed_dim) if embed_dim is not None else self.n_features
        if self.embed_dim <= 0:
            raise ValueError("embed_dim 必须 > 0")
        self.bn = nn.BatchNorm1d(self.n_features, affine=True)
        # 默认 embed_dim == n_features，即保持维度；仅显式指定不同维度时加投影
        self.proj = (nn.Linear(self.n_features, self.embed_dim)
                     if self.embed_dim != self.n_features else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(x)
        return h if self.proj is None else self.proj(h)


class PropensityLearner(nn.Module):
    """论文 §4.1.2：MLP(ReLU) + Linear + Sigmoid -> p_hat (B,)。"""

    def __init__(self, in_dim: int, hidden_dim: int, n_layers: int) -> None:
        super().__init__()
        self.net = _MLP(in_dim, hidden_dim, n_layers, 1)

    def forward(self, x_rep: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x_rep)).squeeze(-1)


def _cross_head_attention(
        q: torch.Tensor,
        k_self: torch.Tensor, v_self: torch.Tensor,
        k_other: torch.Tensor, v_other: torch.Tensor,
        score_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """论文 §4.1.3 的两路 softmax 融合；返回 (x_attn, alpha_other)。

    q, k_*, v_* 形状均为 (B, d)。q k 为逐样本内积标量，无多头。
    score_scale=1.0 为论文原式（无缩放）；>0 且 !=1 时缩放打分以软化 softmax。
    减去两个 logit 的最大值保证数值稳定。
    """
    s_self = score_scale * (q * k_self).sum(dim=-1, keepdim=True)    # (B,1)
    s_other = score_scale * (q * k_other).sum(dim=-1, keepdim=True)  # (B,1)
    m = torch.maximum(s_self, s_other)
    e_self = torch.exp(s_self - m)
    e_other = torch.exp(s_other - m)
    denom = e_self + e_other
    fused = (e_self * v_self + e_other * v_other) / denom
    alpha_other = (e_other / denom).squeeze(-1)        # (B,)
    return fused, alpha_other


class OutcomeLearner(nn.Module):
    """论文 §4.1.3：双分支 + cross-head attention + 双潜在结果头。"""

    def __init__(self, in_dim: int, hidden_dim: int, n_layers: int,
                 attn_scale: float = 0.0) -> None:
        super().__init__()
        d = int(hidden_dim)
        if attn_scale < 0:
            raise ValueError("attn_scale 必须 >= 0")
        # 0 表示关闭缩放（论文原式）；s>0 时 score = (s/sqrt(d)) * (q·k)
        self.score_scale = (1.0 if float(attn_scale) == 0.0
                            else float(attn_scale) / (d ** 0.5))
        self.branch_c = _MLP(in_dim, d, n_layers, d)
        self.branch_t = _MLP(in_dim, d, n_layers, d)
        # 6 个可学习线性投影得到 q/k/v
        self.q_c = nn.Linear(d, d)
        self.k_c = nn.Linear(d, d)
        self.v_c = nn.Linear(d, d)
        self.q_t = nn.Linear(d, d)
        self.k_t = nn.Linear(d, d)
        self.v_t = nn.Linear(d, d)
        # lightweight output layer
        self.out_c = nn.Linear(d, 1)
        self.out_t = nn.Linear(d, 1)

    def forward(
        self, x_rep: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rc = self.branch_c(x_rep)
        rt = self.branch_t(x_rep)
        qc, kc, vc = self.q_c(rc), self.k_c(rc), self.v_c(rc)
        qt, kt, vt = self.q_t(rt), self.k_t(rt), self.v_t(rt)

        x_attn_c, alpha_cross_c = _cross_head_attention(
            qc, kc, vc, kt, vt, score_scale=self.score_scale)
        x_attn_t, alpha_cross_t = _cross_head_attention(
            qt, kt, vt, kc, vc, score_scale=self.score_scale)

        mu0 = torch.sigmoid(self.out_c(x_attn_c)).squeeze(-1)  # (B,)
        mu1 = torch.sigmoid(self.out_t(x_attn_t)).squeeze(-1)  # (B,)
        return mu0, mu1, alpha_cross_c, alpha_cross_t


class CHAUNNet(nn.Module):
    """论文标准 CHAUN：共享嵌入 + 倾向得分分支 + 跨头注意力结果分支。"""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 128,
        n_layers: int = 2,
        embed_dim: Optional[int] = None,
        p_eps: float = 1e-6,
        attn_scale: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or p_eps <= 0 or p_eps >= 0.5:
            raise ValueError("hidden_dim 必须 > 0，p_eps 须在 (0, 0.5)")
        if attn_scale < 0:
            raise ValueError("attn_scale 必须 >= 0")
        self.n_features = int(n_features)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.p_eps = float(p_eps)
        self.attn_scale = float(attn_scale)

        self.embed = SharedFeatureEmbedding(self.n_features, embed_dim)
        d_in = self.embed.embed_dim
        self.propensity = PropensityLearner(d_in, self.hidden_dim, self.n_layers)
        self.outcome = OutcomeLearner(
            d_in, self.hidden_dim, self.n_layers, attn_scale=self.attn_scale)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_rep = self.embed(x)
        p_hat = self.propensity(x_rep).clamp(self.p_eps, 1.0 - self.p_eps)
        mu0, mu1, alpha_cross_c, alpha_cross_t = self.outcome(x_rep)
        return dict(
            p_hat=p_hat,
            mu0=mu0,
            mu1=mu1,
            tau=mu1 - mu0,
            alpha_cross_c=alpha_cross_c,
            alpha_cross_t=alpha_cross_t,
        )

    @staticmethod
    def nominal_weights(p_hat: torch.Tensor, t: torch.Tensor,
                        eps: float = 1e-6) -> torch.Tensor:
        """w_tilde = t/p + (1-t)/(1-p)，返回 (B,)。"""
        p = p_hat.detach().clamp(eps, 1.0 - eps)
        return t / p + (1.0 - t) / (1.0 - p)

    @staticmethod
    def ra_ips_weights(
        w_tilde: torch.Tensor,
        losses: torch.Tensor,
        gamma: float,
        lam: float,
        sign: str = "minus",
        n_bisect: int = 28,
    ) -> torch.Tensor:
        """求解 RA-IPS 对抗权重 hat_W（论文 §4.2 Eq.12-13）。

        w_tilde, losses 形状均为 (B,)，均已 detach。
        上下界: a = 1 + (w_tilde-1)/Gamma, b = 1 + (w_tilde-1)*Gamma。
        令 d = w - w_tilde，A = a - w_tilde <= 0, B = b - w_tilde >= 0。

        sign='minus'（默认，与论文文字/命题一致的惩罚符号）:
            max_{A<=d<=B}  mean(l*d) - lam * mean(d)^2
            KKT 驻点由标量 c = 2*lam*mean(d) 决定:
                d_i = B_i if l_i > c else A_i
            对 h(c) = 2*lam*mean(d(c)) - c 做二分（单调递减）得唯一根。
        sign='paper'（逐字复现 Eq.13 中 "+lam*mean(d)^2" 的 argmax）:
            目标关于 d 为凸函数，最大值取在箱角，等价于 w_hat = b（RD-IPS）。
        """
        if gamma < 1.0:
            raise ValueError("gamma 必须 >= 1")
        if lam < 0.0:
            raise ValueError("lambda 必须 >= 0")
        if sign not in ("minus", "paper"):
            raise ValueError("sign 仅支持 'minus' 或 'paper'")
        if sign == "paper" or gamma == 1.0 or lam == 0.0:
            if sign == "paper" or lam == 0.0:
                return 1.0 + (w_tilde - 1.0) * gamma
            return w_tilde

        a = 1.0 + (w_tilde - 1.0) / gamma
        b = 1.0 + (w_tilde - 1.0) * gamma
        d_low = a - w_tilde   # <= 0
        d_high = b - w_tilde  # >= 0

        def _mu(c: torch.Tensor) -> torch.Tensor:
            d = torch.where(losses > c, d_high, d_low)
            return d.mean()

        # h(lo) >= 0, h(hi) < 0
        lo = torch.zeros((), device=losses.device, dtype=losses.dtype)
        hi = losses.max() + 2.0 * lam * d_high.max() + 1e-6
        for _ in range(int(n_bisect)):
            mid = 0.5 * (lo + hi)
            h = 2.0 * lam * _mu(mid) - mid
            lo = torch.where(h > 0, mid, lo)
            hi = torch.where(h > 0, hi, mid)
        c = 0.5 * (lo + hi)
        d = torch.where(losses > c, d_high, d_low)
        return (w_tilde + d).clamp(a, b)

    def compute_losses(
        self,
        out: Dict[str, torch.Tensor],
        y: torch.Tensor,
        t: torch.Tensor,
        alpha: float,
        beta: float,
        *,
        use_ra_ips: bool = False,
        gamma: float = 1.1,
        ra_ips_lambda: float = 1.0,
        ra_ips_sign: str = "minus",
        loss_cap: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """论文 §4.1.4 / §4.2 完整目标函数（loss_cap>0 启用 Capped IPS）。"""
        if loss_cap < 0:
            raise ValueError("loss_cap 必须 >= 0（0 表示关闭）")
        p = out["p_hat"]                              # 带梯度（用于 L_prop / L_prop_reg）
        p_det = p.detach()                            # detach 后用于 IPS 权重

        l0 = F.binary_cross_entropy(out["mu0"], y, reduction="none")
        l1 = F.binary_cross_entropy(out["mu1"], y, reduction="none")
        l_fact = t * l1 + (1.0 - t) * l0              # (B,)

        w_tilde = t / p_det + (1.0 - t) / (1.0 - p_det)
        if use_ra_ips:
            w_hat = self.ra_ips_weights(
                w_tilde.detach(), l_fact.detach(), gamma, ra_ips_lambda, ra_ips_sign)
        else:
            w_hat = w_tilde

        weighted = w_hat * l_fact                     # (B,)
        if loss_cap > 0:
            l_out = weighted.clamp(max=float(loss_cap)).mean()
            capped_frac = (weighted > float(loss_cap)).detach().to(weighted.dtype).mean()
        else:
            l_out = weighted.mean()
            capped_frac = torch.zeros((), device=weighted.device, dtype=weighted.dtype)

        l_prop = F.binary_cross_entropy(p, t)
        l_reg = (((t / p).mean() - 1.0) ** 2
                 + (((1.0 - t) / (1.0 - p)).mean() - 1.0) ** 2)
        total = l_out + alpha * l_prop + beta * l_reg
        return dict(
            loss=total,
            outcome=l_out,
            prop=l_prop,
            prop_reg=l_reg,
            w_tilde_mean=w_tilde.detach().mean(),
            w_hat_mean=w_hat.detach().mean(),
            w_hat_excess=(w_hat - w_tilde).detach().mean(),
            capped_frac=capped_frac.detach(),
        )


# ==============================================================================
# 2. 训练与预测封装
# ==============================================================================

class ChaunModel:
    """CHAUN 训练与预测封装（与 M3TNModel / EuenModel 同接口风格）。"""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 128,
        n_layers: int = 2,
        embed_dim: Optional[int] = None,
        alpha: float = 1.0,
        beta: float = 1.0,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        n_epochs: int = 50,
        patience: int = 10,
        use_ra_ips: bool = False,
        gamma: float = 1.1,
        ra_ips_lambda: float = 1.0,
        ra_ips_sign: str = "minus",
        ra_ips_bisect: int = 28,
        p_eps: float = 1e-6,
        attn_scale: float = 0.0,
        loss_cap: float = 0.0,
        seed: int = 42,
        use_gpu: bool = True,
        verbose: bool = True,
        monitor: str = "qini",
        monitor_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], float]] = None,
    ) -> None:
        if alpha < 0 or beta < 0:
            raise ValueError("alpha 与 beta 必须 >= 0")
        if gamma < 1.0:
            raise ValueError("gamma 必须 >= 1")
        if ra_ips_sign not in ("minus", "paper"):
            raise ValueError("ra_ips_sign 仅支持 'minus' 或 'paper'")
        if attn_scale < 0 or loss_cap < 0:
            raise ValueError("attn_scale 与 loss_cap 必须 >= 0")
        if monitor not in ("qini", "loss"):
            raise ValueError("monitor 仅支持 'qini' 或 'loss'")
        if monitor == "qini" and monitor_fn is None:
            raise ValueError("monitor='qini' 时必须提供 monitor_fn")

        self.seed = int(seed)
        self.device = torch.device(
            "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        # 必须在构造网络前设 seed，保证权重初始化可复现
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.net = CHAUNNet(
            n_features=n_features, hidden_dim=hidden_dim, n_layers=n_layers,
            embed_dim=embed_dim, p_eps=p_eps, attn_scale=attn_scale,
        ).to(self.device)

        self.attn_scale = float(attn_scale)
        self.loss_cap = float(loss_cap)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.n_epochs = int(n_epochs)
        self.patience = int(patience)
        self.use_ra_ips = bool(use_ra_ips)
        self.gamma = float(gamma)
        self.ra_ips_lambda = float(ra_ips_lambda)
        self.ra_ips_sign = ra_ips_sign
        self.ra_ips_bisect = int(ra_ips_bisect)
        self.verbose = bool(verbose)
        self.monitor = monitor
        self.monitor_fn = monitor_fn

        self.opt = torch.optim.Adam(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.history_: List[Dict[str, float]] = []
        self.best_epoch_: int = -1
        self.best_monitor_: float = float("-inf")
        self.tau_train_: Optional[np.ndarray] = None
        self.mean_tau_train_: float = float("nan")

    def _tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=self.device)

    def _check_input(self, X, y=None, t=None):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.net.n_features:
            raise ValueError(f"X 维度异常: {X.shape}, n_features={self.net.n_features}")
        if t is not None:
            t_raw = np.asarray(t).ravel()
            if len(t_raw) != len(X) or not np.isin(t_raw, [0, 1]).all():
                raise ValueError("t 必须与 X 等长且为二值 0/1")
            t = t_raw.astype(np.float32)
        if y is not None:
            y = np.asarray(y, dtype=np.float32).ravel()
            if len(y) != len(X):
                raise ValueError("y 必须与 X 等长")
        return X, y, t

    def _batch_losses(self, out, y_b, t_b) -> Dict[str, torch.Tensor]:
        return self.net.compute_losses(
            out, y_b, t_b, self.alpha, self.beta,
            use_ra_ips=self.use_ra_ips, gamma=self.gamma,
            ra_ips_lambda=self.ra_ips_lambda, ra_ips_sign=self.ra_ips_sign,
            loss_cap=self.loss_cap,
        )

    @torch.no_grad()
    def _evaluate_split(self, x_all, y_all, t_all, perm
                        ) -> Tuple[Dict[str, float], np.ndarray]:
        """在给定索引上评估（eval 模式，BN 用 running stats）。"""
        self.net.eval()
        n = len(perm)
        acc = dict(loss=0.0, outcome=0.0, prop=0.0, prop_reg=0.0,
                   w_tilde_mean=0.0, w_hat_mean=0.0, w_hat_excess=0.0,
                   capped_frac=0.0)
        tau = np.empty(n, dtype=np.float32)
        for s in range(0, n, self.batch_size):
            idx = perm[s:s + self.batch_size]
            out = self.net(x_all[idx])
            ls = self._batch_losses(out, y_all[idx], t_all[idx])
            for k in acc:
                acc[k] += float(ls[k].detach()) * len(idx)
            tau[s:s + len(idx)] = out["tau"].detach().cpu().numpy()
        return {k: v / max(n, 1) for k, v in acc.items()}, tau

    def fit(self, X, y, t,
            X_val=None, y_val=None, t_val=None) -> "ChaunModel":
        X, y, t = self._check_input(X, y=y, t=t)
        has_val = X_val is not None
        if has_val:
            X_val, y_val, t_val = self._check_input(X_val, y=y_val, t=t_val)

        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        rng = np.random.default_rng(self.seed)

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

        for ep in range(1, self.n_epochs + 1):
            self.net.train()
            perm = rng.permutation(n)
            acc = dict(loss=0.0, outcome=0.0, prop=0.0, prop_reg=0.0,
                       w_tilde_mean=0.0, w_hat_mean=0.0, w_hat_excess=0.0,
                       capped_frac=0.0)
            nb = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                if len(idx) < 2:   # BatchNorm1d 训练模式至少需 2 个样本
                    continue
                self.opt.zero_grad(set_to_none=True)
                out = self.net(x_all[idx])
                ls = self._batch_losses(out, y_all[idx], t_all[idx])
                ls["loss"].backward()
                self.opt.step()
                for k in acc:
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
                         f"val_Qini={rec['val_qini']:+.5f}"
                         if has_val else "")
                cap_str = (f" cap={rec['capped_frac']:.4f}"
                           if self.loss_cap > 0 else "")
                print(f"    epoch {ep:3d}/{self.n_epochs} "
                      f"loss={rec['loss']:.5f} out={rec['outcome']:.5f} "
                      f"prop={rec['prop']:.5f} reg={rec['prop_reg']:.5f}"
                      f"{cap_str}{extra}")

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

    def _predict_arrays(self, X, chunk: int = 65536
                        ) -> Dict[str, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        keys = ("p_hat", "mu0", "mu1", "tau", "alpha_cross_c", "alpha_cross_t")
        out = {k: np.empty(n, dtype=np.float32) for k in keys}
        self.net.eval()
        with torch.no_grad():
            for s in range(0, n, chunk):
                o = self.net(self._tensor(X[s:s + chunk]))
                for k in keys:
                    out[k][s:s + len(o[k])] = o[k].detach().cpu().numpy()
        return out

    def predict_uplift(self, X) -> np.ndarray:
        """主 uplift 分数 tau(x) = mu_1(x) - mu_0(x)。"""
        return self._predict_arrays(X)["tau"].astype(np.float64)

    def predict_components(self, X) -> Dict[str, np.ndarray]:
        """返回 mu0 / mu1 / tau / p_hat / 跨头注意力权重，便于诊断。"""
        d = self._predict_arrays(X)
        return {k: v.astype(np.float64) for k, v in d.items()}
