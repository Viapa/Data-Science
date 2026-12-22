"""
flextenet.py — 标准 FlexTENet (Curth & van der Schaar, NeurIPS 2021)
================================================================================
论文
----
    "On Inductive Biases for Heterogeneous Treatment Effect Estimation"
    Alicia Curth, Mihaela van der Schaar, NeurIPS 2021
    官方仓库: https://github.com/AliciaCurth/CATENets
    对应文件: catenets/models/jax/flextenet.py (论文实验所用)
              catenets/models/torch/flextenet.py (社区 PyTorch 复现)

核心归纳偏置：逐层非对称 split representation
--------------------------------------------------------------------------------
TARNet 只在最后分叉 (共享表示 + 两个 head)，T-Learner 完全不分叉。
FlexTENet 在**每一层**都把隐表示拆成三个子空间：shared、private_0、private_1：

    首层 (first_layer=True):
        X_s   = f_s(X)
        X_p0  = f_p0(X)
        X_p1  = f_p1(X)

    后续层 (first_layer=False), k in {0, 1}:
        X_s^l   = f_s^l(X_s^{l-1})
        X_pk^l  = f_pk^l([ X_s^{l-1} || X_pk^{l-1} ])

即私有分支始终能看到共享上下文，但在其上学习 treatment-specific 变换；
treatment 指示 W 原样穿过所有层，只在最终输出门控：

    y_hat(x, W) = f_shared(X_s) + (1-W) * f_p0([X_s, X_p0]) + W * f_p1([X_s, X_p1])

(private_out=True 时去掉 f_shared(X_s) 项。)

正交正则：防止 shared / private 子空间塌缩为冗余表示
--------------------------------------------------------------------------------
本文件支持两种官方口径，默认 "paper"（论文/JAX 版，论文全部实验用它）：

    ortho_mode="paper" (JAX / 论文口径): 用 PyTorch 权重记法 W=(out, in)，
        对应 JAX 的 Theta=W.T，计算 ||Theta_0^T Theta_1||_F^2 = ||W_0 W_1^T||_F^2：

        L_ortho = c_ortho * [
              ||W_p0 W_p1^T||_F^2                          (首个 split 层, p0 vs p1)
            + sum_l ( ||W_s^l (W_p0^l[:, :d_s])^T||_F^2
                    + ||W_s^l (W_p1^l[:, :d_s])^T||_F^2 )  (每个 split 层)
            + [private_out=False] 输出层两项 shared-vs-private
        ]

        其中 d_s 是该层 shared 分支的输入维度；private 权重的前 d_s 行/列
        正好对应 "从 X_s 拼接而来" 的那部分输入。

    ortho_mode="torch" (官方 PyTorch 贡献版口径): 逐元素乘积的 Frobenius 范数
        ||W_0[:x,:y] ⊙ W_1[:x,:y]||_F^2，且对 SplitLayer 会额外重复一次
        shared-vs-private 项（忠实照搬 catenets/models/torch/flextenet.py）。

两条口径都保留，方便与官方任一实现逐项对齐；默认 "paper" 对应论文标准。

损失函数 (factual / potential-outcomes loss)
--------------------------------------------------------------------------------
支持两种官方口径，默认 "jax"（论文实验所用 JAX 版）：

    loss_mode="jax" (JAX / 论文实验版):
        对同一 batch 做两次前向得到 z0=f(X,W=0), z1=f(X,W=1)，
        再按真实 W 组合出 factual logit 算一次损失：

            z_f = (1 - W) * z0 + W * z1
            L_PO = BCE(sigmoid(z_f), y)      (二分类)
                 = mean((z_f - y)^2)         (连续 y)
            L    = L_PO + L_ortho

        因为 shared 分支不依赖 W，z_f 与 JAX 单次 factual 前向
        Sigmoid((1-W)*rep_p0 + W*rep_p1 + rep_s) 逐字等价；
        每个样本只沿真实 W 对应的分支反传，不会把 mu0/mu1 互相拉平。
        可选样本权重 sample_weight（IPW）做加权平均：

            L_PO = sum_i w_i * BCE(z_f_i, y_i) / sum_i w_i

        w_i 在 treatment / control 组内归一化为均值 1，保持与未加权同尺度。

    loss_mode="torch" (CATENets PyTorch 贡献版):
        L_PO = mean[(1 - W) * BCE(mu0, y)] + mean[W * BCE(mu1, y)]
        注意是两个 mean 相加（不是先逐样本加权再取一个 mean）；
        由于 BCE 先在全 batch 上取均值，两个分支都会被全 batch 的 y 监督。

数值稳定性：二分类末层输出 logit，统一用 BCEWithLogitsLoss(z, y)
= BCE(sigmoid(z), y)，避免 sigmoid 饱和后出现 log(0)/梯度消失。
L2 正则通过 Adam(weight_decay=1e-4) 实现。

推理
--------------------------------------------------------------------------------
    z0 = f(X, W=0),  z1 = f(X, W=1)
    mu0 = sigmoid(z0),  mu1 = sigmoid(z1)
    tau_hat = mu1 - mu0        (二分类；必要时可 clip 到 [-1, 1])

连续 outcome (binary_y=False) 时末层直接输出实数值，tau_hat = z1 - z0，
此时不应使用 [-1, 1] clip —— 由 clip_uplift 开关控制。

网络默认超参 (官方 constants.py)
--------------------------------------------------------------------------------
    n_layers_r=3, n_units_s_r=100, n_units_p_r=100
    n_layers_out=2, n_units_s_out=50, n_units_p_out=50
    activation=SELU, private_out=False, shared_repr=False
    penalty_orthogonal=0.01, weight_decay=1e-4, lr=1e-4
    batch_size=100, n_iter=10000, val_split_prop=0.3 (按 treatment 分层)
    patience=10, n_iter_min=200, clipping_value=1, dropout=False
    same_init=True (论文 JAX 默认：两个 private 分支对称初始化)

接口（与本 benchmark 其它深度模型同构）
--------------------------------------------------------------------------------
    model = FlexTENetModel(n_features=83, binary_y=True, ...)
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
    model.predict_potential_outcomes(X) -> (mu0, mu1)

依赖: numpy, torch
"""

from __future__ import annotations

import copy
import time
from typing import Any, Callable, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# 官方 catenets/models/constants.py 默认值
DEFAULT_LAYERS_R = 3
DEFAULT_LAYERS_OUT = 2
DEFAULT_DIM_S_R = 100
DEFAULT_DIM_P_R = 100
DEFAULT_DIM_S_OUT = 50
DEFAULT_DIM_P_OUT = 50
DEFAULT_PENALTY_L2 = 1e-4
DEFAULT_PENALTY_ORTHOGONAL = 0.01
DEFAULT_STEP_SIZE = 1e-4
DEFAULT_N_ITER = 10000
DEFAULT_BATCH_SIZE = 100
DEFAULT_VAL_SPLIT = 0.3
DEFAULT_PATIENCE = 10
DEFAULT_N_ITER_MIN = 200
DEFAULT_N_ITER_PRINT = 1
DEFAULT_SEED = 42
LARGE_VAL = float(np.iinfo(np.int32).max)


def resolve_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 1. 基础层（严格对照官方 PyTorch 实现）
# ==============================================================================

class FlexTELinearLayer(nn.Module):
    """完全共享的线性层，仅把 W 原样向下传递（shared_repr=True 时使用）。"""

    def __init__(self, name: str, dropout: bool = False, dropout_prob: float = 0.5,
                 *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.name = name
        if dropout:
            self.model = nn.Sequential(nn.Dropout(dropout_prob), nn.Linear(*args, **kwargs))
        else:
            self.model = nn.Sequential(nn.Linear(*args, **kwargs))

    def forward(self, tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        if len(tensors) != 2:
            raise ValueError("FlexTELinearLayer 需要 [X, W] 两个 tensor")
        return [self.model(tensors[0]), tensors[1]]


class FlexTESplitLayer(nn.Module):
    """非对称三分支 split 层：shared / private_0 / private_1。"""

    def __init__(self, name: str, n_units_in: int, n_units_in_p: int,
                 n_units_s: int, n_units_p: int, first_layer: bool,
                 dropout: bool = False, dropout_prob: float = 0.5) -> None:
        super().__init__()
        self.name = name
        self.first_layer = first_layer
        self.n_units_in = n_units_in          # shared 分支输入维度
        self.n_units_in_p = n_units_in_p      # private 分支输入维度
        self.n_units_s = n_units_s
        self.n_units_p = n_units_p
        linear = (lambda i, o: nn.Sequential(nn.Dropout(dropout_prob), nn.Linear(i, o))
                  if dropout else nn.Sequential(nn.Linear(i, o)))
        self.net_shared = linear(n_units_in, n_units_s)
        self.net_p0 = linear(n_units_in_p, n_units_p)
        self.net_p1 = linear(n_units_in_p, n_units_p)

    def forward(self, tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        if self.first_layer:
            if len(tensors) != 2:
                raise ValueError("首层 FlexTESplitLayer 需要 [X, W]")
            X, W = tensors
            return [self.net_shared(X), self.net_p0(X), self.net_p1(X), W]

        if len(tensors) != 4:
            raise ValueError("后续 FlexTESplitLayer 需要 [X_s, X_p0, X_p1, W]")
        X_s, X_p0, X_p1, W = tensors
        return [
            self.net_shared(X_s),
            self.net_p0(torch.cat([X_s, X_p0], dim=1)),
            self.net_p1(torch.cat([X_s, X_p1], dim=1)),
            W,
        ]


class FlexTEOutputLayer(nn.Module):
    """最终输出层：shared baseline + (1-W)*p0 + W*p1。"""

    def __init__(self, n_units_in: int, n_units_in_p: int, private: bool = False,
                 dropout: bool = False, dropout_prob: float = 0.5) -> None:
        super().__init__()
        self.private = private
        linear = (lambda i: nn.Sequential(nn.Dropout(dropout_prob), nn.Linear(i, 1))
                  if dropout else nn.Sequential(nn.Linear(i, 1)))
        self.net_shared = linear(n_units_in)
        self.net_p0 = linear(n_units_in_p)
        self.net_p1 = linear(n_units_in_p)

    def forward(self, tensors: List[torch.Tensor]) -> torch.Tensor:
        if len(tensors) != 4:
            raise ValueError("FlexTEOutputLayer 需要 [X_s, X_p0, X_p1, W]")
        X_s, X_p0, X_p1, W = tensors
        rep_p0 = self.net_p0(torch.cat([X_s, X_p0], dim=1)).squeeze(-1)
        rep_p1 = self.net_p1(torch.cat([X_s, X_p1], dim=1)).squeeze(-1)
        out = (1.0 - W) * rep_p0 + W * rep_p1
        if not self.private:
            out = out + self.net_shared(X_s).squeeze(-1)
        return out


class ElementWiseParallelActivation(nn.Module):
    def __init__(self, act: Callable, **act_kwargs: Any) -> None:
        super().__init__()
        self.act = act
        self.act_kwargs = act_kwargs

    def forward(self, tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        return [self.act(tensors[0], **self.act_kwargs),
                self.act(tensors[1], **self.act_kwargs),
                self.act(tensors[2], **self.act_kwargs),
                tensors[3]]


class ElementWiseSplitActivation(nn.Module):
    def __init__(self, act: Callable, **act_kwargs: Any) -> None:
        super().__init__()
        self.act = act
        self.act_kwargs = act_kwargs

    def forward(self, tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        return [self.act(tensors[0], **self.act_kwargs), tensors[1]]


# ==============================================================================
# 2. FlexTENet 主体
# ==============================================================================

class FlexTENet(nn.Module):
    """官方 FlexTENet 网络；forward 接受 [X, W]，输出 y_hat(x, W)。"""

    def __init__(
        self,
        n_unit_in: int,
        binary_y: bool = True,
        n_layers_out: int = DEFAULT_LAYERS_OUT,
        n_units_s_out: int = DEFAULT_DIM_S_OUT,
        n_units_p_out: int = DEFAULT_DIM_P_OUT,
        n_layers_r: int = DEFAULT_LAYERS_R,
        n_units_s_r: int = DEFAULT_DIM_S_R,
        n_units_p_r: int = DEFAULT_DIM_P_R,
        private_out: bool = False,
        penalty_orthogonal: float = DEFAULT_PENALTY_ORTHOGONAL,
        shared_repr: bool = False,
        normalize_ortho: bool = False,
        mode: int = 1,
        dropout: bool = False,
        dropout_prob: float = 0.5,
        ortho_mode: str = "paper",
        same_init: bool = True,
        loss_mode: str = "jax",
    ) -> None:
        super().__init__()
        if n_layers_out < 1:
            raise ValueError("FlexTENet 至少需要 1 个 output hidden layer")
        if ortho_mode not in ("paper", "torch"):
            raise ValueError("ortho_mode 必须为 'paper' 或 'torch'")
        if loss_mode not in ("jax", "torch"):
            raise ValueError("loss_mode 必须为 'jax' 或 'torch'")

        self.loss_mode = loss_mode
        self.binary_y = bool(binary_y)
        self.n_layers_r = n_layers_r if n_layers_r else 1
        self.n_layers_out = int(n_layers_out)
        self.n_units_s_out, self.n_units_p_out = n_units_s_out, n_units_p_out
        self.n_units_s_r, self.n_units_p_r = n_units_s_r, n_units_p_r
        self.private_out = bool(private_out)
        self.penalty_orthogonal = float(penalty_orthogonal)
        self.shared_repr = bool(shared_repr)
        self.normalize_ortho = bool(normalize_ortho)
        self.mode = int(mode)
        self.ortho_mode = ortho_mode
        self.same_init = bool(same_init)

        layers: list[nn.Module] = []
        self.split_layers: list[FlexTESplitLayer] = []

        # ---- representation block ----
        if self.shared_repr:
            # TARNet 式完全共享表示层（不参与 split 正交惩罚）
            layers.extend([
                FlexTELinearLayer(
                    "shared_repr_layer_0", dropout, dropout_prob,
                    n_unit_in, n_units_s_r,
                ),
                ElementWiseSplitActivation(nn.SELU(inplace=True)),
            ])
            for i in range(self.n_layers_r - 1):
                layers.extend([
                    FlexTELinearLayer(
                        f"shared_repr_layer_{i + 1}", dropout, dropout_prob,
                        n_units_s_r, n_units_s_r,
                    ),
                    ElementWiseSplitActivation(nn.SELU(inplace=True)),
                ])
        else:
            first = FlexTESplitLayer(
                "shared_private_layer_0", n_unit_in, n_unit_in,
                n_units_s_r, n_units_p_r, first_layer=True,
                dropout=dropout, dropout_prob=dropout_prob,
            )
            self.split_layers.append(first)
            layers.extend([first, ElementWiseParallelActivation(nn.SELU(inplace=True))])
            for i in range(self.n_layers_r - 1):
                lay = FlexTESplitLayer(
                    f"shared_private_layer_{i + 1}",
                    n_units_s_r, n_units_s_r + n_units_p_r,
                    n_units_s_r, n_units_p_r, first_layer=False,
                    dropout=dropout, dropout_prob=dropout_prob,
                )
                self.split_layers.append(lay)
                layers.extend([lay, ElementWiseParallelActivation(nn.SELU(inplace=True))])

        # ---- output (hypothesis) block ----
        out0 = FlexTESplitLayer(
            "output_layer_0",
            n_units_s_r,
            n_units_s_r if self.shared_repr else n_units_s_r + n_units_p_r,
            n_units_s_out, n_units_p_out,
            first_layer=self.shared_repr,
            dropout=dropout, dropout_prob=dropout_prob,
        )
        self.split_layers.append(out0)
        layers.extend([out0, ElementWiseParallelActivation(nn.SELU(inplace=True))])
        for i in range(self.n_layers_out - 1):
            lay = FlexTESplitLayer(
                f"output_layer_{i + 1}",
                n_units_s_out, n_units_s_out + n_units_p_out,
                n_units_s_out, n_units_p_out, first_layer=False,
                dropout=dropout, dropout_prob=dropout_prob,
            )
            self.split_layers.append(lay)
            layers.extend([lay, ElementWiseParallelActivation(nn.SELU(inplace=True))])

        self.output_layer = FlexTEOutputLayer(
            n_units_s_out, n_units_s_out + n_units_p_out,
            private=self.private_out, dropout=dropout, dropout_prob=dropout_prob,
        )
        layers.append(self.output_layer)
        # 二分类末层保持 logit 输出，配合 BCEWithLogitsLoss 数值稳定训练
        self.model = nn.Sequential(*layers)

        if self.same_init:
            # 论文 JAX 默认 same_init=True：两个 private 分支对称初始化
            with torch.no_grad():
                for lay in self.split_layers:
                    lay.net_p1.load_state_dict(lay.net_p0.state_dict())
                self.output_layer.net_p1.load_state_dict(
                    self.output_layer.net_p0.state_dict())

    # -------------------------------------------------------------------------
    # 正交惩罚
    # -------------------------------------------------------------------------
    def _get_cos_reg(self, w0: torch.Tensor, w1: torch.Tensor,
                     normalize: bool | None = None) -> torch.Tensor:
        """
        两个线性权重矩阵 (out, in) 的交叉项。

        ortho_mode="paper" (JAX 口径): ||W0 W1^T||_F^2 = ||Theta0^T Theta1||_F^2
        ortho_mode="torch" (PyTorch 口径): ||W0[:x,:y] ⊙ W1[:x,:y]||_F^2
        """
        if normalize is None:
            normalize = self.normalize_ortho
        if self.ortho_mode == "paper":
            # JAX 在 (in,out) 上按 axis=0 归一化 -> PyTorch (out,in) 上按 dim=1
            if normalize:
                w0 = w0 / torch.linalg.norm(w0, dim=1, keepdim=True).clamp_min(1e-12)
                w1 = w1 / torch.linalg.norm(w1, dim=1, keepdim=True).clamp_min(1e-12)
            return torch.linalg.norm(torch.matmul(w0, w1.T), "fro") ** 2
        # 官方 PyTorch 贡献版
        if normalize:
            w0 = w0 / torch.linalg.norm(w0, dim=0, keepdim=True).clamp_min(1e-12)
            w1 = w1 / torch.linalg.norm(w1, dim=0, keepdim=True).clamp_min(1e-12)
        x_min, y_min = min(w0.shape[0], w1.shape[0]), min(w0.shape[1], w1.shape[1])
        return torch.linalg.norm(w0[:x_min, :y_min] * w1[:x_min, :y_min], "fro") ** 2

    def _split_layer_reg(self, lay: FlexTESplitLayer, *, include_p0_p1: bool) -> torch.Tensor:
        w_s = lay.net_shared[-1].weight
        w_p0 = lay.net_p0[-1].weight
        w_p1 = lay.net_p1[-1].weight
        # private 权重的前 n_units_in 行对应拼接进来的 X_s 部分
        d_s = lay.n_units_in
        reg = (self._get_cos_reg(w_s, w_p0[:, :d_s])
               + self._get_cos_reg(w_s, w_p1[:, :d_s]))
        if include_p0_p1:
            reg = reg + self._get_cos_reg(w_p0, w_p1)
        return reg

    def _output_layer_reg(self) -> torch.Tensor:
        w_s = self.output_layer.net_shared[-1].weight       # (1, n_units_s_out)
        w_p0 = self.output_layer.net_p0[-1].weight[:, :self.n_units_s_out]
        w_p1 = self.output_layer.net_p1[-1].weight[:, :self.n_units_s_out]
        return self._get_cos_reg(w_s, w_p0) + self._get_cos_reg(w_s, w_p1)

    def _ortho_penalty_asymmetric(self) -> torch.Tensor:
        if self.ortho_mode == "paper":
            # JAX 口径：首个 split 层算一次 p0 vs p1；所有 split 层各算两次
            # shared-vs-private；private_out=False 时输出层再算两次。
            ortho = torch.zeros((), device=self.output_layer.net_p0[-1].weight.device)
            if len(self.split_layers) > 0:
                ortho = ortho + self._get_cos_reg(
                    self.split_layers[0].net_p0[-1].weight,
                    self.split_layers[0].net_p1[-1].weight)
            for lay in self.split_layers:
                ortho = ortho + self._split_layer_reg(lay, include_p0_p1=False)
            if not self.private_out:
                ortho = ortho + self._output_layer_reg()
            return self.mode * self.penalty_orthogonal * ortho

        # 官方 PyTorch 贡献版口径（对 SplitLayer 会重复一次 shared-vs-private）
        ortho = torch.zeros((), device=self.output_layer.net_p0[-1].weight.device)
        for lay in self.split_layers:
            ortho = ortho + self._split_layer_reg(lay, include_p0_p1=True)
            ortho = ortho + self._split_layer_reg(lay, include_p0_p1=False)
        if not self.private_out:
            ortho = ortho + self._output_layer_reg()
        return self.penalty_orthogonal * ortho

    def loss(self, y0_pred: torch.Tensor, y1_pred: torch.Tensor,
             y_true: torch.Tensor, t_true: torch.Tensor,
             sample_weight: torch.Tensor | None = None) -> torch.Tensor:
        """factual loss + 正交惩罚；口径由 loss_mode 控制。

        binary_y=True 时 y0_pred/y1_pred 必须是 logit（由 predict_tensor
        return_logits=True 给出），统一用 BCEWithLogitsLoss 避免 log(0)。

        loss_mode="jax" (默认，论文/JAX 版):
            z_f = (1-t)*z0 + t*z1 即按真实 W 选出的 factual logit；
            与 JAX 单次前向 Sigmoid((1-W)*rep_p0 + W*rep_p1 + rep_s) + BCE
            逐字等价，每个样本只沿真实 treatment 分支反传。
            sample_weight 不为 None 时做 IPW 加权平均（sum(w*l)/sum(w)）。

        loss_mode="torch" (PyTorch 贡献版):
            mean((1-t) * mean_all(BCE(z0,y))) + mean(t * mean_all(BCE(z1,y)))；
            两个分支都在全 batch 上被 y 监督（不使用 sample_weight）。
        """
        if self.loss_mode == "jax":
            z_f = (1.0 - t_true) * y0_pred + t_true * y1_pred
            if self.binary_y:
                per_sample = F.binary_cross_entropy_with_logits(
                    z_f, y_true, reduction="none")
            else:
                per_sample = (z_f - y_true) ** 2
            if sample_weight is None:
                po_loss = torch.mean(per_sample)
            else:
                po_loss = (torch.sum(sample_weight * per_sample)
                           / torch.sum(sample_weight).clamp_min(1e-12))
        else:
            if self.binary_y:
                l0 = F.binary_cross_entropy_with_logits(y0_pred, y_true)
                l1 = F.binary_cross_entropy_with_logits(y1_pred, y_true)
            else:
                l0 = (y0_pred - y_true) ** 2
                l1 = (y1_pred - y_true) ** 2
            po_loss = torch.mean((1.0 - t_true) * l0) + torch.mean(t_true * l1)
        return po_loss + self._ortho_penalty_asymmetric()

    def predict_tensor(self, X: torch.Tensor, return_po: bool = False,
                       training: bool = False, return_logits: bool = False):
        """两次前向: W=0 -> mu0, W=1 -> mu1; te = mu1 - mu0。

        return_logits=True 时返回 (te, z0, z1) 未过 sigmoid 的 logit，供 loss 使用；
        否则 (te, mu0, mu1) 为概率，te = mu1 - mu0。
        """
        if not training:
            self.eval()
        W0 = torch.zeros(X.shape[0], dtype=X.dtype, device=X.device)
        W1 = torch.ones(X.shape[0], dtype=X.dtype, device=X.device)
        z0 = self.model([X, W0])
        z1 = self.model([X, W1])
        if self.binary_y and not return_logits:
            mu0, mu1 = torch.sigmoid(z0), torch.sigmoid(z1)
            te = mu1 - mu0
            return (te, mu0, mu1) if return_po else te
        te = z1 - z0
        return (te, z0, z1) if return_po else te

    def forward(self, tensors: List[torch.Tensor]) -> torch.Tensor:
        """nn.Module 标准 forward: [X, W] -> logit(二分类) 或实数值(连续 y)。"""
        return self.model(tensors)


# ==============================================================================
# 3. 训练封装（与本 benchmark 其它深度模型同构）
# ==============================================================================

class FlexTENetModel:
    """
    封装 FlexTENet 的标准化、分层 val split、早停与推理。

    与 run_benchmark 口径一致：
        - 输入 X 应为已 median-impute 的 ndarray；本类内部再做 z-score
          （用 train_idx 的统计量拟合，SELU 要求标准化输入）
        - 内部 val split 按 treatment 分层（官方 make_val_split 默认 stratify_w=True）
        - 训练只用 train；test 仅在 predict_uplift 时读取，绝不参与任何训练/早停
    """

    def __init__(
        self,
        n_features: int,
        *,
        binary_y: bool = True,
        n_layers_r: int = DEFAULT_LAYERS_R,
        n_units_s_r: int = DEFAULT_DIM_S_R,
        n_units_p_r: int = DEFAULT_DIM_P_R,
        n_layers_out: int = DEFAULT_LAYERS_OUT,
        n_units_s_out: int = DEFAULT_DIM_S_OUT,
        n_units_p_out: int = DEFAULT_DIM_P_OUT,
        private_out: bool = False,
        shared_repr: bool = False,
        normalize_ortho: bool = False,
        penalty_orthogonal: float = DEFAULT_PENALTY_ORTHOGONAL,
        weight_decay: float = DEFAULT_PENALTY_L2,
        lr: float = DEFAULT_STEP_SIZE,
        n_iter: int = DEFAULT_N_ITER,
        batch_size: int = DEFAULT_BATCH_SIZE,
        val_split_prop: float = DEFAULT_VAL_SPLIT,
        early_stopping: bool = True,
        patience: int = DEFAULT_PATIENCE,
        n_iter_min: int = DEFAULT_N_ITER_MIN,
        n_iter_print: int = DEFAULT_N_ITER_PRINT,
        clipping_value: float = 1.0,
        dropout: bool = True,
        dropout_prob: float = 0.5,
        ortho_mode: str = "paper",
        same_init: bool = True,
        loss_mode: str = "jax",
        restore_best: bool = False,
        clip_uplift: bool = True,
        seed: int = DEFAULT_SEED,
        use_gpu: bool = True,
        device=None,
        verbose: bool = True,
    ) -> None:
        self.n_features = int(n_features)
        self.cfg = dict(
            binary_y=binary_y, n_layers_r=n_layers_r,
            n_units_s_r=n_units_s_r, n_units_p_r=n_units_p_r,
            n_layers_out=n_layers_out, n_units_s_out=n_units_s_out,
            n_units_p_out=n_units_p_out, private_out=private_out,
            shared_repr=shared_repr, normalize_ortho=normalize_ortho,
            penalty_orthogonal=penalty_orthogonal, dropout=dropout,
            dropout_prob=dropout_prob, ortho_mode=ortho_mode,
            same_init=same_init, loss_mode=loss_mode,
        )
        self.lr, self.weight_decay = float(lr), float(weight_decay)
        self.n_iter, self.batch_size = int(n_iter), int(batch_size)
        self.val_split_prop = float(val_split_prop)
        self.early_stopping, self.patience = bool(early_stopping), int(patience)
        self.n_iter_min, self.n_iter_print = int(n_iter_min), int(n_iter_print)
        self.clipping_value = float(clipping_value)
        self.restore_best = bool(restore_best)
        self.clip_uplift = bool(clip_uplift)
        self.seed, self.verbose = int(seed), bool(verbose)
        self.device = torch.device(device if device is not None else resolve_device(use_gpu))
        self.net: FlexTENet | None = None
        self.mean_: torch.Tensor | None = None
        self.std_: torch.Tensor | None = None
        self.history_: list[dict] = []
        self.best_val_loss_: float | None = None
        self.best_epoch_: int | None = None
        self.tau_train_: np.ndarray | None = None
        self.mean_tau_train_: float | None = None

    @staticmethod
    def _stratified_val_split(t: np.ndarray, val_prop: float, seed: int):
        """官方 make_val_split(stratify_w=True)：按 treatment 分层随机切分。"""
        if val_prop <= 0:
            return np.arange(len(t)), np.zeros(0, dtype=np.int64)
        rng = np.random.default_rng(seed)
        tr_parts: list[np.ndarray] = []
        va_parts: list[np.ndarray] = []
        for arm in (0, 1):
            idx = np.flatnonzero(t == arm)
            n_val = int(round(val_prop * len(idx)))
            n_val = min(max(n_val, 0), max(len(idx) - 1, 0))
            perm = rng.permutation(idx)
            va_parts.append(perm[:n_val])
            tr_parts.append(perm[n_val:])
        tr = np.concatenate(tr_parts)
        va = np.concatenate(va_parts)
        return rng.permutation(tr), rng.permutation(va)

    def _init(self, X: np.ndarray):
        seed_everything(self.seed)
        self.net = FlexTENet(n_unit_in=self.n_features, **self.cfg).to(self.device)
        self.mean_ = torch.as_tensor(X.mean(axis=0), dtype=torch.float32, device=self.device)
        self.std_ = torch.as_tensor(
            np.maximum(np.asarray(X.std(axis=0), dtype=np.float64), 1e-6),
            dtype=torch.float32, device=self.device)

    def _tensor(self, X: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        return (x - self.mean_) / self.std_

    def fit(self, X, y, t, train_idx=None, sample_weight=None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        t = np.asarray(t, dtype=np.float32).ravel()
        if X.ndim != 2 or X.shape[0] != y.shape[0] or y.shape[0] != t.shape[0]:
            raise ValueError("X/y/t 维度不一致")
        if X.shape[1] != self.n_features:
            raise ValueError(f"X 特征数 {X.shape[1]} != n_features {self.n_features}")
        if not np.isin(t, [0, 1]).all():
            raise ValueError("treatment 必须为 0/1")
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=np.float32).ravel()
            if sample_weight.shape[0] != len(y):
                raise ValueError("sample_weight 长度必须与 X/y 一致")

        if train_idx is None:
            tr_pool = np.arange(len(y))
        else:
            tr_pool = np.asarray(train_idx, dtype=np.int64)
        self._init(X if train_idx is None else X[tr_pool])

        x_all = self._tensor(X)
        y_all = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        t_all = torch.as_tensor(t, dtype=torch.float32, device=self.device)
        w_all = (torch.as_tensor(sample_weight, dtype=torch.float32, device=self.device)
                 if sample_weight is not None else None)

        tr_np, va_np = self._stratified_val_split(
            t[tr_pool], self.val_split_prop, self.seed)
        tr = torch.as_tensor(tr_pool[tr_np], dtype=torch.long, device=self.device)
        va = torch.as_tensor(tr_pool[va_np], dtype=torch.long, device=self.device)
        x_tr, y_tr, t_tr = x_all[tr], y_all[tr], t_all[tr]
        print(f"  [FlexTENet] train={len(tr)} val={len(va)} "
              f"(stratified by treatment, val_t={float(t_all[va].mean()):.4f})", flush=True)

        n = len(tr)
        batch_size = min(self.batch_size, n) if n > 0 else 1
        n_batches = max(1, int(np.round(n / batch_size)))

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        best_val = LARGE_VAL
        best_state = None
        self.best_epoch_ = None
        patience_cnt = 0
        self.history_ = []

        for epoch in range(self.n_iter):
            t0 = time.perf_counter()
            self.net.train()
            order = np.random.default_rng(self.seed + epoch).permutation(n)
            train_losses = []
            ortho_acc = 0.0
            for b in range(n_batches):
                idx = order[b * batch_size:min((b + 1) * batch_size, n)]
                if len(idx) == 0:
                    continue
                bidx = torch.as_tensor(idx, dtype=torch.long, device=self.device)
                _, z0, z1 = self.net.predict_tensor(
                    x_tr[bidx], return_po=True, training=True, return_logits=True)
                ortho = self.net._ortho_penalty_asymmetric()
                loss = self.net.loss(
                    z0, z1, y_tr[bidx], t_tr[bidx],
                    sample_weight=None if w_all is None else w_all[bidx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.clipping_value)
                opt.step()
                train_losses.append(float(loss.detach()))
                ortho_acc += float(ortho.detach())

            # 验证损失（官方 PyTorch 在验证时同样保持 train 模式 / training=True）
            # 分块计算以控制 val=0.3*926k 时的显存/内存峰值
            if len(va) > 0:
                self.net.train()  # 与官方 predict(X_val, training=True) 一致
                val_sum, val_n = 0.0, 0
                with torch.no_grad():
                    for s in range(0, len(va), 65536):
                        vb = va[s:s + 65536]
                        _, z0_v, z1_v = self.net.predict_tensor(
                            x_all[vb], return_po=True, training=True, return_logits=True)
                        val_sum += float(self.net.loss(
                            z0_v, z1_v, y_all[vb], t_all[vb],
                            sample_weight=None if w_all is None else w_all[vb])) * len(vb)
                        val_n += len(vb)
                val_loss = val_sum / max(1, val_n)
            else:
                val_loss = float(np.mean(train_losses)) if train_losses else 0.0

            rec = dict(
                epoch=epoch + 1,
                train_loss=float(np.mean(train_losses)) if train_losses else np.nan,
                val_loss=val_loss,
                ortho_penalty=ortho_acc / max(1, n_batches),
                lr=self.lr,
            )
            self.history_.append(rec)
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                self.best_epoch_ = epoch + 1
                patience_cnt = 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                patience_cnt += 1

            if self.verbose and (self.n_iter_print <= 1 or (epoch + 1) % self.n_iter_print == 0
                                 or epoch == 0):
                print(f"    epoch {epoch + 1:4d}/{self.n_iter} "
                      f"train={rec['train_loss']:.5f} val={val_loss:.5f} "
                      f"ortho={rec['ortho_penalty']:.5f} "
                      f"| {time.perf_counter() - t0:5.1f}s"
                      f"{' *' if improved else ''}", flush=True)

            if (self.early_stopping and patience_cnt > self.patience
                    and (epoch + 1) * n_batches > self.n_iter_min):
                if self.verbose:
                    print(f"    early stop at epoch {epoch + 1} "
                          f"(best val={best_val:.5f} @ epoch {self.best_epoch_})", flush=True)
                break

        self.best_val_loss_ = best_val
        if self.restore_best and best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self.tau_train_ = self.predict_uplift(X)
        self.mean_tau_train_ = float(self.tau_train_.mean())
        return self

    def predict_potential_outcomes(self, X):
        if self.net is None:
            raise RuntimeError("请先调用 fit")
        X = np.asarray(X, dtype=np.float32)
        mu0 = np.empty(len(X), dtype=np.float64)
        mu1 = np.empty(len(X), dtype=np.float64)
        self.net.eval()
        with torch.no_grad():
            for s in range(0, len(X), 65536):
                _, m0, m1 = self.net.predict_tensor(
                    self._tensor(X[s:s + 65536]), return_po=True, training=False)
                mu0[s:s + 65536] = m0.cpu().numpy().reshape(-1)
                mu1[s:s + 65536] = m1.cpu().numpy().reshape(-1)
        return mu0, mu1

    def predict_uplift(self, X, clip: bool | None = None) -> np.ndarray:
        """ITE = mu1 - mu0。二分类默认 clip 到 [-1,1]；连续 y 请设 False。"""
        mu0, mu1 = self.predict_potential_outcomes(X)
        tau = mu1 - mu0
        do_clip = self.clip_uplift if clip is None else bool(clip)
        return np.clip(tau, -1.0, 1.0) if do_clip else tau
