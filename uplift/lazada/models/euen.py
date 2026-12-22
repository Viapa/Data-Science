# -*- coding: utf-8 -*-
"""
EUEN — Explicit Uplift Effect Network
================================================================================
论文: Ke, Liu, Shi, Dai, Philip, Zhu. "Addressing Exposure Bias in Uplift
      Modeling for Large-scale Online Advertising", ICDM 2021, pp. 1156-1161.
官方代码: https://github.com/aifor/eeuen
    - end2end_experiment/euen.py   (Criteo-UPLIFT1 入口与超参)
    - end2end_experiment_spare/euen.py (Ali-BrandLift 入口与超参)
    - helper/models.py             (class EUEN / class EEUEN)
    - helper/utils.py              (fc / lift_mse_loss / group_loss)

模型结构（严格对齐官方 class EUEN）
--------------------------------------------------------------------------------
两个独立 MLP，均直接吃原始特征 X，输出均为 1 维 logit 空间的无激活标量：

    ControlNet :  X -> hc -> hc/2 -> hc/4 [-> hc/8] -> c_logit
    UpliftNet  :  X -> hu -> hu/2 -> hu/4 [-> hu/8] -> u_tau

官方两个网络各还有一个未接入 loss 的辅助输出（ControlNet 的 c_tau、
UpliftNet 的 t_logit/t_prob），本实现只保留真正参与训练/推理的头部，
不影响任何梯度与数值。

显式增量建模（核心）：

    c_logit_fix = stop_gradient(c_logit)
    uc = c_logit                      # control 预测（logit 空间）
    ut = c_logit_fix + u_tau          # treated 预测（logit 空间显式加 τ）
    y_hat = (1 - T) * uc + T * ut
    uplift_score = u_tau              # 推理直接输出，不经过 sigmoid

梯度语义非常特殊，正是 EUEN 的设计要点：
  * T=0 样本：y_hat = c_logit，只训练 ControlNet；u_tau 不参与；
  * T=1 样本：y_hat = sg(c_logit) + u_tau，ControlNet 被 stop_gradient
    截断、不接收 treated 梯度，UpliftNet 独自承担 y - sg(c_logit)。
因此 UpliftNet 是"以 control logit 为基线的显式 uplift 回归头"，
等价于 logit 空间端到端训练的 X-Learner（τ_1(x) = μ_1(x) - μ_0(x)）。

损失（官方 lift_mse_loss, use_huber=False, use_group_reduce=False）：

    L_resp = mean[ ((1-T)·uc + T·ut - y)^2 ]      # 对 logit 做 MSE，非 BCE
    L      = L_resp + l2_reg * sum_{l>=2} ||W_l||_F^2

注意：官方 utils.fc 中第一层不传 l2_reg，其余全连接层（含输出头）传
l2_reg=0.01；TensorFlow contrib.layers.l2_regularizer 的口径是
l2_reg * sum(W^2)（不带 1/2），此处显式相加，不使用 Adam weight_decay
（PyTorch 的 weight_decay 等价于 0.5*wd*sum(W^2)，相差 2 倍）。

官方 Criteo 配置（end2end_experiment/euen.py + config/train_config.json）：
    hc_dim=64, hu_dim=64, is_self=False, l2_reg=0.01, act_type="elu",
    Adam(lr=0.001), batch_size=512, epochs=4, 无 BN / 无 Dropout / 无早停。
官方 Ali-BrandLift 配置：hc_dim=hu_dim=512, is_self=True, l2_reg=0.001,
    act_type="prelu", epochs=3, batch_size=512。

与 benchmark 的口径差异：run_euen.py 沿用全项目统一的
"train median imputation + z-score + 同一 train/test + 统一评估"，
仅模型结构与损失按官方实现；不额外加 IPW/MMD/cross-response 等纠偏。

依赖: numpy, torch
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_act(act_type: str) -> nn.Module:
    act = act_type.lower()
    if act == "elu":
        return nn.ELU()
    if act == "relu":
        return nn.ReLU()
    if act == "prelu":
        return nn.PReLU()
    if act == "softplus":
        return nn.Softplus()
    if act == "tanh":
        return nn.Tanh()
    raise ValueError(f"不支持的 act_type={act_type}")


class EUENNet(nn.Module):
    """官方 EUEN 双网络（ControlNet + UpliftNet）。"""

    def __init__(
        self,
        n_features: int,
        hc_dim: int = 64,
        hu_dim: int = 64,
        is_self: bool = False,
        l2_reg: float = 0.01,
        act_type: str = "elu",
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.hc_dim = int(hc_dim)
        self.hu_dim = int(hu_dim)
        self.is_self = bool(is_self)
        self.l2_reg = float(l2_reg)
        self.act_type = str(act_type)

        self.control_layers = self._build_body("c", self.n_features, self.hc_dim)
        self.uplift_layers = self._build_body("u", self.n_features, self.hu_dim)
        c_last_dim = self.hc_dim // (8 if self.is_self else 4)
        u_last_dim = self.hu_dim // (8 if self.is_self else 4)
        self.c_logit = nn.Linear(c_last_dim, 1)
        self.u_tau = nn.Linear(u_last_dim, 1)

        # 官方 utils.fc: 第一层不传 l2_reg，其余全连接层（含输出头）传 l2_reg
        self._l2_params: List[torch.Tensor] = []
        for body in (self.control_layers, self.uplift_layers):
            linears = [m for m in body if isinstance(m, nn.Linear)]
            self._l2_params.extend(m.weight for m in linears[1:])
        self._l2_params.extend([self.c_logit.weight, self.u_tau.weight])

        self.apply(self._init_fc)
        # 偏置按官方 bias_initializer=constant(0.1)
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.constant_(m.bias, 0.1)

    def _build_body(self, prefix: str, in_dim: int, h_dim: int) -> nn.Sequential:
        """fc1(h_dim) -> fc2(h_dim/2) -> fc3(h_dim/4) [-> fc4(h_dim/8)]，ELU。"""
        dims = [h_dim, h_dim // 2, h_dim // 4]
        if self.is_self:
            dims.append(h_dim // 8)
        layers: List[nn.Module] = []
        cur = in_dim
        for j, out in enumerate(dims, start=1):
            if out <= 0:
                raise ValueError(f"{prefix}_fc{j} 维度非正: {out}（请增大 {prefix}_dim）")
            layers.append(nn.Linear(cur, out))
            layers.append(_make_act(self.act_type))
            cur = out
        return nn.Sequential(*layers)

    @staticmethod
    def _init_fc(m: nn.Module) -> None:
        """对齐官方 utils.fc 的 He 初始化: N(0, sqrt(2/units_in))。"""
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=np.sqrt(2.0 / m.in_features))
            nn.init.constant_(m.bias, 0.1)

    def l2_penalty(self) -> torch.Tensor:
        """官方 l2_reg * sum(W^2)，不含 bias，不含各网络第一层。"""
        if self.l2_reg <= 0:
            return torch.zeros((), device=self._l2_params[0].device,
                               dtype=self._l2_params[0].dtype)
        return self.l2_reg * sum(torch.sum(w * w) for w in self._l2_params)

    def forward(self, X: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (y_hat, c_logit, u_tau)，形状均为 (B, 1)。"""
        c_logit = self.c_logit(self.control_layers(X))
        u_tau = self.u_tau(self.uplift_layers(X))
        c_logit_fix = c_logit.detach()          # 官方 tf.stop_gradient(c_logit)
        uc = c_logit
        ut = c_logit_fix + u_tau
        t2 = t.reshape(-1, 1)
        y_hat = (1.0 - t2) * uc + t2 * ut
        return y_hat, c_logit, u_tau

    def response_loss(self, y_hat: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """官方 lift_mse_loss(use_huber=False, use_group_reduce=False) = mean((y_hat-y)^2)。"""
        return torch.mean((y_hat - y_true.reshape(-1, 1)) ** 2)


class EuenModel:
    """EUEN 训练与预测封装（与 FlexTENetModel 同接口风格）。"""

    def __init__(
        self,
        n_features: int,
        hc_dim: int = 64,
        hu_dim: int = 64,
        is_self: bool = False,
        l2_reg: float = 0.01,
        act_type: str = "elu",
        loss_type: str = "mse",
        lr: float = 1e-3,
        batch_size: int = 512,
        n_epochs: int = 4,
        seed: int = 42,
        use_gpu: bool = True,
        verbose: bool = True,
    ) -> None:
        if loss_type not in ("mse", "bce"):
            raise ValueError("loss_type 仅支持 'mse'（官方）或 'bce'（对照）")
        self.net = EUENNet(
            n_features=n_features, hc_dim=hc_dim, hu_dim=hu_dim,
            is_self=is_self, l2_reg=l2_reg, act_type=act_type,
        )
        self.loss_type = loss_type
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.n_epochs = int(n_epochs)
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.device = torch.device(
            "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        self.net.to(self.device)
        self.history_: List[Dict[str, float]] = []
        self.tau_train_: np.ndarray | None = None
        self.mean_tau_train_: float = float("nan")

    def _tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=self.device)

    def _data_loss(self, y_hat: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "mse":
            return self.net.response_loss(y_hat, y_true)
        return F.binary_cross_entropy_with_logits(y_hat, y_true.reshape(-1, 1))

    def fit(self, X, y, t) -> "EuenModel":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        t = np.asarray(t, dtype=np.float32).ravel()
        if X.ndim != 2 or X.shape[0] != y.shape[0] or y.shape[0] != t.shape[0]:
            raise ValueError("X/y/t 维度不一致")
        if X.shape[1] != self.net.n_features:
            raise ValueError(f"X 特征数 {X.shape[1]} != n_features {self.net.n_features}")
        if not np.isin(t, [0, 1]).all():
            raise ValueError("treatment 必须为 0/1")

        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        rng = np.random.default_rng(self.seed)

        x_all = self._tensor(X)
        y_all = self._tensor(y)
        t_all = self._tensor(t)
        n = len(y)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.history_ = []

        for ep in range(1, self.n_epochs + 1):
            self.net.train()
            perm = rng.permutation(n)
            loss_sum = resp_sum = l2_sum = 0.0
            n_batches = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                opt.zero_grad(set_to_none=True)
                y_hat, _, _ = self.net(x_all[idx], t_all[idx])
                resp = self._data_loss(y_hat, y_all[idx])
                l2 = self.net.l2_penalty()
                loss = resp + l2
                loss.backward()
                opt.step()
                loss_sum += float(loss.detach())
                resp_sum += float(resp.detach())
                l2_sum += float(l2.detach())
                n_batches += 1
            rec = dict(
                epoch=ep,
                loss=loss_sum / max(n_batches, 1),
                response=resp_sum / max(n_batches, 1),
                l2=l2_sum / max(n_batches, 1),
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

    def _predict_tensors(self, X, chunk: int = 65536) -> Tuple[np.ndarray, np.ndarray]:
        """分块返回 (c_logit, u_tau) 的 numpy 数组，形状 (N,)。"""
        X = np.asarray(X, dtype=np.float32)
        c_out = np.empty(len(X), dtype=np.float32)
        u_out = np.empty(len(X), dtype=np.float32)
        self.net.eval()
        with torch.no_grad():
            for s in range(0, len(X), chunk):
                xb = self._tensor(X[s:s + chunk])
                _, c_logit, u_tau = self.net(xb, torch.zeros(len(xb), device=self.device))
                c_out[s:s + chunk] = c_logit.cpu().numpy().ravel()
                u_out[s:s + chunk] = u_tau.cpu().numpy().ravel()
        return c_out, u_out

    def predict_uplift(self, X) -> np.ndarray:
        """官方推理输出 u_tau（logit 空间显式 uplift，不做 sigmoid / clip）。"""
        _, u_tau = self._predict_tensors(X)
        return u_tau.astype(np.float64)

    def predict_potential_outcomes(self, X) -> Tuple[np.ndarray, np.ndarray]:
        """诊断用：mu0=sigmoid(c_logit), mu1=sigmoid(c_logit + u_tau)。"""
        c_logit, u_tau = self._predict_tensors(X)
        mu0 = 1.0 / (1.0 + np.exp(-c_logit))
        mu1 = 1.0 / (1.0 + np.exp(-(c_logit + u_tau)))
        return mu0.astype(np.float64), mu1.astype(np.float64)
