# -*- coding: utf-8 -*-
"""
EEUEN — Explicit Uplift Effect Network with Exposure modeling
================================================================================
论文: Ke, Liu, Shi, Dai, Philip, Zhu. "Addressing Exposure Bias in Uplift
      Modeling for Large-scale Online Advertising", ICDM 2021, pp. 1156-1161.
官方代码: https://github.com/aifor/eeuen
    - end2end_experiment/eeuen.py        (Criteo-UPLIFT1 入口，两阶段训练)
    - end2end_experiment_spare/eeuen.py  (Ali-BrandLift 入口)
    - helper/models.py::EEUEN            (ControlNet / UpliftNet / TreatExpNet)
    - helper/utils.py::fc / lift_mse_loss

本文件是**完全独立的全新实现**，不复用、不改装 models/euen.py。

模型结构（严格对齐官方 class EEUEN）
--------------------------------------------------------------------------------
三个独立 MLP 同吃原始特征 X，各输出 1 维无激活 logit 标量：

    ControlNet : X -> hc -> hc/2 -> hc/4 [-> hc/8] -> c_logit
    UpliftNet  : X -> hu -> hu/2 -> hu/4 [-> hu/8] -> u_tau
    TreatExpNet: X -> he -> he/2 -> he/4 [-> he/8] -> e_logit -> e_prob=sigmoid(e_logit)

显式增量建模 + 曝光门控（核心）：

    c_logit_fix = stop_gradient(c_logit)
    uc = c_logit
    ut = c_logit_fix + e_prob * u_tau
    y_hat = (1 - T) * uc + T * ut

梯度语义：
  * T=0：只训练 ControlNet；
  * T=1：ControlNet 被 stop_gradient 截断，UpliftNet 与 TreatExpNet 共同承担
          y - sg[c_logit]，其中 e_prob 对 u_tau 做逐样本曝光加权。
相比 EUEN (ut = sg[c_logit] + u_tau)，EEUEN 认为「进入投放池 (T=1)」不等于
「真正被曝光 (E=1)」，用 e_prob = P(E=1 | X, T=1) 缩放显式 uplift。

两阶段训练（官方 Criteo 入口 end2end_experiment/eeuen.py）
--------------------------------------------------------------------------------
Step 1 (ExpPreFit, 1 epoch)：仅训练 TreatExpNet

    L_exp_pre = mean[ T * BCEWithLogits(e_logit, E) ]

Step 2 (EEUENFit, 4 epochs)：联合训练全部参数

    L_resp = mean[ ((1-T)*uc + T*ut - y)^2 ]          # 官方 lift_mse_loss,
                                                       # use_huber=False,
                                                       # use_group_reduce=False
    L_exp  = mean[ T * log_loss(E, e_prob) ]          # 官方 tf.losses.log_loss
                                                       # epsilon=1e-6
    L_l2   = l2_reg * sum_{l>=2} ||W_l||^2            # 各网络第一层无 L2
    L      = L_resp + exp_loss_weight * L_exp + L_l2

官方参数
--------------------------------------------------------------------------------
Criteo-UPLIFT1: hc_dim=hu_dim=he_dim=64, is_self=False, l2_reg=0.001,
    act_type="elu", Adam(lr=0.001/worker_num), batch=512,
    ExpPreFit=1 epoch + EEUENFit=4 epochs, label=visit, exposure=get_exp()
Ali-BrandLift : hc_dim=hu_dim=he_dim=512, is_self=True, l2_reg=0.001,
    act_type="prelu", Adam(lr=0.001/worker_num), batch=512, epochs=2（单阶段）

推理分数（官方 predict 同时 trace 三项）
--------------------------------------------------------------------------------
    multi_uplift_score = e_prob * u_tau   # 曝光加权 uplift（EEUEN 主分数）
    uplift_score       = u_tau            # 未加权显式 uplift（诊断/对照）
    e_prob             = P(E=1 | X)       # 曝光概率（诊断）

重要数据前提
--------------------------------------------------------------------------------
EEUEN 必须有曝光标签 E（如 Criteo 的 exposure 列）。Lazada 数据集只有
data_id / label / is_treat / f0..f82，没有 exposure 列；在 Lazada benchmark 上
使用时需由 run_eeuen.py 显式构造代理标签，并在结论中标注这一适配差异。

依赖: numpy, torch
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_act(act_type: str) -> nn.Module:
    """对齐官方 utils.py: prelu 的 alpha 初始化为 0.1。"""
    act = act_type.lower()
    if act == "elu":
        return nn.ELU()
    if act == "relu":
        return nn.ReLU()
    if act == "prelu":
        return nn.PReLU(init=0.1)
    if act == "softplus":
        return nn.Softplus()
    if act == "tanh":
        return nn.Tanh()
    raise ValueError(f"不支持的 act_type={act_type}")


class EEUENNet(nn.Module):
    """官方 EEUEN 三网络（ControlNet + UpliftNet + TreatExpNet）。"""

    def __init__(
        self,
        n_features: int,
        hc_dim: int = 64,
        hu_dim: int = 64,
        he_dim: int = 64,
        is_self: bool = False,
        l2_reg: float = 0.001,
        act_type: str = "elu",
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.hc_dim = int(hc_dim)
        self.hu_dim = int(hu_dim)
        self.he_dim = int(he_dim)
        self.is_self = bool(is_self)
        self.l2_reg = float(l2_reg)
        self.act_type = str(act_type)

        self.control_layers = self._build_body("c", self.n_features, self.hc_dim)
        self.uplift_layers = self._build_body("u", self.n_features, self.hu_dim)
        self.exp_layers = self._build_body("e", self.n_features, self.he_dim)

        div = 8 if self.is_self else 4
        self.c_logit = nn.Linear(self.hc_dim // div, 1)
        self.u_tau = nn.Linear(self.hu_dim // div, 1)
        self.e_logit = nn.Linear(self.he_dim // div, 1)

        # 官方 utils.fc: 第一层不传 l2_reg，其余全连接层（含输出头）传 l2_reg
        self._l2_params: List[torch.Tensor] = []
        for body in (self.control_layers, self.uplift_layers, self.exp_layers):
            linears = [m for m in body if isinstance(m, nn.Linear)]
            self._l2_params.extend(m.weight for m in linears[1:])
        self._l2_params.extend([self.c_logit.weight, self.u_tau.weight,
                                self.e_logit.weight])

        self.apply(self._init_fc)

    def _build_body(self, prefix: str, in_dim: int, h_dim: int) -> nn.Sequential:
        """h_dim -> h_dim/2 -> h_dim/4 [-> h_dim/8]，末尾带激活。"""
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
        """对齐官方 utils.fc: He 初始化 N(0, sqrt(2/units_in))，bias=0.1。"""
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=np.sqrt(2.0 / m.in_features))
            nn.init.constant_(m.bias, 0.1)

    def l2_penalty(self) -> torch.Tensor:
        """官方 l2_reg * sum(W^2)，不含 bias，不含各网络第一层。"""
        if self.l2_reg <= 0:
            return torch.zeros((), device=self._l2_params[0].device,
                               dtype=self._l2_params[0].dtype)
        return self.l2_reg * sum(torch.sum(w * w) for w in self._l2_params)

    def forward(
        self, X: torch.Tensor, t: torch.Tensor, e: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (y_hat, c_logit, u_tau, e_logit, e_prob)，形状均为 (B, 1)。"""
        c_logit = self.c_logit(self.control_layers(X))
        u_tau = self.u_tau(self.uplift_layers(X))
        e_logit = self.e_logit(self.exp_layers(X))
        e_prob = torch.sigmoid(e_logit)
        if getattr(self, "gate_off", False):
            e_prob = torch.ones_like(e_prob)  # 消融开关：关闭曝光门控 (=EUEN)

        c_logit_fix = c_logit.detach()      # 官方 tf.stop_gradient(c_logit)
        uc = c_logit
        ut = c_logit_fix + e_prob * u_tau
        t2 = t.reshape(-1, 1)
        y_hat = (1.0 - t2) * uc + t2 * ut
        return y_hat, c_logit, u_tau, e_logit, e_prob

    def exp_pretrain_loss(self, t: torch.Tensor, e_logit: torch.Tensor,
                          e: torch.Tensor) -> torch.Tensor:
        """官方 ExpPreFit: mean[T * sigmoid_cross_entropy(E, e_logit)]。"""
        per = F.binary_cross_entropy_with_logits(
            e_logit, e.reshape(-1, 1), reduction="none")
        return torch.mean(t.reshape(-1, 1) * per)

    def response_loss(self, y_hat: torch.Tensor, y_true: torch.Tensor,
                      loss_type: str = "mse") -> torch.Tensor:
        """官方 lift_mse_loss(use_huber=False, use_group_reduce=False)。"""
        y = y_true.reshape(-1, 1)
        if loss_type == "mse":
            return torch.mean((y_hat - y) ** 2)
        if loss_type == "bce":
            return F.binary_cross_entropy_with_logits(y_hat, y)
        raise ValueError(f"不支持的 loss_type={loss_type}")

    def exposure_loss(self, t: torch.Tensor, e_prob: torch.Tensor,
                      e: torch.Tensor) -> torch.Tensor:
        """官方 exp_loss = mean[T * log_loss(E, e_prob, epsilon=1e-6)]。"""
        p = e_prob.clamp(1e-6, 1.0 - 1e-6)
        e2 = e.reshape(-1, 1)
        per = -(e2 * torch.log(p + 1e-6) + (1.0 - e2) * torch.log(1.0 - p + 1e-6))
        return torch.mean(t.reshape(-1, 1) * per)


class EEUENModel:
    """EEUEN 两阶段训练与预测封装（与 EuenModel 同接口风格）。"""

    def __init__(
        self,
        n_features: int,
        hc_dim: int = 64,
        hu_dim: int = 64,
        he_dim: int = 64,
        is_self: bool = False,
        l2_reg: float = 0.001,
        act_type: str = "elu",
        loss_type: str = "mse",
        exp_loss_weight: float = 1.0,
        gate_off: bool = False,
        lr: float = 1e-3,
        batch_size: int = 512,
        n_epochs: int = 4,
        exp_pretrain_epochs: int = 1,
        seed: int = 42,
        use_gpu: bool = True,
        verbose: bool = True,
    ) -> None:
        if loss_type not in ("mse", "bce"):
            raise ValueError("loss_type 仅支持 'mse'（官方）或 'bce'（对照）")

        self.seed = int(seed)
        self.device = torch.device(
            "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        # 关键：必须在构造 EEUENNet 之前设 seed，否则权重初始化不可复现
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.net = EEUENNet(
            n_features=n_features, hc_dim=hc_dim, hu_dim=hu_dim, he_dim=he_dim,
            is_self=is_self, l2_reg=l2_reg, act_type=act_type,
        ).to(self.device)
        self.loss_type = loss_type
        self.exp_loss_weight = float(exp_loss_weight)
        self.net.gate_off = bool(gate_off)   # True 时 e_prob=1，退化 EUEN 作消融对照
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.n_epochs = int(n_epochs)
        self.exp_pretrain_epochs = int(exp_pretrain_epochs)
        self.verbose = bool(verbose)
        self.history_: List[Dict[str, float]] = []
        self.pretrain_history_: List[Dict[str, float]] = []
        self.tau_train_: np.ndarray | None = None
        self.mean_tau_train_: float = float("nan")

    def _tensor(self, arr: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=self.device)

    def _check_input(self, X, y=None, t=None, e=None):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.net.n_features:
            raise ValueError(f"X 维度异常: {X.shape}, n_features={self.net.n_features}")
        if t is not None:
            t = np.asarray(t, dtype=np.float32).ravel()
            if len(t) != len(X) or not np.isin(t, [0, 1]).all():
                raise ValueError("t 必须与 X 等长且为 0/1")
        if y is not None:
            y = np.asarray(y, dtype=np.float32).ravel()
            if len(y) != len(X):
                raise ValueError("y 必须与 X 等长")
        if e is not None:
            e = np.asarray(e, dtype=np.float32).ravel()
            if len(e) != len(X) or not np.isin(e, [0, 1]).all():
                raise ValueError("e 必须与 X 等长且为 0/1")
        return X, y, t, e

    def fit_exp_pretrain(self, X, t, e) -> "EEUENModel":
        """官方 Step 1 (ExpPreFit)：仅优化 TreatExpNet。"""
        if self.exp_pretrain_epochs <= 0:
            return self
        X, _, t, e = self._check_input(X, t=t, e=e)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        rng = np.random.default_rng(self.seed)

        x_all, t_all, e_all = self._tensor(X), self._tensor(t), self._tensor(e)
        exp_params = list(self.net.exp_layers.parameters()) + list(self.net.e_logit.parameters())
        opt = torch.optim.Adam(exp_params, lr=self.lr)
        n = len(X)
        self.pretrain_history_ = []

        for ep in range(1, self.exp_pretrain_epochs + 1):
            self.net.train()
            perm = rng.permutation(n)
            s = 0.0
            nb = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                opt.zero_grad(set_to_none=True)
                _, _, _, e_logit, _ = self.net(x_all[idx], t_all[idx], e_all[idx])
                loss = (self.net.exp_pretrain_loss(t_all[idx], e_logit, e_all[idx])
                        + self.net.l2_penalty())
                loss.backward()
                opt.step()
                s += float(loss.detach())
                nb += 1
            rec = dict(epoch=ep, exp_pre_loss=s / max(nb, 1))
            self.pretrain_history_.append(rec)
            if self.verbose:
                print(f"    [exp-pre] epoch {ep}/{self.exp_pretrain_epochs} "
                      f"loss={rec['exp_pre_loss']:.5f}")
        return self

    def fit(self, X, y, t, e) -> "EEUENModel":
        """官方 Step 2 (EEUENFit)：联合训练响应损失 + 曝光损失 + L2。"""
        X, y, t, e = self._check_input(X, y=y, t=t, e=e)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        rng = np.random.default_rng(self.seed)

        x_all = self._tensor(X)
        y_all = self._tensor(y)
        t_all = self._tensor(t)
        e_all = self._tensor(e)
        n = len(X)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.history_ = []

        for ep in range(1, self.n_epochs + 1):
            self.net.train()
            perm = rng.permutation(n)
            loss_sum = resp_sum = exp_sum = l2_sum = 0.0
            nb = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                opt.zero_grad(set_to_none=True)
                y_hat, _, _, _, e_prob = self.net(
                    x_all[idx], t_all[idx], e_all[idx])
                resp = self.net.response_loss(y_hat, y_all[idx], self.loss_type)
                exp = self.net.exposure_loss(t_all[idx], e_prob, e_all[idx])
                l2 = self.net.l2_penalty()
                loss = resp + self.exp_loss_weight * exp + l2
                loss.backward()
                opt.step()
                loss_sum += float(loss.detach())
                resp_sum += float(resp.detach())
                exp_sum += float(exp.detach())
                l2_sum += float(l2.detach())
                nb += 1
            rec = dict(
                epoch=ep,
                loss=loss_sum / max(nb, 1),
                response=resp_sum / max(nb, 1),
                exposure=exp_sum / max(nb, 1),
                l2=l2_sum / max(nb, 1),
            )
            self.history_.append(rec)
            if self.verbose and (ep == 1 or ep % 5 == 0 or ep == self.n_epochs):
                print(f"    epoch {ep:3d}/{self.n_epochs} "
                      f"loss={rec['loss']:.5f} resp={rec['response']:.5f} "
                      f"exp={rec['exposure']:.5f} l2={rec['l2']:.5f}")

        self.net.eval()
        self.tau_train_ = self.predict_uplift(X, score_mode="u_tau")
        self.mean_tau_train_ = float(np.mean(self.tau_train_))
        return self

    def _predict_tensors(self, X, chunk: int = 65536
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """分块返回 (c_logit, u_tau, e_logit, e_prob)，形状均为 (N,)。"""
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        c_out = np.empty(n, dtype=np.float32)
        u_out = np.empty(n, dtype=np.float32)
        el_out = np.empty(n, dtype=np.float32)
        ep_out = np.empty(n, dtype=np.float32)
        self.net.eval()
        dummy_t = torch.zeros(1, device=self.device)
        dummy_e = torch.zeros(1, device=self.device)
        with torch.no_grad():
            for s in range(0, n, chunk):
                xb = self._tensor(X[s:s + chunk])
                t_b = dummy_t.expand(len(xb))
                e_b = dummy_e.expand(len(xb))
                _, c_logit, u_tau, e_logit, e_prob = self.net(xb, t_b, e_b)
                c_out[s:s + chunk] = c_logit.cpu().numpy().ravel()
                u_out[s:s + chunk] = u_tau.cpu().numpy().ravel()
                el_out[s:s + chunk] = e_logit.cpu().numpy().ravel()
                ep_out[s:s + chunk] = e_prob.cpu().numpy().ravel()
        return c_out, u_out, el_out, ep_out

    def predict_uplift(self, X, score_mode: str = "multi") -> np.ndarray:
        """官方推理分数: 'multi'=e_prob*u_tau（主分数）; 'u_tau'=u_tau。"""
        _, u_tau, _, e_prob = self._predict_tensors(X)
        if score_mode == "multi":
            return (e_prob * u_tau).astype(np.float64)
        if score_mode == "u_tau":
            return u_tau.astype(np.float64)
        raise ValueError(f"score_mode 仅支持 'multi' 或 'u_tau'，收到 {score_mode}")

    def predict_components(self, X) -> Dict[str, np.ndarray]:
        """返回全部中间量，便于诊断曝光门控的作用。"""
        c_logit, u_tau, e_logit, e_prob = self._predict_tensors(X)
        return dict(
            c_logit=c_logit.astype(np.float64),
            u_tau=u_tau.astype(np.float64),
            e_logit=e_logit.astype(np.float64),
            e_prob=e_prob.astype(np.float64),
            multi_uplift=(e_prob * u_tau).astype(np.float64),
        )
