"""
deep_dr.py — 深度 DR-Learner（两阶段正交化，概率尺度）
================================================================================
定位
----
XGB DR-Learner（dml2.py）的深度版本：把 nuisance（μ1/μ0/e）和 CATE 回归器
从 XGBoost 换成神经网络，但**严格保留 DR-Learner 的两阶段正交结构**。

与"端到端联合训练"的关键区别
--------------------------------------------------------------------------------
网上常见的"Deep DR"写法是：共享表示 + 多头(μ1/μ0/e/τ) + 单一总 loss，
把 DR 伪结局损失直接反向传播。这在 DR-Learner 语境下是**错误**的：

    1. ∂L_DR/∂e 会把 propensity head 推向"拟合 pseudo outcome"而非真实 P(T=1|X)，
       e 失真后 1/e 项系统性偏移 → overlap 危机回来。
    2. φ 里已含 μ1-μ0，τ head 可直接抄这个差值拿满分，DR 纠偏退化成 TARNet。
    3. 同一样本既训 μ 又用其预测构造自己的 φ → 自预测偏差（cross-fitting 要消除的）。

本实现把"正交边界"显式化：
    Stage 1：只训 nuisance（共享表示三头 μ1/μ0/e），与 τ 完全无关；
    Stage 2：冻结 Stage1，用其输出构造 φ（numpy 数组，天然 detach），
             独立 MLP 对 φ 做 MSE 回归。
两个阶段之间没有梯度通路，DR 的双稳健性与 XGB 版同口径。

与 XGB DR（dml2.py）的可比性
--------------------------------------------------------------------------------
    φ = μ1 - μ0 + T(Y-μ1)/e - (1-T)(Y-μ0)/(1-e)   ← 同一公式
    e 分母 clip 到 [clip_e, 1-clip_e]              ← 同一口径（默认 0.01）
    φ clip 到 ±pseudo_clip                         ← 同一口径（默认 5.0）
    CATE = E[φ|X]，用普通回归（无 T̃² 权重）         ← 同一口径
    predict_uplift clip 到 [-1, 1]                 ← 同一口径
    ATE = mean(φ)，SE = std(φ)/√n                  ← 同一口径

概率尺度：μ1/μ0 输出 sigmoid∈(0,1)，BCE 训练；e 用 causalml 平滑
(sigmoid+eps_clip)/(1+2*eps_clip)∈(eps_clip, 1-eps_clip)。y 为 0/1 响应，
与 XGB 分类器的 _positive_proba 完全对齐。

Stage2 回归损失（tau_loss）
--------------------------------------------------------------------------------
    "mse"（默认）：F.mse_loss，与 XGB DR 同口径，作为基准。
    "huber"      ：F.huber_loss(delta=huber_delta)，当 |pred - φ| > delta 时
                   改用线性惩罚，降低 φ 尾部离群（被 pseudo_clip 截到 ±5 的样本）
                   对 τ 回归的支配作用。delta 默认 0.1（约 φ std 的 0.4 倍）；
                   调小更激进(接近 L1/中位数回归)，调大更保守(接近 MSE)。
    train / val 使用同一损失口径，保证 early stopping 的选择与训练目标一致。

cross-fitting
--------------------------------------------------------------------------------
    use_crossfit=True：K 折 OOF 构造 φ（与 dml2.py 默认行为一致），每折独立网络。
    use_crossfit=False（默认）：单份网络 in-sample 构造 φ，快但有自预测偏差；
                              留作开关，方便先看深度版能否跑通、再决定是否加折。

验证集按 treatment 分层抽样（延续 dragonnet.py 的做法），early stopping
只看各阶段自己的 val loss，不碰 test。

接口（与 dml2 / dragonnet 同构）
--------------------------------------------------------------------------------
    model = build_deep_dr("DeepDR", n_features, ...)
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
诊断属性: ate_, ate_se_, ate_ci95_, oof_propensity_, oof_mu1_, oof_mu0_,
          dr_pseudo_, tau_train_, mean_tau_train_, net_prop_auc_,
          fold_histories_, tau_history_, val_t_frac_, summary()

依赖: numpy, torch, scikit-learn(KFold, roc_auc_score)
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

try:
    from .tarnet import _resolve_device, _SharedRepresentation, _OutcomeHead
except ImportError:  # pragma: no cover
    from tarnet import _resolve_device, _SharedRepresentation, _OutcomeHead


# ==============================================================================
# 1. 工具：分层验证集切分
# ==============================================================================

def _stratified_split(t, val_fraction: float, seed: int, require: bool = True):
    """按 treatment 分层切 val，保持 val 的 T 占比 ≈ 整体；返回 numpy 索引。"""
    n = len(t)
    tv = np.asarray(t)
    if not require or val_fraction <= 0 or n <= 1000:
        idx = np.arange(n)
        return idx, idx[:0]
    rng = np.random.default_rng(seed)
    tr_parts, val_parts = [], []
    for tval in (0.0, 1.0):
        idx_t = np.flatnonzero(tv == tval)
        rng.shuffle(idx_t)
        n_val = int(round(len(idx_t) * val_fraction))
        n_val = min(max(n_val, 1 if len(idx_t) > 1 else 0), len(idx_t))
        val_parts.append(idx_t[:n_val])
        tr_parts.append(idx_t[n_val:])
    val_idx = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.int64)
    tr_idx = np.concatenate(tr_parts)
    rng.shuffle(val_idx)
    rng.shuffle(tr_idx)
    return tr_idx, val_idx


# ==============================================================================
# 2. Stage 1：nuisance 网络（共享表示 + μ1/μ0/e 三头）
# ==============================================================================

class _NuisanceNet:
    """
    共享表示 + 三头，输出概率尺度 μ1/μ0/e。

    loss = factual BCE(观测组) + beta * propensity BCE
    factual_balance=True 时 treatment 样本按 n_ctrl/n_treat 加权（只在 train split 上算）。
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
        epochs: int = 100,
        patience: int = 20,
        val_fraction: float = 0.1,
        grad_clip: float = 5.0,
        beta: float = 0.5,
        eps_clip: float = 0.01,
        factual_balance: bool = True,
        device=None,
        seed: int = 42,
        verbose: bool = True,
        tag: str = "",
    ):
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
        self.beta = float(beta)
        self.eps_clip = float(eps_clip)
        self.factual_balance = bool(factual_balance)
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.tag = tag
        self.device = torch.device(device if device is not None else _resolve_device(True))

        self.shared = None
        self.head1 = None
        self.head0 = None
        self.prop_head = None
        self.mean_ = None
        self.std_ = None
        self.history_: list[dict] = []
        self.w_treatment_ = None
        self.val_t_frac_ = None

    def _init_network(self):
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self.shared = _SharedRepresentation(
            self.n_features, self.representation_dim, self.n_layers, self.dropout
        ).to(self.device)
        self.head1 = _OutcomeHead(self.representation_dim, self.head_dim, self.dropout).to(self.device)
        self.head0 = _OutcomeHead(self.representation_dim, self.head_dim, self.dropout).to(self.device)
        self.prop_head = _OutcomeHead(self.representation_dim, self.head_dim, self.dropout).to(self.device)

    def _standardize_fit(self, X: np.ndarray):
        self.mean_ = torch.as_tensor(X.mean(axis=0), dtype=torch.float32, device=self.device)
        std = np.maximum(np.asarray(X.std(axis=0), dtype=np.float64), 1e-6)
        self.std_ = torch.as_tensor(std, dtype=torch.float32, device=self.device)

    def _to_tensor(self, X: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        return (x - self.mean_) / self.std_

    def _parameters(self):
        return (list(self.shared.parameters()) + list(self.head1.parameters())
                + list(self.head0.parameters()) + list(self.prop_head.parameters()))

    def _propensity(self, logp: torch.Tensor) -> torch.Tensor:
        return (torch.sigmoid(logp) + self.eps_clip) / (1.0 + 2.0 * self.eps_clip)

    def fit(self, X, y, t):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).ravel()
        t = np.asarray(t, dtype=np.float32).ravel()

        self._init_network()
        self._standardize_fit(X)
        x_all = self._to_tensor(X)
        y_all = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        t_all = torch.as_tensor(t, dtype=torch.float32, device=self.device)

        tr_idx_np, val_idx_np = _stratified_split(t, self.val_fraction, self.seed)
        tr_idx = torch.as_tensor(tr_idx_np, dtype=torch.long, device=self.device)
        val_idx = torch.as_tensor(val_idx_np, dtype=torch.long, device=self.device)
        self.val_t_frac_ = (float(t_all[val_idx].mean())
                            if val_idx.numel() > 0 else float(t_all.mean()))
        x_tr, y_tr, t_tr = x_all[tr_idx], y_all[tr_idx], t_all[tr_idx]

        if self.factual_balance:
            n_treat = float((t_tr == 1).sum())
            n_ctrl = float((t_tr == 0).sum())
            self.w_treatment_ = n_ctrl / max(n_treat, 1.0)
        else:
            self.w_treatment_ = 1.0

        opt = torch.optim.Adam(self._parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_loss, best_state, bad_epochs = float("inf"), None, 0
        self.history_ = []
        tag = f"[{self.tag}] " if self.tag else ""

        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            self.shared.train(); self.head1.train(); self.head0.train(); self.prop_head.train()
            perm = torch.randperm(x_tr.shape[0], device=self.device)
            bce_sum, prop_sum, n_batch = 0.0, 0.0, 0
            for start in range(0, x_tr.shape[0], self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb, yb, tb = x_tr[idx], y_tr[idx], t_tr[idx]
                z = self.shared(xb)
                q1, q0 = torch.sigmoid(self.head1(z)), torch.sigmoid(self.head0(z))
                logp = self.prop_head(z)

                factual = (F.binary_cross_entropy(q1, yb, reduction="none") * tb
                           + F.binary_cross_entropy(q0, yb, reduction="none") * (1.0 - tb))
                if self.factual_balance:
                    wb = tb * self.w_treatment_ + (1.0 - tb)
                    factual_loss = (factual * wb).sum() / wb.sum().clamp(min=1.0)
                else:
                    factual_loss = factual.mean()
                prop_loss = F.binary_cross_entropy_with_logits(logp, tb)

                loss = factual_loss + self.beta * prop_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._parameters(), self.grad_clip)
                opt.step()
                bce_sum += float(factual_loss.detach())
                prop_sum += float(prop_loss.detach())
                n_batch += 1

            if val_idx.numel() > 0:
                self.shared.eval(); self.head1.eval(); self.head0.eval(); self.prop_head.eval()
                with torch.no_grad():
                    zv = self.shared(x_all[val_idx])
                    p1v, p0v = torch.sigmoid(self.head1(zv)), torch.sigmoid(self.head0(zv))
                    yv, tv = y_all[val_idx], t_all[val_idx]
                    mse_v = (F.binary_cross_entropy(p1v, yv, reduction="none") * tv
                             + F.binary_cross_entropy(p0v, yv, reduction="none") * (1.0 - tv))
                    if self.factual_balance:
                        wv = tv * self.w_treatment_ + (1.0 - tv)
                        val_loss = float((mse_v * wv).sum() / wv.sum().clamp(min=1.0))
                    else:
                        val_loss = float(mse_v.mean())
            else:
                val_loss = bce_sum / max(1, n_batch)

            nb = max(1, n_batch)
            rec = dict(epoch=epoch, factual=bce_sum / nb, prop=prop_sum / nb, val=val_loss)
            self.history_.append(rec)
            if self.verbose:
                marker = " *" if val_loss < best_loss - 1e-6 else ""
                print(f"    {tag}epoch {epoch:3d}/{self.epochs} "
                      f"factual={rec['factual']:.5f} prop={rec['prop']:.5f} "
                      f"val={val_loss:.5f} | {time.perf_counter()-t0:4.1f}s{marker}", flush=True)

            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {
                    "shared": copy.deepcopy(self.shared.state_dict()),
                    "head1": copy.deepcopy(self.head1.state_dict()),
                    "head0": copy.deepcopy(self.head0.state_dict()),
                    "prop": copy.deepcopy(self.prop_head.state_dict()),
                }
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    if self.verbose:
                        print(f"    {tag}early stop at epoch {epoch} (best val={best_loss:.5f})", flush=True)
                    break

        if best_state is not None:
            self.shared.load_state_dict(best_state["shared"])
            self.head1.load_state_dict(best_state["head1"])
            self.head0.load_state_dict(best_state["head0"])
            self.prop_head.load_state_dict(best_state["prop"])
        return self

    def predict(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """分块返回 (μ1, μ0, e)，均为概率尺度 float64。"""
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        mu1 = np.empty(n, dtype=np.float64)
        mu0 = np.empty(n, dtype=np.float64)
        ee = np.empty(n, dtype=np.float64)
        chunk = 65536
        self.shared.eval(); self.head1.eval(); self.head0.eval(); self.prop_head.eval()
        with torch.no_grad():
            for start in range(0, n, chunk):
                z = self.shared(self._to_tensor(X[start:start + chunk]))
                mu1[start:start + chunk] = torch.sigmoid(self.head1(z)).cpu().numpy()
                mu0[start:start + chunk] = torch.sigmoid(self.head0(z)).cpu().numpy()
                ee[start:start + chunk] = self._propensity(self.prop_head(z)).cpu().numpy()
        return mu1, mu0, ee


# ==============================================================================
# 3. Stage 2：独立 τ 网络（对 φ 做 MSE 回归）
# ==============================================================================

class _TauNet:
    """独立 MLP（不与 nuisance 共享参数），输入 X 输出 raw τ，训练目标 MSE/Huber(τ, φ)。"""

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
        epochs: int = 100,
        patience: int = 20,
        val_fraction: float = 0.1,
        grad_clip: float = 5.0,
        loss_type: str = "mse",
        huber_delta: float = 0.1,
        device=None,
        seed: int = 42,
        verbose: bool = True,
    ):
        if loss_type not in ("mse", "huber"):
            raise ValueError("loss_type 必须是 'mse' 或 'huber'")
        if huber_delta <= 0:
            raise ValueError("huber_delta 必须 > 0")
        self.loss_type = str(loss_type)
        self.huber_delta = float(huber_delta)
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
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.device = torch.device(device if device is not None else _resolve_device(True))

        self.shared = None
        self.out = None
        self.mean_ = None
        self.std_ = None
        self.history_: list[dict] = []

    def _init_network(self):
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        self.shared = _SharedRepresentation(
            self.n_features, self.representation_dim, self.n_layers, self.dropout
        ).to(self.device)
        self.out = nn.Sequential(
            nn.Linear(self.representation_dim, self.head_dim),
            nn.LayerNorm(self.head_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.head_dim, 1),
        ).to(self.device)

    def _standardize_fit(self, X: np.ndarray):
        self.mean_ = torch.as_tensor(X.mean(axis=0), dtype=torch.float32, device=self.device)
        std = np.maximum(np.asarray(X.std(axis=0), dtype=np.float64), 1e-6)
        self.std_ = torch.as_tensor(std, dtype=torch.float32, device=self.device)

    def _to_tensor(self, X: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        return (x - self.mean_) / self.std_

    def _parameters(self):
        return list(self.shared.parameters()) + list(self.out.parameters())

    def _loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """按 loss_type 计算 τ 回归损失（train/val 同一口径，保证早停一致）。"""
        if self.loss_type == "huber":
            return F.huber_loss(pred, target, delta=self.huber_delta)
        return F.mse_loss(pred, target)

    def fit(self, X, phi):
        X = np.asarray(X, dtype=np.float32)
        phi = np.asarray(phi, dtype=np.float32).ravel()

        self._init_network()
        self._standardize_fit(X)
        x_all = self._to_tensor(X)
        phi_all = torch.as_tensor(phi, dtype=torch.float32, device=self.device)
        tr_idx_np, val_idx_np = _stratified_split(np.zeros(len(phi)), self.val_fraction, self.seed)
        tr_idx = torch.as_tensor(tr_idx_np, dtype=torch.long, device=self.device)
        val_idx = torch.as_tensor(val_idx_np, dtype=torch.long, device=self.device)
        x_tr, p_tr = x_all[tr_idx], phi_all[tr_idx]

        opt = torch.optim.Adam(self._parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_loss, best_state, bad_epochs = float("inf"), None, 0
        self.history_ = []

        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            self.shared.train(); self.out.train()
            perm = torch.randperm(x_tr.shape[0], device=self.device)
            loss_sum, n_batch = 0.0, 0
            for start in range(0, x_tr.shape[0], self.batch_size):
                idx = perm[start:start + self.batch_size]
                z = self.shared(x_tr[idx])
                pred = self.out(z).squeeze(-1)
                loss = self._loss(pred, p_tr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._parameters(), self.grad_clip)
                opt.step()
                loss_sum += float(loss.detach())
                n_batch += 1

            if val_idx.numel() > 0:
                self.shared.eval(); self.out.eval()
                with torch.no_grad():
                    zv = self.shared(x_all[val_idx])
                    val_loss = float(self._loss(self.out(zv).squeeze(-1), phi_all[val_idx]))
            else:
                val_loss = loss_sum / max(1, n_batch)

            rec = dict(epoch=epoch, train=loss_sum / max(1, n_batch), val=val_loss)
            self.history_.append(rec)
            if self.verbose:
                marker = " *" if val_loss < best_loss - 1e-6 else ""
                lname = self.loss_type if self.loss_type == "mse" else f"huber(d={self.huber_delta:g})"
                print(f"    [tau/{lname}] epoch {epoch:3d}/{self.epochs} "
                      f"train={rec['train']:.6f} val={val_loss:.6f} "
                      f"| {time.perf_counter()-t0:4.1f}s{marker}", flush=True)

            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {
                    "shared": copy.deepcopy(self.shared.state_dict()),
                    "out": copy.deepcopy(self.out.state_dict()),
                }
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    if self.verbose:
                        print(f"    [tau] early stop at epoch {epoch} (best val={best_loss:.6f})", flush=True)
                    break

        if best_state is not None:
            self.shared.load_state_dict(best_state["shared"])
            self.out.load_state_dict(best_state["out"])
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        out = np.empty(n, dtype=np.float64)
        chunk = 65536
        self.shared.eval(); self.out.eval()
        with torch.no_grad():
            for start in range(0, n, chunk):
                z = self.shared(self._to_tensor(X[start:start + chunk]))
                out[start:start + chunk] = self.out(z).squeeze(-1).cpu().numpy()
        return out


# ==============================================================================
# 4. DeepDRLearner：两阶段编排
# ==============================================================================

class DeepDRLearner:
    """
    深度 DR-Learner（两阶段正交化，概率尺度）。

    参数
        n_features / *dim / n_layers / dropout / lr / weight_decay / batch_size : 网络
        epochs / patience / val_fraction / grad_clip : 两阶段共用（τ 可用 tau_* 覆盖）
        beta          : Stage1 propensity loss 权重（默认 0.5，与 dragonnet 一致）
        eps_clip      : propensity 平滑区间（默认 0.01）
        factual_balance: Stage1 factual 组间加权（默认 True）
        clip_e        : φ 分母 e 的裁剪（默认 0.01，与 dml2 一致）
        pseudo_clip   : φ 的裁剪边界（默认 5.0，与 dml2 一致）
        loss_type     : Stage2 τ 回归损失 "mse"(默认) / "huber"
        huber_delta   : Huber 损失的 delta（默认 0.1，约 φ std 的 0.4 倍）
        use_crossfit  : 是否 K 折 OOF 构造 φ（默认 False；True 与 dml2 一致）
        n_folds       : 交叉拟合折数（默认 5）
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
        epochs: int = 100,
        patience: int = 20,
        val_fraction: float = 0.1,
        grad_clip: float = 5.0,
        beta: float = 0.5,
        eps_clip: float = 0.01,
        factual_balance: bool = True,
        clip_e: float = 0.01,
        pseudo_clip: float = 5.0,
        loss_type: str = "mse",
        huber_delta: float = 0.1,
        use_crossfit: bool = False,
        n_folds: int = 5,
        tau_epochs: int | None = None,
        tau_patience: int | None = None,
        use_gpu: bool = True,
        device=None,
        seed: int = 42,
        verbose: bool = True,
    ):
        if not (0.0 < clip_e < 0.5):
            raise ValueError("clip_e 必须在 (0, 0.5)")
        if not (0.0 < eps_clip < 0.5):
            raise ValueError("eps_clip 必须在 (0, 0.5)")
        if n_folds < 1:
            raise ValueError("n_folds 必须 >= 1")
        if loss_type not in ("mse", "huber"):
            raise ValueError("loss_type 必须是 'mse' 或 'huber'")
        if huber_delta <= 0:
            raise ValueError("huber_delta 必须 > 0")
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
        self.beta = float(beta)
        self.eps_clip = float(eps_clip)
        self.factual_balance = bool(factual_balance)
        self.clip_e = float(clip_e)
        self.pseudo_clip = float(pseudo_clip)
        self.loss_type = str(loss_type)
        self.huber_delta = float(huber_delta)
        self.use_crossfit = bool(use_crossfit)
        self.n_folds = int(n_folds)
        self.tau_epochs = int(tau_epochs) if tau_epochs is not None else self.epochs
        self.tau_patience = int(tau_patience) if tau_patience is not None else self.patience
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.device = torch.device(device if device is not None else _resolve_device(use_gpu))

        # fit 后填充
        self.tau_net_ = None
        self.ate_ = None
        self.ate_se_ = None
        self.ate_ci95_ = None
        self.oof_propensity_ = None
        self.oof_mu1_ = None
        self.oof_mu0_ = None
        self.dr_pseudo_ = None
        self.tau_train_ = None
        self.mean_tau_train_ = None
        self.net_prop_auc_ = None
        self.fold_histories_: list[list[dict]] = []
        self.tau_history_: list[dict] = []
        self.val_t_frac_ = None

    def _new_nuisance(self, seed_offset: int, tag: str) -> _NuisanceNet:
        return _NuisanceNet(
            self.n_features, representation_dim=self.representation_dim,
            head_dim=self.head_dim, n_layers=self.n_layers, dropout=self.dropout,
            lr=self.lr, weight_decay=self.weight_decay, batch_size=self.batch_size,
            epochs=self.epochs, patience=self.patience, val_fraction=self.val_fraction,
            grad_clip=self.grad_clip, beta=self.beta, eps_clip=self.eps_clip,
            factual_balance=self.factual_balance, device=self.device,
            seed=self.seed + seed_offset, verbose=self.verbose, tag=tag,
        )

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

        n = X.shape[0]
        mu1_oof = np.zeros(n, dtype=np.float64)
        mu0_oof = np.zeros(n, dtype=np.float64)
        e_oof = np.zeros(n, dtype=np.float64)
        self.fold_histories_ = []

        # ---------- Stage 1：nuisance ----------
        if self.use_crossfit and self.n_folds > 1:
            kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
            for fold, (tr, va) in enumerate(kf.split(X)):
                if self.verbose:
                    print(f"  [Stage1] fold {fold+1}/{self.n_folds} "
                          f"(train={len(tr)}, oof={len(va)})", flush=True)
                net = self._new_nuisance(100 + fold, f"f{fold+1}")
                net.fit(X[tr], y[tr], t[tr])
                m1, m0, e = net.predict(X[va])
                mu1_oof[va], mu0_oof[va], e_oof[va] = m1, m0, e
                self.fold_histories_.append(net.history_)
                self.val_t_frac_ = net.val_t_frac_
        else:
            if self.verbose:
                print(f"  [Stage1] single net (no cross-fitting, in-sample φ)", flush=True)
            net = self._new_nuisance(100, "full")
            net.fit(X, y, t)
            mu1_oof, mu0_oof, e_oof = net.predict(X)
            self.fold_histories_.append(net.history_)
            self.val_t_frac_ = net.val_t_frac_

        # ---------- 构造 AIPW φ（numpy 数组 → 天然 detach，与 Stage1 无梯度通路） ----------
        e_clipped = np.clip(e_oof, self.clip_e, 1.0 - self.clip_e)
        phi = ((mu1_oof - mu0_oof)
               + t * (y - mu1_oof) / e_clipped
               - (1.0 - t) * (y - mu0_oof) / (1.0 - e_clipped))
        phi = np.clip(phi, -self.pseudo_clip, self.pseudo_clip)

        self.ate_ = float(np.mean(phi))
        self.ate_se_ = float(np.std(phi, ddof=1) / np.sqrt(n))
        self.ate_ci95_ = (self.ate_ - 1.96 * self.ate_se_, self.ate_ + 1.96 * self.ate_se_)

        # ---------- Stage 2：独立 τ 网络对 φ 回归 ----------
        if self.verbose:
            lname = self.loss_type if self.loss_type == "mse" else f"huber(d={self.huber_delta:g})"
            print(f"  [Stage2] tau net: epochs={self.tau_epochs}, "
                  f"target=φ (clip=±{self.pseudo_clip}), loss={lname}", flush=True)
        self.tau_net_ = _TauNet(
            self.n_features, representation_dim=self.representation_dim,
            head_dim=self.head_dim, n_layers=self.n_layers, dropout=self.dropout,
            lr=self.lr, weight_decay=self.weight_decay, batch_size=self.batch_size,
            epochs=self.tau_epochs, patience=self.tau_patience,
            val_fraction=self.val_fraction, grad_clip=self.grad_clip,
            loss_type=self.loss_type, huber_delta=self.huber_delta,
            device=self.device, seed=self.seed + 400, verbose=self.verbose,
        )
        self.tau_net_.fit(X, phi)
        self.tau_history_ = self.tau_net_.history_

        self.oof_mu1_, self.oof_mu0_, self.oof_propensity_ = mu1_oof, mu0_oof, e_oof
        self.dr_pseudo_ = phi
        self.tau_train_ = self.predict_uplift(X)
        self.mean_tau_train_ = float(self.tau_train_.mean())
        net_prop = e_oof
        if np.unique(t).size > 1:
            self.net_prop_auc_ = float(roc_auc_score(t, net_prop))
        return self

    # -------------------------------------------------------------------------
    # predict / summary
    # -------------------------------------------------------------------------
    def predict_uplift(self, X) -> np.ndarray:
        if self.tau_net_ is None:
            raise RuntimeError("请先调用 fit")
        return np.clip(np.asarray(self.tau_net_.predict(X), dtype=np.float64), -1.0, 1.0)

    def summary(self) -> dict:
        if self.ate_ is None:
            raise RuntimeError("请先调用 fit")
        return dict(
            ate=self.ate_, ate_se=self.ate_se_,
            ci95_lo=self.ate_ci95_[0], ci95_hi=self.ate_ci95_[1],
            phi_min=float(self.dr_pseudo_.min()), phi_max=float(self.dr_pseudo_.max()),
            phi_std=float(self.dr_pseudo_.std()),
            net_prop_auc=self.net_prop_auc_,
            use_crossfit=self.use_crossfit, n_folds=self.n_folds,
        )


# ==============================================================================
# 5. 工厂 / 注册表
# ==============================================================================

DEEP_DR_MODELS = {
    "DeepDR": dict(use_crossfit=False),
    "DeepDR-CF": dict(use_crossfit=True),
}


def build_deep_dr(
    name: str,
    n_features: int,
    *,
    use_gpu: bool = True,
    seed: int = 42,
    verbose: bool = True,
    use_crossfit: bool | None = None,
    n_folds: int | None = None,
    beta: float | None = None,
    clip_e: float | None = None,
    pseudo_clip: float | None = None,
    loss_type: str | None = None,
    huber_delta: float | None = None,
    **net_kwargs,
) -> DeepDRLearner:
    """按名字构造深度 DR-Learner；name ∈ DEEP_DR_MODELS。"""
    if name not in DEEP_DR_MODELS:
        raise ValueError(f"未知模型: {name}，可选 {list(DEEP_DR_MODELS)}")
    cfg = dict(DEEP_DR_MODELS[name])
    cfg.update(net_kwargs)
    if use_crossfit is not None:
        cfg["use_crossfit"] = bool(use_crossfit)
    if n_folds is not None:
        cfg["n_folds"] = int(n_folds)
    if beta is not None:
        cfg["beta"] = float(beta)
    if clip_e is not None:
        cfg["clip_e"] = float(clip_e)
    if pseudo_clip is not None:
        cfg["pseudo_clip"] = float(pseudo_clip)
    if loss_type is not None:
        cfg["loss_type"] = str(loss_type)
    if huber_delta is not None:
        cfg["huber_delta"] = float(huber_delta)
    return DeepDRLearner(
        n_features=n_features, use_gpu=use_gpu, seed=seed,
        verbose=verbose, **cfg,
    )
