"""
tarnet.py — 纯净 TARNet (Shalit et al. 2017)
================================================================================
严格定义
--------
TARNet (Treatment-Agnostic Representation Network) 只有三件事：
    1. 共享表示 phi(X)  ——  两组样本共用同一个特征提取器
    2. 两个响应 head   ——  mu1(z)=P(Y=1|X,T=1), mu0(z)=P(Y=1|X,T=0)
    3. factual BCE      ——  只对实际观测到的那一组算损失

    L = 1/n SUM_i [ T_i * BCE(h1(z_i), y_i) + (1-T_i) * BCE(h0(z_i), y_i) ]
    tau_hat(x) = sigmoid(h1(phi(x))) - sigmoid(h0(phi(x)))

**本文件不含任何 imbalance penalty（MMD / Wasserstein / CORAL 一概没有）。**
带分布对齐的升级版在独立的 cfrnet.py，方便分开跑、分开看效果。

为什么共享表示有用（即使没有对齐项）
--------------------------------------------------------------------------------
T-Learner 两个模型完全独立，各自只看自己那组样本；TARNet 逼两组共用 phi，
相当于一种软参数共享——在样本少的一组上能借到另一组的表示层统计，
降低过拟合。但它不主动纠正 T/C 的特征分布差异，这是 CFR 的工作。

网络结构
--------------------------------------------------------------------------------
    X -> phi(X): MLP + LayerNorm + ReLU + Dropout  (多层)
          |-> h1(z) -> logit p1
          +-> h0(z) -> logit p0

LayerNorm 而非 BatchNorm：tabular + 极不平衡标签(响应率 2-5%)下，
BatchNorm 的 mini-batch 统计量噪声大、train/test 行为不一致。

接口（与 meta_learners / dml / dml2 同构）
--------------------------------------------------------------------------------
    model = build_tarnet_model("TARNet", n_features, ...)
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
诊断属性: history_(每轮 factual loss), tau_train_, mean_tau_train_,
          z_train_(train 表示, 供外部算 MMD/CORAL 对照), n_features_in_, device

依赖: numpy, torch
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. 工具（cfrnet.py 会复用这三个）
# ==============================================================================

def _resolve_device(prefer_gpu: bool = True):
    """有 CUDA 且 prefer_gpu=True 时用 GPU，否则 CPU。"""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class _SharedRepresentation(nn.Module):
    """共享表示层 phi(X)：MLP + LayerNorm + ReLU + Dropout。"""

    def __init__(self, n_features: int, representation_dim: int,
                 n_layers: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = n_features
        for _ in range(max(1, n_layers)):
            layers += [
                nn.Linear(in_dim, representation_dim),
                nn.LayerNorm(representation_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = representation_dim
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _OutcomeHead(nn.Module):
    """响应 head: z -> logit。输出 logit 供 BCEWithLogitsLoss 数值稳定训练。"""

    def __init__(self, representation_dim: int, head_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(representation_dim, head_dim),
            nn.LayerNorm(head_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_dim, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


# ==============================================================================
# 2. TARNet（纯净版，无对齐项）
# ==============================================================================

class TARNet:
    """
    纯净 TARNet：共享表示 + 双 head + factual BCE，无任何分布对齐惩罚。

    参数
        n_features        : 输入特征维度（Lazada=83）
        representation_dim: 共享表示维度，默认 200
        head_dim          : 两个 head 的隐层维度，默认 200
        n_layers          : 共享表示层数，默认 2
        dropout           : 默认 0.1
        lr / weight_decay : Adam 参数，默认 3e-4 / 1e-4
        batch_size        : 默认 4096
        epochs            : 最大训练轮数，默认 30
        patience          : early stopping 耐心（监控 val factual loss）
        val_fraction      : 从 train 内部切出的验证比例，默认 0.1（绝不碰 test）
        grad_clip         : 梯度裁剪阈值，默认 5.0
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
        epochs: int = 30,
        patience: int = 5,
        val_fraction: float = 0.1,
        grad_clip: float = 5.0,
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
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.device = torch.device(device if device is not None else _resolve_device(use_gpu))

        self.shared = None
        self.head1 = None
        self.head0 = None
        self.mean_ = None
        self.std_ = None
        self.history_: list[dict] = []
        self.tau_train_ = None
        self.mean_tau_train_ = None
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
                + list(self.head0.parameters()))

    # -------------------------------------------------------------------------
    # fit —— 只有 factual BCE，无任何对齐项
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

        # train/val 切分（只在 train 内部切，绝不碰 test）
        if self.val_fraction > 0 and n > 1000:
            perm_np = np.random.default_rng(self.seed).permutation(n)
            n_val = int(n * self.val_fraction)
            val_idx = torch.as_tensor(perm_np[:n_val], dtype=torch.long, device=self.device)
            tr_idx = torch.as_tensor(perm_np[n_val:], dtype=torch.long, device=self.device)
        else:
            all_idx = torch.arange(n, device=self.device)
            tr_idx, val_idx = all_idx, all_idx[:0]
        x_tr, y_tr, t_tr = x_all[tr_idx], y_all[tr_idx], t_all[tr_idx]

        opt = torch.optim.Adam(self._parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_loss, best_state, bad_epochs = float("inf"), None, 0
        self.history_ = []

        for epoch in range(1, self.epochs + 1):
            epoch_t0 = time.perf_counter()
            self.shared.train(); self.head1.train(); self.head0.train()
            perm = torch.randperm(x_tr.shape[0], device=self.device)
            loss_sum, n_batch = 0.0, 0
            for start in range(0, x_tr.shape[0], self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb, yb, tb = x_tr[idx], y_tr[idx], t_tr[idx]
                z = self.shared(xb)
                log1, log0 = self.head1(z), self.head0(z)
                bce = (F.binary_cross_entropy_with_logits(log1, yb, reduction="none") * tb
                       + F.binary_cross_entropy_with_logits(log0, yb, reduction="none") * (1.0 - tb))
                loss = bce.mean()  # 纯净 TARNet：仅此一项

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._parameters(), self.grad_clip)
                opt.step()
                loss_sum += float(loss.detach()); n_batch += 1

            # 验证（只看 val factual loss）
            if val_idx.numel() > 0:
                self.shared.eval(); self.head1.eval(); self.head0.eval()
                with torch.no_grad():
                    zv = self.shared(x_all[val_idx])
                    l1v, l0v = self.head1(zv), self.head0(zv)
                    yv, tv = y_all[val_idx], t_all[val_idx]
                    bce_v = (F.binary_cross_entropy_with_logits(l1v, yv, reduction="none") * tv
                             + F.binary_cross_entropy_with_logits(l0v, yv, reduction="none") * (1.0 - tv))
                    val_loss = float(bce_v.mean())
            else:
                val_loss = loss_sum / max(1, n_batch)

            rec = dict(epoch=epoch, train_loss=loss_sum / max(1, n_batch), val_loss=val_loss)
            self.history_.append(rec)
            if self.verbose:
                elapsed = time.perf_counter() - epoch_t0
                marker = " *" if val_loss < best_loss - 1e-6 else ""
                print(f"    epoch {epoch:3d}/{self.epochs} "
                      f"train={rec['train_loss']:.5f} val={val_loss:.5f} "
                      f"| {elapsed:5.1f}s{marker}", flush=True)

            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {
                    "shared": copy.deepcopy(self.shared.state_dict()),
                    "head1": copy.deepcopy(self.head1.state_dict()),
                    "head0": copy.deepcopy(self.head0.state_dict()),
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

        self.tau_train_ = self.predict_uplift(X)
        self.mean_tau_train_ = float(self.tau_train_.mean())
        # train 表示（供 run 脚本算 MMD/CORAL 对照，不参与训练）
        self.shared.eval()
        with torch.no_grad():
            self.z_train_ = self.shared(self._to_tensor(X)).cpu().numpy()
        return self

    # -------------------------------------------------------------------------
    # predict
    # -------------------------------------------------------------------------
    def predict_uplift(self, X) -> np.ndarray:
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


# ==============================================================================
# 3. 工厂 / 注册表
# ==============================================================================

TARNET_MODELS = {"TARNet": dict()}


def build_tarnet_model(name: str, n_features: int, *, use_gpu: bool = True,
                       seed: int = 42, verbose: bool = True, **net_kwargs) -> TARNet:
    """按名字构造纯净 TARNet。name 目前仅 'TARNet'（对齐项请见 cfrnet.py）。"""
    if name not in TARNET_MODELS:
        raise ValueError(f"未知模型: {name}，可选 {list(TARNET_MODELS)}；"
                         f"带对齐的变体在 cfrnet.py")
    return TARNet(n_features=n_features, use_gpu=use_gpu, seed=seed,
                  verbose=verbose, **dict(TARNET_MODELS[name]), **net_kwargs)
