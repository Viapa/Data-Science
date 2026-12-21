"""
cfrnet.py — 升级版 CFRNet (Counterfactual Regression, Shalit et al. 2017)
================================================================================
与纯净 TARNet 的关系
--------------------------------------------------------------------------------
CFRNet = TARNet 网络骨架 + **表示分布对齐惩罚**（imbalance penalty）。

    L = factual BCE  +  lambda * Discrepancy( phi(X)|T=1 , phi(X)|T=0 )

    TARNet (tarnet.py): 只有第一项 —— 共享表示但不主动纠正分布差异
    CFRNet (本文件)    : 加上第二项 —— 逼共享表示层抹掉 T/C 的分布差异

理论动机 (Shalit 2017)
--------------------------------------------------------------------------------
若 phi 让 T/C 两组表示分布接近，则在表示空间中做反事实外推的误差有上界：

    | E[Y(1)-Y(0) | phi] 的估计误差 |  <=  L_F  *  Disc(phi#T1, phi#T0) + ...

即表示分布差距越小，uplift 估计的泛化误差界越紧。注意这只是**上界**，
现实中 Disc 降下来不代表 CATE 排序一定变好——尤其当 overlap 缺失是数据
本身的属性时（Lazada e=0.94），对齐无法凭空造出对照样本。这正是要验证的。

三种 Discrepancy（可切换对比效果）
--------------------------------------------------------------------------------
1) CFR-MMD   : 多尺度 RBF-MMD^2。论文主力方法，匹配表示的高阶矩。
                 MMD^2 = mean K(z1,z1)+mean K(z2,z2)-2 mean K(z1,z2),
                 K = sum_s exp(-||z-z'||^2 / 2s^2)

2) CFR-CORAL : CORAL (CORrelation ALignment, Sun et al. 2016)。对齐二阶统计量
                 (协方差矩阵)，比 MMD 便宜、无需选核带宽，domain adaptation 经典：
                 L_CORAL = 1/(4d^2) ||C1 - C0||_F^2,  C = (z-mean)(z-mean)^T/(n-1)

3) CFR-WASS  : Sliced Wasserstein-1。随机方向 u 上投影后排序，1D Wasserstein
                 等于排序值逐位差均值；对多个方向取平均：
                 SW = E_u [ (1/m) sum_k |sort(z1@u)_k - sort(z0@u)_k| ]
                 比 WGAN critic 稳定得多（无对抗训练、无需 1-Lipschitz 约束）。

三者都无对抗训练、无 critic，工程上稳定易跑。 registry 里三个变体分开，
方便分开跑、分开看哪一种对齐在 Lazada 上真正有效。

接口
--------------------------------------------------------------------------------
    model = build_cfrnet_model("CFR-MMD", n_features, ...)
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
诊断属性: history_(每轮 train_loss/bce/penalty/val_loss), tau_train_,
          mean_tau_train_, z_train_, discrepancy_(最终对齐值)

依赖: numpy, torch；网络骨架复用 tarnet.py
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .tarnet import TARNet, _resolve_device, _SharedRepresentation, _OutcomeHead
except ImportError:  # pragma: no cover
    from tarnet import TARNet, _resolve_device, _SharedRepresentation, _OutcomeHead


# ==============================================================================
# 1. 三种 Discrepancy 实现
# ==============================================================================

def mmd_rbf(z1: torch.Tensor, z2: torch.Tensor, sigmas) -> torch.Tensor:
    """多尺度 RBF-MMD^2。F.relu 截断浮点误差造成的负距离。"""
    x = torch.cat((z1, z2), dim=0)
    sq = (x * x).sum(dim=1, keepdim=True)
    dist2 = F.relu(sq + sq.t() - 2.0 * torch.matmul(x, x.t()))
    k = None
    for s in sigmas:
        ks = torch.exp(-dist2 / (2.0 * float(s) ** 2))
        k = ks if k is None else k + ks
    n1 = z1.shape[0]
    return k[:n1, :n1].mean() + k[n1:, n1:].mean() - 2.0 * k[:n1, n1:].mean()


def coral_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    """CORAL：对齐协方差矩阵（二阶统计量）。"""
    d = z1.shape[1]
    z1c, z2c = z1 - z1.mean(0, keepdim=True), z2 - z2.mean(0, keepdim=True)
    c1 = z1c.t() @ z1c / max(1, z1.shape[0] - 1)
    c2 = z2c.t() @ z2c / max(1, z2.shape[0] - 1)
    return ((c1 - c2) ** 2).sum() / (4.0 * d * d)


def sliced_wasserstein(z1: torch.Tensor, z2: torch.Tensor,
                       n_proj: int = 32, seed: int = 0) -> torch.Tensor:
    """Sliced Wasserstein-1：随机投影后排序，逐位差的均值。"""
    d = z1.shape[1]
    g = torch.Generator(device=z1.device).manual_seed(seed)
    u = torch.randn(d, n_proj, device=z1.device, generator=g)
    u = u / u.norm(dim=0, keepdim=True).clamp(min=1e-8)
    p1 = z1 @ u  # (n1, n_proj)
    p2 = z2 @ u  # (n0, n_proj)
    p1s, p2s = torch.sort(p1, dim=0).values, torch.sort(p2, dim=0).values
    m = min(p1s.shape[0], p2s.shape[0])
    return (p1s[:m] - p2s[:m]).abs().mean()


def discrepancy(z1: torch.Tensor, z2: torch.Tensor, kind: str, *,
                sigmas=(0.5, 1.0, 2.0, 5.0), n_proj: int = 32,
                seed: int = 0) -> torch.Tensor:
    """统一入口，按 kind 选惩罚。"""
    if kind == "mmd":
        return mmd_rbf(z1, z2, sigmas)
    if kind == "coral":
        return coral_loss(z1, z2)
    if kind == "wass":
        return sliced_wasserstein(z1, z2, n_proj=n_proj, seed=seed)
    raise ValueError(f"未知 discrepancy: {kind}，可选 mmd/coral/wass")


# ==============================================================================
# 2. CFRNet
# ==============================================================================

class CFRNet(TARNet):
    """
    CFRNet：TARNet + 表示分布对齐惩罚。继承 TARNet 的网络骨架与预测逻辑，
    只重写 fit（加入 penalty 项）。

    新增参数
        penalty       : 'mmd' / 'coral' / 'wass'
        lambda_balance: 对齐惩罚系数，默认 1.0
        mmd_sigmas    : MMD 核带宽（仅 mmd 用）
        n_proj        : sliced Wasserstein 投影数（仅 wass 用）
        max_samples   : 每 batch 参与对齐计算的两组最大样本数（控核矩阵/排序开销）
    """

    def __init__(self, n_features: int, *, penalty: str = "mmd",
                 lambda_balance: float = 1.0,
                 mmd_sigmas=(0.5, 1.0, 2.0, 5.0), n_proj: int = 32,
                 max_samples: int = 512, **tarnet_kwargs):
        if penalty not in ("mmd", "coral", "wass"):
            raise ValueError("penalty 必须为 'mmd'/'coral'/'wass'")
        if lambda_balance < 0:
            raise ValueError("lambda_balance 必须 >= 0")
        super().__init__(n_features, **tarnet_kwargs)
        self.penalty = penalty
        self.lambda_balance = float(lambda_balance)
        self.mmd_sigmas = tuple(float(s) for s in mmd_sigmas)
        self.n_proj = int(n_proj)
        self.max_samples = int(max_samples)
        self.discrepancy_ = None

    def _disc(self, z1, z2, epoch: int = 0):
        return discrepancy(
            z1, z2, self.penalty, sigmas=self.mmd_sigmas,
            n_proj=self.n_proj, seed=epoch,  # 每轮换随机投影方向，避免过拟合固定方向
        )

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
            bce_sum, disc_sum, n_batch = 0.0, 0.0, 0
            for start in range(0, x_tr.shape[0], self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb, yb, tb = x_tr[idx], y_tr[idx], t_tr[idx]
                z = self.shared(xb)
                log1, log0 = self.head1(z), self.head0(z)
                bce = (F.binary_cross_entropy_with_logits(log1, yb, reduction="none") * tb
                       + F.binary_cross_entropy_with_logits(log0, yb, reduction="none") * (1.0 - tb))
                bce_loss = bce.mean()

                # 表示分布对齐惩罚
                disc_loss = torch.zeros((), device=self.device)
                if self.lambda_balance > 0:
                    zt, zc = z[tb == 1], z[tb == 0]
                    m = min(zt.shape[0], zc.shape[0], self.max_samples)
                    if m > 8:
                        zt_s = zt[torch.randperm(zt.shape[0], device=self.device)[:m]]
                        zc_s = zc[torch.randperm(zc.shape[0], device=self.device)[:m]]
                        disc_loss = self._disc(zt_s, zc_s, epoch)

                loss = bce_loss + self.lambda_balance * disc_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._parameters(), self.grad_clip)
                opt.step()
                bce_sum += float(bce_loss.detach())
                disc_sum += float(disc_loss.detach())
                n_batch += 1

            # 验证只看 val factual loss（与纯净 TARNet 口径一致，便于公平 early stop）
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
                val_loss = bce_sum / max(1, n_batch)

            rec = dict(epoch=epoch, train_loss=(bce_sum + self.lambda_balance * disc_sum) / max(1, n_batch),
                       bce=bce_sum / max(1, n_batch), penalty=disc_sum / max(1, n_batch),
                       val_loss=val_loss)
            self.history_.append(rec)
            if self.verbose:
                elapsed = time.perf_counter() - epoch_t0
                marker = " *" if val_loss < best_loss - 1e-6 else ""
                print(f"    epoch {epoch:3d}/{self.epochs} "
                      f"bce={rec['bce']:.5f} penalty={rec['penalty']:.5f} "
                      f"val={val_loss:.5f} | {elapsed:5.1f}s{marker}", flush=True)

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
        self.shared.eval()
        with torch.no_grad():
            self.z_train_ = self.shared(self._to_tensor(X)).cpu().numpy()
            # 最终表示空间的对齐值（全量抽样子集，统一口径便于跨变体对比）
            rng = np.random.default_rng(0)
            it, ic = np.flatnonzero(t == 1), np.flatnonzero(t == 0)
            m = min(len(it), len(ic), 4000)
            sub = np.concatenate([rng.choice(it, m, replace=False), rng.choice(ic, m, replace=False)])
            zs = self.shared(self._to_tensor(X[sub]))
            self.discrepancy_ = float(
                discrepancy(zs[:m], zs[m:], "mmd", sigmas=(0.5, 1.0, 2.0, 5.0))
            )  # 统一用 MMD 度量，跨 penalty 可比
        return self


# ==============================================================================
# 3. 工厂 / 注册表
# ==============================================================================

CFRNET_MODELS = {
    "CFR-MMD": dict(penalty="mmd", lambda_balance=1.0),
    "CFR-CORAL": dict(penalty="coral", lambda_balance=1.0),
    "CFR-WASS": dict(penalty="wass", lambda_balance=1.0),
}


def build_cfrnet_model(name: str, n_features: int, *, use_gpu: bool = True,
                       seed: int = 42, verbose: bool = True,
                       lambda_balance: float | None = None,
                       **net_kwargs) -> CFRNet:
    """
    按名字构造 CFRNet。name ∈ CFRNET_MODELS。
    lambda_balance 显式传入时覆盖注册表默认值（供网格搜索）。
    """
    if name not in CFRNET_MODELS:
        raise ValueError(f"未知模型: {name}，可选 {list(CFRNET_MODELS)}")
    cfg = dict(CFRNET_MODELS[name])
    cfg.update(net_kwargs)
    if lambda_balance is not None:
        cfg["lambda_balance"] = float(lambda_balance)
    return CFRNet(n_features=n_features, use_gpu=use_gpu, seed=seed,
                  verbose=verbose, **cfg)
