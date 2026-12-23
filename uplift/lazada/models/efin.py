# -*- coding: utf-8 -*-
"""
EFIN — Explicit Feature Interaction-aware Uplift Network for Online Marketing
================================================================================
论文: Dugang Liu, Xing Tang, Han Gao, Fuyuan Lyu, Xiuqiang He.
      "Explicit Feature Interaction-aware Uplift Network for Online Marketing",
      arXiv:2306.00315 (2023), Tencent.

标准实现（严格对齐论文 §4，二值 treatment t in {0,1} 即公共数据集口径）
--------------------------------------------------------------------------------
论文针对多值处理提出四个模块；在 CRITEO-UPLIFT / EC-LIFT 两个公共数据集上，
作者明确将 treatment 作为 binary feature 处理，故本实现为论文的二值特例：

1) Feature Encoder（Eq.3）
   每个非处理特征 x_j 编码为 e^x_j = W^x_j * x_j + b^x_j in R^r；
   处理特征显式编码为 e^t = W^t * t + b^t（二值下等价于 2 行 embedding）。
   e^x 形状 (B, d_x, r)，e^t 形状 (B, r)。

2) Self-interaction Module（Eq.4-7）
   以特征嵌入为 token：Q = K = V = e^x，
       e_bar = softmax(Q K^T / sqrt(r)) V                       (Eq.4-5)
       y0 = W_s * concat(e_bar) + b_s                           (Eq.6)
   处理信息被隔离，只用 control 样本监督：
       L_S = BCE(y0, y) on t=0                                  (Eq.7)

3) Treatment-aware Interaction Module（Eq.8-12）
   用处理表示引导，对每个非处理特征 j 计算敏感性权重：
       alpha_j = softmax_j( W_t0^T ReLU(W_t1 e^t + W_t2 e^x_j + b_t2) )  (Eq.8)
       e_xt = sum_j alpha_j e^x_j                                (Eq.9)
       tau  = W_t3 e_xt + b_t3                                   (Eq.10)
       y1   = y0 + tau                                           (Eq.11)
   用 treated 样本监督：
       L_T = BCE(y1, y) on t=1                                   (Eq.12)

4) Intervention Constraint Module（Eq.13-14）
   为缓解非随机干预下的分布差异，用 e_xt 预测组标签，但以「反转标签」训练：
       t_hat = W_c e_xt + b_c                                    (Eq.13)
       L_C   = BCE(t_hat, 1 - t)                                 (Eq.14)
   二值下反转标签即 1-t；它相当于对 e_xt 施加反向组分类压力，使 T/C 的 ITE
   表示更难区分，而非 MMD 或显式梯度反转层。

总损失（Eq.2）：
    L = L_S + L_T + constraint_weight * L_C + l2_reg * ||theta||^2
其中 L_S / L_T 按各自组内的样本数取均值，避免 3.5:1 的组比例失衡；
y0 / tau 为线性输出（logit 空间可加 uplift），二值响应配 BCEWithLogitsLoss，
与 EUEN 的 logit 空间显式 tau 同口径。

官方超参（论文 Table 2 仅给 Optuna 搜索网格，未公布分数据集选中值）
--------------------------------------------------------------------------------
    rank   in {32, 64, 128}                              默认 64
    bs     in {256, 512, 1024, 2048}                     默认 1024
    lr     in {1e-4, 1e-3, 1e-2, 1e-1}                   默认 1e-3
    lambda in {1e-5, 1e-4, 1e-3, 1e-2, 1e-1}             默认 1e-4
    AdamW, max 20 iterations / epochs, early stopping patience = 5, Optuna 按 QINI

可选消融开关（默认关闭，保持论文原式）
--------------------------------------------------------------------------------
    stop_grad_y0: treated 分支使用 y0.detach() + tau，截断 y0 的 treated 梯度
        （对齐 EUEN / M3TN 在 Lazada 上的经验；论文未使用）
    constraint_weight: L_C 的权重系数，0 表示移除干预约束模块做消融
    balance_l_c: L_C 按 T/C 类别数倒数加权（T/C 等贡献），缓解 3.5:1  imbalance
        下 control 主导 L_C；默认 False 保持论文原式（公开数据集组比例接近均衡）

推理分数：直接取 tau_1(x)（论文 §4.2.5 / Eq.10-11），须以 treated embedding
    e^t(t=1) 计算 treatment-aware attention；infer_t=0 仅作消融对照。

依赖: numpy, torch
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureEncoder(nn.Module):
    """论文 §4.2.1 Eq.3：逐特征线性编码 e^x_ij = W_j x_ij + b_j，处理特征显式编码。"""

    def __init__(self, n_features: int, rank: int) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.rank = int(rank)
        self.w_x = nn.Parameter(torch.empty(self.n_features, self.rank))
        self.b_x = nn.Parameter(torch.zeros(self.n_features, self.rank))
        # 二值 treatment: 0=control, 1=treated；等价于 W^t * t + b^t
        self.treat_emb = nn.Embedding(2, self.rank)
        nn.init.xavier_uniform_(self.w_x)
        nn.init.normal_(self.treat_emb.weight, std=0.05)

    def forward(self, x: torch.Tensor, t_long: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        # (B, d_x, 1) * (d_x, r) + (d_x, r) -> (B, d_x, r)
        e_x = x.unsqueeze(-1) * self.w_x.unsqueeze(0) + self.b_x.unsqueeze(0)
        e_t = self.treat_emb(t_long)                       # (B, r)
        return e_x, e_t


class SelfInteractionModule(nn.Module):
    """论文 §4.2.2 Eq.4-6：特征级 self-attention 建模自然响应 y(0)。"""

    def __init__(self, n_features: int, rank: int) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.rank = int(rank)
        self.out = nn.Linear(self.n_features * self.rank, 1)
        nn.init.zeros_(self.out.bias)

    def forward(self, e_x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Q=K=V=e_x, (B, d_x, r)
        attn = torch.softmax(
            torch.matmul(e_x, e_x.transpose(1, 2)) / (self.rank ** 0.5),
            dim=-1,
        )                                                  # (B, d_x, d_x)
        e_bar = torch.matmul(attn, e_x)                    # (B, d_x, r)
        y0 = self.out(e_bar.reshape(e_bar.size(0), -1)).squeeze(-1)
        return y0, attn


class TreatmentAwareInteractionModule(nn.Module):
    """论文 §4.2.3 Eq.8-10：处理特征引导的特征敏感性注意力，输出 tau。"""

    def __init__(self, rank: int, attn_hidden: int = 64) -> None:
        super().__init__()
        self.rank = int(rank)
        h = int(attn_hidden)
        self.score_t = nn.Linear(self.rank, h)
        self.score_x = nn.Linear(self.rank, h)
        self.score_out = nn.Linear(h, 1)
        self.tau_head = nn.Linear(self.rank, 1)
        nn.init.zeros_(self.tau_head.bias)

    def forward(self, e_x: torch.Tensor, e_t: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        # (B, 1, h) + (B, d_x, h) -> (B, d_x, h)
        h = self.score_t(e_t).unsqueeze(1) + self.score_x(e_x)
        logits = self.score_out(torch.relu(h)).squeeze(-1)       # (B, d_x)
        alpha = torch.softmax(logits, dim=-1)                     # (B, d_x)
        e_xt = (alpha.unsqueeze(-1) * e_x).sum(dim=1)            # (B, r)
        tau = self.tau_head(e_xt).squeeze(-1)                     # (B,)
        return tau, alpha


class InterventionConstraintModule(nn.Module):
    """论文 §4.2.4 Eq.13：从 e_xt 预测处理组标签（训练时用反转标签）。"""

    def __init__(self, rank: int) -> None:
        super().__init__()
        self.head = nn.Linear(int(rank), 1)

    def forward(self, e_xt: torch.Tensor) -> torch.Tensor:
        return self.head(e_xt).squeeze(-1)                        # (B,) logit


class EFINNet(nn.Module):
    """论文标准 EFIN：四模块 + logit 空间显式 tau 重参数化。"""

    def __init__(self, n_features: int, rank: int = 64,
                 attn_hidden: int = 64,
                 l2_reg: float = 1e-4,
                 constraint_weight: float = 1.0,
                 stop_grad_y0: bool = False,
                 balance_l_c: bool = False) -> None:
        super().__init__()
        if rank <= 0 or l2_reg < 0 or constraint_weight < 0:
            raise ValueError("rank 必须 > 0，l2_reg 与 constraint_weight 必须 >= 0")
        self.n_features = int(n_features)
        self.rank = int(rank)
        self.l2_reg = float(l2_reg)
        self.constraint_weight = float(constraint_weight)
        self.stop_grad_y0 = bool(stop_grad_y0)
        self.balance_l_c = bool(balance_l_c)

        self.encoder = FeatureEncoder(self.n_features, self.rank)
        self.self_inter = SelfInteractionModule(self.n_features, self.rank)
        self.treat_attn = TreatmentAwareInteractionModule(self.rank, attn_hidden)
        self.constraint = InterventionConstraintModule(self.rank)
        # 预缓存需要 L2 的参数（Linear/Embedding 权重 + FeatureEncoder.w_x，不含 bias）
        # 注意 encoder.w_x 名为 "w_x" 而非 "weight"，漏掉会让 83*rank 参数完全不受 l2_reg 约束
        self._l2_params = [p for name, p in self.named_parameters()
                           if name.endswith("weight") or name.endswith("w_x")]

    def l2_penalty(self) -> torch.Tensor:
        if self.l2_reg == 0.0:
            return torch.zeros((), device=self._l2_params[0].device,
                               dtype=self._l2_params[0].dtype)
        return self.l2_reg * sum((p ** 2).sum() for p in self._l2_params)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        t_long = t.reshape(-1).to(dtype=torch.long)
        e_x, e_t = self.encoder(x, t_long)
        y0, self_attn = self.self_inter(e_x)                     # (B,)
        tau, alpha = self.treat_attn(e_x, e_t)                   # (B,), (B, d_x)
        e_xt = (alpha.unsqueeze(-1) * e_x).sum(dim=1)            # (B, r)
        t_hat = self.constraint(e_xt)                            # (B,)
        y0_use = y0.detach() if self.stop_grad_y0 else y0
        y1 = y0_use + tau                                        # Eq.11
        return dict(
            y0=y0,
            tau=tau,
            y1=y1,
            t_hat=t_hat,
            alpha=alpha,
            self_attn_mean=self_attn.mean(dim=(1, 2)),
            e_xt=e_xt,
        )

    def compute_losses(self, out: Dict[str, torch.Tensor],
                       y: torch.Tensor, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        """论文 Eq.2：L = L_S + L_T + constraint_weight*L_C + lambda*||theta||^2。"""
        y2 = y.reshape(-1)
        t_long = t.reshape(-1).to(dtype=torch.long)
        ctrl = (t_long == 0)
        treat = (t_long == 1)

        l0 = F.binary_cross_entropy_with_logits(out["y0"], y2, reduction="none")
        l1 = F.binary_cross_entropy_with_logits(out["y1"], y2, reduction="none")
        l_s = l0[ctrl].mean() if ctrl.any() else l0.sum() * 0.0
        l_t = l1[treat].mean() if treat.any() else l1.sum() * 0.0
        # Eq.14：二值下反转标签 t_bar = 1 - t
        l_c_elem = F.binary_cross_entropy_with_logits(
            out["t_hat"], (1.0 - t_long).to(y2.dtype), reduction="none")
        l_c_ctrl = l_c_elem[ctrl].mean() if ctrl.any() else l_c_elem.sum() * 0.0
        l_c_treat = l_c_elem[treat].mean() if treat.any() else l_c_elem.sum() * 0.0
        if self.balance_l_c:
            # T/C 等贡献权重（PyTorch 带权 BCE 的 mean 除以 sum(weights)=2，
            # 故等价于 0.5*(mean_T + mean_C)，不被 77.8% 的 control 样本主导）
            n_t = treat.sum().clamp_min(1)
            n_c = ctrl.sum().clamp_min(1)
            w_c = torch.where(treat, 1.0 / n_t, 1.0 / n_c).to(y2.dtype)
            l_c = (w_c * l_c_elem).sum() / w_c.sum().clamp_min(1e-8)
        else:
            l_c = l_c_elem.mean()
        l2 = self.l2_penalty()
        total = l_s + l_t + self.constraint_weight * l_c + l2
        return dict(
            loss=total, l_s=l_s, l_t=l_t, l_c=l_c,
            l_c_ctrl=l_c_ctrl, l_c_treat=l_c_treat, l2=l2,
        )


class EfinModel:
    """EFIN 训练与预测封装（与 ChaunModel / M3TNModel 同接口风格）。"""

    def __init__(
        self,
        n_features: int,
        rank: int = 64,
        attn_hidden: int = 64,
        l2_reg: float = 1e-4,
        constraint_weight: float = 1.0,
        stop_grad_y0: bool = False,
        balance_l_c: bool = False,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        batch_size: int = 1024,
        n_epochs: int = 20,
        patience: int = 5,
        seed: int = 42,
        use_gpu: bool = True,
        verbose: bool = True,
        infer_t: int = 1,
        monitor: str = "qini",
        monitor_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], float]] = None,
    ) -> None:
        if monitor not in ("qini", "loss"):
            raise ValueError("monitor 仅支持 'qini' 或 'loss'")
        if monitor == "qini" and monitor_fn is None:
            raise ValueError("monitor='qini' 时必须提供 monitor_fn")

        self.seed = int(seed)
        self.device = torch.device(
            "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)

        self.net = EFINNet(
            n_features=n_features, rank=rank, attn_hidden=attn_hidden,
            l2_reg=l2_reg, constraint_weight=constraint_weight,
            stop_grad_y0=stop_grad_y0, balance_l_c=balance_l_c,
        ).to(self.device)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.n_epochs = int(n_epochs)
        self.patience = int(patience)
        self.verbose = bool(verbose)
        if int(infer_t) not in (0, 1):
            raise ValueError("infer_t 仅支持 0 或 1（二值 treatment）")
        self.infer_t = int(infer_t)
        self.monitor = monitor
        self.monitor_fn = monitor_fn
        # 论文用 AdamW；目标函数已有显式 lambda||theta||^2，故默认 wd=0 避免重复
        self.opt = torch.optim.AdamW(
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

    def _evaluate_split(self, x_all, y_all, t_all, perm
                        ) -> Tuple[Dict[str, float], np.ndarray]:
        self.net.eval()
        n = len(perm)
        acc = dict(loss=0.0, l_s=0.0, l_t=0.0, l_c=0.0,
                   l_c_ctrl=0.0, l_c_treat=0.0, l2=0.0)
        tau = np.empty(n, dtype=np.float32)
        with torch.no_grad():
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                out = self.net(x_all[idx], t_all[idx])
                ls = self.net.compute_losses(out, y_all[idx], t_all[idx])
                for k in acc:
                    acc[k] += float(ls[k]) * len(idx)
                tau[s:s + len(idx)] = out["tau"].cpu().numpy()
        return {k: v / max(n, 1) for k, v in acc.items()}, tau

    def fit(self, X, y, t,
            X_val=None, y_val=None, t_val=None) -> "EfinModel":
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
            acc = dict(loss=0.0, l_s=0.0, l_t=0.0, l_c=0.0,
                   l_c_ctrl=0.0, l_c_treat=0.0, l2=0.0)
            nb = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                self.opt.zero_grad(set_to_none=True)
                out = self.net(x_all[idx], t_all[idx])
                ls = self.net.compute_losses(out, y_all[idx], t_all[idx])
                ls["loss"].backward()
                self.opt.step()
                for k in acc:
                    acc[k] += float(ls[k].detach())
                nb += 1
            rec = dict(epoch=ep, **{k: v / max(nb, 1) for k, v in acc.items()})

            if has_val:
                val_stats, val_tau = self._evaluate_split(xv, yv, tv, val_perm)
                mon = (float(self.monitor_fn(y_val, val_tau, t_val))
                       if self.monitor == "qini" else -val_stats["loss"])
                rec["val_loss"] = val_stats["loss"]
                rec["val_qini"] = (mon if self.monitor == "qini" else float("nan"))
                rec["monitor"] = mon
                if mon > self.best_monitor_ + 1e-8:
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
                print(f"    epoch {ep:3d}/{self.n_epochs} "
                      f"loss={rec['loss']:.5f} "
                      f"Ls={rec['l_s']:.5f} Lt={rec['l_t']:.5f} "
                      f"Lc={rec['l_c']:.5f}(c/t={rec['l_c_ctrl']:.3f}/"
                      f"{rec['l_c_treat']:.3f}) l2={rec['l2']:.5f}{extra}")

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

    def _predict_arrays(self, X, chunk: int = 32768) -> Dict[str, np.ndarray]:
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        keys = ("y0", "tau", "y1", "t_hat_at_infer", "alpha_top", "alpha_entropy",
                "self_attn_mean")
        out = {k: np.empty(n, dtype=np.float32) for k in keys}
        self.net.eval()
        with torch.no_grad():
            for s in range(0, n, chunk):
                xb = self._tensor(X[s:s + chunk])
                # Eq.10/11：tau_1(x) 是 treated embedding e^t(1) 与 e^x 交互的结果，
                # 因此推理必须喂 t=1；喂 t=0 会取到从未被 L_T 直接监督的分支。
                tb = torch.full((len(xb),), float(self.infer_t),
                                dtype=torch.float32, device=self.device)
                o = self.net(xb, tb)
                alpha = o["alpha"]
                vals = dict(
                    y0=o["y0"], tau=o["tau"], y1=o["y1"],
                    t_hat_at_infer=torch.sigmoid(o["t_hat"]),
                    alpha_top=alpha.max(dim=-1).values,
                    alpha_entropy=-(alpha * (alpha.clamp_min(1e-8)).log()).sum(dim=-1),
                    self_attn_mean=o["self_attn_mean"],
                )
                for k in keys:
                    out[k][s:s + len(xb)] = vals[k].cpu().numpy()
        return out

    def predict_uplift(self, X) -> np.ndarray:
        """论文 §4.2.5：推理只用 treatment-aware interaction 的 tau(x)。"""
        return self._predict_arrays(X)["tau"].astype(np.float64)

    def predict_components(self, X) -> Dict[str, np.ndarray]:
        return {k: v.astype(np.float64) for k, v in self._predict_arrays(X).items()}
