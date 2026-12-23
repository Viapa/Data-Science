# -*- coding: utf-8 -*-
"""
ptonet.py — PTONet 标准版（ICML 2025, "Rethinking Causal Ranking"）
================================================================================
官方实现逐字对齐
----------------
    repo : https://github.com/euzmin/PUC
    - models/PTONet.py        : 网络结构 + criterion + predict
    - utils.py                : principled_uplift_auc_score (PUC AUUQC)
    - models/earlystop.py     : patience=10, min_delta=0
    - main_synthetic_ptonet.py: alpha=0.5, beta=10, epochs=50,
                                train_bs=512, valid_metric='pu'
                                (最终网格选中 h_dim=16, num_layers=5, lr=1e-1)

核心思想（ranking 纯净做法）
--------------------------------------------------------------------------------
    PUC（Principled Uplift Curve）把四格按 persuadable / sleeping-dog 赋权：
        g(t, y) = I(y == t)
        (1,1) TP 与 (0,0) CN -> g=1，应排在前面；
        (1,0) TN 与 (0,1) CP -> g=0，应排在后面。
    代理标签 g 的 PUL 损失：
        L_PUL = BCE( sigmoid(tau_hat), g )
    官方代码中该函数名为 pu_pairwise_loss，但实现是 pointwise BCE，不构造样本对。
    总损失（官方 criterion）：
        L = (BCE(y_hat, y) + BCE(t_recon, t) + BCE(e_hat, t))
            + alpha * BCE(sigmoid(y_out + eps*h), y)
            + beta  * BCE(sigmoid(tau_hat), g)
    其中 targeted regularization 的扰动项：
        e_hat_c = (e_hat + 0.01) / 1.02
        h = t / e_hat_c - (1 - t) / (1 - e_hat_c)
        eps = Linear(1, 1)(ones)   # 可学习的标量扰动系数，xavier_normal 初始化
    tau_hat = y_hat(t=1) - y_hat(t=0)，与 factual 前向在同一个 batch 内拼接计算
    （tri_x = [x, x, x]，tri_t = [t_factual, 0, 1]）。

与本项目 benchmark 的口径
--------------------------------------------------------------------------------
    - 输入为统一预处理后的 X(83维, z-score)、y、t；train 内部按 (t,y) 分层划 val
    - 早停监控默认 'pu'（官方 valid_metric），可选 'qini' 作对照
    - test 为 RCT，只评估不训练；输出 tau = y1 - y0 进入统一指标

注意（官方代码原样保留，非本实现笔误）
--------------------------------------------------------------------------------
    官方 PTONet.__init__ 中 x_net 的循环为
        range(num_layers - len(layer_cfg) - 1)
    当 num_layers=5（官方网格唯一使用值）时循环 0 次，x_net 实际为
        Linear(input_dim, h_dim) -> Linear(h_dim, h_dim) -> ELU
    两个 Linear 之间没有激活。此处逐字保留，不做"修正"，以保证与官方一致。
"""

from __future__ import annotations

import copy
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def setup_seed(seed: int) -> None:
    """与官方 utils.setup_seed 一致。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def principled_uplift_auc_score(y_true: np.ndarray, uplift: np.ndarray,
                                treatment: np.ndarray) -> float:
    """
    PUC AUUQC（官方 utils.principled_uplift_auc_score 的等价实现，不依赖 sklift）。

    曲线值：
        C(k) = sum_{i<=k} [ I(y=1,t=1) + I(y=0,t=0) - I(y=1,t=0) - I(y=0,t=1) ]
             = sum_{i<=k} (2 * I(y_i == t_i) - 1)
    完美曲线：把 g=1 的样本全排在前面，g=0 的排在后面，再代入同一公式。
    得分 = (AUC_actual - AUC_random) / (AUC_perfect - AUC_random)。
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    uplift = np.asarray(uplift, dtype=np.float64)
    treatment = np.asarray(treatment, dtype=np.int64)
    order = np.argsort(uplift, kind="mergesort")[::-1]
    y_s, t_s = y_true[order], treatment[order]
    g_s = (y_s == t_s).astype(np.float64)
    y_actual = np.cumsum(2.0 * g_s - 1.0)

    g_perfect = (y_true == treatment).astype(np.float64)
    order_p = np.argsort(g_perfect, kind="mergesort")[::-1]
    y_perfect = np.cumsum(2.0 * g_perfect[order_p] - 1.0)

    n = len(y_true)
    x = np.arange(1, n + 1, dtype=np.float64)
    x_b = np.array([0.0, float(n)])
    y_b = np.array([0.0, float(y_perfect[-1])])
    auc_base = float(np.trapz(y_b, x_b))
    auc_perfect = float(np.trapz(y_perfect, x)) - auc_base
    auc_actual = float(np.trapz(y_actual, x)) - auc_base
    if abs(auc_perfect) < 1e-12:
        return float("nan")
    return auc_actual / auc_perfect


class PTONet(nn.Module):
    """官方 models/PTONet.py 的标准实现。"""

    def __init__(self, input_dim: int, h_dim: int, num_layers: int) -> None:
        super().__init__()
        self.layer_cfg = [h_dim, h_dim // 2, h_dim // 2, h_dim // 4]

        # 官方逐字结构（见模块文档说明）
        x_net: list[nn.Module] = [nn.Linear(input_dim, self.layer_cfg[0])]
        for _ in range(num_layers - len(self.layer_cfg) - 1):
            x_net.append(nn.ELU())
        x_net.append(nn.Linear(h_dim, h_dim))
        x_net.append(nn.ELU())
        self.x_net = nn.Sequential(*x_net)

        self.h_net = nn.Sequential(
            nn.Linear(self.layer_cfg[0] + 1, self.layer_cfg[1]),
            nn.ELU(),
            nn.Linear(self.layer_cfg[1], self.layer_cfg[2]),
            nn.ELU(),
        )
        self.ht_net = nn.Sequential(
            nn.Linear(self.layer_cfg[2], self.layer_cfg[3]),
            nn.ELU(),
            nn.Linear(self.layer_cfg[3], 1),
        )
        self.hy_net = nn.Sequential(
            nn.Linear(self.layer_cfg[2], self.layer_cfg[3]),
            nn.ELU(),
            nn.Linear(self.layer_cfg[3], 1),
        )
        self.e_net = nn.Sequential(
            nn.Linear(self.layer_cfg[0], self.layer_cfg[3]),
            nn.ELU(),
            nn.Linear(self.layer_cfg[3], 1),
        )

        self.hy_bce = nn.BCELoss()
        self.ht_bce = nn.BCELoss()
        self.e_bce = nn.BCELoss()
        self.tr_bce = nn.BCELoss()
        self.pu_bce = nn.BCELoss()
        self.epsilon = nn.Linear(in_features=1, out_features=1)
        nn.init.xavier_normal_(self.epsilon.weight)

    def forward(self, x: torch.Tensor, t: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                           torch.Tensor, torch.Tensor]:
        x_rep = self.x_net(x)
        e_hat = self.e_net(x_rep)
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        xt_rep = torch.cat([x_rep, t], dim=1)
        h_rep = self.h_net(xt_rep)
        t_recon = torch.sigmoid(self.ht_net(h_rep))
        y_out = self.hy_net(h_rep)
        e_hat = torch.sigmoid(e_hat)
        y_hat = torch.sigmoid(y_out)
        eps = self.epsilon(torch.ones_like(e_hat)[:, :1])
        return y_hat, t_recon, e_hat, eps, y_out

    @staticmethod
    def ra_ips_weights(w_tilde: torch.Tensor, losses: torch.Tensor,
                       gamma: float, lam: float, sign: str = "paper",
                       n_bisect: int = 28) -> torch.Tensor:
        """
        与 CHAUN 论文 §4.2 Eq.12-13 一致的 RA-IPS KKT 权重求解。

        此处 losses 传入 PUL 的逐样本损失 pul_elem.detach()（而非 factual 损失），
        使对抗权重直接对准 PUL 目标；gamma=1 或 sign='paper' 时退化为上界放大
        w_hat = 1 + (w_tilde - 1) * gamma。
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
            return torch.where(losses > c, d_high, d_low).mean()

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

    def criterion(self, y_hat: torch.Tensor, t_recon: torch.Tensor,
                  e_hat: torch.Tensor, eps: torch.Tensor, y_out: torch.Tensor,
                  tau_hat: torch.Tensor, y: torch.Tensor, t: torch.Tensor,
                  alpha: float, beta: float, w: float = 1.0,
                  *,
                  pul_weight_mode: str = "none",
                  w_clip: float = 10.0,
                  p_eps: float = 1e-6,
                  ra_ips_gamma: float = 1.2,
                  ra_ips_lambda: float = 1.0,
                  ra_ips_sign: str = "paper",
                  ra_ips_bisect: int = 28,
                  ) -> Dict[str, torch.Tensor]:
        """criterion；pul_weight_mode='none' 时与官方完全一致。

        pul_weight_mode='ips' / 'ra-ips' 时对 PUL 逐样本损失加权去偏：
            w_tilde = t/p + (1-t)/(1-p),  p = e_hat.detach()
        理论上 E_obs[w_tilde * g | x] = 1 + tau(x)，使加权 PUL 的群体最优
        sigma(f*) = (1 + tau(x))/2 与 RCT 下一致（排序与 tau 单调等价）。
        e_hat 全 detach，避免权重与倾向网络形成自指梯度环。
        权重在 batch 内均值归一为 1，保持 beta=10 的相对尺度与官方可比。
        """
        if pul_weight_mode not in ("none", "ips", "ra-ips"):
            raise ValueError("pul_weight_mode 仅支持 'none' / 'ips' / 'ra-ips'")
        clip = lambda z: z.clamp(1e-7, 1.0 - 1e-7)
        hy_loss = self.hy_bce(clip(y_hat.squeeze()), y.squeeze()).mean()
        ht_loss = self.ht_bce(clip(t_recon.squeeze()), t.squeeze()).mean()
        e_loss = self.e_bce(clip(e_hat.squeeze()), t.squeeze()).mean()
        to_loss = hy_loss + ht_loss + e_loss

        e_hat_c = ((e_hat + 0.01) / 1.02).squeeze()
        h = (t.squeeze() / e_hat_c) - ((1.0 - t.squeeze()) / (1.0 - e_hat_c))
        y_pert = torch.sigmoid(y_out.squeeze() + eps.squeeze() * h)
        tr_loss = self.tr_bce(clip(y_pert), y.squeeze())

        t_s = t.squeeze()
        y_s = y.squeeze()
        g = t_s * y_s + (1.0 - t_s) * (1.0 - y_s)
        pul_elem = F.binary_cross_entropy(
            clip(torch.sigmoid(tau_hat.squeeze())), g, reduction="none")

        if pul_weight_mode == "none":
            pw = torch.ones_like(pul_elem)
        else:
            p = e_hat.detach().squeeze().clamp(p_eps, 1.0 - p_eps)
            w_tilde = t_s / p + (1.0 - t_s) / (1.0 - p)
            if pul_weight_mode == "ra-ips":
                pw = self.ra_ips_weights(
                    w_tilde, pul_elem.detach(), ra_ips_gamma,
                    ra_ips_lambda, ra_ips_sign, ra_ips_bisect)
            else:
                pw = w_tilde
            if w_clip > 0:
                pw = pw.clamp(max=float(w_clip))
            pw = pw / pw.mean().clamp(min=1e-8)
        pul_loss = (pw * pul_elem).mean()

        total = to_loss + alpha * tr_loss + beta * pul_loss
        return dict(
            loss=total, to_loss=to_loss, hy_loss=hy_loss, ht_loss=ht_loss,
            e_loss=e_loss, tr_loss=tr_loss, pul_loss=pul_loss,
            eps=eps.detach().mean(),
            w_mean=pw.detach().mean(),
            w_max=pw.detach().max(),
            g_pos_rate=g.detach().mean(),
            g_weighted_pos_rate=(pw.detach() * g.detach()).sum()
                                / pw.detach().sum().clamp(min=1e-8),
        )

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t0 = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
        t1 = torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)
        y0, _, _, _, _ = self.forward(x, t0)
        y1, _, _, _, _ = self.forward(x, t1)
        return y0, y1


class _EarlyStopper:
    """官方 models/earlystop.py 的等价实现（max 初值用 -inf 避免指标范围假设）。"""

    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.max_val = -float("inf")

    def early_stop(self, val_score: float) -> bool:
        if val_score > self.max_val:
            self.max_val = val_score
            self.counter = 0
        elif val_score <= (self.max_val + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


class PtonetModel:
    """按本项目统一范式包装 PTONet（默认启用 IPS-PUL 去偏；none 回退官方标准版）。"""

    def __init__(
        self,
        n_features: int,
        h_dim: int = 16,
        num_layers: int = 5,
        lr: float = 1e-2,
        weight_decay: float = 0.0,
        batch_size: int = 512,
        n_epochs: int = 50,
        alpha: float = 0.5,
        beta: float = 10.0,
        patience: int = 10,
        min_delta: float = 0.0,
        monitor: str = "qini",
        pul_weight_mode: str = "ips",
        w_clip: float = 10.0,
        p_eps: float = 1e-6,
        ra_ips_gamma: float = 1.2,
        ra_ips_lambda: float = 1.0,
        ra_ips_sign: str = "paper",
        ra_ips_bisect: int = 28,
        seed: int = 42,
        use_gpu: bool = True,
        verbose: bool = True,
    ) -> None:
        if monitor not in ("pu", "qini"):
            raise ValueError("monitor 仅支持 'pu' / 'qini'")
        if pul_weight_mode not in ("none", "ips", "ra-ips"):
            raise ValueError("pul_weight_mode 仅支持 'none' / 'ips' / 'ra-ips'")
        setup_seed(seed)
        self.h_dim = int(h_dim)
        self.num_layers = int(num_layers)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.n_epochs = int(n_epochs)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.monitor = monitor
        self.pul_weight_mode = pul_weight_mode
        self.w_clip = float(w_clip)
        self.p_eps = float(p_eps)
        self.ra_ips_gamma = float(ra_ips_gamma)
        self.ra_ips_lambda = float(ra_ips_lambda)
        self.ra_ips_sign = ra_ips_sign
        self.ra_ips_bisect = int(ra_ips_bisect)
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.device = torch.device(
            "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")

        self.net = PTONet(n_features, self.h_dim, self.num_layers).to(self.device)
        self.history_: list[Dict[str, float]] = []
        self.best_epoch_: int = -1
        self.best_state_: Optional[Dict[str, torch.Tensor]] = None
        self.mean_tau_train_: float = float("nan")
        self.tau_train_: Optional[np.ndarray] = None

    def _tensor(self, arr: np.ndarray, dtype=torch.float32) -> torch.Tensor:
        return torch.as_tensor(np.asarray(arr), dtype=dtype, device=self.device)

    @torch.no_grad()
    def _evaluate(self, X: np.ndarray, y: np.ndarray, t: np.ndarray
                  ) -> Dict[str, float]:
        self.net.eval()
        comp = self.predict_components(X, batch_size=max(self.batch_size * 4, 4096))
        tau = comp["tau"]
        res = dict(
            val_pu=principled_uplift_auc_score(y, tau, t),
            val_qini=self.qini_fn(y, tau, t),
            val_tau_mean=float(tau.mean()),
            val_tau_std=float(tau.std()),
        )
        return res

    @staticmethod
    def qini_fn(y: np.ndarray, u: np.ndarray, t: np.ndarray) -> float:
        """与项目统一口径一致的 Qini 系数（延迟 import，避免循环依赖）。"""
        from metrics.uplift_metrics import qini_coef
        return qini_coef(y, u, t, negative_effect=True)

    def fit(self, X_fit: np.ndarray, y_fit: np.ndarray, t_fit: np.ndarray,
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
            t_val: Optional[np.ndarray] = None) -> "PtonetModel":
        x_all = self._tensor(X_fit)
        y_all = self._tensor(y_fit)
        t_all = self._tensor(t_fit)
        n = len(X_fit)
        has_val = X_val is not None
        use_early_stop = has_val and self.patience > 0
        if has_val:
            stopper = _EarlyStopper(patience=self.patience, min_delta=self.min_delta)
            best_score = -float("inf")

        opt = torch.optim.Adam(
            self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        rng = np.random.default_rng(self.seed)
        keys = ("loss", "to_loss", "hy_loss", "ht_loss", "e_loss",
                "tr_loss", "pul_loss", "eps", "w_mean", "w_max",
                "g_pos_rate", "g_weighted_pos_rate")

        for ep in range(1, self.n_epochs + 1):
            self.net.train()
            perm = rng.permutation(n)
            acc = {k: 0.0 for k in keys}
            nb = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                if len(idx) < 2:
                    continue
                xb = x_all[idx]
                yb = y_all[idx]
                tb = t_all[idx]
                b = xb.shape[0]
                t0 = torch.zeros((b, 1), device=self.device, dtype=xb.dtype)
                t1 = torch.ones((b, 1), device=self.device, dtype=xb.dtype)
                # 官方三路拼接：factual / t=0 / t=1
                tri_x = torch.cat([xb, xb, xb], dim=0)
                tri_t = torch.cat([tb.unsqueeze(-1), t0, t1], dim=0)
                y_hat, t_hat, e_hat, eps, y_out = self.net(tri_x, tri_t)
                tau_hat = y_hat[2 * b:] - y_hat[b:2 * b]
                losses = self.net.criterion(
                    y_hat[:b], t_hat[:b], e_hat[:b], eps[:b], y_out[:b],
                    tau_hat, yb, tb, self.alpha, self.beta,
                    pul_weight_mode=self.pul_weight_mode,
                    w_clip=self.w_clip, p_eps=self.p_eps,
                    ra_ips_gamma=self.ra_ips_gamma,
                    ra_ips_lambda=self.ra_ips_lambda,
                    ra_ips_sign=self.ra_ips_sign,
                    ra_ips_bisect=self.ra_ips_bisect)
                opt.zero_grad(set_to_none=True)
                losses["loss"].backward()
                opt.step()
                for k in keys:
                    acc[k] += float(losses[k].detach())
                nb += 1
            rec = {k: acc[k] / max(nb, 1) for k in keys}
            extra = ""
            if has_val:
                v = self._evaluate(X_val, y_val, t_val)
                rec.update(v)
                score = v["val_pu"] if self.monitor == "pu" else v["val_qini"]
                extra = (f" val_pu={v['val_pu']:+.5f} val_qini={v['val_qini']:+.5f}"
                         f" eps={rec['eps']:+.5f}")
                if score > best_score:
                    best_score = score
                    self.best_epoch_ = ep
                    self.best_state_ = copy.deepcopy(self.net.state_dict())
                if use_early_stop and stopper.early_stop(score):
                    if self.verbose:
                        print(f"    early stop at epoch {ep}/{self.n_epochs} "
                              f"(best={self.best_score_str(best_score)})")
                    break
            else:
                self.best_epoch_ = ep
                self.best_state_ = copy.deepcopy(self.net.state_dict())
            self.history_.append(rec)
            if self.verbose and (ep <= 5 or ep % 5 == 0 or ep == self.n_epochs):
                w_str = (f" w={rec['w_mean']:.3f}/{rec['w_max']:.2f}"
                         f" g_w={rec['g_weighted_pos_rate']:.3f}"
                         if self.pul_weight_mode != "none" else "")
                print(f"    epoch {ep:3d}/{self.n_epochs} "
                      f"loss={rec['loss']:.5f} to={rec['to_loss']:.5f} "
                      f"tr={rec['tr_loss']:.5f} pul={rec['pul_loss']:.5f}"
                      f"{w_str}{extra}")

        # 官方做法：载入验证集最优权重
        if self.best_state_ is not None:
            self.net.load_state_dict(self.best_state_)

        comp = self.predict_components(X_fit, batch_size=max(self.batch_size * 4, 4096))
        self.tau_train_ = comp["tau"]
        self.mean_tau_train_ = float(self.tau_train_.mean())
        return self

    @staticmethod
    def best_score_str(score: float) -> str:
        return f"{score:+.5f}"

    @torch.no_grad()
    def predict_components(self, X: np.ndarray, batch_size: int = 8192
                           ) -> Dict[str, np.ndarray]:
        self.net.eval()
        n = len(X)
        mu0 = np.empty(n, dtype=np.float32)
        mu1 = np.empty(n, dtype=np.float32)
        p_hat = np.empty(n, dtype=np.float32)
        eps_vals = []
        for start in range(0, n, batch_size):
            xb = self._tensor(X[start:start + batch_size])
            b = xb.shape[0]
            t0 = torch.zeros((b, 1), device=self.device, dtype=xb.dtype)
            t1 = torch.ones((b, 1), device=self.device, dtype=xb.dtype)
            # e_net 不依赖 t，故 t=0 / t=1 的 e_hat 与 eps 相同
            y0, _, e0, eps0, _ = self.net(xb, t0)
            y1, _, _, _, _ = self.net(xb, t1)
            mu0[start:start + b] = y0.squeeze(-1).cpu().numpy()
            mu1[start:start + b] = y1.squeeze(-1).cpu().numpy()
            p_hat[start:start + b] = e0.squeeze(-1).cpu().numpy()
            eps_vals.append(float(eps0.detach().mean()))
        return dict(
            mu0=mu0, mu1=mu1, tau=mu1 - mu0, p_hat=p_hat,
            eps=float(np.mean(eps_vals)) if eps_vals else float("nan"),
        )

    @torch.no_grad()
    def predict_uplift(self, X: np.ndarray) -> np.ndarray:
        return self.predict_components(X)["tau"]
