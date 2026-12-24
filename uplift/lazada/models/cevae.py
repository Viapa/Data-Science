# -*- coding: utf-8 -*-
"""
cevae.py — 标准 CEVAE (Counterfactual Variational Autoencoder)
================================================================================
论文
----
    Christos Louizos, Uri Shalit, Margo Seltzer, Max Welling,
    Richard Zemel, Katherine Palla.
    "The Counterfactual Variational Autoencoder for Causal Inference".
    AISTATS 2017 (arXiv:1611.10244).

生成过程（论文 §2.1，单 treatment / 单 outcome）
--------------------------------------------------------------------------------
    z_i ~ N(0, I_d)                             潜在混淆因子（含未观测 confounder）
    x_i ~ p(x | z_i) = N(μ_x(z_i), σ_x² I)      obs 特征由 z 生成
    t_i ~ Bernoulli(σ(f_t(z_i)))                处理分配由 z 决定（隐式建模倾向）
    y_i ~ p(y | t_i, z_i)                       结果由 (t, z) 共同决定

关键：t ← z → y 的图结构使 do(t=1) / do(t=0) 可通过「固定 t、对 z 积分」实现，
      无需 IPS 权重即可对抗基于 z 的混淆偏差。本文件默认**严格标准 ELBO**，
      不含 IPS / RA-IPS / 额外去偏项（与 HUM 适配版不同）。

变分后验与 ELBO（论文 §2.2 Eq.(2)）
--------------------------------------------------------------------------------
    编码器同时吃 (x, t, y) 以利用结果信息反推 z：
        q(z_i | x_i, t_i, y_i) = N(μ_q(x,t,y), diag(σ_q²(x,t,y)))

    单样本 ELBO：
        L_i = E_{q(z|x,t,y)} [ log p(x_i|z)
                             + log p(t_i|z)
                             + log p(y_i|t_i, z) ]
              - KL( q(z_i|x_i,t_i,y_i) || p(z_i) )

    其中高斯 KL 有闭式解（d_z 维求和）：
        KL(N(μ,σ²) || N(0,I)) = 0.5 * Σ_j ( -log σ_j² + σ_j² + μ_j² - 1 )

    本场景的似然选择（标准设置的直接落地）：
        log p(x|z) : 对角高斯（83 维 z-score 连续特征），按维平均以平衡量级；
                     可用 --x-weight 调整（标准 = 1.0）
        log p(t|z) : BCEWithLogits（二值 treatment）
        log p(y|z,t) : BCEWithLogits（二值低正例率转化 label；论文 IHDP 用高斯，
                      本场景二值响应按标准 GLM 似然替换）

推理网络 q(z|x) 与 CATE（论文 §3.3）
--------------------------------------------------------------------------------
    CATE 定义 τ(x) = E[Y(1)|x] - E[Y(0)|x]，推理时**绝不能把 t,y 喂进编码器**
    （否则 treatment / outcome leakage，破坏反事实定义）。论文用辅助网络
    q(z|x) 近似 q(z|x,t,y) 在边际上的期望，通过蒸馏对齐：
        min_{q(z|x)} E_{p(x,t,y)} [ KL( q(z|x,t,y) || q(z|x) ) ]    (target detach)
    两个高斯间 KL 闭式解：
        KL(N(μ₁,σ₁²) || N(μ₂,σ₂²)) =
            0.5 * Σ_j [ log(σ₂²/σ₁²) + (σ₁² + (μ₁-μ₂)²)/σ₂² - 1 ]

    推理时 Monte Carlo 平均（S 次采样，重参数化）：
        z^(s) ~ q(z|x)
        μ₁(x) = (1/S) Σ_s σ(f_y(z^(s), 1)),   μ₀(x) = (1/S) Σ_s σ(f_y(z^(s), 0))
        τ̂(x)  = μ₁(x) - μ₀(x),   ê(x) = (1/S) Σ_s σ(f_t(z^(s)))

适配 Lazada 时的已知风险（详见 run_cevae.py 头部）
--------------------------------------------------------------------------------
    1. x 为 83 维连续高维、y 正例率仅 ~2%；若 z 容量不足或 x 重构项过大，
       ELBO 会让 z 只编码 x 而忽略 y（信息瓶颈失效）→ 提供 --x-weight / --z-dim
       做消融，默认按标准设置 x_weight=1.0（按维平均后量级与 t/y 可比）。
    2. train 倾向 AUC≈0.935，CEVAE 的 p(t|z) 能否学到这一强选择机制，
       由诊断 ê(x) 的 AUC 与 corr(τ̂,t)、train mean(τ̂) vs RCT ATE 共同检验。
    3. 变分下界依赖 ELBO 近似与高斯/伯努利似然设定，属于「模型型」去偏；
       若 z 未覆盖全部混淆因子，仍会有残余偏差（这一点与 RA-IPS 互补）。

接口与 benchmark 统一：
    model.fit(X, y, t, X_val=None, y_val=None, t_val=None) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
    model.predict_components(X) -> dict(mu0, mu1, tau, p_hat, ...)
依赖: numpy, torch（不依赖 sklearn / xgboost）
"""

from __future__ import annotations

import copy
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_2PI = float(np.log(2.0 * np.pi))


def gaussian_kl(mu_q: torch.Tensor, logvar_q: torch.Tensor,
                mu_p: torch.Tensor, logvar_p: torch.Tensor) -> torch.Tensor:
    """逐样本 KL(N(mu_q, diag(exp(logvar_q))) || N(mu_p, diag(exp(logvar_p))))，输出 (B,)。"""
    logvar_q = logvar_q.clamp(-10.0, 6.0)
    logvar_p = logvar_p.clamp(-10.0, 6.0)
    var_q = logvar_q.exp()
    var_p = logvar_p.exp()
    return 0.5 * (logvar_p - logvar_q
                  + (var_q + (mu_q - mu_p) ** 2) / var_p
                  - 1.0).sum(dim=-1)


def _mlp(in_dim: int, out_dim: int, hidden_dim: int, n_layers: int) -> nn.Sequential:
    """论文式全连接 MLP（ReLU）；n_layers=隐层数，至少 1。"""
    layers = []
    d = in_dim
    for _ in range(max(1, int(n_layers))):
        layers += [nn.Linear(d, hidden_dim), nn.ReLU()]
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class CevaeNet(nn.Module):
    """CEVAE 网络：双编码器 (q(z|x,t,y) 与 q(z|x)) + 三个解码器 (x / t / y)。"""

    def __init__(self, n_features: int, *, z_dim: int = 20,
                 hidden_dim: int = 128, n_layers: int = 2,
                 x_var: float = 1.0, learn_x_var: bool = True):
        super().__init__()
        self.n_features = int(n_features)
        self.z_dim = int(z_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)

        # 后验编码器 q(z | x, t, y)
        self.encoder_post = _mlp(self.n_features + 2, 2 * self.z_dim,
                                 hidden_dim, n_layers)
        # 边际推理编码器 q(z | x)（用于反事实预测，不含 t / y）
        self.encoder_prior = _mlp(self.n_features, 2 * self.z_dim,
                                  hidden_dim, n_layers)
        # 解码器 p(x|z), p(t|z), p(y|t,z)
        self.decoder_x = _mlp(self.z_dim, self.n_features, hidden_dim, n_layers)
        self.decoder_t = _mlp(self.z_dim, 1, hidden_dim, n_layers)
        self.decoder_y = _mlp(self.z_dim + 1, 1, hidden_dim, n_layers)

        # p(x|z) 的对角同性方差；论文对二值 x 用伯努利，对连续 x 用高斯
        init_logvar = float(np.log(max(float(x_var), 1e-6)))
        self.logvar_x = nn.Parameter(
            torch.tensor(init_logvar), requires_grad=bool(learn_x_var))

    @staticmethod
    def _split_gauss(h: torch.Tensor):
        mu, logvar = h.chunk(2, dim=-1)
        return mu, logvar.clamp(-10.0, 6.0)

    @staticmethod
    def _reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        eps = torch.randn_like(mu)
        return mu + eps * torch.exp(0.5 * logvar)

    def encode_post(self, x, t, y):
        return self._split_gauss(
            self.encoder_post(torch.cat([x, t.unsqueeze(-1), y.unsqueeze(-1)], dim=-1)))

    def encode_prior(self, x):
        return self._split_gauss(self.encoder_prior(x))

    def decode(self, z: torch.Tensor, t: torch.Tensor) -> Dict[str, torch.Tensor]:
        return dict(
            x_mu=self.decoder_x(z),
            t_logits=self.decoder_t(z).squeeze(-1),
            y_logits=self.decoder_y(torch.cat([z, t.unsqueeze(-1)], dim=-1)).squeeze(-1),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, *,
                x_weight: float = 1.0, t_weight: float = 1.0,
                y_weight: float = 1.0, kl_weight: float = 1.0,
                distill_weight: float = 1.0) -> Dict[str, torch.Tensor]:
        """训练一步：ELBO + q(z|x) 蒸馏。"""
        # ① 后验采样与 ELBO
        mu_q, logvar_q = self.encode_post(x, t, y)
        z = self._reparameterize(mu_q, logvar_q)
        d = self.decode(z, t)

        logvar_x = self.logvar_x.clamp(-10.0, 6.0)
        var_x = logvar_x.exp()
        # 对角高斯 log p(x|z)，按特征维平均，避免 83 维重构项淹没 1 维 y/t
        log_px = -0.5 * (((x - d["x_mu"]) ** 2) / var_x
                         + logvar_x + LOG_2PI).mean(dim=-1)
        log_pt = -F.binary_cross_entropy_with_logits(d["t_logits"], t, reduction="none")
        log_py = -F.binary_cross_entropy_with_logits(d["y_logits"], y, reduction="none")

        mu_0 = torch.zeros_like(mu_q)
        logvar_0 = torch.zeros_like(logvar_q)
        kl_prior = gaussian_kl(mu_q, logvar_q, mu_0, logvar_0)

        elbo = (x_weight * log_px + t_weight * log_pt + y_weight * log_py
                - kl_weight * kl_prior)

        # ② 蒸馏：训练 q(z|x) 匹配 q(z|x,t,y)，target 不回传梯度
        # 复用上面后验参数（ELBO 已为其回传梯度，此处仅 detach 作为蒸馏 target）
        mu_tgt, logvar_tgt = mu_q.detach(), logvar_q.detach()
        mu_p, logvar_p = self.encode_prior(x)
        kl_distill = gaussian_kl(mu_tgt, logvar_tgt, mu_p, logvar_p)

        loss = -elbo.mean() + distill_weight * kl_distill.mean()
        return dict(
            loss=loss, elbo=elbo.mean(), log_px=log_px.mean(),
            log_pt=log_pt.mean(), log_py=log_py.mean(),
            kl_prior=kl_prior.mean(), kl_distill=kl_distill.mean(),
            x_mse=((x - d["x_mu"]) ** 2).mean(),
        )


class CevaeModel:
    """与 ChaunModel / HumModel 同风格的 fit / predict 封装，接入统一 benchmark。"""

    def __init__(self, n_features: int, *,
                 z_dim: int = 20, hidden_dim: int = 128, n_layers: int = 2,
                 x_var: float = 1.0, learn_x_var: bool = True,
                 x_weight: float = 1.0, t_weight: float = 1.0,
                 y_weight: float = 1.0, kl_weight: float = 1.0,
                 distill_weight: float = 1.0, n_samples: int = 5,
                 lr: float = 1e-3, weight_decay: float = 1e-4,
                 batch_size: int = 2048, n_epochs: int = 20,
                 patience: int = 5, lr_factor: float = 0.6, lr_patience: int = 2,
                 monitor: str = "qini", monitor_fn=None,
                 seed: int = 42, use_gpu: bool = True, verbose: bool = True):
        self.n_features = int(n_features)
        self.z_dim = int(z_dim)
        self.x_weight = float(x_weight)
        self.t_weight = float(t_weight)
        self.y_weight = float(y_weight)
        self.kl_weight = float(kl_weight)
        self.distill_weight = float(distill_weight)
        self.n_samples = max(1, int(n_samples))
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

        self.net = CevaeNet(
            n_features, z_dim=z_dim, hidden_dim=hidden_dim,
            n_layers=n_layers, x_var=x_var, learn_x_var=learn_x_var,
        ).to(self.device)
        self.opt = torch.optim.Adam(
            self.net.parameters(), lr=self.lr, weight_decay=float(weight_decay))
        self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.opt, mode="max", factor=self.lr_factor, patience=self.lr_patience)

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

    def _batch_losses(self, x_b, y_b, t_b) -> Dict[str, torch.Tensor]:
        return self.net(
            x_b, t_b, y_b,
            x_weight=self.x_weight, t_weight=self.t_weight,
            y_weight=self.y_weight, kl_weight=self.kl_weight,
            distill_weight=self.distill_weight,
        )

    def _infer_batch(self, xb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """反事实推理：只用 q(z|x)，对 z 做 S 次 Monte Carlo 采样。"""
        mu, logvar = self.net.encode_prior(xb)
        std = torch.exp(0.5 * logvar)
        n = len(xb)
        zeros = torch.zeros(n, device=xb.device)
        ones = torch.ones(n, device=xb.device)
        acc0 = torch.zeros(n, device=xb.device)
        acc1 = torch.zeros(n, device=xb.device)
        acct = torch.zeros(n, device=xb.device)
        z_std = torch.zeros(n, device=xb.device)
        for _ in range(self.n_samples):
            z = mu + std * torch.randn_like(mu)
            d = self.net.decode(z, zeros)
            d1 = self.net.decode(z, ones)
            acc0 += torch.sigmoid(d["y_logits"])
            acc1 += torch.sigmoid(d1["y_logits"])
            acct += torch.sigmoid(d["t_logits"])
            z_std += std.mean(dim=-1)
        mu0, mu1 = acc0 / self.n_samples, acc1 / self.n_samples
        return dict(
            mu0=mu0, mu1=mu1, tau=mu1 - mu0,
            p_hat=acct / self.n_samples, z_std=z_std / self.n_samples,
            z_mu_norm=mu.norm(dim=-1),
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
                ls = self._batch_losses(x_all[idx], y_all[idx], t_all[idx])
                for k in ("loss", "elbo", "log_px", "log_pt", "log_py",
                          "kl_prior", "kl_distill", "x_mse"):
                    acc[k] = acc.get(k, 0.0) + float(ls[k].detach())
                nb += 1
                inf = self._infer_batch(x_all[idx])
                tau[idx.cpu().numpy()] = inf["tau"].cpu().numpy()
        return {k: v / max(nb, 1) for k, v in acc.items()}, tau

    def fit(self, X, y, t, X_val=None, y_val=None, t_val=None) -> "CevaeModel":
        X, y, t = self._check_input(X, y, t)
        has_val = X_val is not None
        if has_val:
            X_val, y_val, t_val = self._check_input(X_val, y_val, t_val)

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
        keys = ("loss", "elbo", "log_px", "log_pt", "log_py",
                "kl_prior", "kl_distill", "x_mse")

        for ep in range(1, self.n_epochs + 1):
            self.net.train()
            perm = rng.permutation(n)
            acc = {k: 0.0 for k in keys}
            nb = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                self.opt.zero_grad(set_to_none=True)
                ls = self._batch_losses(x_all[idx], y_all[idx], t_all[idx])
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
                      f"loss={rec['loss']:.5f} px={rec['log_px']:.4f} "
                      f"pt={rec['log_pt']:.4f} py={rec['log_py']:.4f} "
                      f"KL={rec['kl_prior']:.4f} dist={rec['kl_distill']:.4f} "
                      f"x_mse={rec['x_mse']:.4f} "
                      f"lr={self.opt.param_groups[0]['lr']:.2e}{extra}")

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
        keys = ("mu0", "mu1", "tau", "p_hat", "z_std", "z_mu_norm")
        out = {k: np.empty(n, dtype=np.float32) for k in keys}
        self.net.eval()
        with torch.no_grad():
            for s in range(0, n, chunk):
                xb = self._tensor(X[s:s + chunk])
                vals = self._infer_batch(xb)
                for k in keys:
                    out[k][s:s + len(xb)] = vals[k].detach().cpu().numpy()
        return out

    def predict_uplift(self, X) -> np.ndarray:
        return self._predict_arrays(X)["tau"].astype(np.float64)

    def predict_components(self, X) -> Dict[str, np.ndarray]:
        return {k: v.astype(np.float64) for k, v in self._predict_arrays(X).items()}
