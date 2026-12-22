"""
descn.py — DESCN 官方完整版 (Zhong et al., "DESCN: Deep Entire Space Cross
Networks for Individual Treatment Effect Estimation", KDD 2022)

本文件是**严格复现官方实现**的独立代码，不依赖 tarnet.py / xnet.py。
来源已逐行核对：
    https://github.com/kailiang-zhong/DESCN
      - model/models.py  (ShareNetwork / BaseModel / Prpsy / Mu1 / Mu0 / Tau / ESX)
      - main.py          (loss 组合、StepLR、validation split、无 early stop)
      - conf4models/lzd_real_data/DESCN.txt  (Lazada 官方最优超参)

与本项目 xnet.py 的关键差异（务必注意，不要混用）
-------------------------------------------------
1. 交叉监督方向相反：
       官方: T=1 上 σ(mu0_logit + tau_logit) -> y ; T=0 上 σ(mu1_logit - tau_logit) -> y
       xnet: T=1 上 σ(h1 - tau')            -> y ; T=0 上 σ(h0 + tau')            -> y
   官方 tau 的语义是 mu1 - mu0（正向），ITE 仍为 σ(mu1_logit)-σ(mu0_logit)。
2. 官方 Lazada 配置 h1_w=h0_w=0：μ1/μ0 head 不直接拟合 y，
   而是靠 ESTR/ESCR 的 entire-space 监督：
       ESTR = p_prpsy * sigma(mu1_logit)        监督目标 y * t
       ESCR = (1 - p_prpsy) * sigma(mu0_logit)  监督目标 y * (1 - t)
   这使每个样本都参与两个 response 的学习（"Entire Space" 的含义）。
3. propensity head 自带 BCEWithLogitsLoss(pos_weight=1/(2 p_t))。
4. 官方 DESCN.txt 中 imb_dist_w=0，即 MMD/Wasserstein 对齐项关闭；
   本文件仍实现该项（可选），默认关闭以保持与官方一致。
5. 训练：5 epochs、Adam(lr=1e-3, weight_decay=1e-3)、StepLR(step_size=1, gamma=0.95)
   每 epoch 衰减；无 early stopping，取最后一个 epoch；val_rate=0.2 随机划分
   （不分层），n_experiments 次不同划分重复实验。

e 标记的处理
------------
官方用 e 区分 randomized(e=1) 与 production(e=0) 样本；propensity/ESTR/ESCR
损失只在 e=0 上计算。Lazada CSV 无 e 列，train 整份是 production policy 数据，
故调用方传 e≡0 —— 与官方 production-only 情形完全等价。test 是 RCT，仅评估不训练。

接口
----
    net = DESCN(n_features=83, ...)        # nn.Module，forward 返回 dict
    out = net(X_tensor)
    losses = compute_losses(out, y, t, e, weights, reweight_sample)

    model = DESCNModel(n_features=83, ...)  # 训练封装
    model.fit(X, y, t, e=None, train_idx=None) -> self
    model.predict_uplift(X) -> ndarray(ITE)
    model.predict_propensity(X) -> ndarray(e_hat)
依赖: numpy, torch
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


# 官方 conf4models/lzd_real_data/DESCN.txt 的 loss 权重（照搬）
DEFAULT_WEIGHTS = dict(
    prpsy_w=0.5,     # propensity head BCE
    escvr1_w=0.5,    # ESTR  -> y*t
    escvr0_w=1.0,    # ESCR  -> y*(1-t)
    h1_w=0.0,        # factual treatment BCE（官方 DESCN 配置为 0）
    h0_w=0.0,        # factual control BCE（官方 DESCN 配置为 0）
    mu1hat_w=1.0,    # cross: sigma(mu0_logit + tau) on T=1
    mu0hat_w=0.5,    # cross: sigma(mu1_logit - tau) on T=0
    imb_dist_w=0.5,  # shared_h 的 MMD/Wasserstein 对齐（官方配置关闭）
)


def resolve_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_weights(m: nn.Module) -> None:
    """官方 init_weights：Linear weight ~ N(0, 1/sqrt(fan_in)), bias=0。"""
    if isinstance(m, nn.Linear):
        stdv = 1.0 / math.sqrt(m.weight.size(1))
        nn.init.normal_(m.weight, mean=0.0, std=stdv)
        if m.bias is not None:
            m.bias.data.fill_(0.0)


def safe_sqrt(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.clip(x, 1e-9, 1e9))


# ==============================================================================
# 1. 网络组件（严格对照官方 model/models.py）
# ==============================================================================

class ShareNetwork(nn.Module):
    """
    官方 ShareNetwork（ESN 的共享表示）：
        [BatchNorm1d?] -> Linear(input,share) -> ELU -> Dropout
                       -> Linear(share,share) -> ELU -> Dropout
                       -> Linear(share,base)  -> ELU
        normalization='divide' 时 h_rep /= safe_sqrt(sum(h_rep^2))
    官方 DESCN.txt 未启用 BatchNorm1d，故默认 use_batchnorm=False。
    """

    def __init__(self, input_dim: int, share_dim: int, base_dim: int,
                 dropout: float, use_batchnorm: bool = False,
                 divide_norm: bool = True):
        super().__init__()
        layers: list[nn.Module] = []
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(input_dim))
        layers += [
            nn.Linear(input_dim, share_dim), nn.ELU(), nn.Dropout(p=dropout),
            nn.Linear(share_dim, share_dim), nn.ELU(), nn.Dropout(p=dropout),
            nn.Linear(share_dim, base_dim), nn.ELU(),
        ]
        self.DNN = nn.Sequential(*layers)
        self.DNN.apply(init_weights)
        self.divide_norm = bool(divide_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.DNN(x)
        if self.divide_norm:
            h = h / safe_sqrt(torch.sum(torch.square(h), dim=1, keepdim=True))
        return h


class MLPHead(nn.Module):
    """
    官方 BaseModel + logitLayer：
        Linear(base,base)->ELU->Dropout  ×3, 然后 Linear(base,1) -> logit
    PrpsyNetwork / Mu1Network / Mu0Network / TauNetwork 同为这个结构
    （官方 TauNetwork 虽有 tanh 属性但 forward 未使用，logit 直接输出）。
    """

    def __init__(self, base_dim: int, dropout: float):
        super().__init__()
        self.DNN = nn.Sequential(
            nn.Linear(base_dim, base_dim), nn.ELU(), nn.Dropout(p=dropout),
            nn.Linear(base_dim, base_dim), nn.ELU(), nn.Dropout(p=dropout),
            nn.Linear(base_dim, base_dim), nn.ELU(), nn.Dropout(p=dropout),
        )
        self.logitLayer = nn.Linear(base_dim, 1)
        self.DNN.apply(init_weights)
        self.logitLayer.apply(init_weights)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.logitLayer(self.DNN(h))


class DESCN(nn.Module):
    """
    官方 ESX 模型：ShareNetwork + 四个 head(prpsy/mu1/mu0/tau)。

    forward 返回 dict，字段与官方 12 个返回值一一对应：
        prpsy_logit, estr, escr, tau_logit, mu1_logit, mu0_logit,
        prpsy, mu1, mu0, h1, h0, shared_h
    """

    def __init__(self, n_features: int, *, share_dim: int = 128,
                 base_dim: int = 64, dropout: float = 0.1,
                 use_batchnorm: bool = False, divide_norm: bool = True):
        super().__init__()
        self.share = ShareNetwork(n_features, share_dim, base_dim,
                                  dropout, use_batchnorm, divide_norm)
        self.prpsy = MLPHead(base_dim, dropout)
        self.mu1 = MLPHead(base_dim, dropout)
        self.mu0 = MLPHead(base_dim, dropout)
        self.tau = MLPHead(base_dim, dropout)

    def forward(self, x: torch.Tensor) -> dict:
        shared_h = self.share(x)
        prpsy_logit = self.prpsy(shared_h)
        prpsy = torch.clip(torch.sigmoid(prpsy_logit), 0.001, 0.999)
        mu1_logit = self.mu1(shared_h)
        mu0_logit = self.mu0(shared_h)
        tau_logit = self.tau(shared_h)
        mu1 = torch.sigmoid(mu1_logit)
        mu0 = torch.sigmoid(mu0_logit)
        h1, h0 = mu1, mu0
        estr = prpsy * h1
        escr = (1.0 - prpsy) * h0
        return dict(
            prpsy_logit=prpsy_logit, estr=estr, escr=escr,
            tau_logit=tau_logit, mu1_logit=mu1_logit, mu0_logit=mu0_logit,
            prpsy=prpsy, mu1=mu1, mu0=mu0, h1=h1, h0=h0, shared_h=shared_h,
        )


# ==============================================================================
# 2. 损失（严格对照官方 main.py）
# ==============================================================================

def _mmd_rbf(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """可选的 shared_h 分布对齐项（官方 DESCN 配置默认关闭）。"""
    t_flat = t.reshape(-1)  # t 是 (B,1)，直接当掩码会把 x 索引成 1-D 导致 cdist 报错
    x1, x0 = x[t_flat > 0.5], x[t_flat < 0.5]
    if len(x1) < 2 or len(x0) < 2:
        return torch.zeros((), device=x.device)
    med = torch.median(torch.cdist(x, x)) ** 2
    med = torch.clip(med, min=1e-8)
    def kern(a, b):
        return torch.exp(-torch.cdist(a, b) ** 2 / med)
    return (kern(x1, x1).mean() + kern(x0, x0).mean()
            - 2.0 * kern(x1, x0).mean())


def compute_losses(out: dict, y: torch.Tensor, t: torch.Tensor, e: torch.Tensor,
                   weights: dict, *, reweight_sample: bool = True,
                   imb_dist: str = "") -> dict:
    """
    严格照抄官方 main.py 的 8 项 loss。

    y/t/e 形状 (B,1) float；e=1 表示 randomized（这些样本不参与
    propensity/ESTR/ESCR 损失），production(e=0) 参与。
    Lazada train 全为 production -> e≡0 -> 全部样本参与。
    """
    p_t = float(t.mean().item())
    if reweight_sample:
        # 官方: w_t = t/(2p_t), w_c = (1-t)/(2(1-p_t)), sw = w_t + w_c
        p_t_safe = max(min(p_t, 1 - 1e-6), 1e-6)
        w_t = t / (2.0 * p_t_safe)
        w_c = (1.0 - t) / (2.0 * (1.0 - p_t_safe))
        sw = w_t + w_c
    else:
        p_t = 0.5
        sw = torch.ones_like(t)

    nonrand = ~e.bool()                       # e=0 的样本
    idx = nonrand.reshape(-1)
    sw_n = sw[idx]

    bce_w = nn.BCELoss(weight=sw_n)           # ESTR/ESCR 专用（带样本权重）
    bce_logit = nn.BCEWithLogitsLoss(          # propensity 专用（带 pos_weight）
        pos_weight=torch.tensor(1.0 / (2.0 * max(p_t, 1e-6)), device=t.device))
    bce = nn.BCELoss()                        # factual / cross

    prpsy_loss = weights["prpsy_w"] * bce_logit(
        out["prpsy_logit"][idx], t[idx]) if idx.any() and weights["prpsy_w"] else out["prpsy_logit"].new_zeros(())
    estr_loss = weights["escvr1_w"] * bce_w(
        out["estr"][idx], (y * t)[idx]) if idx.any() and weights["escvr1_w"] else out["estr"].new_zeros(())
    escr_loss = weights["escvr0_w"] * bce_w(
        out["escr"][idx], (y * (1.0 - t))[idx]) if idx.any() and weights["escvr0_w"] else out["escr"].new_zeros(())

    m_t, m_c = (t > 0.5).reshape(-1), (t < 0.5).reshape(-1)
    factual_t = (weights["h1_w"] * bce(out["h1"][m_t], y[m_t])
                 if m_t.any() and weights["h1_w"] else out["h1"].new_zeros(()))
    factual_c = (weights["h0_w"] * bce(out["h0"][m_c], y[m_c])
                 if m_c.any() and weights["h0_w"] else out["h0"].new_zeros(()))

    # 官方交叉方向：T=1 上 mu0+tau -> y ; T=0 上 mu1-tau -> y
    cross_tr = (weights["mu1hat_w"] * bce(
        torch.sigmoid(out["mu0_logit"] + out["tau_logit"])[m_t], y[m_t])
        if m_t.any() and weights["mu1hat_w"] else out["mu1_logit"].new_zeros(()))
    cross_cr = (weights["mu0hat_w"] * bce(
        torch.sigmoid(out["mu1_logit"] - out["tau_logit"])[m_c], y[m_c])
        if m_c.any() and weights["mu0hat_w"] else out["mu1_logit"].new_zeros(()))

    if weights["imb_dist_w"] and imb_dist == "mmd":
        imb = weights["imb_dist_w"] * _mmd_rbf(out["shared_h"], t)
    else:
        imb = out["shared_h"].new_zeros(())

    total = (prpsy_loss + estr_loss + escr_loss + factual_t + factual_c
             + cross_tr + cross_cr + imb)
    return dict(total=total, prpsy=prpsy_loss, estr=estr_loss, escr=escr_loss,
                factual_t=factual_t, factual_c=factual_c,
                cross_tr=cross_tr, cross_cr=cross_cr, imb=imb)


# ==============================================================================
# 3. 训练封装
# ==============================================================================

class DESCNModel:
    """封装 DESCN 的训练/推理，接口与本 benchmark 其它深度模型一致。"""

    def __init__(self, n_features: int, *, share_dim: int = 128, base_dim: int = 64,
                 dropout: float = 0.1, lr: float = 1e-3, weight_decay: float = 1e-3,
                 batch_size: int = 5000, epochs: int = 5,
                 decay_rate: float = 0.95, decay_step_size: int = 1,
                 reweight_sample: bool = True, weights: dict | None = None,
                 imb_dist: str = "", seed: int = 2,
                 use_gpu: bool = True, device=None, verbose: bool = True):
        self.n_features = int(n_features)
        self.share_dim, self.base_dim, self.dropout = share_dim, base_dim, dropout
        self.lr, self.weight_decay = lr, weight_decay
        self.batch_size, self.epochs = batch_size, epochs
        self.decay_rate, self.decay_step_size = decay_rate, decay_step_size
        self.reweight_sample = bool(reweight_sample)
        self.weights = dict(DEFAULT_WEIGHTS) if weights is None else dict(weights)
        self.imb_dist = imb_dist
        self.seed, self.verbose = int(seed), bool(verbose)
        self.device = torch.device(device if device is not None
                                   else resolve_device(use_gpu))
        seed_everything(self.seed)
        self.net: DESCN | None = None
        self.mean_: torch.Tensor | None = None
        self.std_: torch.Tensor | None = None
        self.history_: list[dict] = []
        self.tau_train_: np.ndarray | None = None
        self.mean_tau_train_: float | None = None

    def _init(self, X: np.ndarray):
        seed_everything(self.seed)
        self.net = DESCN(self.n_features, share_dim=self.share_dim,
                         base_dim=self.base_dim, dropout=self.dropout).to(self.device)
        self.mean_ = torch.as_tensor(X.mean(axis=0), dtype=torch.float32, device=self.device)
        self.std_ = torch.as_tensor(
            np.maximum(np.asarray(X.std(axis=0), dtype=np.float64), 1e-6),
            dtype=torch.float32, device=self.device)

    def _tensor(self, X: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        return (x - self.mean_) / self.std_

    def fit(self, X, y, t, e=None, train_idx=None):
        seed_everything(self.seed)  # 官方入口只固定一次全局 seed；此处每次 fit 重置以可复现
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        t = np.asarray(t, dtype=np.float32).reshape(-1, 1)
        if e is None:
            e = np.zeros_like(y)  # Lazada train 全为 production -> e=0
        e = np.asarray(e, dtype=np.float32).reshape(-1, 1)
        self._init(X)

        x_all = self._tensor(X)
        y_all = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        t_all = torch.as_tensor(t, dtype=torch.float32, device=self.device)
        e_all = torch.as_tensor(e, dtype=torch.float32, device=self.device)

        if train_idx is not None:
            tr = torch.as_tensor(np.asarray(train_idx, dtype=np.int64), device=self.device)
        else:
            tr = torch.arange(len(y_all), device=self.device)
        x_tr, y_tr, t_tr, e_tr = x_all[tr], y_all[tr], t_all[tr], e_all[tr]

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.StepLR(
            opt, step_size=self.decay_step_size, gamma=self.decay_rate)

        self.history_ = []
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            perm = torch.randperm(len(x_tr), device=self.device)
            acc = dict(total=0.0, prpsy=0.0, estr=0.0, escr=0.0,
                       factual_t=0.0, factual_c=0.0,
                       cross_tr=0.0, cross_cr=0.0, imb=0.0)
            n_batch = 0
            for start in range(0, len(x_tr), self.batch_size):
                b = perm[start:start + self.batch_size]
                out = self.net(x_tr[b])
                losses = compute_losses(out, y_tr[b], t_tr[b], e_tr[b],
                                        self.weights,
                                        reweight_sample=self.reweight_sample,
                                        imb_dist=self.imb_dist)
                opt.zero_grad(set_to_none=True)
                losses["total"].backward()
                opt.step()
                for k in acc:
                    acc[k] += float(losses[k].detach())
                n_batch += 1
            rec = {k: v / max(1, n_batch) for k, v in acc.items()}
            rec["epoch"] = epoch
            rec["lr"] = float(sched.get_last_lr()[0])
            self.history_.append(rec)
            if self.verbose:
                print(f"    epoch {epoch:2d}/{self.epochs} "
                      f"total={rec['total']:.5f} prpsy={rec['prpsy']:.5f} "
                      f"ESTR={rec['estr']:.5f} ESCR={rec['escr']:.5f} "
                      f"crossTR={rec['cross_tr']:.5f} crossCR={rec['cross_cr']:.5f} "
                      f"lr={rec['lr']:.5f}", flush=True)
            sched.step()  # 官方：每个 epoch 末尾衰减一次

        self.net.eval()
        with torch.no_grad():
            out = self.net(x_all)
            self.tau_train_ = torch.sigmoid(out["mu1_logit"]).cpu().numpy().reshape(-1) \
                - torch.sigmoid(out["mu0_logit"]).cpu().numpy().reshape(-1)
        self.mean_tau_train_ = float(self.tau_train_.mean())
        return self

    def predict_uplift(self, X) -> np.ndarray:
        """ITE = sigma(mu1_logit) - sigma(mu0_logit)（官方 p_h1 - p_h0）。"""
        if self.net is None:
            raise RuntimeError("请先调用 fit")
        X = np.asarray(X, dtype=np.float32)
        out = np.empty(len(X), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(X), 65536):
                o = self.net(self._tensor(X[s:s + 65536]))
                out[s:s + 65536] = (torch.sigmoid(o["mu1_logit"]).cpu().numpy().reshape(-1)
                                    - torch.sigmoid(o["mu0_logit"]).cpu().numpy().reshape(-1))
        return np.clip(out, -1.0, 1.0)

    def predict_propensity(self, X) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("请先调用 fit")
        X = np.asarray(X, dtype=np.float32)
        out = np.empty(len(X), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(X), 65536):
                o = self.net(self._tensor(X[s:s + 65536]))
                out[s:s + 65536] = o["prpsy"].cpu().numpy().reshape(-1)
        return out
