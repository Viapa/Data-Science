"""
dragonnet.py — DragonNet (Shi, Blei & Veitch, 2019, NeurIPS)
================================================================================
为什么是它
--------------------------------------------------------------------------------
TARNet/CFRNet 只学 μ₀,μ₁ 再相减，把 AIPW/TMLE 的纠偏完全留在了训练目标之外——
在 Lazada 这种 train 强选择偏差(propensity AUC≈0.94)的数据上，结果已证实
"纯表示共享 / 强行分布对齐"都不行(TARNet Qini≈0.003、CFR-MMD 对齐到 MMD=0.00018
反而 Qini 更低)。

DragonNet 的关键改造：把 DR 的纠偏写进网络本身。网络输出三个 head：

    z = phi(X)
    q0(z), q1(z) = outcome head 的 RAW 输出(经 MSE 拟合 E[Y|X,T=t]),  e(z) = P(T=1|X)

第三个 propensity head 是 DragonNet 相对 TARNet 的核心创新：它让网络自己估计
选择机制，从而能在训练时用 clever covariate 做 TMLE targeting。

训练目标 (joint) — 严格对齐 causalml / 原论文实现
--------------------------------------------------------------------------------
    L = L_factual + beta * L_propensity + gamma * L_target

    L_factual    = 加权 MSE on RAW(默认开启 factual_balance)：
                    treatment 样本权重 w_t = n_ctrl/n_treat ≈ 3.5，control 权重 1
                    L_factual = sum_i[ w_i * (y-q_obs_i)^2 ] / sum_i[ w_i ]
                    → 等价于 (mean_treated + mean_control)/2，两组贡献均衡、量级稳定
                    (关闭时退回 causalml 原版不加权 mean)
    L_propensity = BCE(e_logit, T)                        (学选择机制)
    L_target     = mean[ (y - (q_obs + eps*H))^2 ]        (MSE on RAW scale，TMLE targeting)
                    注意：target loss 不加权——它是 AIPW 影响函数的最小二乘，加权破坏无偏性

    q1/q0 是 outcome head 的 RAW 输出(无 sigmoid，activation=None)，与 causalml 一致。
    RAW 尺度修复对齐了 causalml，但实测证明 eps≈0 的根因不是尺度，而是最小二乘
    正规方程让残差 (y-q_obs) 与 H(t,x) 正交——见下方"训练模式"。

训练模式 (target_mode)
--------------------------------------------------------------------------------
    joint      : 原联合训练，target loss 同时更新 q 与 eps，eps 会被 q 吸收(不可识别)。
    detach     : 计算 target loss 时 detach(q_obs) 与 detach(H)，梯度只回传 eps。
    two_stage  : (默认,推荐) 阶段1 gamma=0 只训 factual+beta*propensity 到早停，固定 q/e；
                 阶段2【废弃训练集梯度下降】，改在【验证集】上直接求 TMLE 一步更新的
                 解析最优解 eps* = Σ_val H·(y-q_obs) / Σ_val H²。
                 验证集不参与 q 的训练，q 不会把 eps*H 吸收掉——这是 targeted
                 从"减分"翻转为"加分"的关键；闭式解无迭代、无学习率，完全可复现。

targeting step (TMLE, 与 DR-Learner 的 AIPW 影响函数同根)
--------------------------------------------------------------------------------
    clever covariate:  H(x,t) = t/e(x) - (1-t)/(1-e(x))
    targeted outcome:  q_tilde_t(x) = q_t(x) + eps * H(x,t)

    two_stage 下 eps 由验证集闭式解给出（非梯度下降）：
        eps* = Σ_val H·(y-q_obs) / Σ_val H²
    targeted CATE：
        tau_tilde(x) = q1 - q0 + clip( eps*[1/e + 1/(1-e)], ±target_clip_mult*|ATE_ref| )
    ATE_ref 取验证集上的 AIPW ATE（对"真实 ATE"的稳健代理）；修正项默认裁到
    ±5*|ATE_ref|，防止 e→0/1 时 1/e 爆炸破坏 tau 排序（兜底安全网）。

工程细节
--------------------------------------------------------------------------------
- e 用平滑 (sigmoid(logp)+eps_clip)/(1+2*eps_clip) 对齐 causalml 的 (t+0.01)/1.02，
  保证 e∈[0.01,0.99]；H clip 到 [-clever_clip, clever_clip] 防 1/e 爆炸。
- 验证集按 treatment 分层抽样（各层按 val_fraction 抽），保持 train 的 ~22% 处理组占比，
  使 val factual MSE 稳定、early stopping 不因比例波动选到次优模型；同一验证集也用于
  闭式解 eps 与 ATE_ref（均不回传梯度到权重，复用风险低）。
- joint/detach 模式下 H 保留对 e 的梯度，与官方联合优化口径一致；two_stage 阶段1 gamma=0。
- early stopping 只看 val factual MSE(与训练 loss 同口径)。
- 两个预测口径都保留：predict_uplift 给 untargeted tau=q1-q0(RAW 尺度，与官方 ITE 一致)，
  predict_uplift_targeted 给 TMLE 修正后的 tau_tilde。run 脚本把两者都纳入评估。

接口（与 tarnet / cfrnet / dml2 同构）
--------------------------------------------------------------------------------
    model = build_dragonnet("DragonNet", n_features, ...)
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
    model.predict_uplift_targeted(X) -> ndarray(tau_tilde)
诊断属性: history_(每轮 bce/prop/target/val_bce), tau_train_, mean_tau_train_,
          z_train_, prop_train_(网络自估 e), epsilon_(最终 eps),
          ate_ref_(AIPW ATE 代理), target_clip_bound_(裁剪阈值),
          last_target_clip_info_(最近一次 predict 的裁剪诊断)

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
    from .tarnet import _resolve_device, _SharedRepresentation, _OutcomeHead
except ImportError:  # pragma: no cover
    from tarnet import _resolve_device, _SharedRepresentation, _OutcomeHead


class DragonNet:
    """
    DragonNet：共享表示 + 三 head(mu0/mu1/e) + TMLE targeted regularization。

    新增参数
        beta / gamma   : propensity loss / target loss 的权重，默认 beta=0.5、gamma=1.0
        eps_clip       : propensity 平滑区间，e=(sigmoid+eps_clip)/(1+2*eps_clip)，默认 0.01
        clever_clip    : clever covariate H 的裁剪绝对值，默认 100.0(causalml 不裁剪，仅作安全网)
        target_mode    : "two_stage"(默认,推荐) / "detach" / "joint"，见文件头说明
        target_epochs  : 【仅兼容保留】two_stage 已改闭式解，不再使用
        target_lr      : 【仅兼容保留】two_stage 已改闭式解，不再使用
        target_clip_mult: 靶向修正项幅度裁剪倍数（×|ATE_ref|），默认 5.0
        factual_balance: factual loss 是否按 n_ctrl/n_treat 加权 treatment 组，默认 True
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
        epochs: int = 500,
        patience: int = 50,
        val_fraction: float = 0.1,
        grad_clip: float = 5.0,
        beta: float = 0.5,
        gamma: float = 1.0,
        eps_clip: float = 0.01,
        clever_clip: float = 100.0,
        target_mode: str = "two_stage",
        target_epochs: int = 100,
        target_lr: float = 1e-2,
        target_clip_mult: float = 5.0,
        factual_balance: bool = True,
        use_gpu: bool = True,
        device=None,
        seed: int = 42,
        verbose: bool = True,
    ):
        if not 0.0 <= val_fraction < 1.0:
            raise ValueError("val_fraction 必须在 [0,1)")
        if not 0.0 < eps_clip < 0.5:
            raise ValueError("eps_clip 必须在 (0,0.5)")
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
        self.gamma = float(gamma)
        self.eps_clip = float(eps_clip)
        self.clever_clip = float(clever_clip)
        if target_mode not in ("two_stage", "detach", "joint"):
            raise ValueError("target_mode 必须是 two_stage / detach / joint")
        self.target_mode = target_mode
        self.target_epochs = int(target_epochs)
        self.target_lr = float(target_lr)
        self.target_clip_mult = float(target_clip_mult)
        if self.target_clip_mult <= 0:
            raise ValueError("target_clip_mult 必须 > 0")
        self.factual_balance = bool(factual_balance)
        self.w_treatment_ = None  # fit 时按 n_ctrl/n_treat 计算
        self.val_t_frac_ = None   # fit 时记录验证集 treatment 占比（分层抽样校验）
        self.seed = int(seed)
        self.verbose = bool(verbose)
        self.device = torch.device(device if device is not None else _resolve_device(use_gpu))

        self.shared = None
        self.head1 = None
        self.head0 = None
        self.prop_head = None
        self.epsilon = None
        self.mean_ = None
        self.std_ = None
        self.history_: list[dict] = []
        self.tau_train_ = None
        self.mean_tau_train_ = None
        self.z_train_ = None
        self.prop_train_ = None
        self.epsilon_ = None
        self.epsilon_stage1_ = None   # two_stage: 阶段1结束(求解闭式解前)的 epsilon
        self.stage2_history_: list[dict] = []  # two_stage: 闭式解结果（单行，兼容旧 trace）
        self.ate_ref_ = None         # 验证集 AIPW ATE，作为"真实 ATE"的稳健代理
        self.target_clip_bound_ = None  # target_clip_mult * |ate_ref_|
        self.last_target_clip_info_ = None  # 最近一次 predict_uplift_targeted 的裁剪诊断

    # -------------------------------------------------------------------------
    # 网络与工具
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
        self.prop_head = _OutcomeHead(self.representation_dim, self.head_dim, self.dropout).to(self.device)
        # causalml EpsilonLayer 用 RandomNormal 初始化；zeros 会让 targeting 卡在起点
        self.epsilon = nn.Parameter(torch.randn(1, device=self.device) * 0.01)

    def _standardize_fit(self, X: np.ndarray):
        self.mean_ = torch.as_tensor(X.mean(axis=0), dtype=torch.float32, device=self.device)
        std = np.maximum(np.asarray(X.std(axis=0), dtype=np.float64), 1e-6)
        self.std_ = torch.as_tensor(std, dtype=torch.float32, device=self.device)

    def _to_tensor(self, X: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(X, dtype=np.float32), device=self.device)
        return (x - self.mean_) / self.std_

    def _parameters(self):
        return (list(self.shared.parameters()) + list(self.head1.parameters())
                + list(self.head0.parameters()) + list(self.prop_head.parameters())
                + [self.epsilon])

    def _propensity(self, logp: torch.Tensor) -> torch.Tensor:
        """e = (sigmoid(logp)+eps_clip)/(1+2*eps_clip)，等价 causalml 的 (t+0.01)/1.02。"""
        return (torch.sigmoid(logp) + self.eps_clip) / (1.0 + 2.0 * self.eps_clip)

    def _clever(self, logp: torch.Tensor, tb: torch.Tensor) -> torch.Tensor:
        """clever covariate H = t/e - (1-t)/(1-e)，保留对 e 的梯度，H 已 clip。"""
        e = self._propensity(logp)
        h = tb / e - (1.0 - tb) / (1.0 - e)
        return h.clamp(-self.clever_clip, self.clever_clip)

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

        self._init_network()
        self._standardize_fit(X)

        x_all = self._to_tensor(X)
        y_all = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        t_all = torch.as_tensor(t, dtype=torch.float32, device=self.device)
        n = x_all.shape[0]

        if self.val_fraction > 0 and n > 1000:
            # treatment 分层抽样：各层按同一 val_fraction 取，保证 val 的 T 占比 ≈ train(~22%)。
            # 纯随机划分在 T 仅 22% 时会让 val 比例波动，直接扰动 val factual MSE 与早停选择；
            # 分层后用于闭式解 eps 的 H 分布也更稳定、实验可复现。
            rng_split = np.random.default_rng(self.seed)
            tr_parts, val_parts = [], []
            for tval in (0.0, 1.0):
                idx_t = np.flatnonzero(t == tval)
                rng_split.shuffle(idx_t)
                n_val_t = int(round(len(idx_t) * self.val_fraction))
                n_val_t = min(max(n_val_t, 1 if len(idx_t) > 1 else 0), len(idx_t))
                val_parts.append(idx_t[:n_val_t])
                tr_parts.append(idx_t[n_val_t:])
            val_np = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.int64)
            tr_np = np.concatenate(tr_parts)
            rng_split.shuffle(val_np)
            rng_split.shuffle(tr_np)
            val_idx = torch.as_tensor(val_np, dtype=torch.long, device=self.device)
            tr_idx = torch.as_tensor(tr_np, dtype=torch.long, device=self.device)
        else:
            all_idx = torch.arange(n, device=self.device)
            tr_idx, val_idx = all_idx, all_idx[:0]
        x_tr, y_tr, t_tr = x_all[tr_idx], y_all[tr_idx], t_all[tr_idx]
        self.val_t_frac_ = (float(t_all[val_idx].mean())
                            if val_idx.numel() > 0 else float(t_all.mean()))

        # factual loss 组间均衡：treatment 权重 = n_ctrl/n_treat，control 权重 = 1
        # 只在 train split 上算，不碰 val（避免泄漏）；target/propensity loss 不加权
        if self.factual_balance:
            n_treat = float((t_tr == 1).sum())
            n_ctrl = float((t_tr == 0).sum())
            self.w_treatment_ = n_ctrl / max(n_treat, 1.0)
        else:
            self.w_treatment_ = 1.0

        opt = torch.optim.Adam(self._parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best_loss, best_state, bad_epochs = float("inf"), None, 0
        self.history_ = []
        # two_stage 阶段1 关闭 target loss（gamma=0），只训 factual+propensity 得到固定 q/e
        stage1_gamma = 0.0 if self.target_mode == "two_stage" else self.gamma

        for epoch in range(1, self.epochs + 1):
            epoch_t0 = time.perf_counter()
            self.shared.train(); self.head1.train(); self.head0.train(); self.prop_head.train()
            perm = torch.randperm(x_tr.shape[0], device=self.device)
            bce_sum, prop_sum, target_sum, n_batch = 0.0, 0.0, 0.0, 0
            for start in range(0, x_tr.shape[0], self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb, yb, tb = x_tr[idx], y_tr[idx], t_tr[idx]

                z = self.shared(xb)
                # RAW output（无 sigmoid），与 causalml 的 activation=None 一致
                q1, q0, logp = self.head1(z), self.head0(z), self.prop_head(z)

                # factual MSE on RAW（只对观测组），对齐 causalml regression_loss
                # factual_balance: 每样本权重 w_i = t*w_t+(1-t)，按 sum(w_i) 归一化
                # → 等价于 (mean_treated + mean_control)/2，两组贡献均衡
                factual = (F.mse_loss(q1, yb, reduction="none") * tb
                           + F.mse_loss(q0, yb, reduction="none") * (1.0 - tb))
                if self.factual_balance:
                    wb = tb * self.w_treatment_ + (1.0 - tb)
                    factual_loss = (factual * wb).sum() / wb.sum().clamp(min=1.0)
                else:
                    factual_loss = factual.mean()

                # propensity BCE（网络自学选择机制）
                prop_loss = F.binary_cross_entropy_with_logits(logp, tb)

                # TMLE targeting on RAW scale：q_tilde = q_obs + eps * H
                # detach 模式：q_obs / H 断开梯度，target loss 只推 epsilon；
                # joint / two_stage(阶段1 gamma=0)：维持原路径。
                h = self._clever(logp, tb)
                q_obs = tb * q1 + (1.0 - tb) * q0
                if self.target_mode == "detach":
                    h = h.detach()
                    q_obs = q_obs.detach()
                q_tilde = q_obs + self.epsilon * h
                target_loss = F.mse_loss(q_tilde, yb)

                loss = factual_loss + self.beta * prop_loss + stage1_gamma * target_loss

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._parameters(), self.grad_clip)
                opt.step()

                bce_sum += float(factual_loss.detach())
                prop_sum += float(prop_loss.detach())
                target_sum += float(target_loss.detach())
                n_batch += 1

            # 验证只看 factual MSE（与训练 loss 同口径，保证 early stop 公平）
            if val_idx.numel() > 0:
                self.shared.eval(); self.head1.eval(); self.head0.eval(); self.prop_head.eval()
                with torch.no_grad():
                    zv = self.shared(x_all[val_idx])
                    q1v, q0v = self.head1(zv), self.head0(zv)
                    yv, tv = y_all[val_idx], t_all[val_idx]
                    mse_v = (F.mse_loss(q1v, yv, reduction="none") * tv
                             + F.mse_loss(q0v, yv, reduction="none") * (1.0 - tv))
                    if self.factual_balance:
                        wv = tv * self.w_treatment_ + (1.0 - tv)
                        val_loss = float((mse_v * wv).sum() / wv.sum().clamp(min=1.0))
                    else:
                        val_loss = float(mse_v.mean())
            else:
                val_loss = bce_sum / max(1, n_batch)

            nb = max(1, n_batch)
            rec = dict(epoch=epoch, train_loss=(bce_sum + self.beta * prop_sum + self.gamma * target_sum) / nb,
                       bce=bce_sum / nb, prop=prop_sum / nb, target=target_sum / nb,
                       val_bce=val_loss)  # bce 字段实际是 factual MSE（保留字段名以兼容 run 脚本）
            self.history_.append(rec)
            if self.verbose:
                elapsed = time.perf_counter() - epoch_t0
                marker = " *" if val_loss < best_loss - 1e-6 else ""
                print(f"    epoch {epoch:3d}/{self.epochs} "
                      f"bce={rec['bce']:.5f} prop={rec['prop']:.5f} "
                      f"target={rec['target']:.5f} val={val_loss:.5f} "
                      f"| {elapsed:5.1f}s{marker}", flush=True)

            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {
                    "shared": copy.deepcopy(self.shared.state_dict()),
                    "head1": copy.deepcopy(self.head1.state_dict()),
                    "head0": copy.deepcopy(self.head0.state_dict()),
                    "prop": copy.deepcopy(self.prop_head.state_dict()),
                    "epsilon": self.epsilon.detach().clone(),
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
            self.prop_head.load_state_dict(best_state["prop"])
            with torch.no_grad():
                self.epsilon.copy_(best_state["epsilon"])

        # ============ 阶段2：验证集闭式解 epsilon + ATE_ref ============
        # 网络已加载 best_state。一次前向（val 优先，无 val 则退化到 train）同时产出
        # q_obs/H（闭式解用）与 q1/q0/e（AIPW ATE_ref 用），不回传任何梯度到权重。
        eval_idx = val_idx if val_idx.numel() > 0 else tr_idx
        eval_tag = "val" if val_idx.numel() > 0 else "train(no-val)"
        self.shared.eval(); self.head1.eval(); self.head0.eval(); self.prop_head.eval()
        q1_chunks, q0_chunks, e_chunks = [], [], []
        q_obs_chunks, h_chunks = [], []
        with torch.no_grad():
            for start in range(0, eval_idx.numel(), 65536):
                sub = eval_idx[start:start + 65536]
                zc = self.shared(x_all[sub])
                q1c, q0c, lpc = self.head1(zc), self.head0(zc), self.prop_head(zc)
                tc = t_all[sub]
                q1_chunks.append(q1c)
                q0_chunks.append(q0c)
                e_chunks.append(self._propensity(lpc))
                q_obs_chunks.append(tc * q1c + (1.0 - tc) * q0c)
                h_chunks.append(self._clever(lpc, tc))
        q1_e = torch.cat(q1_chunks)
        q0_e = torch.cat(q0_chunks)
        e_e = torch.cat(e_chunks)
        q_obs_e = torch.cat(q_obs_chunks)
        h_e = torch.cat(h_chunks)
        y_e, t_e = y_all[eval_idx], t_all[eval_idx]

        # ATE_ref：验证集 AIPW（双重稳健），作为"真实 ATE"的稳健代理，供修正项裁剪使用
        psi = ((q1_e - q0_e) + t_e * (y_e - q1_e) / e_e
               - (1.0 - t_e) * (y_e - q0_e) / (1.0 - e_e))
        self.ate_ref_ = float(psi.mean())
        self.target_clip_bound_ = max(self.target_clip_mult * abs(self.ate_ref_), 1e-6)

        if self.target_mode == "two_stage":
            self.epsilon_stage1_ = float(self.epsilon.detach())
            # TMLE 一步更新的正规方程：Σ H·(y - q_obs - eps*H) = 0 → eps* = ΣH(y-q_obs)/ΣH²
            num = float(((y_e - q_obs_e) * h_e).sum())
            den = float((h_e * h_e).sum())
            eps_closed = num / max(den, 1e-8)
            with torch.no_grad():
                self.epsilon.fill_(eps_closed)
            self.stage2_history_ = [dict(
                epoch=1,
                target=float(F.mse_loss(q_obs_e + eps_closed * h_e, y_e)),
                epsilon=eps_closed,
                split=eval_tag,
                numerator=num,
                denominator=den,
            )]
            if self.verbose:
                print(f"    [stage2] closed-form eps on {eval_tag}: {eps_closed:+.6f} "
                      f"(num={num:+.6f}, den={den:.4f}), "
                      f"eps_stage1={self.epsilon_stage1_:+.6f}", flush=True)
        else:
            self.stage2_history_ = []

        self.tau_train_ = self.predict_uplift(X)
        self.mean_tau_train_ = float(self.tau_train_.mean())
        self.epsilon_ = float(self.epsilon.detach())
        self.shared.eval(); self.prop_head.eval()
        with torch.no_grad():
            z_all = self.shared(self._to_tensor(X))
            self.z_train_ = z_all.cpu().numpy()
            self.prop_train_ = self._propensity(self.prop_head(z_all)).cpu().numpy()
        return self

    # -------------------------------------------------------------------------
    # predict
    # -------------------------------------------------------------------------
    def _forward_parts(self, X) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """分块返回 RAW (q1, q0, e)，降低显存峰值；q 不做 sigmoid（对齐 causalml）。"""
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        q1 = np.empty(n, dtype=np.float64)
        q0 = np.empty(n, dtype=np.float64)
        ee = np.empty(n, dtype=np.float64)
        chunk = 65536
        self.shared.eval(); self.head1.eval(); self.head0.eval(); self.prop_head.eval()
        with torch.no_grad():
            for start in range(0, n, chunk):
                z = self.shared(self._to_tensor(X[start:start + chunk]))
                q1[start:start + chunk] = self.head1(z).cpu().numpy()
                q0[start:start + chunk] = self.head0(z).cpu().numpy()
                ee[start:start + chunk] = self._propensity(self.prop_head(z)).cpu().numpy()
        return q1, q0, ee

    def predict_uplift(self, X) -> np.ndarray:
        """untargeted CATE = q1 - q0（RAW 尺度，与 causalml predict_tau 一致，不裁剪）。"""
        if self.shared is None:
            raise RuntimeError("请先调用 fit")
        q1, q0, _ = self._forward_parts(X)
        return q1 - q0

    def predict_uplift_targeted(self, X) -> np.ndarray:
        """TMLE targeted CATE = q1-q0 + clip(eps*[1/e+1/(1-e)], ±target_clip_mult*|ATE_ref|)。"""
        if self.shared is None:
            raise RuntimeError("请先调用 fit")
        q1, q0, e = self._forward_parts(X)
        e = np.clip(e, self.eps_clip, 1.0 - self.eps_clip)
        corr_raw = self.epsilon_ * (1.0 / e + 1.0 / (1.0 - e))
        bound = self.target_clip_bound_ if self.target_clip_bound_ is not None else np.inf
        corr = np.clip(corr_raw, -bound, bound)
        self.last_target_clip_info_ = dict(
            bound=float(bound),
            n_clipped=int(np.sum(np.abs(corr_raw) > bound)) if np.isfinite(bound) else 0,
            n_total=int(corr_raw.size),
            max_abs_raw=float(np.max(np.abs(corr_raw))) if corr_raw.size else 0.0,
        )
        return (q1 - q0) + corr


# ==============================================================================
# 工厂 / 注册表
# ==============================================================================

DRAGON_MODELS = {
    "DragonNet": dict(beta=0.5, gamma=1.0),
}


def build_dragonnet(name: str, n_features: int, *, use_gpu: bool = True,
                    seed: int = 42, verbose: bool = True,
                    beta: float | None = None, gamma: float | None = None,
                    target_mode: str | None = None, target_epochs: int | None = None,
                    target_lr: float | None = None, target_clip_mult: float | None = None,
                    factual_balance: bool | None = None,
                    **net_kwargs) -> DragonNet:
    """
    按名字构造 DragonNet。name ∈ DRAGON_MODELS。
    beta/gamma/target_clip_mult 显式传入时覆盖注册表默认值（供网格搜索）。
    """
    if name not in DRAGON_MODELS:
        raise ValueError(f"未知模型: {name}，可选 {list(DRAGON_MODELS)}")
    cfg = dict(DRAGON_MODELS[name])
    cfg.update(net_kwargs)
    if beta is not None:
        cfg["beta"] = float(beta)
    if gamma is not None:
        cfg["gamma"] = float(gamma)
    if target_mode is not None:
        cfg["target_mode"] = target_mode
    if target_epochs is not None:
        cfg["target_epochs"] = int(target_epochs)
    if target_lr is not None:
        cfg["target_lr"] = float(target_lr)
    if target_clip_mult is not None:
        cfg["target_clip_mult"] = float(target_clip_mult)
    if factual_balance is not None:
        cfg["factual_balance"] = bool(factual_balance)
    return DragonNet(n_features=n_features, use_gpu=use_gpu, seed=seed,
                     verbose=verbose, **cfg)
