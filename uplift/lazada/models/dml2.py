"""
dml2.py — DR-Learner (Doubly Robust Learner) Uplift 模型
================================================================================
作用
----
实现 DR-Learner（Kennedy 2020, "Optimal doubly robust estimation of
heterogeneous causal effects"）—— 与 dml.py 的 R-Learner **并列的另一条
正交化路线**。作为 benchmark 平台的第三类模型，三者（元学习 / R-Learner /
DR-Learner）在同一把尺子上对比。

与 R-Learner（dml.py）的核心区别
--------------------------------------------------------------------------------
R-Learner 用 Robinson 正交化：Ỹ=Y-m(X), T̃=T-e(X)，
    pseudo = Ỹ/T̃，权重 = T̃²，只需 2 个 nuisance（m, e）。

DR-Learner 用 **AIPW / 影响函数伪结果**，需要 3 个 nuisance：
    μ1(X)=E[Y|X,T=1], μ0(X)=E[Y|X,T=0], e(X)=P(T=1|X)
    对每个样本构造双稳健伪结果（doubly robust pseudo outcome）：

        φ_i = μ1(x_i) - μ0(x_i)
              + T_i · (Y_i - μ1(x_i)) / e(x_i)
              - (1 - T_i) · (Y_i - μ0(x_i)) / (1 - e(x_i))

双稳健性（Double Robustness）
--------------------------------------------------------------------------------
E[φ|X] = τ(X) 只要满足以下**任一**条件：
    (a) e(x) 估计正确（propensity 对），或
    (b) μ1(x)、μ0(x) 估计正确（outcome 对）。
即允许其中一个模型估错，伪结果仍无偏 —— 这正是它相对 R-Learner 和
T-Learner 的理论优势，尤其适合 Lazada 这种 propensity 高度可预测的场景。

两种估计量
--------------------------------------------------------------------------------
1) ATE（AIPW，双稳健 + 影响函数推断）
        τ̂_ATE = mean(φ_i)
   因 φ 本身就是 ATE 的影响函数，SE = std(φ) / sqrt(n)，95%CI = τ̂ ± 1.96·SE。

2) CATE（DR-Learner 第二步）
        τ̂(X) = E[φ | X]，即对 φ 直接做加权/普通回归（本实现用普通回归，
        Kennedy 原文的 DR-Learner 即对伪结果做非参数回归，不额外乘 T̃² 权重）。

交叉拟合
--------------------------------------------------------------------------------
μ1/μ0/e 全部用 K 折 OOF 预测构造 φ，避免自预测过拟合偏差（noCF 变体作对照）。
propensity 分母 clip 到 [clip_e, 1-clip_e] 防止 IPW 爆炸；φ 再 clip 到
±pseudo_clip 做稳健保护（DR 伪结果的 IPW 项方差大，尾部可能很重）。

能解决什么、不能解决什么
--------------------------------------------------------------------------------
✓ 双稳健：e 或 μ 任一正确即可无偏估计 ATE/CATE 伪结果
✓ cross-fitting 消除自预测偏差
✗ 同样不能直接消除 train→test 样本分布漂移（那是 IDUM / 重要性加权的任务）

接口（与 meta_learners / dml 完全一致）
--------------------------------------------------------------------------------
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
额外诊断: model.ate_, model.ate_se_, model.ate_ci95_,
          model.oof_propensity_, model.oof_mu1_, model.oof_mu0_,
          model.dR_pseudo_, model.summary()

base 模型统一用 XGBoost（复用 meta_learners 工厂），GPU 自适应。
依赖: numpy, scikit-learn(KFold), xgboost
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

# 复用 meta_learners 的 XGB 工厂与工具（兼容包导入 / 直接导入两种路径）
try:
    from .meta_learners import build_xgb_estimator, _positive_proba, _check_xy
except ImportError:  # pragma: no cover
    from meta_learners import build_xgb_estimator, _positive_proba, _check_xy


class DRLearner:
    """
    DR-Learner：AIPW 双稳健伪结果 + 直接回归 CATE。

    参数
        n_folds        : cross-fitting 折数；1 表示关闭交叉拟合（仅作对照）
        clip_e         : propensity 分母裁剪下限，防止 1/e 爆炸
        pseudo_clip    : DR 伪结果 φ 的裁剪边界（IPW 尾部稳健保护）
        use_crossfit   : 是否启用交叉拟合
        use_gpu        : XGBoost 是否尝试 GPU
        seed           : 随机种子
        **xgb_kwargs   : 透传给 XGBoost（n_estimators / max_depth 等）
    """

    def __init__(
        self,
        *,
        n_folds: int = 5,
        clip_e: float = 0.01,
        pseudo_clip: float = 5.0,
        use_crossfit: bool = True,
        use_gpu: bool = True,
        seed: int = 42,
        **xgb_kwargs,
    ):
        if n_folds < 1:
            raise ValueError("n_folds 必须 >= 1")
        if not (0.0 < clip_e < 0.5):
            raise ValueError("clip_e 必须在 (0, 0.5) 区间")
        self.n_folds = n_folds
        self.clip_e = clip_e
        self.pseudo_clip = pseudo_clip
        self.use_crossfit = use_crossfit
        self.use_gpu = use_gpu
        self.seed = seed
        self.xgb_kwargs = xgb_kwargs

        # fit 后填充
        self.tau_model = None
        self.ate_ = None
        self.ate_se_ = None
        self.ate_ci95_ = None
        self.oof_propensity_ = None   # ê(X)
        self.oof_mu1_ = None          # μ̂1(X)
        self.oof_mu0_ = None          # μ̂0(X)
        self.dr_pseudo_ = None        # φ

    # -------------------------------------------------------------------------
    # 工具：构造 nuisance 估计器（Y 二值 -> 分类；μ1/μ0/e 均为概率输出）
    # -------------------------------------------------------------------------
    def _new_estimator(self, seed_offset: int):
        return build_xgb_estimator(
            "classify",
            use_gpu=self.use_gpu,
            seed=self.seed + seed_offset,
            **self.xgb_kwargs,
        )

    # -------------------------------------------------------------------------
    # fit
    # -------------------------------------------------------------------------
    def fit(self, X, y, t):
        X, y, t = _check_xy(X, y, t)
        n = X.shape[0]

        e_oof = np.zeros(n, dtype=np.float64)
        mu1_oof = np.zeros(n, dtype=np.float64)
        mu0_oof = np.zeros(n, dtype=np.float64)

        if self.use_crossfit and self.n_folds > 1:
            kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
            for fold, (tr, va) in enumerate(kf.split(X)):
                # --- e(X) = P(T=1|X) ---
                eg = self._new_estimator(100 + fold)
                eg.fit(X[tr], t[tr])
                e_oof[va] = _positive_proba(eg, X[va])

                # --- μ1(X) = E[Y|X,T=1]：只用训练折里的 treatment 样本 ---
                tr_t = tr[t[tr] == 1]
                m1 = self._new_estimator(200 + fold)
                m1.fit(X[tr_t], y[tr_t])
                mu1_oof[va] = _positive_proba(m1, X[va])

                # --- μ0(X) = E[Y|X,T=0]：只用训练折里的 control 样本 ---
                tr_c = tr[t[tr] == 0]
                m0 = self._new_estimator(300 + fold)
                m0.fit(X[tr_c], y[tr_c])
                mu0_oof[va] = _positive_proba(m0, X[va])
        else:
            # 对照：in-sample 拟合（DR-Learner 正交化要消除的正是这种自预测偏差）
            eg = self._new_estimator(100)
            eg.fit(X, t)
            e_oof[:] = _positive_proba(eg, X)

            m1 = self._new_estimator(200)
            m1.fit(X[t == 1], y[t == 1])
            mu1_oof[:] = _positive_proba(m1, X)

            m0 = self._new_estimator(300)
            m0.fit(X[t == 0], y[t == 0])
            mu0_oof[:] = _positive_proba(m0, X)

        #------------------------------------------------------------------
        # 构造 AIPW 双稳健伪结果 φ
        #   φ = μ1 - μ0 + T·(Y-μ1)/e - (1-T)·(Y-μ0)/(1-e)
        #------------------------------------------------------------------
        e_clipped = np.clip(e_oof, self.clip_e, 1.0 - self.clip_e)
        yf = y.astype(np.float64)
        tf = t.astype(np.float64)

        phi = (
            (mu1_oof - mu0_oof)
            + tf * (yf - mu1_oof) / e_clipped
            - (1.0 - tf) * (yf - mu0_oof) / (1.0 - e_clipped)
        )
        phi = np.clip(phi, -self.pseudo_clip, self.pseudo_clip)

        #------------------------------------------------------------------
        # 1) ATE（AIPW = mean(φ)，φ 即影响函数）
        #------------------------------------------------------------------
        ate = float(np.mean(phi))
        se = float(np.std(phi, ddof=1) / np.sqrt(n))
        ci95 = (ate - 1.96 * se, ate + 1.96 * se)

        #------------------------------------------------------------------
        # 2) CATE：对 φ 直接回归（DR-Learner 第二步，不加 T̃² 权重）
        #------------------------------------------------------------------
        self.tau_model = build_xgb_estimator(
            "regress", use_gpu=self.use_gpu, seed=self.seed + 400, **self.xgb_kwargs
        )
        self.tau_model.fit(X, phi)

        self.ate_, self.ate_se_, self.ate_ci95_ = ate, se, ci95
        self.oof_propensity_ = e_oof
        self.oof_mu1_, self.oof_mu0_ = mu1_oof, mu0_oof
        self.dr_pseudo_ = phi
        return self

    # -------------------------------------------------------------------------
    # predict
    # -------------------------------------------------------------------------
    def predict_uplift(self, X) -> np.ndarray:
        if self.tau_model is None:
            raise RuntimeError("请先调用 fit")
        X = np.asarray(X, dtype=np.float32)
        return np.clip(
            np.asarray(self.tau_model.predict(X), dtype=np.float64), -1.0, 1.0
        )

    # -------------------------------------------------------------------------
    # 诊断摘要
    # -------------------------------------------------------------------------
    def summary(self) -> dict:
        if self.ate_ is None:
            raise RuntimeError("请先调用 fit")
        return dict(
            ate=self.ate_,
            ate_se=self.ate_se_,
            ci95_lo=self.ate_ci95_[0],
            ci95_hi=self.ate_ci95_[1],
            phi_min=float(self.dr_pseudo_.min()),
            phi_max=float(self.dr_pseudo_.max()),
        )


# ==============================================================================
# 工厂 & 注册表（与 meta_learners / dml 保持同构）
# ==============================================================================

DR_MODELS = {
    "DR-Learner": dict(use_crossfit=True),
    # 对照：关闭交叉拟合，观察自预测偏差对 ATE 的影响（默认不跑）
    "DR-Learner-noCF": dict(use_crossfit=False),
}


def build_dr_model(
    name: str = "DR-Learner",
    *,
    n_folds: int = 5,
    use_gpu: bool = True,
    seed: int = 42,
    **xgb_kwargs,
) -> DRLearner:
    """按名字构造 DR-Learner 模型。name ∈ DR_MODELS。"""
    if name not in DR_MODELS:
        raise ValueError(f"未知 DR 模型: {name}，可选 {list(DR_MODELS)}")
    cfg = dict(DR_MODELS[name])
    cfg.update(xgb_kwargs)
    return DRLearner(n_folds=n_folds, use_gpu=use_gpu, seed=seed, **cfg)
