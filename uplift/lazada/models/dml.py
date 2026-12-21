"""
dml.py — Double Machine Learning (DML / R-Learner) Uplift 模型
================================================================================
作用
----
实现 DML 在异质处理效应估计中的标准落地形式：**R-Learner + K 折交叉拟合**。
作为 benchmark 平台的第二类模型，与元学习 baseline（S/T/X-Learner）在
**同一把尺子**上对比。

为什么 DML 理论上优于 T-Learner
--------------------------------------------------------------------------------
T-Learner 的 τ̂ = μ̂1 - μ̂0，两组估计误差**直接传播**，样本不平衡时小样本组
误差被放大 —— 这正是本次 baseline 里 T-Learner 几乎等于 Random 的原因之一。

DML 用 Robinson (1988) 变换把结构方程写成正交形式：

    Y - m(X) = τ(X) · (T - e(X)) + ε

其中 m(X)=E[Y|X]、e(X)=P(T=1|X) 为 nuisance。记
    Ỹ = Y - m(X),   T̃ = T - e(X)

矩条件 E[T̃ · (Ỹ - τ·T̃)] = 0 对 nuisance 的一阶误差不敏感（Neyman 正交性）：
即使 m̂、ê 有 √n 收敛速度的估计误差，它对 τ̂ 的影响是二阶小量。
再用 **cross-fitting**（K 折：用 K-1 折训 nuisance，在剩下的 1 折上取残差）
避免"自己预测自己"带来的正则化偏差。

两种估计量
--------------------------------------------------------------------------------
1) ATE（正交、可加置信区间）
        τ̂_ATE = Σ(T̃_i · Ỹ_i) / Σ(T̃_i²)
   影响函数 ψ_i = [T̃_i·Ỹ_i - τ̂·T̃_i²] / mean(T̃²)
   SE = std(ψ) / sqrt(n)，95%CI = τ̂ ± 1.96·SE
   这是本次要重点观察的诊断量：train 的 naive ATE=+4.72pp、test RCT ATE=+0.37pp，
   看 DML 正交 ATE 能否把有偏 train 的效应估计拉回合理量级。

2) CATE（R-loss，用于 uplift 排序）
   最小化  E[(Ỹ - τ(X)·T̃)²]
   等价于对 pseudo outcome p=Ỹ/T̃ 做加权回归，权重 w=T̃²。
    p 在 |T̃| 很小时会爆炸 → 分母 clip 到 min_t_resid；
    p 本身是比值量纲（非 uplift），默认不裁剪以保持 R-loss 等价性。
能解决什么、不能解决什么
--------------------------------------------------------------------------------
✓ 缓解 nuisance 估计误差 / 正则化偏差带来的效应估计偏倚
✓ cross-fitting 消除自预测过拟合偏差
✗ 不能直接消除 train→test 的样本分布漂移（那是 IDUM / 重要性加权的任务）
✗ 不产生个体级真值，test 上仍只能用聚合排序指标评估

接口（与 meta_learners 完全一致）
--------------------------------------------------------------------------------
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
额外诊断属性: model.ate_, model.ate_se_, model.ate_ci95_, model.summary()

base 模型统一用 XGBoost（复用 meta_learners 的工厂），GPU 自适应。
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


class DMLRLearner:
    """
    DML / R-Learner：正交化 ATE + R-loss CATE。

    参数
        n_folds        : cross-fitting 折数；1 表示关闭交叉拟合（仅作对照实验）
        min_t_resid    : T̃ 分母的最小裁剪值，防止 pseudo outcome 爆炸
        pseudo_clip    : pseudo outcome 的裁剪边界
        use_gpu        : XGBoost 是否尝试 GPU
        seed           : 随机种子
        **xgb_kwargs   : 透传给 XGBoost（n_estimators / max_depth 等）
    """

    def __init__(
        self,
        *,
        n_folds: int = 5,
        min_t_resid: float = 0.05,
        pseudo_clip: float = None,
        use_crossfit: bool = True,
        use_gpu: bool = True,
        seed: int = 42,
        **xgb_kwargs,
    ):
        if n_folds < 1:
            raise ValueError("n_folds 必须 >= 1")
        self.n_folds = n_folds
        self.min_t_resid = min_t_resid
        self.pseudo_clip = pseudo_clip
        self.use_crossfit = use_crossfit
        self.use_gpu = use_gpu
        self.seed = seed
        self.xgb_kwargs = xgb_kwargs

        # fit 后填充
        self.cate_model = None
        self.ate_ = None
        self.ate_se_ = None
        self.ate_ci95_ = None
        self.oof_propensity_ = None   # ê(X) 的 out-of-fold 预测
        self.oof_outcome_ = None      # m̂(X) 的 out-of-fold 预测

    # -------------------------------------------------------------------------
    # 工具：构造 nuisance 估计器（分类任务：Y 与 T 均为二值）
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

        e_oof = np.zeros(n, dtype=np.float64)  # propensity OOF
        m_oof = np.zeros(n, dtype=np.float64)  # outcome OOF

        if self.use_crossfit and self.n_folds > 1:
            kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
            for fold, (tr, va) in enumerate(kf.split(X)):
                # --- e(X) = P(T=1|X) ---
                eg = self._new_estimator(100 + fold)
                eg.fit(X[tr], t[tr])
                e_oof[va] = _positive_proba(eg, X[va])

                # --- m(X) = E[Y|X] ---
                mg = self._new_estimator(200 + fold)
                mg.fit(X[tr], y[tr])
                m_oof[va] = _positive_proba(mg, X[va])
        else:
            # 对照：in-sample 拟合（DML 正交化要消除的就是这种自预测偏差）
            eg = self._new_estimator(100)
            eg.fit(X, t)
            e_oof[:] = _positive_proba(eg, X)
            mg = self._new_estimator(200)
            mg.fit(X, y)
            m_oof[:] = _positive_proba(mg, X)

        #------------------------------------------------------------------
        # 残差化
        #------------------------------------------------------------------
        eps = 1e-4
        e_oof = np.clip(e_oof, eps, 1.0 - eps)
        y_tilde = y.astype(np.float64) - m_oof
        t_tilde = t.astype(np.float64) - e_oof

        #------------------------------------------------------------------
        # 1) 正交 ATE + 影响函数标准误
        #------------------------------------------------------------------
        denom = float(np.mean(t_tilde ** 2))
        if denom <= 1e-8:
            raise RuntimeError("T̃² 均值接近 0，propensity 退化为常数，无法估计 ATE")
        ate = float(np.mean(t_tilde * y_tilde) / denom)

        psi = (t_tilde * y_tilde - ate * t_tilde ** 2) / denom
        se = float(np.std(psi, ddof=1) / np.sqrt(n))
        ci95 = (ate - 1.96 * se, ate + 1.96 * se)

        #------------------------------------------------------------------
        # 2) R-loss CATE：pseudo outcome + 权重回归
        #------------------------------------------------------------------
        sign = np.sign(t_tilde)
        safe = np.where(np.abs(t_tilde) < self.min_t_resid,
                        sign * self.min_t_resid, t_tilde)
        pseudo = y_tilde / safe
        if self.pseudo_clip is not None:  # 保留开关供消融实验
            pseudo = np.clip(pseudo, -self.pseudo_clip, self.pseudo_clip)
        weight = t_tilde ** 2  # 原始权重：|T̃| 小处自动降权

        self.cate_model = build_xgb_estimator(
            "regress", use_gpu=self.use_gpu, seed=self.seed + 300, **self.xgb_kwargs
        )
        self.cate_model.fit(X, pseudo, sample_weight=weight)

        self.ate_, self.ate_se_, self.ate_ci95_ = ate, se, ci95
        self.oof_propensity_, self.oof_outcome_ = e_oof, m_oof
        return self

    # -------------------------------------------------------------------------
    # predict
    # -------------------------------------------------------------------------
    def predict_uplift(self, X) -> np.ndarray:
        if self.cate_model is None:
            raise RuntimeError("请先调用 fit")
        X = np.asarray(X, dtype=np.float32)
        return np.clip(np.asarray(self.cate_model.predict(X), dtype=np.float64), -1.0, 1.0)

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
            propensity_oof_auc=None,  # 主流程用 sklearn 单独算，避免本模块依赖指标包
        )


# ==============================================================================
# 工厂 & 注册表（与 meta_learners 保持同构）
# ==============================================================================

DML_MODELS = {
    "DML-R": dict(use_crossfit=True),
    # 对照：关闭交叉拟合，观察自预测偏差对 ATE 的影响（默认不跑）
    "DML-R-noCF": dict(use_crossfit=False),
}


def build_dml_model(
    name: str = "DML-R",
    *,
    n_folds: int = 5,
    use_gpu: bool = True,
    seed: int = 42,
    **xgb_kwargs,
) -> DMLRLearner:
    """按名字构造 DML 模型。name ∈ DML_MODELS。"""
    if name not in DML_MODELS:
        raise ValueError(f"未知 DML 模型: {name}，可选 {list(DML_MODELS)}")
    cfg = dict(DML_MODELS[name])
    cfg.update(xgb_kwargs)
    return DMLRLearner(
        n_folds=n_folds, use_gpu=use_gpu, seed=seed, **cfg
    )
