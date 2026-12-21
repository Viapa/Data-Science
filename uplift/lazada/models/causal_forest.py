"""
causal_forest.py — 标准因果森林 (econml.dml.CausalForestDML)
================================================================================
作用
----
用 econml 官方实现的因果森林（GRF, Generalized Random Forest, C++ 内核）替换
之前手写的自研因果森林，作为 benchmark 平台的第三类模型，与元学习 /
R-Learner / DR-Learner 在**同一把尺子**上对比。

与自研 causal_forest.py 的本质区别
--------------------------------------------------------------------------------
自研版是 Wager-Athey 原始 causal tree 的纯 Python 简化实现；econml 版是 GRF
的完整工程实现，多出三项关键能力：

1. local centering：分裂前对各目标点做局部中心化，进一步降低 nuisance 估计
   误差带来的偏差，异质性估计更准。
2. adaptive kernel weights：预测时按样本与目标点「落入同一叶子的频率」加权，
   而非自研版的叶子效应简单平均，边界更平滑。
3. 个体级方差估计（inference='blb'）：每个用户的 CATE 都有标准误和置信区间。
   这对补贴决策很实用 —— 能区分「效应确实为正」和「噪声大、不确定」的用户。

两版的共同点：都用 Robinson 残差化 + cross-fitting 处理 nuisance 与选择偏差，
都不直接解决 train→test 样本分布漂移（那要靠 IDUM / 重要性加权）。

实现结构
--------------------------------------------------------------------------------
    model_y = XGBRegressor(E[Y|X])      ┐
    model_t = XGBClassifier(P(T|X))     ┘─ cv 交叉拟合（由 econml 内部完成）
                    │
                    ▼  Robinson 残差 Ỹ=Y-m(X), T̃=T-e(X)
                    ▼
    CausalForestDML(discrete_treatment=True, inference='blb')
                    │
                    ▼  const_marginal_effect(X) → τ̂(x) + 置信区间

GPU 说明
--------------------------------------------------------------------------------
✓ nuisance 的 XGBoost 可用 GPU（use_gpu=True，复用 build_xgb_estimator）
✗ GRF 森林本体是 C++ 实现，只用 CPU（econml 无 GPU 后端）
因此「部分 GPU 加速」，瓶颈在森林构建，可用 n_jobs 多线程缓解。

接口（与 meta_learners / dml / dml2 完全一致）
--------------------------------------------------------------------------------
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
    model.predict_interval(X, alpha=0.05) -> (lo, hi)   # 个体 CATE 置信区间
额外诊断: model.ate_, model.ate_se_, model.ate_ci95_,
          model.oof_propensity_, model.feature_importances_, model.summary()

依赖: numpy, scikit-learn, xgboost, econml（用户本地已安装）
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold

try:
    from .meta_learners import build_xgb_estimator, _positive_proba, _check_xy
except ImportError:  # pragma: no cover
    from meta_learners import build_xgb_estimator, _positive_proba, _check_xy


# ==============================================================================
# 主体：EconmlCausalForest
# ==============================================================================

class EconmlCausalForest:
    """
    基于 econml CausalForestDML 的标准因果森林。

    参数
        n_trees         : 森林树数量，默认 200
        max_depth       : 单棵树最大深度，默认 10
        min_samples_leaf: 叶子最小样本数，默认 20
        max_features    : 每棵树候选特征数；None=sqrt(d)
        cv              : nuisance 交叉拟合折数，默认 5
        inference       : 'blb'（可算置信区间，较慢）/ None（快，无 CI）
        n_jobs          : 并行的树构建线程数，默认 -1（用全部核）
        use_gpu         : XGBoost nuisance 是否尝试 GPU
        nuisance        : 'xgb'（XGBoost）/ 'sk'（sklearn HistGradientBoosting）
        seed            : 随机种子
        **xgb_kwargs    : 透传给 XGBoost nuisance（n_estimators/max_depth 等）
    """

    def __init__(self, *, n_trees: int = 200, max_depth: int = 10,
                 min_samples_leaf: int = 20, max_features=None,
                 cv: int = 5, inference="blb", n_jobs: int = -1,
                 use_gpu: bool = True, nuisance: str = "xgb",
                 nuisance_max_depth: int = 6,
                 seed: int = 42, **xgb_kwargs):
        self.n_trees = n_trees
        # max_depth 专指因果森林树的深度；nuisance 的深度单独用 nuisance_max_depth，
        # 两者解耦，避免同名参数在工厂/主流程间互相冲突。
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.cv = cv
        self.inference = inference
        self.n_jobs = n_jobs
        self.use_gpu = use_gpu
        self.nuisance = nuisance
        self.nuisance_max_depth = nuisance_max_depth
        self.seed = seed
        self.xgb_kwargs = xgb_kwargs

        self.est_ = None
        self.ate_ = None
        self.ate_se_ = None
        self.ate_ci95_ = None
        self.oof_propensity_ = None
        self.feature_importances_ = None

    # -------------------------------------------------------------------------
    def _build_nuisance(self, task: str, seed_offset: int):
        """构造 outcome / treatment 两个 nuisance 模型。"""
        if self.nuisance == "xgb":
            # 剔除可能被误传进来的同名键，统一用 nuisance_max_depth 控制，
            # 彻底避免 max_depth 同时作用于森林树和 nuisance 的冲突。
            kw = {k: v for k, v in self.xgb_kwargs.items() if k != "max_depth"}
            return build_xgb_estimator(
                "regress" if task == "y" else "classify",
                use_gpu=self.use_gpu, seed=self.seed + seed_offset,
                max_depth=self.nuisance_max_depth,
                **kw,
            )
        if self.nuisance == "sk":
            from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
            cls = (HistGradientBoostingClassifier if task == "t"
                   else HistGradientBoostingRegressor)
            return cls(max_iter=200, max_leaf_nodes=31, learning_rate=0.05,
                       random_state=self.seed + seed_offset)
        raise ValueError(f"未知 nuisance 类型: {self.nuisance}，可选 'xgb' / 'sk'")

    # -------------------------------------------------------------------------
    def fit(self, X, y, t):
        from econml.dml import CausalForestDML

        X, y, t = _check_xy(X, y, t)
        n = X.shape[0]

        model_y = self._build_nuisance("y", 100)
        model_t = self._build_nuisance("t", 200)

        self.est_ = CausalForestDML(
            model_y=model_y,
            model_t=model_t,
            discrete_treatment=True,
            cv=self.cv,
            n_estimators=self.n_trees,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.seed,
            inference=self.inference,
            n_jobs=self.n_jobs,
        )
        # econml 的 fit: Y, T 一维；X 为协变量矩阵（Lazada 无单独 W）
        self.est_.fit(y.astype(np.float64), t.astype(int), X=X.astype(np.float64))

        # ---- ATE + 95%CI（在 train 的 X 分布上，与 DML 口径一致）----
        ate = float(np.asarray(self.est_.ate(X.astype(np.float64))).ravel()[0])
        if self.inference is not None:
            lo, hi = self.est_.ate_interval(X.astype(np.float64), alpha=0.05)
            lo = float(np.asarray(lo).ravel()[0])
            hi = float(np.asarray(hi).ravel()[0])
            se = (hi - lo) / (2 * 1.96)
            ci95 = (lo, hi)
        else:
            se = float("nan")
            ci95 = (float("nan"), float("nan"))
        self.ate_, self.ate_se_, self.ate_ci95_ = ate, se, ci95

        # ---- feature importance（GRF 的分裂频率）----
        try:
            self.feature_importances_ = np.asarray(
                self.est_.feature_importances_, dtype=np.float64
            ).ravel()
        except Exception:
            self.feature_importances_ = np.zeros(X.shape[1], dtype=np.float64)

        # ---- propensity OOF AUC：单独算一份，诊断口径与 dml/dml2 对齐 ----
        # econml 内部虽对 model_t 做了 cross-fitting，但不直接暴露 OOF 概率，
        # 这里用相同折数重训一份纯粹用于诊断（不参与建模）。
        e_oof = np.zeros(n, dtype=np.float64)
        kf = KFold(n_splits=self.cv, shuffle=True, random_state=self.seed)
        for fold, (tr, va) in enumerate(kf.split(X)):
            eg = self._build_nuisance("t", 1000 + fold)
            eg.fit(X[tr], t[tr])
            e_oof[va] = _positive_proba(eg, X[va])
        self.oof_propensity_ = np.clip(e_oof, 1e-6, 1.0 - 1e-6)

        return self

    # -------------------------------------------------------------------------
    def predict_uplift(self, X) -> np.ndarray:
        if self.est_ is None:
            raise RuntimeError("请先调用 fit")
        X = np.asarray(X, dtype=np.float64)
        tau = np.asarray(self.est_.const_marginal_effect(X)).ravel()
        # τ 是响应率差，物理区间 [-1,1]；输出端裁剪合理（与训练目标无关）
        return np.clip(tau, -1.0, 1.0)

    # -------------------------------------------------------------------------
    def predict_interval(self, X, alpha: float = 0.05):
        """个体 CATE 的 (1-alpha) 置信区间，econml 相比自研版的核心增量。"""
        if self.est_ is None:
            raise RuntimeError("请先调用 fit")
        if self.inference is None:
            raise RuntimeError("inference=None 时无法输出置信区间")
        X = np.asarray(X, dtype=np.float64)
        lo, hi = self.est_.const_marginal_effect_interval(X, alpha=alpha)
        return np.asarray(lo).ravel(), np.asarray(hi).ravel()

    # -------------------------------------------------------------------------
    def summary(self) -> dict:
        if self.est_ is None:
            raise RuntimeError("请先调用 fit")
        return dict(
            ate=self.ate_, ate_se=self.ate_se_,
            ci95_lo=self.ate_ci95_[0], ci95_hi=self.ate_ci95_[1],
            n_trees=self.n_trees, cv=self.cv, inference=self.inference,
        )


# ==============================================================================
# 工厂 & 注册表（与 meta_learners / dml / dml2 保持同构）
# ==============================================================================

ECONML_CF_MODELS = {
    # 标准配置：blb 方差估计 + XGBoost nuisance + cross-fitting
    "EconmlCF": dict(inference="blb", nuisance="xgb"),
    # 消融：关闭方差估计（更快），用于确认 CI 开销 & 对比打分是否一致
    "EconmlCF-noInference": dict(inference=None, nuisance="xgb"),
    # 消融：nuisance 换成 sklearn HGB，观察 base 模型对结果的影响
    "EconmlCF-skNuisance": dict(inference="blb", nuisance="sk"),
}


def build_econml_causal_forest(
    name: str = "EconmlCF",
    *,
    n_trees: int = 200,
    max_depth: int = 10,
    min_samples_leaf: int = 20,
    cv: int = 5,
    n_jobs: int = -1,
    use_gpu: bool = True,
    nuisance_max_depth: int = 6,
    seed: int = 42,
    **xgb_kwargs,
) -> EconmlCausalForest:
    """按名字构造 econml 因果森林。name ∈ ECONML_CF_MODELS。

    注意：max_depth 控制森林树深度；nuisance（XGBoost）深度用 nuisance_max_depth，
    两者刻意解耦，避免同名关键字参数重复传入。
    """
    if name not in ECONML_CF_MODELS:
        raise ValueError(
            f"未知 econml 因果森林模型: {name}，可选 {list(ECONML_CF_MODELS)}"
        )
    cfg = dict(ECONML_CF_MODELS[name])
    # 防御：若 xgb_kwargs 里混入了 max_depth，移除，统一走 nuisance_max_depth
    xgb_kwargs.pop("max_depth", None)
    return EconmlCausalForest(
        n_trees=n_trees, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, cv=cv,
        n_jobs=n_jobs, use_gpu=use_gpu, seed=seed,
        nuisance_max_depth=nuisance_max_depth,
        **cfg, **xgb_kwargs,
    )


# ==============================================================================
# 合成数据自检：python lazada/models/causal_forest.py
# ==============================================================================

def _self_test():
    rng = np.random.default_rng(0)
    n, d = 3000, 6
    X = rng.normal(size=(n, d)).astype(np.float32)
    tau_true = 0.05 * np.tanh(X[:, 0]) + 0.03 * X[:, 1] ** 2 - 0.01
    e = 1.0 / (1.0 + np.exp(-(2.0 * X[:, 0] - 0.5)))
    t = (rng.random(n) < e).astype(int)
    p0 = 0.05 + 0.02 * X[:, 2]
    y = (rng.random(n) < (p0 + t * tau_true)).astype(int)

    print("=" * 70)
    print("Econml Causal Forest self-test (synthetic, known tau)")
    print("=" * 70)
    print(f"n={n} d={d}  true ATE={tau_true.mean():+.5f}  "
          f"naive ATE={(y[t==1].mean()-y[t==0].mean()):+.5f}")

    model = build_econml_causal_forest(
        "EconmlCF", n_trees=60, cv=3, use_gpu=False, n_jobs=1,
        n_estimators=100,
    )
    model.fit(X, y, t)
    tau_hat = model.predict_uplift(X)
    corr = float(np.corrcoef(tau_hat, tau_true)[0, 1])

    print(f"orthogonal ATE = {model.ate_:+.5f} ± {model.ate_se_:.5f}  "
          f"95%CI=[{model.ate_ci95_[0]:+.5f}, {model.ate_ci95_[1]:+.5f}]")
    print(f"Corr(tau_hat, tau_true) = {corr:.4f}")
    lo, hi = model.predict_interval(X[:200], alpha=0.05)
    cover = float(np.mean((tau_true[:200] >= lo) & (tau_true[:200] <= hi)))
    print(f"CATE 95% CI coverage on first 200 = {cover:.3f} (target ~0.95)")
    print(f"summary: {model.summary()}")
    print("Expected: ATE close to true ATE, corr > 0, coverage reasonably high")
    print("=" * 70)


if __name__ == "__main__":
    _self_test()
