"""
class_transformation.py — Class Transformation Uplift（负面 baseline + 救援对照）
================================================================================
作用
----
按 XGB-base 方式实现 Class Transformation Method（CT），用于验证一个明确结论：
    **CT 的成立前提是 propensity=0.5 的平衡随机实验；Lazada 的有偏 train
      会让它退化成"逆倾向得分"，与真实 uplift 无关。**

三个变体，构成一条完整的实验链
--------------------------------------------------------------------------------
1) CT-Standard（标准 CT，核心负面 baseline）
   变换标签  Z = T·Y + (1-T)·(1-Y)      （treated 响应者 & control 未响应者记 1）
   训练分类器 p(X)=P(Z=1|X)，令 τ̂ = 2p - 1。
   ⚠️ 恒等式: 2p-1 = (1-2e)·(1-2μ0) + 2e·τ
      Lazada e≈0.22、μ0≈0.009 → 偏差项≈0.55，真信号 2e·τ≈0.0017，
      τ̂ 被偏差项完全支配，且 τ̂ ≈ 1-2e(X) —— 排序就是"谁没被发过券"。
   不需要 propensity，但本模块仍训练一份仅供诊断（量化退化）。

2) CT-IPW（transformed outcome，理论救援）
   Z = Y·[T/e - (1-T)/(1-e)]，E[Z|X] = τ(X)，**无需 e=0.5**。
   用 cross-fit 的 ê(X) 构造 Z 后做回归。
   ⚠️ 代价：e 极端时 Z 尾部爆炸（Lazada propensity AUC≈0.94），方差失控。

3) CT-IPW-clip（截断版救援）
   同 CT-IPW，但把 e clip 到 [clip_e, 1-clip_e]、Z clip 到 ±clip_z。
   展示"截断能压住方差，但治不了 train→test 的样本偏差"。

关键诊断属性（fit 后填充）
--------------------------------------------------------------------------------
    oof_propensity_ : ê(X) 的 cross-fit OOF 预测（口径与 dml.py 一致）
    ate_train_      : train 上 mean(τ̂)（CT-Standard ≈ +0.55，真值仅 +0.0037）
    z_stats_        : 变换标签 Z 的分布（看 CT-IPW 是否爆炸）

接口（与 meta_learners / dml 完全一致）
--------------------------------------------------------------------------------
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
    model.get_propensity(X) -> ndarray(e_hat)   # 诊断 corr(τ̂, e) 用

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


# ==============================================================================
# 1. 基类：共享 propensity cross-fit（诊断口径与 dml.py 完全一致）
# ==============================================================================

class _CTBase:
    """CT 变体基类：统一的 propensity 诊断 + 接口骨架。"""

    def __init__(
        self,
        *,
        n_folds: int = 5,
        use_gpu: bool = True,
        seed: int = 42,
        **xgb_kwargs,
    ):
        self.n_folds = n_folds
        self.use_gpu = use_gpu
        self.seed = seed
        self.xgb_kwargs = xgb_kwargs

        # fit 后填充
        self.oof_propensity_ = None
        self.propensity_model_ = None   # 全量拟合，供 get_propensity 诊断
        self.ate_train_ = None
        self.z_stats_ = None

    def _new_estimator(self, task: str, seed_offset: int):
        return build_xgb_estimator(
            task, use_gpu=self.use_gpu, seed=self.seed + seed_offset,
            **self.xgb_kwargs,
        )

    def _fit_propensity(self, X, t):
        """cross-fit 一份 ê(X) 用于诊断；同时训一份全量模型供 test 预测。"""
        n = X.shape[0]
        e_oof = np.zeros(n, dtype=np.float64)
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        for fold, (tr, va) in enumerate(kf.split(X)):
            g = self._new_estimator("classify", 100 + fold)
            g.fit(X[tr], t[tr])
            e_oof[va] = _positive_proba(g, X[va])
        self.oof_propensity_ = np.clip(e_oof, 1e-4, 1 - 1e-4)

        # 全量 propensity（只用于 get_propensity 诊断，不参与 CT-Standard 训练）
        gfull = self._new_estimator("classify", 199)
        gfull.fit(X, t)
        self.propensity_model_ = gfull

    def get_propensity(self, X) -> np.ndarray:
        """在任意 X 上预测 ê(X)，供主流程算 corr(τ̂, e)。"""
        X = np.asarray(X, dtype=np.float32)
        return np.clip(_positive_proba(self.propensity_model_, X), 1e-4, 1 - 1e-4)

    @staticmethod
    def _describe_z(z: np.ndarray) -> dict:
        return dict(
            z_mean=float(z.mean()),
            z_std=float(z.std()),
            z_min=float(z.min()),
            z_max=float(z.max()),
            z_abs_gt5=float((np.abs(z) > 5).mean()),
        )


# ==============================================================================
# 2. CT-Standard：标准变换（核心负面 baseline）
# ==============================================================================

class CTStandard(_CTBase):
    """
    Z = T·Y + (1-T)(1-Y)，τ̂ = 2P(Z=1|X) - 1。

    ⚠️ 在 e≠0.5 时，2p-1 = (1-2e)(1-2μ0) + 2e·τ，
    偏差项主导 → τ̂ 退化为 "谁没被发过券"（≈ 1-2e）。
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = None

    def fit(self, X, y, t):
        X, y, t = _check_xy(X, y, t)
        self._fit_propensity(X, t)   # 仅诊断用，训练本身不需要 e

        z = (t * y + (1 - t) * (1 - y)).astype(np.int8)
        self.z_stats_ = self._describe_z(z.astype(np.float64))

        self.model = self._new_estimator("classify", 0)
        self.model.fit(X, z)
        self.ate_train_ = float(np.mean(self.predict_uplift(X)))
        return self

    def predict_uplift(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        p = _positive_proba(self.model, X)
        return np.clip(2.0 * p - 1.0, -1.0, 1.0)


# ==============================================================================
# 3. CT-IPW：transformed outcome（理论救援，方差是隐患）
# ==============================================================================

class CTIPW(_CTBase):
    """
    Z = Y·[T/e - (1-T)/(1-e)]，E[Z|X]=τ(X)，无需 e=0.5。

    用 cross-fit 的 ê 构造 Z（避免自预测偏差），再对 Z 做回归。
    e 极端时 Z 尾部爆炸 —— clip_e / clip_z 控制这个风险。
    """

    def __init__(self, *, clip_e: float = 0.01, clip_z: float = 5.0, **kwargs):
        super().__init__(**kwargs)
        self.clip_e = clip_e
        self.clip_z = clip_z
        self.model = None

    def fit(self, X, y, t):
        X, y, t = _check_xy(X, y, t)
        self._fit_propensity(X, t)   # cross-fit ê 同时用于构造 Z

        e = np.clip(self.oof_propensity_, self.clip_e, 1 - self.clip_e)
        yf = y.astype(np.float64)
        z = yf * (t / e - (1 - t) / (1 - e))
        z = np.clip(z, -self.clip_z, self.clip_z)
        self.z_stats_ = self._describe_z(z)
        self.z_stats_["clip_e"] = self.clip_e
        self.z_stats_["clip_z"] = self.clip_z

        self.model = self._new_estimator("regress", 0)
        self.model.fit(X, z)
        self.ate_train_ = float(np.mean(self.predict_uplift(X)))
        return self

    def predict_uplift(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return np.clip(np.asarray(self.model.predict(X), dtype=np.float64), -1.0, 1.0)


# ==============================================================================
# 4. CT-IPW-clip：更激进的截断（展示"压住方差但治不了样本偏差"）
# ==============================================================================

class CTIPWClip(CTIPW):
    """CT-IPW 的强截断版：默认 e∈[0.1,0.9]、Z∈[-1,1]（贴近 uplift 物理量纲）。"""

    def __init__(self, **kwargs):
        kwargs.setdefault("clip_e", 0.10)
        kwargs.setdefault("clip_z", 1.0)
        super().__init__(**kwargs)


# ==============================================================================
# 5. 统一构造入口
# ==============================================================================

CT_METHODS = {
    "CT-Standard": CTStandard,
    "CT-IPW": CTIPW,
    "CT-IPW-clip": CTIPWClip,
}


def build_ct_model(
    name: str, *, n_folds: int = 5, use_gpu: bool = True, seed: int = 42,
    **xgb_kwargs,
):
    """按名字构造 CT 变体。name ∈ CT_METHODS。"""
    if name not in CT_METHODS:
        raise ValueError(f"未知 CT 变体: {name}，可选 {list(CT_METHODS)}")
    cls = CT_METHODS[name]
    return cls(n_folds=n_folds, use_gpu=use_gpu, seed=seed, **xgb_kwargs)


# ==============================================================================
# 6. 合成数据 self-test：验证"e=0.5 成立、e≠0.5 退化"
# ==============================================================================

def _selftest():
    """两态对比：平衡 RCT 下 CT 恢复真值；有偏投放下 CT 退化。"""
    rng = np.random.default_rng(0)
    n = 6000
    X = rng.normal(size=(n, 4)).astype(np.float32)
    tau_true = 0.10 + 0.25 * np.tanh(X[:, 0])   # 真 uplift 依赖 X0

    def make_data(biased: bool):
        # e(X)：平衡版恒 0.5；有偏版强依赖 X0（模拟历史策略挑人）
        e = 0.5 * np.ones(n) if not biased else 1.0 / (1.0 + np.exp(-2.0 * X[:, 0]))
        t = rng.binomial(1, e)
        mu0 = 0.05
        y = rng.binomial(1, mu0 + t * tau_true)
        return X, y, t, e

    print("=" * 70)
    print("Class Transformation self-test (synthetic, known tau)")
    print("=" * 70)
    for biased in (False, True):
        Xs, ys, ts, es = make_data(biased)
        naive = float(ys[ts == 1].mean() - ys[ts == 0].mean())
        m = CTStandard(n_folds=3, use_gpu=False, n_estimators=80, max_depth=4)
        m.fit(Xs, ys, ts)
        tau = m.predict_uplift(Xs)
        # 退化诊断：τ̂ 与 (1-2e) 的相关（越接近 1 越是逆倾向）
        corr_inv = float(np.corrcoef(tau, 1 - 2 * es)[0, 1])
        corr_true = float(np.corrcoef(tau, tau_true)[0, 1])
        tag = "BIASED (e != 0.5)" if biased else "BALANCED RCT (e=0.5)"
        print(f"\n[{tag}]")
        print(f"  true ATE(sample) = {tau_true.mean():+.4f}")
        print(f"  naive ATE        = {naive:+.4f}")
        print(f"  CT-Standard ATE  = {m.ate_train_:+.4f}")
        print(f"  corr(tau_hat, true tau)   = {corr_true:+.3f}")
        print(f"  corr(tau_hat, 1-2e)       = {corr_inv:+.3f}  "
              f"(~1 means collapsed to inverse propensity)")

    print("\nExpected: balanced RCT -> CT recovers signal; "
          "biased -> CT collapses toward 1-2e.")
    print("=" * 70)


if __name__ == "__main__":
    _selftest()
