"""
meta_learners.py — 元学习 Uplift Baseline (S / T / X-Learner)
================================================================================
作用
----
实现三种经典元学习器，作为 benchmark 平台的**第一批 baseline**。
本模块**不做任何纠偏处理**（无 IPW / PSM / 表示平衡），只看纯元学习建模效果。
base 模型统一用 XGBoost，GPU 自适应（有 CUDA 用 GPU，否则 CPU）。

三种方法原理
--------------------------------------------------------------------------------
记 μ(x,t)=E[Y|X=x,T=t] 为响应模型，τ(x)=μ(x,1)-μ(x,0) 为目标 uplift。

1) S-Learner（单模型）
   把 t 当作一个普通特征拼进 X，训练单个 μ(x,t)。
   uplift = μ(x,1) - μ(x,0)   （预测时对同一 x 分别喂 t=1 / t=0）
   优点：共享表示、数据利用充分；缺点：t 容易被弱特征"淹没"。

2) T-Learner（双模型）
   分别在 treatment 组训 μ1(x)=E[Y(1)|x]、control 组训 μ0(x)=E[Y(0)|x]。
   uplift = μ1(x) - μ0(x)
   优点：两组独立、不受 t 淹没；缺点：两组样本各被砍半，小样本组方差大。

3) X-Learner（四模型，两阶段）
   stage1: 在 T 组训 μ1，在 C 组训 μ0。
   stage2: 造"伪效应"标签
       T 组: D1 = Y - μ0(x)      （用 μ0 补出反事实 Y(0)）
       C 组: D0 = μ1(x) - Y      （用 μ1 补出反事实 Y(1)）
       在 T 组上回归 D1 得 τ1(x)，在 C 组上回归 D0 得 τ0(x)。
   predict: τ(x) = g(x)·τ1(x) + (1-g(x))·τ0(x)
       g(x)=P(T=1|x) 为倾向得分。
       **本 baseline 默认 g = 总体 treatment 占比（常数）**，即不额外建倾向模型，
       保证"纯元学习、无纠偏"；设 propensity="model" 可开启 XGB 倾向模型，
       供后续纠偏阶段对比（那时才引入 propensity）。

接口统一:
    model.fit(X, y, t) -> self
    model.predict_uplift(X) -> ndarray(tau_hat)
其中 X: ndarray(n, d), y/t: ndarray(n,)，均为 numpy。

依赖: numpy, xgboost；GPU 探测延迟 import torch（无 torch 也能用）。
"""

from __future__ import annotations

from typing import Literal

import numpy as np


# ==============================================================================
# 1. XGBoost base 模型工厂（GPU 自适应）
# ==============================================================================

def _cuda_available() -> bool:
    """探测 CUDA。延迟 import torch；无 torch 时尝试 nvidia-smi 兜底。"""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        pass
    except Exception:
        pass
    # 兜底：有些环境没 torch 但有 GPU
    try:
        import subprocess
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=count", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        return out.returncode == 0 and int(out.stdout.strip().splitlines()[0]) > 0
    except Exception:
        return False


def _xgb_major_version() -> int:
    import xgboost as xgb
    return int(xgb.__version__.split(".")[0])


def build_xgb_estimator(
    task: Literal["classify", "regress"] = "classify",
    *,
    use_gpu: bool = True,
    seed: int = 42,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.05,
    min_child_weight: float = 20.0,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    reg_lambda: float = 1.0,
    **overrides,
):
    """
    构造一个 XGBoost 估计器。

    参数默认值针对 Lazada 量级（~92万行/83特征/响应率~2%）做了稳健设置：
    min_child_weight 较大、深度中等，避免稀疏标签下过拟合。

    task='classify' -> XGBClassifier (binary:logistic)
    task='regress'  -> XGBRegressor  (reg:squarederror)，用于 X-Learner 伪效应
    use_gpu=True 且检测到 CUDA 时启用 GPU；否则 CPU。版本兼容 1.x / 2.x。
    """
    from xgboost import XGBClassifier, XGBRegressor

    params = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_child_weight=min_child_weight,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
    )
    if task == "classify":
        params.update(objective="binary:logistic", eval_metric="logloss")
        cls = XGBClassifier
    elif task == "regress":
        params.update(objective="reg:squarederror", eval_metric="rmse")
        cls = XGBRegressor
    else:
        raise ValueError("task 必须为 'classify' 或 'regress'")

    if use_gpu and _cuda_available():
        if _xgb_major_version() >= 2:
            params["device"] = "cuda"
        else:
            params["tree_method"] = "gpu_hist"

    params.update(overrides)
    return cls(**params)


def _positive_proba(model, X: np.ndarray) -> np.ndarray:
    """取二分类模型的正类概率，兼容不同返回形状。"""
    p = model.predict_proba(X)
    if p.ndim == 2 and p.shape[1] == 2:
        return p[:, 1]
    return p.ravel()


def _check_xy(X: np.ndarray, y: np.ndarray, t: np.ndarray):
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(np.int8)
    t = np.asarray(t).astype(np.int8)
    if not (X.shape[0] == y.shape[0] == t.shape[0]):
        raise ValueError("X / y / t 样本数不一致")
    if not np.isin(t, [0, 1]).all():
        raise ValueError("treatment 必须为 0/1")
    return X, y, t


# ==============================================================================
# 2. S-Learner
# ==============================================================================

class SLearner:
    """单模型：把 treatment 作为特征拼入 X，一次训练，两次预测取差。"""

    def __init__(self, *, use_gpu: bool = True, seed: int = 42, **xgb_kwargs):
        self.use_gpu = use_gpu
        self.seed = seed
        self.xgb_kwargs = xgb_kwargs
        self.model = None

    def fit(self, X, y, t):
        X, y, t = _check_xy(X, y, t)
        X_aug = np.column_stack([X, t.astype(np.float32)])
        self.model = build_xgb_estimator(
            "classify", use_gpu=self.use_gpu, seed=self.seed, **self.xgb_kwargs
        )
        self.model.fit(X_aug, y)
        return self

    def predict_uplift(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        ones = np.ones(n, dtype=np.float32)
        zeros = np.zeros(n, dtype=np.float32)
        p1 = _positive_proba(self.model, np.column_stack([X, ones]))
        p0 = _positive_proba(self.model, np.column_stack([X, zeros]))
        uplift = p1 - p0
        return np.clip(uplift, -1.0, 1.0)


# ==============================================================================
# 3. T-Learner
# ==============================================================================

class TLearner:
    """双模型：T 组训 μ1、C 组训 μ0，预测取差。"""

    def __init__(self, *, use_gpu: bool = True, seed: int = 42, **xgb_kwargs):
        self.use_gpu = use_gpu
        self.seed = seed
        self.xgb_kwargs = xgb_kwargs
        self.model_t = None
        self.model_c = None

    def fit(self, X, y, t):
        X, y, t = _check_xy(X, y, t)
        self.model_t = build_xgb_estimator(
            "classify", use_gpu=self.use_gpu, seed=self.seed, **self.xgb_kwargs
        )
        self.model_c = build_xgb_estimator(
            "classify", use_gpu=self.use_gpu, seed=self.seed + 1, **self.xgb_kwargs
        )
        self.model_t.fit(X[t == 1], y[t == 1])
        self.model_c.fit(X[t == 0], y[t == 0])
        return self

    def predict_uplift(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        p1 = _positive_proba(self.model_t, X)
        p0 = _positive_proba(self.model_c, X)
        uplift = p1 - p0
        return np.clip(uplift, -1.0, 1.0)


# ==============================================================================
# 4. X-Learner
# ==============================================================================

class XLearner:
    """
    四模型两阶段。

    propensity:
        'constant' (默认) -> g = 总体 treatment 占比，纯元学习、无纠偏
        'model'           -> 额外训一个 XGB 倾向模型 g(x)，用于后续纠偏对比
    """

    def __init__(
        self,
        *,
        propensity: Literal["constant", "model"] = "constant",
        use_gpu: bool = True,
        seed: int = 42,
        **xgb_kwargs,
    ):
        if propensity not in ("constant", "model"):
            raise ValueError("propensity 必须为 'constant' 或 'model'")
        self.propensity = propensity
        self.use_gpu = use_gpu
        self.seed = seed
        self.xgb_kwargs = xgb_kwargs
        self.mu1 = self.mu0 = self.tau1 = self.tau0 = self.g_model = None
        self.g_const = None

    def fit(self, X, y, t):
        X, y, t = _check_xy(X, y, t)
        mask_t, mask_c = t == 1, t == 0

        # ---------- stage 1: 响应模型 μ1 / μ0 ----------
        self.mu1 = build_xgb_estimator(
            "classify", use_gpu=self.use_gpu, seed=self.seed, **self.xgb_kwargs
        )
        self.mu0 = build_xgb_estimator(
            "classify", use_gpu=self.use_gpu, seed=self.seed + 1, **self.xgb_kwargs
        )
        self.mu1.fit(X[mask_t], y[mask_t])
        self.mu0.fit(X[mask_c], y[mask_c])

        # ---------- stage 2: 伪效应标签 D1 / D0 ----------
        # T 组: 已观测 Y(1)，用 μ0(x) 给出反事实 Y(0)
        d1 = y[mask_t].astype(np.float64) - _positive_proba(self.mu0, X[mask_t])
        d1 = np.clip(d1, -1.0, 1.0)
        # C 组: 已观测 Y(0)，用 μ1(x) 给出反事实 Y(1)
        d0 = _positive_proba(self.mu1, X[mask_c]) - y[mask_c].astype(np.float64)
        d0 = np.clip(d0, -1.0, 1.0)

        # 伪效应是连续值 -> 回归模型
        self.tau1 = build_xgb_estimator(
            "regress", use_gpu=self.use_gpu, seed=self.seed + 2, **self.xgb_kwargs
        )
        self.tau0 = build_xgb_estimator(
            "regress", use_gpu=self.use_gpu, seed=self.seed + 3, **self.xgb_kwargs
        )
        self.tau1.fit(X[mask_t], d1)
        self.tau0.fit(X[mask_c], d0)

        # ---------- 权重 g(x) ----------
        if self.propensity == "constant":
            self.g_const = float(t.mean())
        else:
            self.g_model = build_xgb_estimator(
                "classify", use_gpu=self.use_gpu, seed=self.seed + 4, **self.xgb_kwargs
            )
            self.g_model.fit(X, t)
        return self

    def predict_uplift(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        tau1 = self.tau1.predict(X)
        tau0 = self.tau0.predict(X)
        if self.propensity == "constant":
            g = np.full(X.shape[0], self.g_const)
        else:
            g = np.clip(_positive_proba(self.g_model, X), 1e-4, 1 - 1e-4)
        uplift = g * tau1 + (1 - g) * tau0
        return np.clip(uplift, -1.0, 1.0)


# ==============================================================================
# 5. 统一构造入口
# ==============================================================================

META_LEARNERS = {
    "S-Learner": SLearner,
    "T-Learner": TLearner,
    "X-Learner": XLearner,
}


def build_meta_learner(
    name: str, *, use_gpu: bool = True, seed: int = 42, **xgb_kwargs
):
    """按名字构造元学习器实例。name ∈ {'S-Learner','T-Learner','X-Learner'}。"""
    if name not in META_LEARNERS:
        raise ValueError(f"未知元学习器: {name}，可选 {list(META_LEARNERS)}")
    cls = META_LEARNERS[name]
    return cls(use_gpu=use_gpu, seed=seed, **xgb_kwargs)
