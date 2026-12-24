"""
uplift_metrics.py — Lazada Uplift Benchmark 统一评估模块
================================================================================
作用
----
为所有 uplift 模型 / 纠偏方法提供**同一把尺子**。任何模型只要在 test 上输出
每个样本的 uplift 打分 (tau_hat)，就能用本模块计算可比的指标。

为什么自己实现而不直接用 scikit-uplift？
    1. 口径完全可控、可解释（公式写在注释里，方便核对）；
    2. 提供「逐样本」曲线（sklift 默认只在分数变化点取点），便于调试；
    3. 统一 MULTI-MODEL 对比入口 + bootstrap 置信区间，避免各模型各写一套。

重要前提
--------
Lazada 的 RCT test 没有个体级反事实真值，所以本模块**全部是聚合排序指标**：
    能算：Qini / AUUC / Uplift@k / 分桶增益 / 策略增量  (均基于聚合响应率)
    算不了：√PEHE、个体 tau 相关性  (需要半合成数据，不在本模块范围)

指标口径 (与 scikit-uplift 官方一致)
--------------------------------------------------------------------------------
设按 tau_hat 降序排序，累计到第 j 个样本：
    N_T(j) = 累计 treatment 人数        N_C(j) = 累计 control 人数
    Y_T(j) = 累计 treatment 响应数      Y_C(j) = 累计 control 响应数

Uplift curve 纵轴:  ( Y_T(j)/N_T(j)  -  Y_C(j)/N_C(j) ) * j      [响应率差 × 人数]
Qini curve   纵轴:  Y_T(j)  -  Y_C(j) * N_T(j)/N_C(j)             [实际增量响应数]
PUC curve    纵轴:  C(j) = Σ_{i<=j} [ 2·I(y_i == t_i) - 1 ]      [PTONet, ICML 2025]

    PUC（Principled Uplift Curve）把 RCT 四格按代理标签 g(t,y)=I(y=t) 赋权：
        (t=1,y=1) TP 与 (t=0,y=0) CN -> g=1，得分 +1（persuadable / lost cause）
        (t=1,y=0) TN 与 (t=0,y=1) CP -> g=0，得分 -1（sleeping dog / sure thing）
    在 RCT 下 E[g|x] = (1+τ(x))/2，故按 g 排序与按真实 τ 排序单调等价；
    在 observational 数据上 E_obs[g|x] = e·μ1 + (1-e)(1-μ0) 会随倾向得分 e 变化，
    因此 PUC 在无去偏训练数据上会偏向 −propensity（见 PTONet 实验记录）。
    得分 = (AUC_actual - AUC_random) / (AUC_perfect - AUC_random)，
    其中 perfect 把 g=1 全排前、random 为 (0,0) 到 perfect 终点的直线。

归一化指标 (perfect=1, random=0):
    score = [ Area(actual) - Area(random) ] / [ Area(perfect) - Area(random) ]

随机基线 random: 从 (0,0) 连到 perfect 曲线终点的直线。

依赖: numpy, pandas, matplotlib （不依赖 sklearn / sklift）
绘图标签一律英文，避免中文渲染异常。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Callable, Dict, Iterable, Sequence


# ==============================================================================
# 1. 基础校验与工具函数
# ==============================================================================

def _validate_inputs(
        y_true: Sequence, uplift: Sequence, treatment: Sequence
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """校验三个输入等长、二值、无 NaN，并转成 float/int numpy 数组。"""
    y = np.asarray(y_true)
    u = np.asarray(uplift, dtype=np.float64)
    t = np.asarray(treatment)
    if not (len(y) == len(u) == len(t)):
        raise ValueError(
            f"y_true / uplift / treatment 长度不一致: {len(y)}, {len(u)}, {len(t)}"
        )
    if y.size == 0:
        raise ValueError("输入为空")
    if not np.all(np.isfinite(u)):
        raise ValueError("uplift 含 NaN 或 Inf，请先填充/处理预测值")
    if not np.isin(y, [0, 1]).all() or not np.isin(t, [0, 1]).all():
        raise ValueError("y_true 与 treatment 必须为二值 0/1")
    return y.astype(np.int8), u, t.astype(np.int8)


def _sort_by_uplift(
        y: np.ndarray, u: np.ndarray, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 uplift 降序排序，用稳定排序保证同分数样本顺序可复现。"""
    order = np.argsort(-u, kind="mergesort")
    return y[order], u[order], t[order]


def _cumulative_counts(
        y: np.ndarray, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    返回排序后逐样本的累计量：
        n_all, n_t, n_c, y_t, y_c
    """
    y_ctrl = y.copy();
    y_ctrl[t == 1] = 0  # 只保留 control 组响应
    y_trmt = y.copy();
    y_trmt[t == 0] = 0  # 只保留 treatment 组响应
    n_all = np.arange(1, y.size + 1, dtype=np.float64)
    n_t = np.cumsum(t, dtype=np.float64)
    n_c = n_all - n_t
    y_t = np.cumsum(y_trmt, dtype=np.float64)
    y_c = np.cumsum(y_ctrl, dtype=np.float64)
    return n_all, n_t, n_c, y_t, y_c


def _safe_rate(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """分母为 0 时返回 0，避免除零。"""
    return np.divide(num, den, out=np.zeros_like(num), where=den != 0)


def _trapz(x: np.ndarray, y: np.ndarray) -> float:
    """梯形积分（x 单调）。等价于 sklearn.metrics.auc，避免多余依赖。"""
    return float(np.trapz(y, x))


def _to_fraction(x: np.ndarray) -> np.ndarray:
    """累计人数 -> 人群占比 (0~1)，便于不同规模数据集画图对比。"""
    if x.size == 0:
        return x
    return x / x[-1]


# ==============================================================================
# 2. 逐样本曲线 (curve)
# ==============================================================================

def uplift_curve(
        y_true: Sequence, uplift: Sequence, treatment: Sequence, *, as_fraction: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    Uplift 曲线：纵轴 = (treatment 响应率 - control 响应率) * 累计人数

    物理含义：前 j 个人里，按当前分组响应率差推算的「增量转化人数」。
    与 sklift 不同：这里**每个样本都取一个点**（逐样本），便于精细调试。
    """
    y, u, t = _validate_inputs(y_true, uplift, treatment)
    y, u, t = _sort_by_uplift(y, u, t)
    n_all, n_t, n_c, y_t, y_c = _cumulative_counts(y, t)
    gain = (_safe_rate(y_t, n_t) - _safe_rate(y_c, n_c)) * n_all
    x = _to_fraction(n_all) if as_fraction else n_all
    x = np.r_[0.0, x]
    gain = np.r_[0.0, gain]
    return x, gain


def qini_curve(
        y_true: Sequence, uplift: Sequence, treatment: Sequence,
        *, negative_effect: bool = True, as_fraction: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    Qini 曲线：纵轴 = Y_T(j) - Y_C(j) * N_T(j)/N_C(j)

    物理含义：前 j 个人里，treatment 实际响应数 减去「按 control 响应率
    推算的 treatment 预期响应数」，即实际增量响应数。

    negative_effect=True : perfect 曲线把“发券反而抑制”的 sleeping dogs 排最末；
    negative_effect=False: perfect 曲线只堆正向人群到增益饱和即停止。
    """
    y, u, t = _validate_inputs(y_true, uplift, treatment)
    y, u, t = _sort_by_uplift(y, u, t)
    _, n_t, n_c, y_t, y_c = _cumulative_counts(y, t)
    gain = y_t - y_c * _safe_rate(n_t, n_c)
    n_all = np.arange(1, y.size + 1, dtype=np.float64)
    x = _to_fraction(n_all) if as_fraction else n_all
    x = np.r_[0.0, x]
    gain = np.r_[0.0, gain]
    return x, gain


def perfect_uplift_curve(y_true: Sequence, treatment: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """理想 Uplift 曲线（上帝视角排序），用于归一化分母。"""
    y, t = np.asarray(y_true), np.asarray(treatment)
    n_cr = np.sum((y == 1) & (t == 0))  # control responders (不券也买)
    n_tn = np.sum((y == 0) & (t == 1))  # treated non-responders (券了也不买)
    # 理想分数：y==t 的给 2 分（persuadable + lost cause），再按哪类更多补 1 分
    summand = y if n_cr > n_tn else t
    perfect_score = 2 * (y == t).astype(int) + summand
    return uplift_curve(y, perfect_score, t)


def perfect_qini_curve(
        y_true: Sequence, treatment: Sequence,
        *, negative_effect: bool = True, as_fraction: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """理想 Qini 曲线，用于归一化分母。"""
    y, t = np.asarray(y_true), np.asarray(treatment)
    n = len(y)
    if negative_effect:
        # 理想分数: treatment responder=+1, control responder=-1, 其余=0
        perfect_score = y * t - y * (1 - t)
        return qini_curve(y, perfect_score, t, negative_effect=True, as_fraction=as_fraction)
    # 不惩罚负效应: 堆叠正向人群到总增益 R 即饱和
    r = y[t == 1].sum() - t.sum() * y[t == 0].sum() / max((t == 0).sum(), 1)
    # 与 qini_curve 保持同一 x 尺度，否则归一化会失真
    x_end = 1.0 if as_fraction else float(n)
    x_mid = r / n if as_fraction else r
    x = np.array([0.0, x_mid, x_end])
    g = np.array([0.0, r, r])
    return x, g


def random_baseline(x_perfect: np.ndarray, y_perfect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """随机投放基线：从 (0,0) 直线连到 perfect 曲线终点。"""
    return np.array([0.0, x_perfect[-1]]), np.array([0.0, y_perfect[-1]])


# ==============================================================================
# 3. 标量指标
# ==============================================================================

def _normalized_auc(
        x_actual: np.ndarray, y_actual: np.ndarray,
        x_perfect: np.ndarray, y_perfect: np.ndarray,
) -> float:
    """通用归一化: (实际面积 - 随机面积) / (理想面积 - 随机面积)。"""
    x_base, y_base = random_baseline(x_perfect, y_perfect)
    a_base = _trapz(x_base, y_base)
    a_perfect = _trapz(x_perfect, y_perfect) - a_base
    a_actual = _trapz(x_actual, y_actual) - a_base
    if a_perfect == 0:
        return np.nan
    return a_actual / a_perfect


def auuc_score(y_true: Sequence, uplift: Sequence, treatment: Sequence) -> float:
    """Area Under Uplift Curve，归一化后 perfect=1 / random=0。"""
    x_a, y_a = uplift_curve(y_true, uplift, treatment)
    x_p, y_p = perfect_uplift_curve(y_true, treatment)
    return _normalized_auc(x_a, y_a, x_p, y_p)


def qini_coef(
        y_true: Sequence, uplift: Sequence, treatment: Sequence,
        *, negative_effect: bool = True
) -> float:
    """Qini 系数（归一化 Qini 曲线面积），perfect=1 / random=0。"""
    x_a, y_a = qini_curve(y_true, uplift, treatment, negative_effect=negative_effect)
    x_p, y_p = perfect_qini_curve(y_true, treatment, negative_effect=negative_effect)
    return _normalized_auc(x_a, y_a, x_p, y_p)


def puc_curve(
        y_true: Sequence, uplift: Sequence, treatment: Sequence,
        *, as_fraction: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    PUC 曲线（Principled Uplift Curve, Zhu et al. ICML 2025 / PTONet）。

    逐样本累计四格代理得分：
        C(j) = Σ_{i<=j} [ I(y_i=1,t_i=1) + I(y_i=0,t_i=0)
                        - I(y_i=1,t_i=0) - I(y_i=0,t_i=1) ]
             = Σ_{i<=j} ( 2·I(y_i == t_i) - 1 )
    等价于 PTONet 官方 utils.principled_uplift_auc_score 中使用的 y_actual。
    """
    y, u, t = _validate_inputs(y_true, uplift, treatment)
    y, u, t = _sort_by_uplift(y, u, t)
    gain = np.cumsum(2.0 * (y == t).astype(np.float64) - 1.0)
    n_all = np.arange(1, y.size + 1, dtype=np.float64)
    x = _to_fraction(n_all) if as_fraction else n_all
    return np.r_[0.0, x], np.r_[0.0, gain]


def perfect_puc_curve(
        y_true: Sequence, treatment: Sequence, *, as_fraction: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """理想 PUC 曲线：把 g=I(y==t)=1 的样本全部排在前面（同分组内任意顺序等价）。"""
    y, t = np.asarray(y_true), np.asarray(treatment)
    g = (y == t).astype(np.int8)
    return puc_curve(y, g, t, as_fraction=as_fraction)


def puc_auc_score(
        y_true: Sequence, uplift: Sequence, treatment: Sequence
) -> float:
    """
    PUC AUUQC（归一化 PUC 曲线面积，perfect=1 / random=0）。

    与 PTONet 官方 principled_uplift_auc_score 完全等价：
        (AUC_actual - AUC_random) / (AUC_perfect - AUC_random)，
    其中 AUC_random 为 (0,0) 到 perfect 终点的直线下面积。
    """
    x_a, y_a = puc_curve(y_true, uplift, treatment)
    x_p, y_p = perfect_puc_curve(y_true, treatment)
    return _normalized_auc(x_a, y_a, x_p, y_p)


# 与 PTONet 官方函数同名的别名，便于交叉核对
principled_uplift_auc_score = puc_auc_score


def uplift_at_k(
        y_true: Sequence, uplift: Sequence, treatment: Sequence,
        *, k: float = 0.3, strategy: str = "overall"
) -> float:
    """
    Top-k 人群的响应率差 = 名次前 k 比例内 treatment 响应率 - control 响应率。

    strategy='overall' : 在全量排序的 top-k 子集里分别算两组响应率（默认，业务最直观）
    strategy='by_group': 组内各自排序取 top-k（消除两组人数不等的影响）
    """
    if not 0 < k < 1:
        raise ValueError(f"k 应为 (0,1) 区间的小数，收到 {k}")
    y, u, t = _validate_inputs(y_true, uplift, treatment)
    if strategy == "overall":
        order = np.argsort(-u, kind="mergesort")
        n_top = int(len(y) * k)
        y_top, t_top = y[order][:n_top], t[order][:n_top]
        c, tr = y_top[t_top == 0], y_top[t_top == 1]
        if c.size == 0 or tr.size == 0:
            return np.nan
        return float(tr.mean() - c.mean())
    if strategy == "by_group":
        n_c = int((t == 0).sum() * k)
        n_t = int((t == 1).sum() * k)
        # 组内各自按 uplift 排序，再取 top-k，消除两组人数不等的影响
        c = y[t == 0][np.argsort(-u[t == 0], kind="mergesort")][:n_c]
        tr = y[t == 1][np.argsort(-u[t == 1], kind="mergesort")][:n_t]
        if c.size == 0 or tr.size == 0:
            return np.nan
        return float(tr.mean() - c.mean())
    raise ValueError(f"strategy 必须为 'overall' 或 'by_group'，收到 {strategy}")


def incremental_conversions_at_k(
        y_true: Sequence, uplift: Sequence, treatment: Sequence, *, k: float = 0.3
) -> float:
    """
    业务量：按模型给 top-k 人群发券，估计带来的增量转化数。
        = uplift_at_k(overall) * top-k 总人数
    这是 test(RCT) 上的聚合估计，比单纯排序指标更贴近 ROI 讨论。
    """
    y, u, t = _validate_inputs(y_true, uplift, treatment)
    n_top = int(len(y) * k)
    lift = uplift_at_k(y, u, t, k=k, strategy="overall")
    return float(lift * n_top) if np.isfinite(lift) else np.nan


# ==============================================================================
# 4. 分位数增益 (decile gain table)
# ==============================================================================

def gain_by_percentile(
        y_true: Sequence, uplift: Sequence, treatment: Sequence, *, n_bins: int = 10
) -> pd.DataFrame:
    """
    按 uplift 降序分 n_bins 桶，逐桶统计真实增益，返回 DataFrame。

    列:
        bin              : 桶号 1(最高 uplift) .. n_bins
        n / n_t / n_c     : 样本 / treatment / control 数
        resp_t / resp_c   : 两组响应率
        gain              : resp_t - resp_c (该桶真实 uplift)
        cum_gain          : 累计增量转化数 (随桶累加)
    这是判断模型「是否把高增益人群排在前面」最直观的表。
    """
    y, u, t = _validate_inputs(y_true, uplift, treatment)
    order = np.argsort(-u, kind="mergesort")
    y, t = y[order], t[order]
    bins = np.array_split(np.arange(len(y)), n_bins)
    rows = []
    for i, idx in enumerate(bins, start=1):
        yi, ti = y[idx], t[idx]
        ct, cc = (ti == 1).sum(), (ti == 0).sum()
        rt = yi[ti == 1].mean() if ct else np.nan
        rc = yi[ti == 0].mean() if cc else np.nan
        gain = rt - rc if (ct and cc) else np.nan
        inc = gain * len(idx) if np.isfinite(gain) else 0.0
        rows.append(
            dict(bin=i, n=len(idx), n_t=int(ct), n_c=int(cc),
                 resp_t=rt, resp_c=rc, gain=gain, inc=inc)
        )
    df = pd.DataFrame(rows)
    df["cum_gain"] = df["inc"].fillna(0.0).cumsum()
    return df


# ==============================================================================
# 5. Bootstrap 置信区间
# ==============================================================================

def bootstrap_ci(
        y_true: Sequence, uplift: Sequence, treatment: Sequence,
        metric_fn: Callable[[Sequence, Sequence, Sequence], float],
        *, n_boot: int = 200, ci: float = 0.95, seed: int = 42,
        min_group: int = 30,
) -> dict:
    """
    对 test 做有放回 bootstrap 重采样，给出指标的均值 / 标准差 / 置信区间。
    标签稀疏时（Lazada ~3.5%）务必看 CI 再下结论，别被小数点后差异迷惑。
    """
    y, u, t = _validate_inputs(y_true, uplift, treatment)
    rng = np.random.default_rng(seed)
    n = len(y)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb, ub, tb = y[idx], u[idx], t[idx]
        if tb.sum() < min_group or (tb == 0).sum() < min_group:
            continue
        val = metric_fn(yb, ub, tb)
        if np.isfinite(val):
            scores.append(val)
    if not scores:
        return dict(point=np.nan, boot_mean=np.nan, std=np.nan, lo=np.nan, hi=np.nan, n_valid=0)
    scores = np.asarray(scores)
    alpha = (1 - ci) / 2
    return dict(
        point=float(metric_fn(y, u, t)),
        boot_mean=float(scores.mean()),
        std=float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
        lo=float(np.quantile(scores, alpha)),
        hi=float(np.quantile(scores, 1 - alpha)),
        n_valid=len(scores),
    )


# ==============================================================================
# 6. 统一对比入口
# ==============================================================================

def evaluate_one(
        y_true: Sequence, uplift: Sequence, treatment: Sequence,
        *, name: str = "model", k: float = 0.3, negative_effect: bool = True
) -> dict:
    """对单个模型算全套标量指标，返回 dict（便于汇成 DataFrame）。"""
    return dict(
        model=name,
        AUUC=auuc_score(y_true, uplift, treatment),
        Qini=qini_coef(y_true, uplift, treatment, negative_effect=negative_effect),
        uplift_at_k=uplift_at_k(y_true, uplift, treatment, k=k, strategy="overall"),
        uplift_at_k_by_group=uplift_at_k(y_true, uplift, treatment, k=k, strategy="by_group"),
        inc_conv_at_k=incremental_conversions_at_k(y_true, uplift, treatment, k=k),
        PUC=puc_auc_score(y_true, uplift, treatment),
    )


def compare_models(
        y_true: Sequence, uplift_dict: Dict[str, Sequence], treatment: Sequence,
        *, k: float = 0.3, negative_effect: bool = True, sort_by: str = "Qini"
) -> pd.DataFrame:
    """
    多模型统一对比入口 —— 本平台的核心出口。

    参数
        uplift_dict: {模型名: 该模型在 test 上的 uplift 打分数组}
    返回
        按 sort_by 降序排列的指标表，所有模型同一口径。
    """
    rows = [
        evaluate_one(y_true, u, treatment, name=nm, k=k, negative_effect=negative_effect)
        for nm, u in uplift_dict.items()
    ]
    df = pd.DataFrame(rows).set_index("model")
    return df.sort_values(sort_by, ascending=False)


# ==============================================================================
# 7. 可视化（英文标签）
# ==============================================================================

def plot_curves(
        y_true: Sequence, uplift_dict: Dict[str, Sequence], treatment: Sequence,
        *, kind: str = "qini", negative_effect: bool = True,
        figsize: tuple = (8, 6), title: str | None = None
) -> plt.Figure:
    """多模型曲线对比：Qini 或 Uplift，叠加 perfect / random 参考线。"""
    if kind == "qini":
        curve_fn, perfect_fn = qini_curve, perfect_qini_curve
        ylabel = "Qini gain"
    elif kind == "uplift":
        curve_fn, perfect_fn = uplift_curve, perfect_uplift_curve
        ylabel = "Uplift gain"
    else:
        raise ValueError("kind 必须为 'qini' 或 'uplift'")

    fig, ax = plt.subplots(figsize=figsize)
    if kind == "qini":
        xp, yp = perfect_fn(y_true, treatment, negative_effect=negative_effect)
    else:
        xp, yp = perfect_fn(y_true, treatment)
    xb, yb = random_baseline(xp, yp)
    ax.plot(xp, yp, "--", color="gray", linewidth=1.5, label="Perfect")
    ax.plot(xb, yb, ":", color="gray", linewidth=1.5, label="Random")

    for nm, u in uplift_dict.items():
        xc, yc = curve_fn(y_true, u, treatment, negative_effect=negative_effect) \
            if kind == "qini" else curve_fn(y_true, u, treatment)
        ax.plot(xc, yc, linewidth=1.8, label=nm)

    ax.set_xlabel("Fraction of population")
    ax.set_ylabel(ylabel)
    ax.set_title(title or f"{kind.capitalize()} curve comparison")
    ax.legend(
        loc="upper right",
        fontsize=9,
        frameon=True,
        framealpha=0.9,
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_gain_by_percentile(
        y_true: Sequence, uplift_dict: Dict[str, Sequence], treatment: Sequence,
        *, n_bins: int = 10, figsize: tuple = (9, 5), title: str | None = None
) -> plt.Figure:
    """分位数增益分桶对比：每个模型一条逐桶 gain 折线（阶梯式），看谁把高增益人群排前面。"""
    fig, ax = plt.subplots(figsize=figsize)
    for nm, u in uplift_dict.items():
        g = gain_by_percentile(y_true, u, treatment, n_bins=n_bins)
        xs = np.arange(1, n_bins + 1)
        ax.plot(xs, g["gain"].values, marker="o", linewidth=1.6, label=nm)
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_xlabel("Uplift decile (1 = highest predicted uplift)")
    ax.set_ylabel("True uplift (resp_t - resp_c)")
    ax.set_xticks(np.arange(1, n_bins + 1))
    ax.set_title(title or "Gain by uplift decile")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def _predicted_uplift_by_percentile(
        uplift: Sequence, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    """按预测 uplift 降序分桶，返回每桶平均预测值和累计人群比例。"""
    u = np.asarray(uplift, dtype=np.float64)
    order = np.argsort(-u, kind="mergesort")
    u_sorted = u[order]
    bins = np.array_split(np.arange(u.size), n_bins)

    pred_mean = np.array(
        [u_sorted[idx].mean() if idx.size else np.nan for idx in bins],
        dtype=np.float64,
    )
    # 每个桶对应的累计人群比例，例如 10%、20%、...、100%
    cumulative_fraction = np.array(
        [idx[-1] + 1 for idx in bins], dtype=np.float64
    ) / u.size
    return pred_mean, cumulative_fraction


def plot_actual_vs_predicted_by_percentile(
        y_true: Sequence,
        uplift: Sequence,
        treatment: Sequence,
        *,
        n_bins: int = 10,
        figsize: tuple = (10, 5.5),
        title: str | None = None,
        actual_color: str = "black",
        predicted_edgecolor: str = "black",
        bar_width: float = 0.38,
) -> plt.Figure:
    """
    绘制真实增益与预测增益的分桶柱状图。

    每个桶中：
        - 黑色实心柱：actual，即桶内 treatment 响应率 - control 响应率；
        - 白色空心柱：predicted，即桶内模型预测 uplift 的平均值。

    X 轴使用累计人群比例，桶 1 表示预测 uplift 最高的人群。
    """
    g = gain_by_percentile(y_true, uplift, treatment, n_bins=n_bins)
    pred_mean, cumulative_fraction = _predicted_uplift_by_percentile(
        uplift, n_bins=n_bins
    )

    x = np.arange(n_bins)
    actual = g["gain"].to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(figsize=figsize)

    # 真实增益：黑色实心柱
    ax.bar(
        x - bar_width / 2,
        actual,
        width=bar_width,
        color=actual_color,
        edgecolor=actual_color,
        label="actual",
    )

    # 预测增益：白色空心柱
    ax.bar(
        x + bar_width / 2,
        pred_mean,
        width=bar_width,
        facecolor="white",
        edgecolor=predicted_edgecolor,
        linewidth=1.4,
        label="predicted",
    )

    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("Cumulative population fraction")
    ax.set_ylabel("Uplift")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(p * 100)}%" for p in cumulative_fraction])
    ax.set_title(title or "Uplift by deciles graph")
    ax.legend(fontsize=11, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


# ==============================================================================
# 8. 自测 demo（仅用随机数据，不读真实数据集）
# ==============================================================================

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 20000
    # 构造一个有信号的假 uplift：真实 tau 与 x 正相关
    x = rng.normal(size=n)
    p0 = 0.03
    tau = 0.02 * x
    t = rng.binomial(1, 0.5, n)
    p = p0 + tau * t
    y = rng.binomial(1, np.clip(p, 0, 1))

    u_good = tau + rng.normal(0, 0.004, n)  # 好模型
    u_rand = rng.normal(size=n)  # 随机模型

    print("=== compare_models (demo, 无个体真值, 仅验证公式口径) ===")
    print(compare_models(y, {"good": u_good, "random": u_rand}, t).round(4))

    print("\n=== Qini bootstrap CI (good model) ===")
    ci = bootstrap_ci(y, u_good, t, lambda yy, uu, tt: qini_coef(yy, uu, tt))
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in ci.items()})

    print("\n=== gain_by_percentile (good model) ===")
    print(gain_by_percentile(y, u_good, t).round(4).to_string(index=False))

    fig1 = plot_curves(y, {"good": u_good, "random": u_rand}, t, kind="qini")
    fig2 = plot_actual_vs_predicted_by_percentile(y, u_good, t)
    fig1.savefig("demo_qini_curve.png", dpi=110)
    fig2.savefig("demo_actual_vs_predicted_decile.png", dpi=110)
    print("\nDemo plots saved: demo_qini_curve.png, demo_actual_vs_predicted_decile.png")
