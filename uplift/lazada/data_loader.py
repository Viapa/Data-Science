"""
data_loader.py — Lazada Voucher 数据统一导入与分析模块
================================================================================
作用
----
为 benchmark 平台提供**统一的数据出口**：任何模型都从这里拿到相同格式的
(X, y, t, data_id)，避免每个模型各写一套 CSV 读取逻辑导致口径不一致。

设计要点
--------
1. 统一接口: load_lazada(split) -> LazyData，字段 .X / .y / .t / .ids / .feature_names
2. 适配不同模型输入格式: 提供 to_numpy() / to_DataFrame() / to_torch() 三种出口
   - sklearn 系模型 (S/T/X-Learner, Causal Forest) -> to_numpy()
   - pandas 管道 -> .X 直接是 DataFrame
   - 深度模型 (TARNet/DragonNet/CHAUN...) -> to_torch(device) 自动 GPU/CPU
3. device 自适应: get_device() 有 CUDA 用 GPU，否则 CPU（供后续深度模型用）
4. 基础分析: 缺失值、分组转化率、train/test 分布漂移(SMD) —— 供偏差诊断复用

注意
----
- 文件有表头，首行是列名，直接 pd.read_csv，不传 names=
- data_id 是字符串标识，非特征，单独放 .ids
- X = [f0..f82], y = label, t = is_treat
- train 含 NaN，建模前需填充；本模块只报告缺失，不擅自填充
- 本模块不执行，由用户在本地运行
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

# PROJECT_ROOT = 本文件所在目录(lazada/) 的上一级 = uplift/
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "lazada", "dataset")

FILES = {
    "train": "full_trainset.csv",
    "test": "full_testset.csv",
}
LABEL_COL = "label"
TREAT_COL = "is_treat"
ID_COL = "data_id"
N_FEATURES = 83


# ==============================================================================
# 1. device 自适应（供后续深度模型使用）
# ==============================================================================

def get_device(prefer_gpu: bool = True):
    """
    返回 torch.device：有 CUDA 且 prefer_gpu=True 则用 GPU，否则 CPU。
    延迟 import torch —— 因此本模块在没有 torch 的环境也能正常导入。
    """
    try:
        import torch
    except ImportError:
        return None
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_device() -> str:
    """打印设备状态的字符串描述（不依赖 torch 也能用）。"""
    try:
        import torch
    except ImportError:
        return "torch not installed -> models will run on numpy/pandas (CPU) only"
    if torch.cuda.is_available():
        return (f"CUDA available: {torch.cuda.device_count()} GPU(s), "
                f"device={torch.cuda.get_device_name(0)}")
    return "CUDA not available -> models will use CPU"


# ==============================================================================
# 2. 统一数据容器
# ==============================================================================

@dataclass
class LazyData:
    """
    Lazada 数据的统一容器。

    字段
        X            : DataFrame, 特征 [f0..f82]
        y            : ndarray(int8), label
        t            : ndarray(int8), is_treat
        ids          : ndarray(str), data_id
        feature_names: list[str]
        split        : 'train' or 'test'
    """
    X: pd.DataFrame
    y: np.ndarray
    t: np.ndarray
    ids: np.ndarray
    feature_names: list[str]
    split: str

    def __len__(self) -> int:
        return len(self.y)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def to_numpy(self, fill_na: float | None = None, dtype=np.float32):
        """
        输出 sklearn 系模型需要的 (X, y, t) numpy 三元组。
        fill_na 不为 None 时，先用该值填充 NaN（默认训练常填中位数）。
        """
        X = self.X if fill_na is None else self.X.fillna(fill_na)
        return X.to_numpy(dtype=dtype), self.y, self.t

    def to_DataFrame(self, fill_na: float | None = None) -> pd.DataFrame:
        """输出带标签的完整 DataFrame（pandas 管道 / 探索分析用）。"""
        df = self.X.copy()
        if fill_na is not None:
            df = df.fillna(fill_na)
        df[LABEL_COL] = self.y
        df[TREAT_COL] = self.t
        return df

    def to_torch(self, fill_na: float | None = None, device=None, dtype=None):
        """
        输出深度模型需要的 (X_tensor, y_tensor, t_tensor)，自动放到 device。
        device=None 时调用 get_device()；dtype=None 时默认 float32。
        """
        import torch
        X_np, y_np, t_np = self.to_numpy(fill_na=fill_na, dtype=np.float32)
        if device is None:
            device = get_device()
        if dtype is None:
            dtype = torch.float32
        X = torch.as_tensor(X_np, dtype=dtype, device=device)
        y = torch.as_tensor(y_np.astype(np.float32), device=device)
        t = torch.as_tensor(t_np.astype(np.float32), device=device)
        return X, y, t


# ==============================================================================
# 3. 加载入口
# ==============================================================================

def load_lazada(
    split: Literal["train", "test"] = "train",
    *,
    data_dir: str | None = None,
    usecols: list[str] | None = None,
    nrows: int | None = None,
    dtype_features: str = "float32",
) -> LazyData:
    """
    加载 train 或 test，返回统一 LazyData 容器。

    参数
        split        : 'train' / 'test'
        data_dir     : CSV 所在目录，默认 lazada/dataset/
        usecols      : 只读取指定列（调试时可读子集加速）
        nrows        : 只读取前 nrows 行（快速冒烟测试）
        dtype_features: 特征读取精度，默认 float32 省内存
    """
    if split not in FILES:
        raise ValueError(f"split 必须为 'train' 或 'test'，收到 {split}")
    data_dir = data_dir or DEFAULT_DATA_DIR
    path = os.path.join(data_dir, FILES[split])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"找不到数据文件: {path}\n请把 Lazada CSV 放到 {data_dir}，或传 data_dir 指定路径"
        )

    if usecols is None:
        feature_cols = [f"f{i}" for i in range(N_FEATURES)]
        cols = [ID_COL, LABEL_COL, TREAT_COL] + feature_cols
    else:
        cols = list(dict.fromkeys(usecols))  # 去重且保序
        feature_cols = [c for c in cols if c not in (ID_COL, LABEL_COL, TREAT_COL)]

    dtypes = {c: dtype_features for c in feature_cols}
    dtypes.update({LABEL_COL: "int8", TREAT_COL: "int8", ID_COL: "string"})

    df = pd.read_csv(path, usecols=cols, dtype=dtypes, nrows=nrows)
    feature_names = [c for c in df.columns if c in feature_cols]

    for required in (LABEL_COL, TREAT_COL):
        if required not in df.columns:
            raise ValueError(f"CSV 缺少必要列: {required}")

    X = df[feature_names].reset_index(drop=True)
    y = df[LABEL_COL].to_numpy(dtype=np.int8)
    t = df[TREAT_COL].to_numpy(dtype=np.int8)
    ids = df[ID_COL].to_numpy() if ID_COL in df.columns else np.array([], dtype=str)

    return LazyData(
        X=X, y=y, t=t, ids=ids, feature_names=feature_names, split=split
    )


def load_both(**kwargs) -> tuple[LazyData, LazyData]:
    """一次加载 train 和 test，返回 (train, test)。kwargs 透传给 load_lazada。"""
    return load_lazada("train", **kwargs), load_lazada("test", **kwargs)


# ==============================================================================
# 4. 基础分析工具
# ==============================================================================

def group_response_stats(data: LazyData) -> pd.DataFrame:
    """
    分组响应率统计：treatment/control 的样本数、响应数、响应率。
    用来一眼看出 train 的选择偏差与 test 的随机性差异。
    """
    rows = []
    for name, mask in [("control", data.t == 0), ("treatment", data.t == 1)]:
        y_g = data.y[mask]
        rows.append(dict(
            group=name,
            n=int(mask.sum()),
            responses=int(y_g.sum()),
            response_rate=float(y_g.mean()) if y_g.size else np.nan,
        ))
    return pd.DataFrame(rows).set_index("group")


def missing_report(data: LazyData, top: int = 15) -> pd.DataFrame:
    """各特征缺失值统计，按缺失率降序返回前 top 个。"""
    miss = data.X.isna().sum()
    rate = miss / len(data)
    out = pd.DataFrame({"n_missing": miss, "missing_rate": rate})
    return out[out.n_missing > 0].sort_values("missing_rate", ascending=False).head(top)


def standardize_mean_diff(
    train: LazyData, test: LazyData, *, max_features: int | None = None
) -> pd.DataFrame:
    """
    标准化均值差 SMD = (mean_test - mean_train) / sqrt((var_train + var_test)/2)
    因果推断里 |SMD| > 0.1 视为分布不平衡。用于量化 train/test 样本偏差。
    返回按 |SMD| 降序的 DataFrame。
    """
    common = [c for c in train.feature_names if c in set(test.feature_names)]
    if max_features:
        common = common[:max_features]
    rows = []
    for c in common:
        a = train.X[c].to_numpy(dtype=np.float64)
        b = test.X[c].to_numpy(dtype=np.float64)
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        if a.size == 0 or b.size == 0:
            continue
        pooled = np.sqrt((a.var() + b.var()) / 2)
        smd = (b.mean() - a.mean()) / pooled if pooled > 0 else 0.0
        rows.append(dict(feature=c, mean_train=a.mean(), mean_test=b.mean(), smd=smd))
    out = pd.DataFrame(rows)
    out["abs_smd"] = out["smd"].abs()
    return out.sort_values("abs_smd", ascending=False).reset_index(drop=True)


def imbalance_summary(data: LazyData) -> dict:
    """返回处理组占比与响应率等汇总数字（快速 sanity check）。"""
    return dict(
        split=data.split,
        n=len(data),
        treat_ratio=float(data.t.mean()),
        overall_response_rate=float(data.y.mean()),
        treat_response_rate=float(data.y[data.t == 1].mean()),
        ctrl_response_rate=float(data.y[data.t == 0].mean()),
        naive_ate=float(data.y[data.t == 1].mean() - data.y[data.t == 0].mean()),
    )


# ==============================================================================
# 5. 冒烟测试（只读前若干行，验证文件可读）
# ==============================================================================

if __name__ == "__main__":
    print("=== Device ===")
    print(describe_device())

    for split in ("train", "test"):
        print(f"\n=== {split.upper()} (nrows=5000 smoke test) ===")
        d = load_lazada(split, nrows=5000)
        print(f"shape X={d.X.shape}, y={d.y.shape}, t={d.t.shape}, ids={d.ids.shape}")
        print(f"feature_names[:5]={d.feature_names[:5]} ... [{d.n_features} features]")
        print("missing (top):")
        print(missing_report(d, top=5).to_string())

    print("\n=== group response stats (full train/test) ===")
    tr, te = load_both()
    print("TRAIN:\n", group_response_stats(tr).round(5).to_string())
    print("TEST:\n", group_response_stats(te).round(5).to_string())
    print("\nTRAIN summary:", {k: round(v, 5) for k, v in imbalance_summary(tr).items() if isinstance(v, float)})
    print("TEST  summary:", {k: round(v, 5) for k, v in imbalance_summary(te).items() if isinstance(v, float)})

    print("\n=== train/test distribution drift (top 10 by |SMD|) ===")
    print(standardize_mean_diff(tr, te).head(10).round(4).to_string(index=False))
