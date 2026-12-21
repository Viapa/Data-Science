"""
run_meta_baseline.py — 元学习 Baseline 主流程
================================================================================
目标
----
在 Lazada 上跑通「数据加载 -> 预处理 -> S/T/X-Learner 训练 -> test 预测 ->
统一评估」的完整链路，作为 benchmark 平台的第一批对照基线。

本脚本**不做任何纠偏**：X-Learner 的 g 用常数（纯元学习口径）。
评估全部在随机 test 上进行，复用 metrics/uplift_metrics.py 的统一尺子。

运行（在仓库根目录）:
    python lazada/run_meta_baseline.py                    # 全量
    python lazada/run_meta_baseline.py --nrows 50000      # 冒烟测试(只读前5万行)
    python lazada/run_meta_baseline.py --max-train-rows 200000 --n-estimators 150
    python lazada/run_meta_baseline.py --no-gpu           # 强制 CPU

输出目录: lazada/output/meta_baseline/
    metrics.csv                  各模型统一指标对比表
    bootstrap_ci.csv             Qini 的 bootstrap 置信区间
    qini_curve.png / uplift_curve.png / gain_decile.png / actual_vs_predicted.png
    test_uplift_preds.npz        各模型在 test 上的 uplift 打分(供后续复用)

依赖: numpy, pandas, matplotlib, xgboost （GPU 可选）
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

# 保证从任意工作目录运行都能找到 lazada/ 下的三个包
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from data.data_loader import (  # noqa: E402
    load_both,
    group_response_stats,
    missing_report,
    describe_device,
)
from metrics.uplift_metrics import (  # noqa: E402
    compare_models,
    qini_coef,
    bootstrap_ci,
    plot_curves,
    plot_gain_by_percentile,
    plot_actual_vs_predicted_by_percentile,
)
from models.meta_learners import (  # noqa: E402
    META_LEARNERS,
    build_meta_learner,
)


# ==============================================================================
# 1. 预处理：训练集拟合中位数，train/test 同用
# ==============================================================================

def median_impute(train_X: pd.DataFrame, test_X: pd.DataFrame):
    """
    用训练集逐列中位数填充 NaN，返回填充后的 numpy 数组与中位数向量。
    XGBoost 原生支持缺失值，这里填充是为了让三种 learner 输入完全统一、
    也便于后续与不支持 NaN 的方法（如部分深度模型）公平对比。
    """
    med = train_X.median(axis=0)
    med = med.fillna(0.0)  # 整列全空的极端情况
    X_tr = train_X.fillna(med).to_numpy(dtype=np.float32)
    X_te = test_X.fillna(med).to_numpy(dtype=np.float32)
    return X_tr, X_te, med.to_numpy(dtype=np.float32)


# ==============================================================================
# 2. 命令行参数
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Lazada meta-learner uplift baseline")
    p.add_argument("--nrows", type=int, default=None,
                   help="每个 split 只读取前 nrows 行(冒烟测试用)")
    p.add_argument("--max-train-rows", type=int, default=None,
                   help="对 train 随机抽样到该行数(加速用)，默认用全量")
    p.add_argument("--n-estimators", type=int, default=500,
                   help="XGBoost 树数量，默认 500")
    p.add_argument("--max-depth", type=int, default=6,
                   help="XGBoost 最大深度，默认 6")
    p.add_argument("--no-gpu", action="store_true",
                   help="强制使用 CPU")
    p.add_argument("--k", type=float, default=0.3,
                   help="Uplift@k 的 k，默认 0.3")
    p.add_argument("--n-boot", type=int, default=100,
                   help="bootstrap 次数(算 Qini 置信区间)，0 表示跳过")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--models", nargs="+", default=list(META_LEARNERS.keys()),
                   choices=list(META_LEARNERS.keys()),
                   help="要跑的元学习器，默认全部")
    p.add_argument("--out-dir", type=str, default=None,
                   help="输出目录，默认 lazada/output/meta_baseline")
    return p.parse_args()


# ==============================================================================
# 3. 主流程
# ==============================================================================

def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "meta_baseline")
    os.makedirs(out_dir, exist_ok=True)
    use_gpu = not args.no_gpu
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("Lazada Uplift — Meta-learner baseline (no debiasing)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"Models: {args.models} | n_estimators={args.n_estimators} | "
          f"max_depth={args.max_depth} | gpu={use_gpu}")

    # ---------- ① 加载 ----------
    print("\n[1/5] Loading data ...")
    train, test = load_both(nrows=args.nrows)
    print(f"train: X={train.X.shape}, y={train.y.shape}, t={train.t.shape}")
    print(f"test : X={test.X.shape}, y={test.y.shape}, t={test.t.shape}")
    print("\nTRAIN group stats (biased by production policy):")
    print(group_response_stats(train).round(5).to_string())
    print("\nTEST group stats (randomized RCT):")
    print(group_response_stats(test).round(5).to_string())
    miss = missing_report(train, top=10)
    if not miss.empty:
        print("\nTrain missing values (top 10):")
        print(miss.round(4).to_string())

    y_te, t_te = test.y, test.t
    rct_ate = float(y_te[t_te == 1].mean() - y_te[t_te == 0].mean())
    print(f"\nRCT ATE on test (unbiased reference) = {rct_ate:+.5f} "
          f"({rct_ate * 100:+.2f} pp)")

    # ---------- ② 预处理 ----------
    print("\n[2/5] Preprocessing (train median imputation) ...")
    X_tr, X_te, med = median_impute(train.X, test.X)
    y_tr, t_tr = train.y, train.t

    # 可选：训练行抽样（加速调试）
    if args.max_train_rows is not None and args.max_train_rows < len(y_tr):
        idx = rng.choice(len(y_tr), size=args.max_train_rows, replace=False)
        X_tr, y_tr, t_tr = X_tr[idx], y_tr[idx], t_tr[idx]
        print(f"Subsampled train to {len(y_tr)} rows")
    print(f"train ratio after prep: treat={t_tr.mean():.4f}, "
          f"response={y_tr.mean():.5f}")

    # ---------- ③ 训练 + 预测 ----------
    print("\n[3/5] Training meta-learners on BIASED train ...")
    xgb_kwargs = dict(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )
    uplift_preds: dict[str, np.ndarray] = {}
    for name in args.models:
        print(f"\n  --- {name} ---")
        model = build_meta_learner(
            name, use_gpu=use_gpu, seed=args.seed, **xgb_kwargs
        )
        model.fit(X_tr, y_tr, t_tr)
        u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
        uplift_preds[name] = u
        print(f"  uplift stats: mean={u.mean():+.6f}, std={u.std():.6f}, "
              f"min={u.min():+.5f}, max={u.max():+.5f}")

    # 随机 baseline：作为 Qini=0 的对照锚点
    uplift_preds["Random"] = rng.normal(size=len(y_te))

    # ---------- ④ 评估 ----------
    print("\n[4/5] Evaluating on randomized test (unified metrics) ...")
    table = compare_models(y_te, uplift_preds, t_te, k=args.k)
    print("\n" + table.round(5).to_string())
    print("\nOfficial tutorial reference (two shallow trees): Qini = -0.0086")
    table.to_csv(os.path.join(out_dir, "metrics.csv"))

    # bootstrap CI for Qini
    if args.n_boot > 0:
        print(f"\nQini bootstrap CI ({args.n_boot} resamples) ...")
        ci_rows = []
        for name, u in uplift_preds.items():
            ci = bootstrap_ci(
                y_te, u, t_te,
                lambda yy, uu, tt: qini_coef(yy, uu, tt, negative_effect=True),
                n_boot=args.n_boot, seed=args.seed,
            )
            ci_rows.append(dict(model=name, **ci))
            print(f"  {name:12s} point={ci['point']:+.4f} "
                  f"95%CI=[{ci['lo']:+.4f}, {ci['hi']:+.4f}] "
                  f"std={ci['std']:.4f}")
        ci_df = pd.DataFrame(ci_rows).set_index("model")
        ci_df.to_csv(os.path.join(out_dir, "bootstrap_ci.csv"))

    # ---------- ⑤ 可视化 & 保存 ----------
    print("\n[5/5] Saving plots and predictions ...")
    f1 = plot_curves(y_te, uplift_preds, t_te, kind="qini")
    f1.savefig(os.path.join(out_dir, "qini_curve.png"), dpi=120)
    f2 = plot_curves(y_te, uplift_preds, t_te, kind="uplift")
    f2.savefig(os.path.join(out_dir, "uplift_curve.png"), dpi=120)
    f3 = plot_gain_by_percentile(y_te, uplift_preds, t_te, n_bins=10)
    f3.savefig(os.path.join(out_dir, "gain_decile.png"), dpi=120)

    # actual vs predicted：挑 Qini 最高的模型
    best = table.index[0]
    f4 = plot_actual_vs_predicted_by_percentile(
        y_te, uplift_preds[best], t_te, n_bins=10,
        title=f"Uplift by deciles — {best}",
    )
    f4.savefig(os.path.join(out_dir, "actual_vs_predicted.png"), dpi=120)

    np.savez_compressed(
        os.path.join(out_dir, "test_uplift_preds.npz"),
        y=y_te, t=t_te, ids=test.ids,
        **uplift_preds,
    )

    print(f"\nDone. Outputs -> {out_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
