"""
run_dml2.py — DR-Learner (Doubly Robust) 主流程
================================================================================
目标
----
在 Lazada 上跑通 DR-Learner（dml2.py）的完整链路，与元学习 baseline、
R-Learner（dml.py）用**同一把尺子**对比。

本脚本的核心诊断
----------------
1. ATE 四方对照：
     naive ATE (train, 有偏)   ~ +4.72pp
     RCT   ATE (test,  无偏)   ~ +0.37pp
     R-Learner ATE (dml, 正交) = ? （若 --compare-dml 提供 npz 则显示）
     DR    ATE (train, 双稳健) = ? （带 95%CI）
   观察双稳健 AIPW 估计是否比 R-Learner 更靠近 RCT 参照。
2. propensity OOF AUC + DR 伪结果 φ 的取值范围（IPW 尾部是否爆炸）。
3. uplift 排序指标：test 上 Qini / AUUC / uplift@k + bootstrap CI。

运行（脚本在 lazada/run/ 下，从仓库根目录执行）:
    python lazada/run/run_dml2.py                            # 全量，默认 DR-Learner
    python lazada/run/run_dml2.py --nrows 50000 --n-boot 0   # 冒烟测试
    python lazada/run/run_dml2.py --models DR-Learner DR-Learner-noCF
    python lazada/run/run_dml2.py --compare-meta --compare-dml  # 三方一起比
    python lazada/run/run_dml2.py --no-gpu                   # 强制 CPU

输出目录: lazada/run/output/dml2/  (与 meta_baseline / dml 平级)
    metrics.csv / bootstrap_ci.csv / ate_diagnostics.csv
    qini_curve.png / uplift_curve.png / gain_decile.png / actual_vs_predicted.png
    test_uplift_preds.npz

依赖: numpy, pandas, matplotlib, scikit-learn, xgboost
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# 脚本在 lazada/run/，其父目录 lazada/ 才是各包的根；两个都加，兼容任意启动方式
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LAZADA_ROOT = os.path.dirname(SCRIPT_DIR)
for _p in (SCRIPT_DIR, LAZADA_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.data_loader import (  # noqa: E402
    load_both,
    group_response_stats,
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
from models.dml2 import DR_MODELS, build_dr_model  # noqa: E402


# ==============================================================================
# 1. 预处理（与 run_meta_baseline.py / run_dml.py 完全一致，保证可比）
# ==============================================================================

def median_impute(train_X: pd.DataFrame, test_X: pd.DataFrame):
    """训练集逐列中位数填充，train/test 用同一组中位数。"""
    med = train_X.median(axis=0).fillna(0.0)
    return (
        train_X.fillna(med).to_numpy(dtype=np.float32),
        test_X.fillna(med).to_numpy(dtype=np.float32),
        med.to_numpy(dtype=np.float32),
    )


# ==============================================================================
# 2. 命令行参数
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Lazada DR-Learner (doubly robust) uplift")
    p.add_argument("--nrows", type=int, default=None,
                   help="每个 split 只读前 nrows 行(冒烟测试)")
    p.add_argument("--max-train-rows", type=int, default=None,
                   help="对 train 随机抽样到该行数(加速用)")
    p.add_argument("--n-estimators", type=int, default=500,
                   help="XGBoost 树数量，默认 500")
    p.add_argument("--max-depth", type=int, default=6,
                   help="XGBoost 最大深度，默认 6")
    p.add_argument("--n-folds", type=int, default=5,
                   help="cross-fitting 折数，默认 5")
    p.add_argument("--clip-e", type=float, default=0.01,
                   help="propensity 分母裁剪下限，默认 0.01")
    p.add_argument("--pseudo-clip", type=float, default=5.0,
                   help="DR 伪结果 φ 的裁剪边界，默认 ±5")
    p.add_argument("--no-gpu", action="store_true", help="强制 CPU")
    p.add_argument("--k", type=float, default=0.3, help="Uplift@k 的 k，默认 0.3")
    p.add_argument("--n-boot", type=int, default=100,
                   help="bootstrap 次数(算 Qini CI)，0 表示跳过")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--models", nargs="+", default=["DR-Learner"],
                   choices=list(DR_MODELS.keys()),
                   help="要跑的 DR 变体，默认仅 DR-Learner")
    p.add_argument("--out-dir", type=str, default=None,
                   help="输出目录，默认 lazada/run/output/dml2")
    p.add_argument("--compare-meta", action="store_true",
                   help="把 meta_baseline 已保存的 test 预测一起纳入对比")
    p.add_argument("--compare-dml", action="store_true",
                   help="把 R-Learner(dml) 已保存的 test 预测一起纳入对比")
    return p.parse_args()


# ==============================================================================
# 3. 主流程
# ==============================================================================

def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "dml2")
    os.makedirs(out_dir, exist_ok=True)
    use_gpu = not args.no_gpu
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("Lazada Uplift — DR-Learner (doubly robust, cross-fitted)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"Models: {args.models} | n_estimators={args.n_estimators} | "
          f"max_depth={args.max_depth} | n_folds={args.n_folds} | "
          f"clip_e={args.clip_e} | gpu={use_gpu}")

    # ---------- ① 加载 ----------
    print("\n[1/5] Loading data ...")
    train, test = load_both(nrows=args.nrows)
    print(f"train: X={train.X.shape}, y={train.y.shape}, t={train.t.shape}")
    print(f"test : X={test.X.shape}, y={test.y.shape}, t={test.t.shape}")
    print("\nTRAIN group stats (biased by production policy):")
    print(group_response_stats(train).round(5).to_string())
    print("\nTEST group stats (randomized RCT):")
    print(group_response_stats(test).round(5).to_string())

    y_te, t_te = test.y, test.t
    rct_ate = float(y_te[t_te == 1].mean() - y_te[t_te == 0].mean())

    # ---------- ② 预处理 ----------
    print("\n[2/5] Preprocessing (train median imputation) ...")
    X_tr, X_te, _ = median_impute(train.X, test.X)
    y_tr, t_tr = train.y, train.t
    if args.max_train_rows is not None and args.max_train_rows < len(y_tr):
        idx = rng.choice(len(y_tr), size=args.max_train_rows, replace=False)
        X_tr, y_tr, t_tr = X_tr[idx], y_tr[idx], t_tr[idx]
        print(f"Subsampled train to {len(y_tr)} rows")

    naive_ate = float(y_tr[t_tr == 1].mean() - y_tr[t_tr == 0].mean())
    print(f"Naive ATE on train (BIASED)  = {naive_ate:+.5f} ({naive_ate*100:+.2f} pp)")
    print(f"RCT   ATE on test  (UNBIASED) = {rct_ate:+.5f} ({rct_ate*100:+.2f} pp)")

    # ---------- ③ 训练 DR-Learner ----------
    print("\n[3/5] Training DR-Learner (cross-fitted AIPW) on BIASED train ...")
    xgb_kwargs = dict(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
    )
    uplift_preds: dict[str, np.ndarray] = {}
    ate_rows = []

    for name in args.models:
        print(f"\n  --- {name} ---")
        model = build_dr_model(
            name,
            n_folds=args.n_folds,
            use_gpu=use_gpu,
            seed=args.seed,
            clip_e=args.clip_e,
            pseudo_clip=args.pseudo_clip,
            **xgb_kwargs,
        )
        model.fit(X_tr, y_tr, t_tr)

        auc = roc_auc_score(t_tr, model.oof_propensity_)
        ate, se = model.ate_, model.ate_se_
        lo, hi = model.ate_ci95_
        phi = model.dr_pseudo_
        print(f"  propensity OOF AUC = {auc:.4f}  "
              f"(>0.5 means treatment was selectable by X)")
        print(f"  DR pseudo φ: mean={phi.mean():+.5f}, std={phi.std():.5f}, "
              f"min={phi.min():+.4f}, max={phi.max():+.4f}")
        print(f"  doubly-robust ATE = {ate:+.5f} ({ate*100:+.2f} pp) | "
              f"SE={se:.5f} | 95%CI=[{lo:+.5f}, {hi:+.5f}]")
        print(f"  naive/RCT ratio = {naive_ate/rct_ate:.2f}x  |  "
              f"DR/RCT gap = {(ate-rct_ate)*100:+.2f} pp")

        ate_rows.append(dict(
            model=name, propensity_oof_auc=auc,
            naive_ate_train=naive_ate, rct_ate_test=rct_ate,
            dr_ate=ate, dr_ate_se=se, ci95_lo=lo, ci95_hi=hi,
            phi_std=float(phi.std()), phi_min=float(phi.min()),
            phi_max=float(phi.max()),
        ))

        u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
        uplift_preds[name] = u
        print(f"  uplift stats: mean={u.mean():+.6f}, std={u.std():.6f}, "
              f"min={u.min():+.5f}, max={u.max():+.5f}")

    pd.DataFrame(ate_rows).set_index("model").to_csv(
        os.path.join(out_dir, "ate_diagnostics.csv")
    )
    uplift_preds["Random"] = rng.normal(size=len(y_te))

    # ---------- ④ 评估 ----------
    print("\n[4/5] Evaluating on randomized test (unified metrics) ...")

    # 沿用既有口径：从其他 baseline 的 npz 里加载 test 预测，纳入同一张对比表
    past_dirs = []
    if args.compare_meta:
        past_dirs.append(("meta", os.path.join(
            SCRIPT_DIR, "output", "meta_baseline", "test_uplift_preds.npz"
        )))
    if args.compare_dml:
        past_dirs.append(("dml(R)", os.path.join(
            SCRIPT_DIR, "output", "dml", "test_uplift_preds.npz"
        )))
    for tag, path in past_dirs:
        if not os.path.exists(path):
            print(f"[WARN] npz not found: {path} (skip {tag})")
            continue
        with np.load(path) as z:
            added = []
            for nm in z.files:
                if nm in ("y", "t", "ids"):
                    continue
                if len(z[nm]) == len(y_te):
                    uplift_preds[f"{tag}:{nm}"] = z[nm]
                    added.append(nm)
        print(f"Included {tag} predictions: {added}")

    table = compare_models(y_te, uplift_preds, t_te, k=args.k)
    print("\n" + table.round(5).to_string())
    print("\nOfficial tutorial reference (two shallow trees): Qini = -0.0086")
    table.to_csv(os.path.join(out_dir, "metrics.csv"))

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
            print(f"  {name:20s} point={ci['point']:+.4f} "
                  f"95%CI=[{ci['lo']:+.4f}, {ci['hi']:+.4f}] std={ci['std']:.4f}")
        pd.DataFrame(ci_rows).set_index("model").to_csv(
            os.path.join(out_dir, "bootstrap_ci.csv")
        )

    # ---------- ⑤ 可视化 & 保存 ----------
    print("\n[5/5] Saving plots and predictions ...")
    f1 = plot_curves(y_te, uplift_preds, t_te, kind="qini")
    f1.savefig(os.path.join(out_dir, "qini_curve.png"), dpi=120)
    f2 = plot_curves(y_te, uplift_preds, t_te, kind="uplift")
    f2.savefig(os.path.join(out_dir, "uplift_curve.png"), dpi=120)
    f3 = plot_gain_by_percentile(y_te, uplift_preds, t_te, n_bins=10)
    f3.savefig(os.path.join(out_dir, "gain_decile.png"), dpi=120)

    best = table.index[0]
    f4 = plot_actual_vs_predicted_by_percentile(
        y_te, uplift_preds[best], t_te, n_bins=10,
        title=f"Uplift by deciles — {best}",
    )
    f4.savefig(os.path.join(out_dir, "actual_vs_predicted.png"), dpi=120)

    np.savez_compressed(
        os.path.join(out_dir, "test_uplift_preds.npz"),
        y=y_te, t=t_te, ids=test.ids, **uplift_preds,
    )

    print(f"\nDone. Outputs -> {out_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
