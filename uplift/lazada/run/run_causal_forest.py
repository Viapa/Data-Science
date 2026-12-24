"""
run_causal_forest.py — 标准因果森林 (econml CausalForestDML) 主流程
================================================================================
目标
----
在 Lazada 上跑通「数据加载 -> 预处理 -> econml 因果森林训练 -> test 预测 ->
统一评估」链路，与 meta-learner / DML / DR 用**同一把尺子**对比。

本脚本的核心诊断
----------------
1. ATE 三方对照：
     naive ATE (train, 有偏)   ~ +4.72pp
     RCT   ATE (test,  无偏)   ~ +0.37pp
     CF    ATE (train, 正交)   = ? （带 95%CI）
2. propensity OOF AUC：交叉拟合 ê(x) 区分 T/C 的能力，量化选择偏差强度。
3. 【econml 独有】个体 CATE 置信区间诊断：
     - lo>0 占比：效应「统计上确定为正」的用户比例
     - 区间平均宽度：效应估计的不确定性
   这是自研版给不出、而补贴决策真正关心的量——能筛出「真值得发券」的人群。
4. uplift 排序指标：test 上的 Qini / AUUC / uplift@k + bootstrap CI。

运行（脚本在 lazada/run/ 下，从仓库根目录执行）:
    python lazada/run/run_causal_forest.py --nrows 50000 --n-boot 0  # 冒烟
    python lazada/run/run_causal_forest.py                          # 全量
    python lazada/run/run_causal_forest.py --compare-meta --compare-dml --compare-dml2
    python lazada/run/run_causal_forest.py --no-gpu                 # 强制 CPU

输出目录: lazada/run/output/causal_forest/
    metrics.csv / bootstrap_ci.csv / ate_diagnostics.csv / cate_interval_diagnostics.csv
    qini_curve.png / uplift_curve.png / gain_decile.png / actual_vs_predicted.png
    test_uplift_preds.npz

依赖: numpy, pandas, matplotlib, scikit-learn, xgboost, econml（已本地安装）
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
from models.causal_forest import (  # noqa: E402
    ECONML_CF_MODELS,
    build_econml_causal_forest,
)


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
    p = argparse.ArgumentParser(
        description="Lazada 标准因果森林 (econml CausalForestDML) uplift"
    )
    p.add_argument("--nrows", type=int, default=None,
                   help="每个 split 只读前 nrows 行(冒烟测试)")
    p.add_argument("--max-train-rows", type=int, default=None,
                   help="对 train 随机抽样到该行数(加速用)")
    p.add_argument("--n-trees", type=int, default=200,
                   help="因果森林树数量，默认 200")
    p.add_argument("--max-depth", type=int, default=6,
                   help="单棵树最大深度，默认 10")
    p.add_argument("--min-samples-leaf", type=int, default=20,
                   help="叶子最小样本数，默认 20")
    p.add_argument("--n-estimators", type=int, default=200,
                   help="XGBoost nuisance 树数量，默认 500")
    p.add_argument("--nuisance-max-depth", type=int, default=6,
                   help="XGBoost nuisance 最大深度，默认 6（与森林 --max-depth 解耦）")
    p.add_argument("--cv", type=int, default=3,
                   help="nuisance 交叉拟合折数，默认 5")
    p.add_argument("--n-jobs", type=int, default=-1,
                   help="森林构建并行线程数，默认 -1(全部核)")
    p.add_argument("--no-gpu", action="store_true", help="强制 CPU")
    p.add_argument("--k", type=float, default=0.3, help="Uplift@k 的 k，默认 0.3")
    p.add_argument("--n-boot", type=int, default=100,
                   help="bootstrap 次数(算 Qini CI)，0 表示跳过")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--models", nargs="+", default=["EconmlCF"],
                   choices=list(ECONML_CF_MODELS.keys()),
                   help="要跑的变体，默认仅 EconmlCF")
    p.add_argument("--out-dir", type=str, default=None,
                   help="输出目录，默认 lazada/run/output/causal_forest")
    p.add_argument("--compare-meta", action="store_true",
                   help="把 meta_baseline 已保存的 test 预测一起纳入对比")
    p.add_argument("--compare-dml", action="store_true",
                   help="把 DML 已保存的 test 预测一起纳入对比")
    p.add_argument("--compare-dml2", action="store_true",
                   help="把 DR-Learner 已保存的 test 预测一起纳入对比")
    return p.parse_args()


# ==============================================================================
# 3. 读取已有模型预测（统一对比用）
# ==============================================================================

def load_prior_preds(args, y_len: int) -> dict[str, np.ndarray]:
    """按开关把已有 npz 里的 test uplift 预测读进来，键名前加标签前缀。"""
    out: dict[str, np.ndarray] = {}
    specs = []
    if args.compare_meta:
        specs.append(("meta_baseline", ["S-Learner", "T-Learner", "X-Learner"], "meta"))
    if args.compare_dml:
        specs.append(("dml", ["DML-R"], "dml"))
    if args.compare_dml2:
        specs.append(("dml2", ["DR-Learner"], "dr"))

    for folder, names, prefix in specs:
        path = os.path.join(SCRIPT_DIR, "output", folder, "test_uplift_preds.npz")
        if not os.path.exists(path):
            print(f"[WARN] npz not found: {path} (skip)")
            continue
        with np.load(path) as z:
            for nm in names:
                if nm in z.files and len(z[nm]) == y_len:
                    out[f"{prefix}:{nm}"] = z[nm]
        print(f"Included predictions from {path}")
    return out


# ==============================================================================
# 4. 主流程
# ==============================================================================

def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "causal_forest")
    os.makedirs(out_dir, exist_ok=True)
    use_gpu = not args.no_gpu
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("Lazada Uplift — Standard Causal Forest (econml CausalForestDML)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"Models: {args.models} | n_trees={args.n_trees} | tree_depth={args.max_depth} | "
          f"nuisance_depth={args.nuisance_max_depth} | "
          f"min_leaf={args.min_samples_leaf} | cv={args.cv} | gpu={use_gpu}(nuisance only)")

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

    # ---------- ③ 训练 econml 因果森林 ----------
    print("\n[3/5] Training econml CausalForestDML on BIASED train ...")
    # max_depth 归森林树；nuisance 深度单列，二者不再共用同名键
    xgb_kwargs = dict(n_estimators=args.n_estimators)
    uplift_preds: dict[str, np.ndarray] = {}
    ate_rows = []
    ci_rows = []

    for name in args.models:
        print(f"\n  --- {name} ---")
        model = build_econml_causal_forest(
            name, n_trees=args.n_trees, max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf, cv=args.cv,
            n_jobs=args.n_jobs, use_gpu=use_gpu, seed=args.seed,
            nuisance_max_depth=args.nuisance_max_depth,
            **xgb_kwargs,
        )
        model.fit(X_tr, y_tr, t_tr)

        # propensity 区分度（OOF，未自预测）
        auc = roc_auc_score(t_tr, model.oof_propensity_)
        ate, se = model.ate_, model.ate_se_
        lo, hi = model.ate_ci95_
        print(f"  propensity OOF AUC = {auc:.4f}  "
              f"(>0.5 means treatment was selectable by X)")
        print(f"  orthogonal ATE = {ate:+.5f} ({ate*100:+.2f} pp) | "
              f"SE={se:.5f} | 95%CI=[{lo:+.5f}, {hi:+.5f}]")
        print(f"  naive/RCT ratio = {naive_ate/rct_ate:.2f}x  |  "
              f"CF/RCT gap = {(ate-rct_ate)*100:+.2f} pp")

        ate_rows.append(dict(
            model=name, propensity_oof_auc=auc,
            naive_ate_train=naive_ate, rct_ate_test=rct_ate,
            cf_ate=ate, cf_ate_se=se, ci95_lo=lo, ci95_hi=hi,
        ))

        u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
        uplift_preds[name] = u
        print(f"  uplift stats: mean={u.mean():+.6f}, std={u.std():.6f}, "
              f"min={u.min():+.5f}, max={u.max():+.5f}")

        # ---- 【econml 独有】个体 CATE 置信区间诊断 ----
        if getattr(model, "inference", None) is not None:
            ci_lo, ci_hi = model.predict_interval(X_te, alpha=0.05)
            frac_positive = float(np.mean(ci_lo > 0))   # 效应统计上确定为正
            frac_negative = float(np.mean(ci_hi < 0))   # 效应统计上确定为负
            avg_width = float(np.mean(ci_hi - ci_lo))
            print(f"  CATE 95%CI: frac(lo>0)={frac_positive:.4f}  "
                  f"frac(hi<0)={frac_negative:.4f}  avg_width={avg_width:.5f}")
            ci_rows.append(dict(
                model=name, frac_ci_positive=frac_positive,
                frac_ci_negative=frac_negative, avg_ci_width=avg_width,
            ))
            # 保存区间供后续业务筛选使用
            np.savez_compressed(
                os.path.join(out_dir, f"cate_interval_{name.replace('/', '_')}.npz"),
                lo=ci_lo, hi=ci_hi, point=u,
            )

        # 特征重要性 top10
        if model.feature_importances_ is not None and len(model.feature_importances_) > 0:
            imp = model.feature_importances_
            top = np.argsort(-imp)[:10]
            names = test.feature_names
            # econml 的 feature_importances_ 是归一化到 [0,1] 的占比，需用小数格式
            print("  top10 features by split frequency: " + ", ".join(
                f"{names[i]}:{imp[i]:.4f}" if i < len(names) else f"f{i}:{imp[i]:.4f}"
                for i in top
            ))

    pd.DataFrame(ate_rows).set_index("model").to_csv(
        os.path.join(out_dir, "ate_diagnostics.csv")
    )
    if ci_rows:
        pd.DataFrame(ci_rows).set_index("model").to_csv(
            os.path.join(out_dir, "cate_interval_diagnostics.csv")
        )
    uplift_preds["Random"] = rng.normal(size=len(y_te))

    # ---------- ④ 评估 ----------
    print("\n[4/5] Evaluating on randomized test (unified metrics) ...")
    uplift_preds.update(load_prior_preds(args, len(y_te)))

    table = compare_models(y_te, uplift_preds, t_te, k=args.k)
    print("\n" + table.round(5).to_string())
    print("\nOfficial tutorial reference (two shallow trees): Qini = -0.0086")
    table.to_csv(os.path.join(out_dir, "metrics.csv"))

    if args.n_boot > 0:
        print(f"\nQini bootstrap CI ({args.n_boot} resamples) ...")
        boot_rows = []
        for name, u in uplift_preds.items():
            ci = bootstrap_ci(
                y_te, u, t_te,
                lambda yy, uu, tt: qini_coef(yy, uu, tt, negative_effect=True),
                n_boot=args.n_boot, seed=args.seed,
            )
            boot_rows.append(dict(model=name, **ci))
            print(f"  {name:20s} point={ci['point']:+.4f} "
                  f"95%CI=[{ci['lo']:+.4f}, {ci['hi']:+.4f}] std={ci['std']:.4f}")
        pd.DataFrame(boot_rows).set_index("model").to_csv(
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

    # 只给本脚本自己的模型画 actual_vs_predicted（避免和带前缀的对比模型混杂）
    own_name = args.models[0]
    f4 = plot_actual_vs_predicted_by_percentile(
        y_te, uplift_preds[own_name], t_te, n_bins=10,
        title=f"Uplift by deciles — {own_name}",
    )
    f4.savefig(os.path.join(out_dir, "actual_vs_predicted.png"), dpi=120)

    save_preds = {k: v for k, v in uplift_preds.items()}
    np.savez_compressed(
        os.path.join(out_dir, "test_uplift_preds.npz"),
        y=y_te, t=t_te, ids=test.ids, **save_preds,
    )

    print(f"\nDone. Outputs -> {out_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
