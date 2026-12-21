"""
run_ct.py — Class Transformation Uplift 主流程
================================================================================
目标
----
在 Lazada 上把「标准 CT 为什么失败」这件事用数字钉死，并观察两个救援变体。
与 meta / DML / CF 用**同一把尺子**（uplift_metrics）对比。

本脚本的核心诊断（CT 特有，其他模型没有）
--------------------------------------------------------------------------------
1. τ̂ 与逆倾向得分的相关性：
     corr(τ̂, e)       —— 标准 CT 应强负相关（被发过券的人得分低）
     corr(τ̂, 1-2e)    —— 标准 CT 应接近 +1（退化为 1-2e 的理论预测）
   这是"CT 学成了谁没被发券、而不是谁因券购买"的直接证据。
2. ATE 对照：CT-Standard 的 mean(τ̂) ≈ +0.55（放大 ~150 倍），
   对比 RCT 真值 +0.0037 与 DR/CF 的正交 ATE ≈ +0.005。
3. Z 标签分布：CT-IPW 的 transformed outcome 是否尾部爆炸。

运行（从仓库根目录执行）:
    python lazada/run/run_ct.py --nrows 50000 --max-train-rows 50000 --n-boot 0  # 冒烟
    python lazada/run/run_ct.py --models CT-Standard CT-IPW CT-IPW-clip
    python lazada/run/run_ct.py --compare-meta --compare-dml2 --compare-cf        # 全场对比

输出目录: lazada/run/output/ct/
    metrics.csv / bootstrap_ci.csv / ct_diagnostics.csv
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

# 脚本在 lazada/run/，其父目录 lazada/ 才是各包的根；两个都加，兼容任意启动方式
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LAZADA_ROOT = os.path.dirname(SCRIPT_DIR)
for _p in (SCRIPT_DIR, LAZADA_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.data_loader import load_both, group_response_stats, describe_device  # noqa: E402
from metrics.uplift_metrics import (  # noqa: E402
    compare_models,
    qini_coef,
    bootstrap_ci,
    plot_curves,
    plot_gain_by_percentile,
    plot_actual_vs_predicted_by_percentile,
)
from models.class_transformation import CT_METHODS, build_ct_model  # noqa: E402


# ==============================================================================
# 1. 预处理（与 run_dml.py 完全一致，保证可比）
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
    p = argparse.ArgumentParser(description="Lazada Class Transformation uplift")
    p.add_argument("--nrows", type=int, default=None,
                   help="每个 split 只读前 nrows 行(冒烟测试)")
    p.add_argument("--max-train-rows", type=int, default=None,
                   help="对 train 随机抽样到该行数(加速用)")
    p.add_argument("--n-estimators", type=int, default=500,
                   help="XGBoost 树数量，默认 500")
    p.add_argument("--max-depth", type=int, default=6,
                   help="XGBoost 最大深度，默认 6")
    p.add_argument("--n-folds", type=int, default=5,
                   help="propensity cross-fitting 折数，默认 5")
    p.add_argument("--no-gpu", action="store_true", help="强制 CPU")
    p.add_argument("--k", type=float, default=0.3, help="Uplift@k 的 k，默认 0.3")
    p.add_argument("--n-boot", type=int, default=100,
                   help="bootstrap 次数(算 Qini CI)，0 表示跳过")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--models", nargs="+", default=list(CT_METHODS.keys()),
                   choices=list(CT_METHODS.keys()),
                   help="要跑的 CT 变体，默认全部三个")
    p.add_argument("--out-dir", type=str, default=None,
                   help="输出目录，默认 lazada/run/output/ct")
    p.add_argument("--compare-meta", action="store_true",
                   help="纳入 meta_baseline 的 test 预测")
    p.add_argument("--compare-dml", action="store_true",
                   help="纳入 DML-R 的 test 预测")
    p.add_argument("--compare-dml2", action="store_true",
                   help="纳入 DR-Learner 的 test 预测")
    p.add_argument("--compare-cf", action="store_true",
                   help="纳入 econml 因果森林的 test 预测")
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
    if args.compare_cf:
        specs.append(("causal_forest", ["EconmlCF"], "cf"))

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
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "ct")
    os.makedirs(out_dir, exist_ok=True)
    use_gpu = not args.no_gpu
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("Lazada Uplift — Class Transformation (negative baseline + rescue)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"Models: {args.models} | n_estimators={args.n_estimators} | "
          f"max_depth={args.max_depth} | n_folds={args.n_folds} | gpu={use_gpu}")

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

    # ---------- ③ 训练 CT ----------
    print("\n[3/5] Training Class Transformation on BIASED train ...")
    xgb_kwargs = dict(n_estimators=args.n_estimators, max_depth=args.max_depth)
    uplift_preds: dict[str, np.ndarray] = {}
    diag_rows = []

    for name in args.models:
        print(f"\n  --- {name} ---")
        model = build_ct_model(
            name, n_folds=args.n_folds, use_gpu=use_gpu,
            seed=args.seed, **xgb_kwargs
        )
        model.fit(X_tr, y_tr, t_tr)

        u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
        uplift_preds[name] = u
        print(f"  uplift stats: mean={u.mean():+.6f}, std={u.std():.6f}, "
              f"min={u.min():+.5f}, max={u.max():+.5f}")

        # ---- CT 专属诊断：τ̂ 与 e / (1-2e) 的相关性 ----
        e_te = model.get_propensity(X_te)
        corr_e = float(np.corrcoef(u, e_te)[0, 1])
        corr_inv = float(np.corrcoef(u, 1 - 2 * e_te)[0, 1])
        print(f"  corr(tau_hat, e)      = {corr_e:+.4f}  "
              f"(strong negative => 'who was NOT vouchered')")
        print(f"  corr(tau_hat, 1-2e)   = {corr_inv:+.4f}  "
              f"(~+1 => collapsed to inverse propensity, CT theory)")
        print(f"  mean(tau_hat) on train = {model.ate_train_:+.5f} "
              f"(RCT ATE = {rct_ate:+.5f}, ratio ≈ {model.ate_train_/rct_ate:.1f}x)")
        if model.z_stats_:
            zs = model.z_stats_
            print(f"  Z stats: mean={zs['z_mean']:+.4f}, std={zs['z_std']:.4f}, "
                  f"min={zs['z_min']:+.3f}, max={zs['z_max']:+.3f}, "
                  f"frac|Z|>5={zs.get('z_abs_gt5', 0):.4f}")

        diag_rows.append(dict(
            model=name, corr_tau_e=corr_e, corr_tau_inv_propensity=corr_inv,
            mean_tau_train=model.ate_train_, rct_ate=rct_ate,
            **(model.z_stats_ or {}),
        ))

    pd.DataFrame(diag_rows).set_index("model").to_csv(
        os.path.join(out_dir, "ct_diagnostics.csv")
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
        ci_rows = []
        for name, u in uplift_preds.items():
            ci = bootstrap_ci(
                y_te, u, t_te,
                lambda yy, uu, tt: qini_coef(yy, uu, tt, negative_effect=True),
                n_boot=args.n_boot, seed=args.seed,
            )
            ci_rows.append(dict(model=name, **ci))
            print(f"  {name:22s} point={ci['point']:+.4f} "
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

    # 只保存 CT 变体自己的预测（不含与历史模型对比的键），便于后续复用
    save_preds = {name: uplift_preds[name] for name in args.models}
    np.savez_compressed(
        os.path.join(out_dir, "test_uplift_preds.npz"),
        y=y_te, t=t_te, ids=test.ids, **save_preds,
    )

    print("\nDone. Outputs ->", out_dir)
    print("=" * 78)


if __name__ == "__main__":
    main()
