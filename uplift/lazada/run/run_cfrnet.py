"""
run_cfrnet.py — 升级版 CFRNet 主流程（TARNet + 表示分布对齐）
================================================================================
目标
----
跑三种 CFRNet 变体（MMD / CORAL / Wasserstein），与纯净 TARNet 的
output/tarnet/ 分开输出，方便直接看"加了对齐到底有没有用"。

    CFR-MMD   : 多尺度 RBF-MMD 对齐（论文主力）
    CFR-CORAL : 协方差二阶统计量对齐（便宜稳定）
    CFR-WASS  : Sliced Wasserstein 对齐（无对抗训练）

本脚本回答
----------
1. 三种对齐里哪一种真的降低了表示空间 T/C 的 MMD/CORAL？
2. 对齐降下来后，Qini 是否比纯净 TARNet（~0.016）有提升？若没有 →
   实锤"表示平衡造不出缺失的 overlap"，下一步转 DragonNet。
3. τ̂ 是否退化成逆倾向排序（corr(τ̂,1−2ê)→+1 = CT 陷阱）？

运行（从仓库根目录）:
    python lazada/run/run_cfrnet.py --nrows 50000 --epochs 5 --n-boot 0  # 冒烟
    python lazada/run/run_cfrnet.py                                     # 全量(三变体)
    python lazada/run/run_cfrnet.py --models CFR-MMD --lambda-balance 0.1  # 单变体调 λ
    # λ 网格：--lambda-balance 只收一个值，请逐个运行并用 --out-dir 分开结果，例如：
    #   python lazada/run/run_cfrnet.py --models CFR-MMD --lambda-balance 0.1 --out-dir lazada/run/output/cfrnet_l01

输出目录: lazada/run/output/cfrnet/
    metrics.csv / bootstrap_ci.csv / cfr_diagnostics.csv
    qini_curve.png / uplift_curve.png / gain_decile.png / actual_vs_predicted.png
    test_uplift_preds.npz

依赖: numpy, pandas, matplotlib, scikit-learn, xgboost, torch
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
LAZADA_ROOT = os.path.dirname(SCRIPT_DIR)
for _p in (SCRIPT_DIR, LAZADA_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from data.data_loader import load_both, group_response_stats, describe_device  # noqa: E402
from metrics.uplift_metrics import (  # noqa: E402
    compare_models, qini_coef, bootstrap_ci, plot_curves,
    plot_gain_by_percentile, plot_actual_vs_predicted_by_percentile,
)
from models.meta_learners import build_xgb_estimator, _positive_proba  # noqa: E402
from models.cfrnet import CFRNET_MODELS, build_cfrnet_model  # noqa: E402

import torch  # noqa: E402


def median_impute(train_X: pd.DataFrame, test_X: pd.DataFrame):
    med = train_X.median(axis=0).fillna(0.0)
    return (train_X.fillna(med).to_numpy(dtype=np.float32),
            test_X.fillna(med).to_numpy(dtype=np.float32),
            med.to_numpy(dtype=np.float32))


def diagnostic_propensity(X, t, *, seed, use_gpu=True, n_estimators=150):
    """倾向得分诊断（仅诊断，不参与训练）：全量拟合一次，不做 k-fold。"""
    m = build_xgb_estimator("classify", use_gpu=use_gpu, seed=seed,
                            n_estimators=n_estimators, max_depth=6)
    m.fit(X, t)
    return _positive_proba(m, X)


def parse_args():
    p = argparse.ArgumentParser(description="Lazada CFRNet uplift (with imbalance penalty)")
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--max-train-rows", type=int, default=None, help="train 随机抽样到该行数")
    p.add_argument("--models", nargs="+", default=list(CFRNET_MODELS.keys()),
                   choices=list(CFRNET_MODELS.keys()), help="默认三个变体都跑")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--representation-dim", type=int, default=128)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda-balance", type=float, default=None,
                   help="覆盖所有变体的对齐系数(默认用注册表值1.0)")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("meta", "dml", "dml2", "cf", "ct", "tarnet"):
        p.add_argument(f"--compare-{tag}", action="store_true", help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "cfrnet")
    os.makedirs(out_dir, exist_ok=True)
    use_gpu = not args.no_gpu
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("Lazada Uplift — CFRNet (TARNet + imbalance penalty)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"Models: {args.models} | epochs={args.epochs} | batch={args.batch_size} | "
          f"repr_dim={args.representation_dim} | lambda_balance={args.lambda_balance} | "
          f"gpu={use_gpu}")

    # ① 加载
    print("\n[1/6] Loading data ...")
    train, test = load_both(nrows=args.nrows)
    print(f"train: X={train.X.shape}, y={train.y.shape}, t={train.t.shape}")
    print(f"test : X={test.X.shape}, y={test.y.shape}, t={test.t.shape}")
    print("\nTRAIN group stats (biased by production policy):")
    print(group_response_stats(train).round(5).to_string())
    print("\nTEST group stats (randomized RCT):")
    print(group_response_stats(test).round(5).to_string())
    y_te, t_te = test.y, test.t
    rct_ate = float(y_te[t_te == 1].mean() - y_te[t_te == 0].mean())

    # ② 预处理
    print("\n[2/6] Preprocessing (train median imputation + internal z-score) ...")
    X_tr, X_te, _ = median_impute(train.X, test.X)
    y_tr, t_tr = train.y, train.t
    if args.max_train_rows is not None and args.max_train_rows < len(y_tr):
        idx = rng.choice(len(y_tr), size=args.max_train_rows, replace=False)
        X_tr, y_tr, t_tr = X_tr[idx], y_tr[idx], t_tr[idx]
        print(f"Subsampled train to {len(y_tr)} rows")
    naive_ate = float(y_tr[t_tr == 1].mean() - y_tr[t_tr == 0].mean())
    print(f"Naive ATE on train (BIASED)  = {naive_ate:+.5f} ({naive_ate*100:+.2f} pp)")
    print(f"RCT   ATE on test  (UNBIASED) = {rct_ate:+.5f} ({rct_ate*100:+.2f} pp)")

    # ③ propensity 诊断
    print("\n[3/6] Diagnostic propensity (XGB, no k-fold, not used in training) ...")
    e_hat = diagnostic_propensity(X_tr, t_tr, seed=args.seed, use_gpu=use_gpu)
    auc = roc_auc_score(t_tr, e_hat)
    e_te = (diagnostic_propensity(X_te, t_te, seed=args.seed, use_gpu=use_gpu)
            if len(np.unique(t_te)) > 1 else np.full(len(t_te), float(t_te.mean())))
    print(f"  propensity AUC (in-sample) = {auc:.4f} (no k-fold; OOF ~0.94 for reference)")

    # ④ 训练三变体
    print("\n[4/6] Training CFRNet variants on BIASED train ...")
    uplift_preds: dict[str, np.ndarray] = {}
    diag_rows = []
    net_kwargs = dict(batch_size=args.batch_size, epochs=args.epochs,
                      patience=args.patience, representation_dim=args.representation_dim,
                      head_dim=args.head_dim, n_layers=args.n_layers,
                      dropout=args.dropout, lr=args.lr)
    for name in args.models:
        print(f"\n  --- {name} ---")
        model = build_cfrnet_model(
            name, n_features=X_tr.shape[1], use_gpu=use_gpu, seed=args.seed,
            lambda_balance=args.lambda_balance, **net_kwargs,
        )
        model.fit(X_tr, y_tr, t_tr)
        u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
        uplift_preds[name] = u

        corr_e = float(np.corrcoef(u, e_te)[0, 1]) if np.std(e_te) > 0 else np.nan
        corr_1m2e = float(np.corrcoef(u, 1.0 - 2.0 * e_te)[0, 1]) if np.std(e_te) > 0 else np.nan
        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        pen_final = model.history_[-1]["penalty"] if model.history_ else np.nan
        print(f"  penalty={model.penalty} λ={model.lambda_balance} "
              f"| final batch penalty={pen_final:.5f} "
              f"| repr MMD(all MMD口径)={model.discrepancy_:.5f}")
        print(f"  train mean(τ̂)={model.mean_tau_train_:+.6f} | amplification vs RCT = {amp:+.1f}x")
        print(f"  corr(τ̂,ê)={corr_e:+.4f} | corr(τ̂,1−2ê)={corr_1m2e:+.4f} (CT trap ~+1)")
        print(f"  uplift stats: mean={u.mean():+.6f}, std={u.std():.6f}, "
              f"min={u.min():+.5f}, max={u.max():+.5f}")

        diag_rows.append(dict(
            model=name, penalty=model.penalty, lambda_balance=model.lambda_balance,
            mean_tau_train=model.mean_tau_train_, amplification_vs_rct=amp,
            final_batch_penalty=pen_final, repr_mmd=model.discrepancy_,
            corr_tau_e=corr_e, corr_tau_1m2e=corr_1m2e, prop_auc=auc,
            uplift_std=float(u.std()), n_epochs=len(model.history_),
        ))

    pd.DataFrame(diag_rows).set_index("model").to_csv(
        os.path.join(out_dir, "cfr_diagnostics.csv")
    )
    uplift_preds["Random"] = rng.normal(size=len(y_te))

    # ⑤ 评估
    print("\n[5/6] Evaluating on randomized test (unified metrics) ...")
    dir_map = {}
    flags = {
        "meta": os.path.join(SCRIPT_DIR, "output", "meta_baseline", "test_uplift_preds.npz"),
        "dml": os.path.join(SCRIPT_DIR, "output", "dml", "test_uplift_preds.npz"),
        "dml2": os.path.join(SCRIPT_DIR, "output", "dml2", "test_uplift_preds.npz"),
        "cf": os.path.join(SCRIPT_DIR, "output", "causal_forest", "test_uplift_preds.npz"),
        "ct": os.path.join(SCRIPT_DIR, "output", "ct", "test_uplift_preds.npz"),
        "tarnet": os.path.join(SCRIPT_DIR, "output", "tarnet", "test_uplift_preds.npz"),
    }
    for tag, path in flags.items():
        if getattr(args, f"compare_{tag}"):
            dir_map[tag] = path
    for tag, path in dir_map.items():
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
    table.to_csv(os.path.join(out_dir, "metrics.csv"))

    if args.n_boot > 0:
        print(f"\nQini bootstrap CI ({args.n_boot} resamples) ...")
        ci_rows = []
        for nm, uu in uplift_preds.items():
            ci = bootstrap_ci(y_te, uu, t_te,
                              lambda yy, u, tt: qini_coef(yy, u, tt, negative_effect=True),
                              n_boot=args.n_boot, seed=args.seed)
            ci_rows.append(dict(model=nm, **ci))
            print(f"  {nm:22s} point={ci['point']:+.4f} "
                  f"95%CI=[{ci['lo']:+.4f}, {ci['hi']:+.4f}] std={ci['std']:.4f}")
        pd.DataFrame(ci_rows).set_index("model").to_csv(os.path.join(out_dir, "bootstrap_ci.csv"))

    # ⑥ 可视化 & 保存
    print("\n[6/6] Saving plots and predictions ...")
    f1 = plot_curves(y_te, uplift_preds, t_te, kind="qini")
    f1.savefig(os.path.join(out_dir, "qini_curve.png"), dpi=120)
    f2 = plot_curves(y_te, uplift_preds, t_te, kind="uplift")
    f2.savefig(os.path.join(out_dir, "uplift_curve.png"), dpi=120)
    f3 = plot_gain_by_percentile(y_te, uplift_preds, t_te, n_bins=10)
    f3.savefig(os.path.join(out_dir, "gain_decile.png"), dpi=120)
    best = table.index[0]
    f4 = plot_actual_vs_predicted_by_percentile(
        y_te, uplift_preds[best], t_te, n_bins=10, title=f"Uplift by deciles — {best}")
    f4.savefig(os.path.join(out_dir, "actual_vs_predicted.png"), dpi=120)
    np.savez_compressed(os.path.join(out_dir, "test_uplift_preds.npz"),
                        y=y_te, t=t_te, ids=test.ids, **uplift_preds)

    print(f"\nDone. Outputs -> {out_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
