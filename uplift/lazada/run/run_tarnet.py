"""
run_tarnet.py — 纯净 TARNet 主流程（Shalit 2017，无对齐项）
================================================================================
目标
----
跑纯净 TARNet（共享表示 + 双 head + factual BCE，**无 imbalance penalty**），
作为深度模型的第一块地板。带对齐的 CFRNet 在独立的 run_cfrnet.py，
两者输出目录分开，方便分开看效果。

本脚本回答
----------
1. 只用共享表示（不纠正分布差异），Qini 是否和 X/S-Learner 同档（~0.016）？
2. 训练后表示空间里 T/C 的 MMD/CORAL 有多大？（作为 CFRNet 的对照基线）
3. τ̂ 是否退化成"逆倾向排序"（corr(τ̂,1−2ê) 接近 +1 = CT 陷阱）。

运行（从仓库根目录）:
    python lazada/run/run_tarnet.py --nrows 50000 --epochs 5 --n-boot 0  # 冒烟
    python lazada/run/run_tarnet.py                                     # 全量

输出目录: lazada/run/output/tarnet/
    metrics.csv / bootstrap_ci.csv / deep_diagnostics.csv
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
from models.tarnet import TARNET_MODELS, build_tarnet_model  # noqa: E402
from models.cfrnet import mmd_rbf, coral_loss  # noqa: E402

import torch  # noqa: E402


def median_impute(train_X: pd.DataFrame, test_X: pd.DataFrame):
    med = train_X.median(axis=0).fillna(0.0)
    return (train_X.fillna(med).to_numpy(dtype=np.float32),
            test_X.fillna(med).to_numpy(dtype=np.float32),
            med.to_numpy(dtype=np.float32))


def diagnostic_propensity(X, t, *, seed, use_gpu=True, n_estimators=150):
    """倾向得分诊断（仅诊断，不参与 TARNet 训练）：全量拟合一次，不做 k-fold。"""
    m = build_xgb_estimator("classify", use_gpu=use_gpu, seed=seed,
                            n_estimators=n_estimators, max_depth=6)
    m.fit(X, t)
    return _positive_proba(m, X)


def repr_discrepancy(z_np: np.ndarray, t: np.ndarray, device, *, max_samples=4000):
    """在拟合后表示空间算 T/C 的 MMD 与 CORAL（诊断基线，不参与训练）。"""
    rng = np.random.default_rng(0)
    it, ic = np.flatnonzero(t == 1), np.flatnonzero(t == 0)
    m = min(len(it), len(ic), max_samples)
    if m < 8:
        return float("nan"), float("nan")
    sub = np.concatenate([rng.choice(it, m, replace=False), rng.choice(ic, m, replace=False)])
    z = torch.as_tensor(z_np[sub], dtype=torch.float32, device=device)
    z1, z0 = z[:m], z[m:]
    with torch.no_grad():
        mmd = float(mmd_rbf(z1, z0, sigmas=(0.5, 1.0, 2.0, 5.0)))
        coral = float(coral_loss(z1, z0))
    return mmd, coral


def parse_args():
    p = argparse.ArgumentParser(description="Lazada pure TARNet uplift")
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--max-train-rows", type=int, default=None, help="train 随机抽样到该行数")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--representation-dim", type=int, default=200)
    p.add_argument("--head-dim", type=int, default=200)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("meta", "dml", "dml2", "cf", "ct", "cfr"):
        p.add_argument(f"--compare-{tag}", action="store_true", help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "tarnet")
    os.makedirs(out_dir, exist_ok=True)
    use_gpu = not args.no_gpu
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("Lazada Uplift — Pure TARNet (no imbalance penalty)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"epochs={args.epochs} | batch={args.batch_size} | "
          f"repr_dim={args.representation_dim} | gpu={use_gpu}")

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

    # ④ 训练（纯净 TARNet，只有一个变体）
    print("\n[4/6] Training pure TARNet on BIASED train ...")
    name = "TARNet"
    net_kwargs = dict(batch_size=args.batch_size, epochs=args.epochs,
                      patience=args.patience, representation_dim=args.representation_dim,
                      head_dim=args.head_dim, n_layers=args.n_layers,
                      dropout=args.dropout, lr=args.lr)
    print(f"\n  --- {name} (factual BCE only, NO imbalance penalty) ---")
    model = build_tarnet_model(name, n_features=X_tr.shape[1], use_gpu=use_gpu,
                               seed=args.seed, **net_kwargs)
    model.fit(X_tr, y_tr, t_tr)
    u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
    uplift_preds = {name: u}

    mmd_repr, coral_repr = repr_discrepancy(model.z_train_, t_tr, model.device)
    corr_e = float(np.corrcoef(u, e_te)[0, 1]) if np.std(e_te) > 0 else np.nan
    corr_1m2e = float(np.corrcoef(u, 1.0 - 2.0 * e_te)[0, 1]) if np.std(e_te) > 0 else np.nan
    amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
    print(f"  train mean(τ̂)={model.mean_tau_train_:+.6f} | amplification vs RCT = {amp:+.1f}x")
    print(f"  repr MMD={mmd_repr:.5f} | repr CORAL={coral_repr:.5f} "
          f"(CFRNet baseline to beat)")
    print(f"  corr(τ̂,ê)={corr_e:+.4f} | corr(τ̂,1−2ê)={corr_1m2e:+.4f} "
          f"(CT trap ~+1 on 1−2ê)")
    print(f"  uplift stats: mean={u.mean():+.6f}, std={u.std():.6f}, "
          f"min={u.min():+.5f}, max={u.max():+.5f}")

    pd.DataFrame([dict(
        model=name, penalty="none", mean_tau_train=model.mean_tau_train_,
        amplification_vs_rct=amp, repr_mmd=mmd_repr, repr_coral=coral_repr,
        corr_tau_e=corr_e, corr_tau_1m2e=corr_1m2e, prop_auc=auc,
        uplift_std=float(u.std()), n_epochs=len(model.history_),
    )]).set_index("model").to_csv(os.path.join(out_dir, "deep_diagnostics.csv"))
    uplift_preds["Random"] = rng.normal(size=len(y_te))

    # ⑤ 评估
    print("\n[5/6] Evaluating on randomized test (unified metrics) ...")
    past_dirs = [
        ("meta", os.path.join(SCRIPT_DIR, "output", "meta_baseline", "test_uplift_preds.npz")),
        ("dml", os.path.join(SCRIPT_DIR, "output", "dml", "test_uplift_preds.npz")),
        ("dml2", os.path.join(SCRIPT_DIR, "output", "dml2", "test_uplift_preds.npz")),
        ("cf", os.path.join(SCRIPT_DIR, "output", "causal_forest", "test_uplift_preds.npz")),
        ("ct", os.path.join(SCRIPT_DIR, "output", "ct", "test_uplift_preds.npz")),
    ]
    flag_map = {"meta": "compare_meta", "dml": "compare_dml", "dml2": "compare_dml2",
                "cf": "compare_cf", "ct": "compare_ct", "cfr": "compare_cfr"}
    dir_map = {"cfr": os.path.join(SCRIPT_DIR, "output", "cfrnet", "test_uplift_preds.npz")}
    for tag, path in past_dirs:
        if getattr(args, flag_map[tag]):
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
            print(f"  {nm:20s} point={ci['point']:+.4f} "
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
