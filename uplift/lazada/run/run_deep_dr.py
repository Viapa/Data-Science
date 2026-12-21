"""
run_deep_dr.py — 深度 DR-Learner 主流程（两阶段正交化）
================================================================================
目标
----
跑深度版 DR-Learner（deep_dr.py）：神经网络 nuisance（共享表示三头 μ1/μ0/e）
+ AIPW φ + 独立 τ 网络，与 XGB DR（dml2.py）用**同一把尺子**对比。

本脚本的核心诊断
----------------
1. ATE 对照：naive(train 有偏) / RCT(test 无偏) / 深度 DR AIPW(带 95%CI)，
   并与 XGB DR（Qini=0.0268）对照，看深度版是否逼近或超过。
2. 正交边界是否成立：网络 propensity AUC vs XGB 0.9367；φ 的取值范围。
3. uplift 排序指标：test 上 Qini / AUUC / uplift@k + bootstrap CI，
   并把 xgb DR / 元学习 / DragonNet 等已存预测纳入同一张表。

运行（从仓库根目录）:
    python lazada/run/run_deep_dr.py --nrows 50000 --epochs 5 --n-boot 0  # 冒烟
    python lazada/run/run_deep_dr.py                                      # 全量(默认不 cross-fit)
    python lazada/run/run_deep_dr.py --crossfit --n-folds 5                # 开 K 折 OOF
    python lazada/run/run_deep_dr.py --crossfit --tau-loss huber --huber-delta 0.1  # Huber 抗离群
    python lazada/run/run_deep_dr.py --no-gpu                              # 强制 CPU

输出目录: lazada/run/output/deep_dr/
    metrics.csv / bootstrap_ci.csv / ate_diagnostics.csv / stage_trace.csv
    qini_curve.png / uplift_curve.png / gain_decile.png / actual_vs_predicted.png
    test_uplift_preds.npz

依赖: numpy, pandas, matplotlib, scikit-learn, torch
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
from models.deep_dr import DEEP_DR_MODELS, build_deep_dr  # noqa: E402


# ==============================================================================
# 1. 预处理（与 run_dml2.py 完全一致，保证可比）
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
    p = argparse.ArgumentParser(description="Lazada deep DR-Learner uplift")
    p.add_argument("--nrows", type=int, default=None,
                   help="每个 split 只读前 nrows 行(冒烟测试)")
    p.add_argument("--max-train-rows", type=int, default=None,
                   help="对 train 随机抽样到该行数(加速用)")
    p.add_argument("--epochs", type=int, default=200,
                   help="Stage1 nuisance 最大轮数，默认 100")
    p.add_argument("--tau-epochs", type=int, default=None,
                   help="Stage2 τ 网络最大轮数，默认与 --epochs 相同")
    p.add_argument("--patience", type=int, default=20, help="early stopping 耐心")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--representation-dim", type=int, default=200)
    p.add_argument("--head-dim", type=int, default=200)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=0.5,
                   help="Stage1 propensity loss 权重，默认 0.5")
    p.add_argument("--clip-e", type=float, default=0.01)
    p.add_argument("--pseudo-clip", type=float, default=5.0,
                   help="φ 裁剪边界，默认 ±5（与 XGB DR 一致）")
    p.add_argument("--tau-loss", type=str, default="huber", choices=["mse", "huber"],
                   help="Stage2 τ 回归损失：mse(默认,基准) / huber(抗 φ 离群)")
    p.add_argument("--huber-delta", type=float, default=0.6,
                   help="Huber delta，默认 0.1（约 φ std 的 0.4 倍；越小越激进）")
    p.add_argument("--crossfit", action="store_true",
                   help="开启 K 折 OOF 构造 φ（默认关闭，in-sample）")
    p.add_argument("--n-folds", type=int, default=5, help="cross-fitting 折数，默认 5")
    p.add_argument("--no-factual-balance", action="store_true",
                   help="关闭 Stage1 factual 组间加权（默认开启）")
    p.add_argument("--no-gpu", action="store_true", help="强制 CPU")
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100,
                   help="bootstrap 次数(算 Qini CI)，0 表示跳过")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", nargs="+", default=["DeepDR"],
                   choices=list(DEEP_DR_MODELS.keys()),
                   help="要跑的变体，默认 DeepDR（无 cross-fit）")
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("meta", "dml", "dml2", "cf", "ct", "tarnet", "cfr", "dragon"):
        p.add_argument(f"--compare-{tag}", action="store_true",
                       help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


# ==============================================================================
# 3. 主流程
# ==============================================================================

def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "deep_dr")
    os.makedirs(out_dir, exist_ok=True)
    use_gpu = not args.no_gpu
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("Lazada Uplift — Deep DR-Learner (two-stage orthogonal)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"Models: {args.models} | epochs={args.epochs} | tau_epochs={args.tau_epochs} | "
          f"batch={args.batch_size} | repr_dim={args.representation_dim}")
    lname = args.tau_loss if args.tau_loss == "mse" else f"huber(d={args.huber_delta:g})"
    print(f"beta={args.beta} | clip_e={args.clip_e} | pseudo_clip=±{args.pseudo_clip} | "
          f"crossfit={args.crossfit} | n_folds={args.n_folds} | gpu={use_gpu}")
    print(f"Stage2 loss={lname}")

    # ---------- ① 加载 ----------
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

    # ---------- ② 预处理 ----------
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

    # ---------- ③ 训练 ----------
    print("\n[3/6] Training Deep DR-Learner on BIASED train ...")
    uplift_preds: dict[str, np.ndarray] = {}
    ate_rows = []
    stage_rows = []

    for name in args.models:
        print(f"\n  --- {name} ---")
        model = build_deep_dr(
            name,
            n_features=X_tr.shape[1],
            use_gpu=use_gpu,
            seed=args.seed,
            use_crossfit=(args.crossfit if name == "DeepDR" else None),
            n_folds=args.n_folds,
            beta=args.beta,
            clip_e=args.clip_e,
            pseudo_clip=args.pseudo_clip,
            loss_type=args.tau_loss,
            huber_delta=args.huber_delta,
            epochs=args.epochs,
            tau_epochs=args.tau_epochs,
            patience=args.patience,
            batch_size=args.batch_size,
            representation_dim=args.representation_dim,
            head_dim=args.head_dim,
            n_layers=args.n_layers,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            factual_balance=not args.no_factual_balance,
        )
        model.fit(X_tr, y_tr, t_tr)

        phi = model.dr_pseudo_
        ate, se = model.ate_, model.ate_se_
        lo, hi = model.ate_ci95_
        auc = model.net_prop_auc_
        print(f"  val treatment share = {model.val_t_frac_:.4f} (stratified split)")
        print(f"  net propensity AUC = {auc:.4f} (XGB ref = 0.9367)")
        print(f"  DR pseudo φ: mean={phi.mean():+.5f}, std={phi.std():.5f}, "
              f"min={phi.min():+.4f}, max={phi.max():+.4f}")
        print(f"  doubly-robust ATE = {ate:+.5f} ({ate*100:+.2f} pp) | "
              f"SE={se:.5f} | 95%CI=[{lo:+.5f}, {hi:+.5f}]")
        print(f"  naive/RCT ratio = {naive_ate/rct_ate:.2f}x | "
              f"DR/RCT gap = {(ate-rct_ate)*100:+.2f} pp")
        print(f"  tau_train: mean={model.mean_tau_train_:+.6f}, "
              f"amplification vs RCT = {model.mean_tau_train_/rct_ate:+.1f}x")

        ate_rows.append(dict(
            model=name, use_crossfit=model.use_crossfit, n_folds=model.n_folds,
            tau_loss=model.loss_type, huber_delta=model.huber_delta,
            net_propensity_auc=auc, val_t_frac=model.val_t_frac_,
            naive_ate_train=naive_ate, rct_ate_test=rct_ate,
            dr_ate=ate, dr_ate_se=se, ci95_lo=lo, ci95_hi=hi,
            phi_std=float(phi.std()), phi_min=float(phi.min()), phi_max=float(phi.max()),
            mean_tau_train=model.mean_tau_train_,
        ))
        for fi, hist in enumerate(model.fold_histories_):
            if hist:
                stage_rows.append(dict(model=name, stage="nuisance", part=fi + 1,
                                       epoch=hist[-1]["epoch"],
                                       final_factual=hist[-1]["factual"],
                                       final_prop=hist[-1]["prop"], final_val=hist[-1]["val"]))
        if model.tau_history_:
            th = model.tau_history_[-1]
            stage_rows.append(dict(model=name, stage="tau", part=0, epoch=th["epoch"],
                                   final_factual=None, final_prop=None, final_val=th["val"]))

        u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
        uplift_preds[name] = u
        print(f"  uplift stats: mean={u.mean():+.6f}, std={u.std():.6f}, "
              f"min={u.min():+.5f}, max={u.max():+.5f}")

    pd.DataFrame(ate_rows).set_index("model").to_csv(
        os.path.join(out_dir, "ate_diagnostics.csv")
    )
    if stage_rows:
        pd.DataFrame(stage_rows).to_csv(os.path.join(out_dir, "stage_trace.csv"), index=False)
    uplift_preds["Random"] = rng.normal(size=len(y_te))

    # ---------- ④ 评估 ----------
    print("\n[4/6] Evaluating on randomized test (unified metrics) ...")
    flags = {
        "meta": os.path.join(SCRIPT_DIR, "output", "meta_baseline", "test_uplift_preds.npz"),
        "dml": os.path.join(SCRIPT_DIR, "output", "dml", "test_uplift_preds.npz"),
        "dml2": os.path.join(SCRIPT_DIR, "output", "dml2", "test_uplift_preds.npz"),
        "cf": os.path.join(SCRIPT_DIR, "output", "causal_forest", "test_uplift_preds.npz"),
        "ct": os.path.join(SCRIPT_DIR, "output", "ct", "test_uplift_preds.npz"),
        "tarnet": os.path.join(SCRIPT_DIR, "output", "tarnet", "test_uplift_preds.npz"),
        "cfr": os.path.join(SCRIPT_DIR, "output", "cfrnet", "test_uplift_preds.npz"),
        "dragon": os.path.join(SCRIPT_DIR, "output", "dragonnet", "test_uplift_preds.npz"),
    }
    for tag, path in flags.items():
        if not getattr(args, f"compare_{tag}"):
            continue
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
            ci = bootstrap_ci(
                y_te, uu, t_te,
                lambda yy, u, tt: qini_coef(yy, u, tt, negative_effect=True),
                n_boot=args.n_boot, seed=args.seed,
            )
            ci_rows.append(dict(model=nm, **ci))
            print(f"  {nm:22s} point={ci['point']:+.4f} "
                  f"95%CI=[{ci['lo']:+.4f}, {ci['hi']:+.4f}] std={ci['std']:.4f}")
        pd.DataFrame(ci_rows).set_index("model").to_csv(
            os.path.join(out_dir, "bootstrap_ci.csv")
        )

    # ---------- ⑤ 可视化 & 保存 ----------
    print("\n[5/6] Saving plots and predictions ...")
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
