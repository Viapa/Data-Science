"""
run_descn.py — DESCN 官方完整版主流程 (Zhong et al., KDD 2022)
================================================================================
严格复现官方设定，用于与本项目 X-Network / DR 系在同一 train/test、同一评估下对比。

官方来源
--------
    model/models.py, main.py, conf4models/lzd_real_data/DESCN.txt
    https://github.com/kailiang-zhong/DESCN

与官方设定逐项对齐
------------------
    网络     : ShareNetwork(83->128->128->64, ELU+Dropout0.1, L2 divide norm)
               4 个 head(prpsy/mu1/mu0/tau)，各 3x(64->64 ELU Dropout)+Linear(64->1)
    loss     : h1_w=h0_w=0, prpsy_w=0.5, escvr1_w=0.5, escvr0_w=1.0,
               mu1hat_w=1.0, mu0hat_w=0.5, imb_dist_w=0, reweight_sample=1
    训练     : Adam(lr=1e-3, wd=1e-3), batch=5000, epochs=5,
               StepLR(step_size=1, gamma=0.95) per epoch, 无 early stop
    划分     : val_rate=0.2 随机 permutation（官方不分层），n_experiments=5 次
    ITE      : sigma(mu1_logit) - sigma(mu0_logit) = p_h1 - p_h0
    e 标记   : 官方 train 的 e 列区分 randomized/production；
               Lazada CSV 无 e 列且 train 整份是 production policy 数据 -> e≡0，
               与官方 production-only 情形等价。test 是 RCT，仅评估不训练。

与 benchmark 的统一口径
------------------------
    - train median 填补 + 内部 z-score（与 xnet 等模型一致；官方 npz 已预归一化）
    - 同一 RCT test 上用统一指标 compare_models + bootstrap CI
    - n_experiments 各产生一份 test ITE，同时评估：
        DESCN         = 5 次 ITE 的均值（主结果，降低随机划分噪声）
        DESCN_e0..e4  = 每次单独结果（观察 split 稳定性）
    - --compare-xnet 拉入 X-Network 已存预测，直接同表对比

运行（仓库根目录）:
    python lazada/run/run_descn.py                                   # 默认官方配置
    python lazada/run/run_descn.py --compare-xnet --compare-dml2 --compare-deepdr
    python lazada/run/run_descn.py --n-experiments 1 --n-boot 0        # 快速冒烟
    python lazada/run/run_descn.py --nrows 50000 --allow-smoke         # 显式小规模

输出目录: lazada/run/output/descn/
    metrics.csv / bootstrap_ci.csv / descn_diagnostics.csv
    qini_curve.png / uplift_curve.png / gain_decile.png / actual_vs_predicted.png
    test_uplift_preds.npz

依赖: numpy, pandas, matplotlib, scikit-learn, torch
本脚本只负责写逻辑，不在编写环境执行；由用户本地运行。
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
from models.descn import DESCNModel, DEFAULT_WEIGHTS  # noqa: E402

EXPECTED_TRAIN_ROWS = 926_669
EXPECTED_TEST_ROWS = 181_669


def check_data_scale(train, test, *, allow_smoke=False, min_frac=0.9):
    """启动自检：防止拿冒烟版数据当全量结论（与 run_xnet.py 同口径）。"""
    n_tr, n_te = len(train.y), len(test.y)
    ok = (n_tr >= EXPECTED_TRAIN_ROWS * min_frac
          and n_te >= EXPECTED_TEST_ROWS * min_frac)
    print(f"[data-scale] train={n_tr} (expect ~{EXPECTED_TRAIN_ROWS}), "
          f"test={n_te} (expect ~{EXPECTED_TEST_ROWS}) -> "
          f"{'OK' if ok else 'SMOKE/SHORT — NOT FULL DATA'}")
    if not ok and not allow_smoke:
        raise RuntimeError(
            f"非全量数据：train={n_tr}/test={n_te}，全量应为 "
            f"{EXPECTED_TRAIN_ROWS}/{EXPECTED_TEST_ROWS}。本配置下 Qini/CI 全是噪声；"
            f"恢复全量 CSV 后重跑，或显式加 --allow-smoke 仅做冒烟。")
    return ok


def median_impute(train_X: pd.DataFrame, test_X: pd.DataFrame):
    med = train_X.median(axis=0).fillna(0.0)
    return (train_X.fillna(med).to_numpy(dtype=np.float32),
            test_X.fillna(med).to_numpy(dtype=np.float32))


def validation_split(n: int, val_rate: float, rng: np.random.Generator):
    """官方 validation_split：随机 permutation（不分层），按 val_rate 切。"""
    idx = rng.permutation(n)
    n_val = int(val_rate * n)
    if n_val <= 0:
        return idx, idx[:0]
    return idx[:-n_val], idx[-n_val:]


def parse_args():
    p = argparse.ArgumentParser(description="Lazada DESCN uplift (official KDD2022)")
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true", help="允许小规模数据")
    p.add_argument("--n-experiments", type=int, default=1, help="官方默认 5 次随机划分")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=5000)
    p.add_argument("--share-dim", type=int, default=128)
    p.add_argument("--base-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--decay-rate", type=float, default=0.95)
    p.add_argument("--decay-step-size", type=int, default=1)
    p.add_argument("--val-rate", type=float, default=0.2)
    p.add_argument("--no-reweight-sample", action="store_true",
                   help="关闭官方的 reweight_sample（默认开启）")
    # 官方 DESCN.txt 权重，命令行可覆盖（默认严格照搬）
    p.add_argument("--prpsy-w", type=float, default=DEFAULT_WEIGHTS["prpsy_w"])
    p.add_argument("--escvr1-w", type=float, default=DEFAULT_WEIGHTS["escvr1_w"])
    p.add_argument("--escvr0-w", type=float, default=DEFAULT_WEIGHTS["escvr0_w"])
    p.add_argument("--h1-w", type=float, default=DEFAULT_WEIGHTS["h1_w"])
    p.add_argument("--h0-w", type=float, default=DEFAULT_WEIGHTS["h0_w"])
    p.add_argument("--mu1hat-w", type=float, default=DEFAULT_WEIGHTS["mu1hat_w"])
    p.add_argument("--mu0hat-w", type=float, default=DEFAULT_WEIGHTS["mu0hat_w"])
    p.add_argument("--imb-dist-w", type=float, default=DEFAULT_WEIGHTS["imb_dist_w"])
    p.add_argument("--imb-dist", type=str, default="mmd", help="'mmd' 或 ''（默认关）")
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--seed", type=int, default=2, help="官方 seed_torch(2)")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("xnet", "meta", "dml", "dml2", "cf", "ct", "cfr", "dragon", "deepdr"):
        p.add_argument(f"--compare-{tag}", action="store_true",
                       help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "descn")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 78)
    print("Lazada Uplift — DESCN (official KDD2022, entire-space cross network)")
    print("=" * 78)
    print("Device:", describe_device())
    weights = dict(
        prpsy_w=args.prpsy_w, escvr1_w=args.escvr1_w, escvr0_w=args.escvr0_w,
        h1_w=args.h1_w, h0_w=args.h0_w, mu1hat_w=args.mu1hat_w,
        mu0hat_w=args.mu0hat_w, imb_dist_w=args.imb_dist_w)
    print(f"weights: {weights}")
    print(f"train: epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
          f"wd={args.weight_decay} StepLR(step={args.decay_step_size}, "
          f"gamma={args.decay_rate}) reweight={not args.no_reweight_sample}")
    print(f"n_experiments={args.n_experiments} | val_rate={args.val_rate} | "
          f"share_dim={args.share_dim} base_dim={args.base_dim}")

    # ① 数据
    print("\n[1/6] Loading data ...")
    train, test = load_both(nrows=args.nrows)
    print(f"train: X={train.X.shape}, y={train.y.shape}, t={train.t.shape}")
    print(f"test : X={test.X.shape}, y={test.y.shape}, t={test.t.shape}")
    check_data_scale(train, test, allow_smoke=(args.nrows is not None or args.allow_smoke))
    print("\nTRAIN group stats (biased production policy):")
    print(group_response_stats(train).round(5).to_string())
    print("\nTEST group stats (randomized RCT):")
    print(group_response_stats(test).round(5).to_string())
    y_te, t_te = test.y, test.t
    rct_ate = float(y_te[t_te == 1].mean() - y_te[t_te == 0].mean())
    naive_ate = float(train.y[train.t == 1].mean() - train.y[train.t == 0].mean())

    # ② 预处理（统一口径）
    print("\n[2/6] Preprocessing (train median imputation + internal z-score) ...")
    X_tr, X_te = median_impute(train.X, test.X)
    y_tr, t_tr = train.y, train.t
    e_tr = np.zeros(len(y_tr), dtype=np.float32)  # train 全为 production -> e=0
    print(f"Naive ATE on train (BIASED)  = {naive_ate:+.5f} ({naive_ate*100:+.2f} pp)")
    print(f"RCT   ATE on test  (UNBIASED) = {rct_ate:+.5f} ({rct_ate*100:+.2f} pp)")
    print("e labels: train all production (e=0) -> ESTR/ESCR/propensity on full train")

    # ③ n_experiments 训练（官方多次随机划分）
    print("\n[3/6] Training DESCN (official config, no early stop) ...")
    uplift_preds: dict[str, np.ndarray] = {}
    diag_rows = []
    for i_exp in range(args.n_experiments):
        print(f"\n  --- experiment {i_exp}/{args.n_experiments} ---")
        rng = np.random.default_rng(args.seed + i_exp)
        tr_idx, val_idx = validation_split(len(y_tr), args.val_rate, rng)
        print(f"  val samples={len(val_idx)} ({len(val_idx)/len(y_tr):.1%}), "
              f"val treat share={float(t_tr[val_idx].mean()):.4f}")
        model = DESCNModel(
            n_features=X_tr.shape[1], share_dim=args.share_dim, base_dim=args.base_dim,
            dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, epochs=args.epochs,
            decay_rate=args.decay_rate, decay_step_size=args.decay_step_size,
            reweight_sample=not args.no_reweight_sample, weights=weights,
            imb_dist=args.imb_dist, seed=args.seed,  # 初始化固定，只让 val split 变化
            use_gpu=not args.no_gpu, verbose=True)
        model.fit(X_tr, y_tr, t_tr, e=e_tr, train_idx=tr_idx)
        u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
        uplift_preds[f"DESCN_e{i_exp}"] = u

        e_hat_te = model.predict_propensity(X_te)
        e_hat_tr = model.predict_propensity(X_tr)
        auc = roc_auc_score(t_tr, e_hat_tr)
        corr_e = float(np.corrcoef(u, e_hat_te)[0, 1]) if np.std(e_hat_te) > 0 else np.nan
        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        rec = dict(experiment=i_exp, n_val=len(val_idx),
                   val_t_frac=float(t_tr[val_idx].mean()),
                   prop_auc_train=auc, mean_tau_train=model.mean_tau_train_,
                   amplification_vs_rct=amp, corr_tau_e=corr_e,
                   uplift_mean=float(u.mean()), uplift_std=float(u.std()),
                   n_epochs=len(model.history_))
        diag_rows.append(rec)
        print(f"  propensity AUC(train, DESCN head)={auc:.4f} | "
              f"e_hat_test mean={e_hat_te.mean():.4f} std={e_hat_te.std():.4f}")
        print(f"  train mean(tau)={model.mean_tau_train_:+.6f} ({amp:+.1f}x RCT) | "
              f"corr(tau,e)={corr_e:+.4f} | uplift mean={u.mean():+.6f} std={u.std():.6f}")

    # 主结果 = 多次 ITE 均值
    mean_key = "DESCN"
    uplift_preds[mean_key] = np.mean(
        [uplift_preds[f"DESCN_e{i}"] for i in range(args.n_experiments)], axis=0)
    print(f"\n  [main] {mean_key} = mean ITE over {args.n_experiments} experiments")
    pd.DataFrame(diag_rows).set_index("experiment").to_csv(
        os.path.join(out_dir, "descn_diagnostics.csv"))

    uplift_preds["Random"] = np.random.default_rng(args.seed).normal(size=len(y_te))

    # ④ 拉入对照模型预测（含 X-Network）
    print("\n[4/6] Including saved predictions from other models ...")
    dir_map = {
        "xnet": os.path.join(SCRIPT_DIR, "output", "xnet", "test_uplift_preds.npz"),
        "meta": os.path.join(SCRIPT_DIR, "output", "meta_baseline", "test_uplift_preds.npz"),
        "dml": os.path.join(SCRIPT_DIR, "output", "dml", "test_uplift_preds.npz"),
        "dml2": os.path.join(SCRIPT_DIR, "output", "dml2", "test_uplift_preds.npz"),
        "cf": os.path.join(SCRIPT_DIR, "output", "causal_forest", "test_uplift_preds.npz"),
        "ct": os.path.join(SCRIPT_DIR, "output", "ct", "test_uplift_preds.npz"),
        "cfr": os.path.join(SCRIPT_DIR, "output", "cfrnet", "test_uplift_preds.npz"),
        "dragon": os.path.join(SCRIPT_DIR, "output", "dragonnet", "test_uplift_preds.npz"),
        "deepdr": os.path.join(SCRIPT_DIR, "output", "deep_dr", "test_uplift_preds.npz"),
    }
    for tag, path in dir_map.items():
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
        print(f"  Included {tag} predictions: {added}")

    # ⑤ 统一评估
    print("\n[5/6] Evaluating on randomized test (unified metrics) ...")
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
            print(f"  {nm:24s} point={ci['point']:+.4f} "
                  f"95%CI=[{ci['lo']:+.4f}, {ci['hi']:+.4f}] std={ci['std']:.4f}")
        pd.DataFrame(ci_rows).set_index("model").to_csv(
            os.path.join(out_dir, "bootstrap_ci.csv"))

    # ⑥ 可视化 & 保存
    print("\n[6/6] Saving plots and predictions ...")
    f1 = plot_curves(y_te, uplift_preds, t_te, kind="qini")
    f1.savefig(os.path.join(out_dir, "qini_curve.png"), dpi=120)
    f2 = plot_curves(y_te, uplift_preds, t_te, kind="uplift")
    f2.savefig(os.path.join(out_dir, "uplift_curve.png"), dpi=120)
    f3 = plot_gain_by_percentile(y_te, uplift_preds, t_te, n_bins=10)
    f3.savefig(os.path.join(out_dir, "gain_decile.png"), dpi=120)
    f4 = plot_actual_vs_predicted_by_percentile(
        y_te, uplift_preds[mean_key], t_te, n_bins=10, title=f"Uplift by deciles — {mean_key}")
    f4.savefig(os.path.join(out_dir, "actual_vs_predicted.png"), dpi=120)
    np.savez_compressed(os.path.join(out_dir, "test_uplift_preds.npz"),
                        y=y_te, t=t_te, ids=test.ids, **uplift_preds)

    print(f"\nDone. Outputs -> {out_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
