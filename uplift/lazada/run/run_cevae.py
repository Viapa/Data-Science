# -*- coding: utf-8 -*-
"""
run_cevae.py — Lazada Uplift Benchmark: 标准 CEVAE (Louizos et al., AISTATS 2017)
================================================================================
CEVAE 是否适配本场景？
--------------------------------------------------------------------------------
✓ 结构适配：
    - 单二值 treatment + 单二值 outcome：与 CEVAE 的 p(t|z)、p(y|t,z) 完全同构；
      本场景 label∈{0,1}（响应率 ~2%），用伯努利/BCE 似然替代论文 IHDP 的高斯 y。
    - 83 维连续特征 z-score 后对应 p(x|z) 对角高斯似然（论文对连续特征亦如此）。
    - train 存在强选择偏差（倾向 AUC≈0.935、naive ATE +0.0472 vs RCT ATE +0.00374），
      CEVAE 通过 z → t 与 z → y 的生成式结构显式建模 confounder，
      属于「模型型」去偏，与 RA-IPS 的「加权型」去偏路线互补。

⚠ 主要风险（需要靠诊断与消融检验，而非默认加补丁）：
    1. x 高维（83 维）且 y 稀疏（~2%）：ELBO 中 log p(x|z) 易主导梯度，
       使 z 只重构 x 而忽略 y。本实现按维平均 log p(x|z)，并提供 --x-weight
       做消融；标准设置 x_weight=1.0，不加 IPS / RA-IPS。
    2. z_dim 太小无法容纳强选择机制，太大则过拟合；论文 IHDP 用 20/30/50，
       本场景默认 z_dim=20、hidden=128、2 层，可按 --z-dim 扫描。
    3. q(z|x) 通过 KL(q(z|x,t,y) || q(z|x)) 蒸馏得到，反事实推理**不使用 t,y**，
       避免 treatment leakage；蒸馏质量由 kl_distill 与 test p_hat AUC 诊断。
    4. 与有偏 val 早停的共性坑：val_Qini 来自有偏 train 分层，只作过程监控，
       不能当选型依据；最终以 test Qini + bootstrap CI 为准。

与 benchmark 的统一口径
--------------------------------------------------------------------------------
    - train=926,669 / test=181,669；test 为无偏 RCT，只评估不训练
    - train median 填补 + z-score；训练集内按 (t,y) 分层划 val 供早停
    - 统一 compare_models + bootstrap CI + 四张图 + test_uplift_preds.npz
      （PUC 列由 metrics/uplift_metrics.py 自动输出）

冒烟示例
--------
    python lazada/run/run_cevae.py --nrows 50000 --allow-smoke \
        --epochs 3 --n-boot 0

标准对比示例
------------
    python lazada/run/run_cevae.py --compare-chaun_raips --compare-hum
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..")))

from data.data_loader import load_both, group_response_stats, describe_device  # noqa: E402
from metrics.uplift_metrics import (  # noqa: E402
    compare_models, qini_coef, bootstrap_ci, plot_curves,
    plot_gain_by_percentile, plot_actual_vs_predicted_by_percentile,
)
from models.cevae import CevaeModel  # noqa: E402


def check_data_scale(train, test, *, allow_smoke=False, min_frac=0.9):
    exp_tr, exp_te = 926669, 181669
    ok = (len(train.y) >= min_frac * exp_tr and len(test.y) >= min_frac * exp_te)
    tag = "OK" if ok else "SMALL"
    print(f"[data-scale] train={len(train.y)} (expect ~{exp_tr}), "
          f"test={len(test.y)} (expect ~{exp_te}) -> {tag}")
    if not ok and not allow_smoke:
        raise RuntimeError(
            "检测到数据量明显小于 official full，疑似被冒烟数据覆盖；"
            "如需继续请显式加 --allow-smoke。")


def median_impute(train_X: pd.DataFrame, test_X: pd.DataFrame):
    med = train_X.median(axis=0).fillna(0.0)
    return (train_X.fillna(med).to_numpy(dtype=np.float32),
            test_X.fillna(med).to_numpy(dtype=np.float32))


def zscore(train_X: np.ndarray, test_X: np.ndarray):
    """用 train 统计量标准化；test 仅变换，不参与统计估计。"""
    mu = train_X.mean(axis=0)
    sd = train_X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return ((train_X - mu) / sd).astype(np.float32), ((test_X - mu) / sd).astype(np.float32)


def stratified_val_split(y: np.ndarray, t: np.ndarray, val_frac: float,
                         seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """按 (t, y) 联合分层划分 train/val，保证四格比例一致。"""
    y = np.asarray(y).astype(np.int64)
    t = np.asarray(t).astype(np.int64)
    rng = np.random.default_rng(seed)
    key = t * 2 + y
    tr_idx, va_idx = [], []
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        idx = rng.permutation(idx)
        n_val = int(round(len(idx) * val_frac))
        n_val = min(max(n_val, 1 if val_frac > 0 else 0), len(idx) - 1 if val_frac > 0 else len(idx))
        va_idx.append(idx[:n_val])
        tr_idx.append(idx[n_val:])
    tr = np.concatenate(tr_idx) if tr_idx else np.arange(len(y))
    va = np.concatenate(va_idx) if va_idx else np.arange(0, dtype=np.int64)
    return np.sort(tr), np.sort(va)


def parse_args():
    p = argparse.ArgumentParser(
        description="Lazada Uplift Benchmark: standard CEVAE (AISTATS 2017)")
    # 数据与实验
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true", help="允许小规模数据")
    p.add_argument("--n-experiments", type=int, default=1,
                   help="重复实验次数（不同 seed 取均值）")
    p.add_argument("--seed", type=int, default=42)
    # CEVAE 结构（论文 IHDP: z_dim=20/30/50, hidden=100, 2 layers）
    p.add_argument("--z-dim", type=int, default=16, help="潜在 confounder 维度 d_z")
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=2, help="编码器/解码器 MLP 隐层数")
    p.add_argument("--x-var", type=float, default=1.0, help="p(x|z) 初始方差")
    p.add_argument("--no-learn-x-var", action="store_true", help="固定 p(x|z) 方差")
    p.add_argument("--n-samples", type=int, default=50,
                   help="反事实推理 q(z|x) 的 Monte Carlo 采样数 S")
    # ELBO 权重（默认 1.0/1.0/1.0/1.0/1.0 = 标准 ELBO + q(z|x) 蒸馏）
    p.add_argument("--x-weight", type=float, default=1.0,
                   help="log p(x|z) 权重；调低可缓解 83 维重构淹没稀疏 y 信号")
    p.add_argument("--t-weight", type=float, default=1.0)
    p.add_argument("--y-weight", type=float, default=1.0)
    p.add_argument("--kl-weight", type=float, default=1.0)
    p.add_argument("--distill-weight", type=float, default=1.0,
                   help="KL(q(z|x,t,y) || q(z|x)) 蒸馏权重，0=关闭")
    # 优化与早停
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5, help="早停 patience，0=不早停")
    p.add_argument("--lr-factor", type=float, default=0.6)
    p.add_argument("--lr-patience", type=int, default=2)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--monitor", choices=["qini", "loss"], default="qini")
    # 评估
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("xnet", "meta", "dml", "dml2", "cf", "ct", "cfr", "dragon",
                "deepdr", "descn", "flexte", "euen", "eeuen", "m3tn",
                "chaun", "chaun_raips", "hum", "hum_raips", "ptonet",
                "efin", "tarnet"):
        p.add_argument(f"--compare-{tag}", action="store_true",
                       help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "cevae")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 78)
    print("Lazada Uplift — Standard CEVAE (Louizos et al., AISTATS 2017)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"arch: z_dim={args.z_dim}, hidden={args.hidden_dim}, "
          f"layers={args.n_layers}, x_var={args.x_var}, "
          f"learn_x_var={not args.no_learn_x_var}, n_samples={args.n_samples}")
    print(f"ELBO: w_x={args.x_weight}, w_t={args.t_weight}, w_y={args.y_weight}, "
          f"w_kl={args.kl_weight}, w_distill={args.distill_weight} (standard ELBO, no IPS)")
    print(f"train: epochs={args.epochs} bs={args.batch_size} lr={args.lr} "
          f"wd={args.weight_decay} lr_factor={args.lr_factor}/{args.lr_patience} "
          f"val_frac={args.val_frac} patience={args.patience} monitor={args.monitor} "
          f"| n_experiments={args.n_experiments} seed={args.seed}")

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

    # ② 预处理
    print("\n[2/6] Preprocessing (train median imputation + z-score) ...")
    X_tr, X_te = zscore(*median_impute(train.X, test.X))
    y_tr, t_tr = train.y, train.t
    print(f"Naive ATE on train (BIASED)  = {naive_ate:+.5f} ({naive_ate*100:+.2f} pp)")
    print(f"RCT   ATE on test  (UNBIASED) = {rct_ate:+.5f} ({rct_ate*100:+.2f} pp)")

    # ③ 训练
    print("\n[3/6] Training CEVAE (q(z|x,t,y) posterior + q(z|x) distill + generative ELBO) ...")
    monitor_fn = (lambda yy, uu, tt: qini_coef(yy, uu, tt, negative_effect=True))
    uplift_preds: dict[str, np.ndarray] = {}
    diag_rows = []
    for i_exp in range(args.n_experiments):
        seed = args.seed + i_exp
        print(f"\n  --- experiment {i_exp}/{args.n_experiments} (seed={seed}) ---")
        if args.val_frac > 0:
            tr_idx, va_idx = stratified_val_split(y_tr, t_tr, args.val_frac, seed)
            print(f"  [val] stratified split: fit={len(tr_idx)} val={len(va_idx)} "
                  f"(val_frac={args.val_frac})")
            X_fit, y_fit, t_fit = X_tr[tr_idx], y_tr[tr_idx], t_tr[tr_idx]
            X_val, y_val, t_val = X_tr[va_idx], y_tr[va_idx], t_tr[va_idx]
        else:
            X_fit, y_fit, t_fit = X_tr, y_tr, t_tr
            X_val = y_val = t_val = None
            print("  [val] disabled: training on full train (early stopping off)")

        model = CevaeModel(
            n_features=X_tr.shape[1],
            z_dim=args.z_dim, hidden_dim=args.hidden_dim, n_layers=args.n_layers,
            x_var=args.x_var, learn_x_var=not args.no_learn_x_var,
            x_weight=args.x_weight, t_weight=args.t_weight,
            y_weight=args.y_weight, kl_weight=args.kl_weight,
            distill_weight=args.distill_weight, n_samples=args.n_samples,
            lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, n_epochs=args.epochs,
            patience=args.patience if args.val_frac > 0 else 0,
            lr_factor=args.lr_factor, lr_patience=args.lr_patience,
            monitor=args.monitor, monitor_fn=monitor_fn,
            seed=seed, use_gpu=not args.no_gpu, verbose=True,
        )
        model.fit(X_fit, y_fit, t_fit, X_val=X_val, y_val=y_val, t_val=t_val)

        comp = model.predict_components(X_te)
        u = comp["tau"]
        uplift_preds[f"CEVAE_e{i_exp}"] = u

        last = model.history_[-1]
        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        corr_t = (float(np.corrcoef(model.tau_train_, t_fit)[0, 1])
                  if np.std(model.tau_train_) > 0 else np.nan)
        try:
            p_hat_auc = float(roc_auc_score(t_fit, model.predict_components(X_fit)["p_hat"]))
        except Exception:
            p_hat_auc = float("nan")
        rec = dict(
            experiment=i_exp,
            best_epoch=model.best_epoch_,
            n_epochs_run=len(model.history_),
            final_loss=last["loss"],
            final_elbo=last["elbo"],
            final_log_px=last["log_px"],
            final_log_pt=last["log_pt"],
            final_log_py=last["log_py"],
            final_kl_prior=last["kl_prior"],
            final_kl_distill=last["kl_distill"],
            final_x_mse=last["x_mse"],
            corr_tau_t_train=corr_t,
            train_mean_tau=model.mean_tau_train_,
            amplification_vs_rct=amp,
            train_p_hat_auc=p_hat_auc,
            test_mu0_mean=float(comp["mu0"].mean()),
            test_mu1_mean=float(comp["mu1"].mean()),
            test_tau_mean=float(comp["tau"].mean()),
            test_tau_std=float(comp["tau"].std()),
            test_p_hat_mean=float(comp["p_hat"].mean()),
            test_p_hat_min=float(comp["p_hat"].min()),
            test_p_hat_max=float(comp["p_hat"].max()),
            test_z_std_mean=float(comp["z_std"].mean()),
            test_z_mu_norm_mean=float(comp["z_mu_norm"].mean()),
        )
        diag_rows.append(rec)
        print(f"  final loss={rec['final_loss']:.5f} (ELBO={rec['final_elbo']:+.5f}, "
              f"px={rec['final_log_px']:.4f}, pt={rec['final_log_pt']:.4f}, "
              f"py={rec['final_log_py']:.4f}, KL={rec['final_kl_prior']:.4f}, "
              f"distill={rec['final_kl_distill']:.4f}, x_mse={rec['final_x_mse']:.4f})")
        print(f"  propensity: train p_hat AUC={rec['train_p_hat_auc']:.4f} | "
              f"test p_hat min/mean/max="
              f"{rec['test_p_hat_min']:.4f}/{rec['test_p_hat_mean']:.4f}/"
              f"{rec['test_p_hat_max']:.4f}")
        print(f"  train mean(tau)={model.mean_tau_train_:+.6f} ({amp:+.1f}x RCT) | "
              f"corr(tau,t)={corr_t:+.4f}")
        print(f"  test  tau mean={rec['test_tau_mean']:+.6f} "
              f"std={rec['test_tau_std']:.6f} | z_std={rec['test_z_std_mean']:.4f} "
              f"z_mu_norm={rec['test_z_mu_norm_mean']:.4f}")

    mean_key = "CEVAE"
    uplift_preds[mean_key] = np.mean(
        [uplift_preds[f"CEVAE_e{i}"] for i in range(args.n_experiments)], axis=0)
    print(f"\n  [main] {mean_key} = mean score over {args.n_experiments} experiments")
    pd.DataFrame(diag_rows).set_index("experiment").to_csv(
        os.path.join(out_dir, "cevae_diagnostics.csv"))

    uplift_preds["Random"] = np.random.default_rng(args.seed).normal(size=len(y_te))

    # ④ 拉入对照模型预测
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
        "descn": os.path.join(SCRIPT_DIR, "output", "descn", "test_uplift_preds.npz"),
        "flexte": os.path.join(SCRIPT_DIR, "output", "flexte", "test_uplift_preds.npz"),
        "euen": os.path.join(SCRIPT_DIR, "output", "euen", "test_uplift_preds.npz"),
        "eeuen": os.path.join(SCRIPT_DIR, "output", "eeuen", "test_uplift_preds.npz"),
        "m3tn": os.path.join(SCRIPT_DIR, "output", "m3tn", "test_uplift_preds.npz"),
        "chaun": os.path.join(SCRIPT_DIR, "output", "chaun", "test_uplift_preds.npz"),
        "chaun_raips": os.path.join(SCRIPT_DIR, "output", "chaun_raips", "test_uplift_preds.npz"),
        "hum": os.path.join(SCRIPT_DIR, "output", "hum", "test_uplift_preds.npz"),
        "hum_raips": os.path.join(SCRIPT_DIR, "output", "hum_raips", "test_uplift_preds.npz"),
        "ptonet": os.path.join(SCRIPT_DIR, "output", "ptonet", "test_uplift_preds.npz"),
        "efin": os.path.join(SCRIPT_DIR, "output", "efin", "test_uplift_preds.npz"),
        "tarnet": os.path.join(SCRIPT_DIR, "output", "tarnet", "test_uplift_preds.npz"),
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
        y_te, uplift_preds[mean_key], t_te, n_bins=10,
        title=f"Uplift by deciles — {mean_key}")
    f4.savefig(os.path.join(out_dir, "actual_vs_predicted.png"), dpi=120)
    np.savez_compressed(os.path.join(out_dir, "test_uplift_preds.npz"),
                        y=y_te, t=t_te, ids=test.ids, **uplift_preds)

    print(f"\nDone. Outputs -> {out_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
