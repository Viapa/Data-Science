# -*- coding: utf-8 -*-
"""
run_chaun.py — Lazada Uplift Benchmark: CHAUN 主流程
================================================================================
论文
----
    Haoran Zhang, Bin Tong, Chuanpu Li, Guan Wang, Yuxin Fu, Feng Zhou, Bo Zheng.
    "Cross-Head Attention Uplift Network with Inverse Propensity Score under
    Unobserved Confounding", arXiv:2606.27114 (2026).

模型（二值 treatment）
--------------------------------------------------------------------------------
    共享嵌入    : x_rep = BN(x) + learnable affine
    倾向得分    : p_hat = Sigmoid(MLP_n(x_rep))
    跨头注意力  : x_attn^c = softmax(q^c k^c, q^c k^t) @ [v^c, v^t]
                  x_attn^t = softmax(q^t k^c, q^t k^t) @ [v^c, v^t]
    潜在结果    : mu_0 = Sigmoid(Linear(x_attn^c)), mu_1 = Sigmoid(Linear(x_attn^t))
                  tau(x) = mu_1(x) - mu_0(x)
    损失(IPS)   : L = L_IPS + alpha*L_prop + beta*L_prop_reg
    损失(RA-IPS): 将 L_IPS 替换为对抗权重 hat_W 加权的 L_RA-IPS（Gamma=1 等价 IPS）

官方超参（论文 Table 2 仅给搜索范围，未给 LAZADA 单独最优值；默认取官方网格中档）
--------------------------------------------------------------------------------
    d in {64,128,256,512} -> 128 ; n in {1,2,3,4} -> 2
    bs in {256,512,1024,2048} -> 1024 ; lr in {5e-3,1e-3,5e-4,1e-4} -> 1e-3
    alpha, beta, lambda in {10,1,0.1,0.01} -> 1.0
    Adam weight_decay=1e-4, max epochs=50, early stopping patience=10, 5 seeds
    gamma 默认 1.1（论文建议从较小 Gamma 开始；Gamma=1 即标准 IPS）

与 benchmark 的统一口径
--------------------------------------------------------------------------------
    - 与 DESCN / FlexTENet / EUEN / EEUEN / M3TN 完全相同的 train/test
      (926,669 / 181,669)
    - train median 填补 + z-score；模型内部再按论文对每个 batch 的连续特征做 BN
    - test 为 RCT，只评估不训练；训练集内按 (t,y) 分层划 val 供早停
    - 统一 compare_models + bootstrap CI + 四张图 + test_uplift_preds.npz

冒烟示例
--------
    python lazada/run/run_chaun.py --nrows 50000 --allow-smoke \
        --epochs 3 --n-experiments 1 --n-boot 0
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..")))

from data.data_loader import load_both, group_response_stats, describe_device  # noqa: E402
from metrics.uplift_metrics import (  # noqa: E402
    compare_models, qini_coef, bootstrap_ci, plot_curves,
    plot_gain_by_percentile, plot_actual_vs_predicted_by_percentile,
)
from models.chaun import ChaunModel  # noqa: E402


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
        description="Lazada CHAUN + IPS / RA-IPS uplift (arXiv:2606.27114)")
    # 数据与实验
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true", help="允许小规模数据")
    p.add_argument("--n-experiments", type=int, default=1,
                   help="重复实验次数（不同 seed 取均值，论文为 5 seeds）")
    p.add_argument("--seed", type=int, default=42)
    # 官方结构与超参网格
    p.add_argument("--hidden-dim", type=int, default=128,
                   help="隐层维度 d，官方网格 {64,128,256,512}")
    p.add_argument("--n-layers", type=int, default=2,
                   help="分支 MLP 隐层数 n，官方网格 {1,2,3,4}")
    p.add_argument("--batch-size", type=int, default=1024,
                   help="batch size，官方网格 {256,512,1024,2048}")
    p.add_argument("--lr", type=float, default=5e-4,
                   help="学习率，官方网格 {5e-3,1e-3,5e-4,1e-4}")
    p.add_argument("--alpha", type=float, default=1.0,
                   help="L_prop 权重，官方网格 {10,1,0.1,0.01}")
    p.add_argument("--beta", type=float, default=1.0,
                   help="L_prop_reg 权重，官方网格 {10,1,0.1,0.01}")
    p.add_argument("--weight-decay", type=float, default=1e-4,
                   help="Adam L2 weight decay（官方固定 1e-4）")
    p.add_argument("--epochs", type=int, default=10,
                   help="最大训练轮数（官方 max iteration count=50）")
    p.add_argument("--patience", type=int, default=10,
                   help="早停 patience（官方 10；0 表示不早停）")
    p.add_argument("--val-frac", type=float, default=0.2,
                   help="训练集内分层验证集比例（论文未指定；0 表示用全量 train 且不早停）")
    p.add_argument("--monitor", choices=["qini", "loss"], default="qini",
                   help="早停监控指标（论文以 QINI 为超参搜索准则）")
    # IPS / RA-IPS
    p.add_argument("--ips-mode", choices=["ips", "ra-ips"], default="ra-ips",
                   help="'ips'=标准 CHAUN 主结果; 'ra-ips'=论文 §4.2 对抗权重")
    p.add_argument("--gamma", type=float, default=1.2,
                   help="RA-IPS 未观测混杂强度 Gamma>=1（1 即标准 IPS；建议小值起步）")
    p.add_argument("--ra-ips-lambda", type=float, default=1.0,
                   help="RA-IPS 全局均值偏差惩罚系数 lambda，官方网格 {10,1,0.1,0.01}")
    p.add_argument("--ra-ips-sign", choices=["minus", "paper"], default="paper",
                   help="minus=与论文命题一致的惩罚符号(默认); paper=逐字 Eq.13")
    p.add_argument("--ra-ips-bisect", type=int, default=28,
                   help="RA-IPS KKT 一维二分迭代次数")
    p.add_argument("--p-eps", type=float, default=1e-6,
                   help="倾向得分数值下界（防除零，非论文超参）")
    # 可选稳健化开关（均默认关闭，保持论文原式）
    p.add_argument("--attn-scale", type=float, default=0.0,
                   help="跨头注意力打分缩放系数 s>0 时 score=(s/sqrt(d))*(q·k)；"
                        "0=论文原式无缩放（推荐先试 1.0）")
    p.add_argument("--loss-cap", type=float, default=0.0,
                   help="Capped IPS loss：逐样本加权 factual 损失上限 C>0 时 "
                        "min(w_hat*l, C)；0=论文原式（推荐先试 1.0~2.0）")
    # 评估
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("xnet", "meta", "dml", "dml2", "cf", "ct", "cfr", "dragon",
                "deepdr", "descn", "flexte", "euen", "eeuen", "m3tn",
                "chaun", "chaun_raips"):
        p.add_argument(f"--compare-{tag}", action="store_true",
                       help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(
        SCRIPT_DIR, "output", "chaun" if args.ips_mode == "ips" else "chaun_raips")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 78)
    print("Lazada Uplift — CHAUN (Cross-Head Attention Uplift Network, arXiv:2606.27114)")
    print("=" * 78)
    print("Device:", describe_device())
    attn_tag = ("unscaled" if args.attn_scale == 0
                else f"scale={args.attn_scale:g}/sqrt(d)")
    cap_tag = "off" if args.loss_cap == 0 else f"{args.loss_cap:g}"
    print(f"arch: d={args.hidden_dim} n_layers={args.n_layers} "
          f"bn+affine | cross-head attention (2-way, {attn_tag}) | loss_cap={cap_tag}")
    print(f"train: epochs={args.epochs} bs={args.batch_size} lr={args.lr} "
          f"wd={args.weight_decay} alpha={args.alpha} beta={args.beta} "
          f"val_frac={args.val_frac} patience={args.patience} monitor={args.monitor}")
    print(f"weighting: mode={args.ips_mode} gamma={args.gamma} "
          f"raips_lambda={args.ra_ips_lambda} sign={args.ra_ips_sign} "
          f"| n_experiments={args.n_experiments} seed={args.seed}")
    print("[NOTE] 官方 Table 2 仅给出超参搜索范围，未公布分数据集最优值；"
          "此处默认值均取自官方网格。")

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
    print("\n[3/6] Training CHAUN (shared embedding + cross-head attention + "
          f"{args.ips_mode.upper()}) ...")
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

        model = ChaunModel(
            n_features=X_tr.shape[1],
            hidden_dim=args.hidden_dim, n_layers=args.n_layers,
            alpha=args.alpha, beta=args.beta,
            lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, n_epochs=args.epochs,
            patience=args.patience if args.val_frac > 0 else 0,
            use_ra_ips=(args.ips_mode == "ra-ips"),
            gamma=args.gamma, ra_ips_lambda=args.ra_ips_lambda,
            ra_ips_sign=args.ra_ips_sign, ra_ips_bisect=args.ra_ips_bisect,
            p_eps=args.p_eps,
            attn_scale=args.attn_scale, loss_cap=args.loss_cap,
            seed=seed, use_gpu=not args.no_gpu, verbose=True,
            monitor=args.monitor, monitor_fn=monitor_fn,
        )
        model.fit(X_fit, y_fit, t_fit, X_val=X_val, y_val=y_val, t_val=t_val)

        comp = model.predict_components(X_te)
        u = comp["tau"]
        uplift_preds[f"CHAUN_e{i_exp}"] = u

        last = model.history_[-1]
        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        corr_t = (float(np.corrcoef(model.tau_train_, t_fit)[0, 1])
                  if np.std(model.tau_train_) > 0 else np.nan)
        p_te = comp["p_hat"]
        rec = dict(
            experiment=i_exp,
            best_epoch=model.best_epoch_,
            n_epochs_run=len(model.history_),
            final_loss=last["loss"],
            final_outcome=last["outcome"],
            final_prop=last["prop"],
            final_prop_reg=last["prop_reg"],
            w_tilde_mean=last["w_tilde_mean"],
            w_hat_mean=last["w_hat_mean"],
            w_hat_excess=last["w_hat_excess"],
            capped_frac=last["capped_frac"],
            train_mean_tau=model.mean_tau_train_,
            amplification_vs_rct=amp,
            corr_tau_t_train=corr_t,
            uplift_mean=float(u.mean()),
            uplift_std=float(u.std()),
            test_p_hat_mean=float(p_te.mean()),
            test_p_hat_min=float(p_te.min()),
            test_p_hat_max=float(p_te.max()),
            alpha_cross_c=float(comp["alpha_cross_c"].mean()),
            alpha_cross_t=float(comp["alpha_cross_t"].mean()),
        )
        diag_rows.append(rec)
        cap_str = (f", cap_frac={rec['capped_frac']:.4f}"
                   if args.loss_cap > 0 else "")
        print(f"  final loss={rec['final_loss']:.5f} "
              f"(out={rec['final_outcome']:.5f}, prop={rec['final_prop']:.5f}, "
              f"reg={rec['final_prop_reg']:.5f}{cap_str})")
        print(f"  weights: w_tilde={rec['w_tilde_mean']:.4f} "
              f"w_hat={rec['w_hat_mean']:.4f} excess={rec['w_hat_excess']:+.4f} "
              f"| p_hat test min/mean/max="
              f"{rec['test_p_hat_min']:.4f}/{rec['test_p_hat_mean']:.4f}/"
              f"{rec['test_p_hat_max']:.4f}")
        print(f"  cross-attn(other) ctrl={rec['alpha_cross_c']:.4f} "
              f"treat={rec['alpha_cross_t']:.4f}")
        print(f"  train mean(tau)={model.mean_tau_train_:+.6f} ({amp:+.1f}x RCT) | "
              f"corr(tau,t)={corr_t:+.4f}")
        print(f"  test  tau mean={u.mean():+.6f} std={u.std():.6f}")

    mean_key = "CHAUN"
    uplift_preds[mean_key] = np.mean(
        [uplift_preds[f"CHAUN_e{i}"] for i in range(args.n_experiments)], axis=0)
    print(f"\n  [main] {mean_key} = mean tau over {args.n_experiments} experiments")
    pd.DataFrame(diag_rows).set_index("experiment").to_csv(
        os.path.join(out_dir, "chaun_diagnostics.csv"))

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
