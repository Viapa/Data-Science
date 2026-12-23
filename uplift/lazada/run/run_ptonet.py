# -*- coding: utf-8 -*-
"""
run_ptonet.py — Lazada Uplift Benchmark: PTONet 标准版主流程
================================================================================
论文与官方实现
--------------
    Zhu et al., "Rethinking Causal Ranking" (ICML 2025)
    https://github.com/euzmin/PUC
    模型在 lazada/models/ptonet.py，结构与超参对齐官方 main_synthetic_ptonet.py：
        h_dim=16, num_layers=5, lr=1e-2, bs=512, epochs=50,
        alpha=0.5 (TR), beta=10 (PUL), wd=0, patience=10
    默认启用 PUL 去偏加权（--pul-weight-mode ips），早停监控改为 Qini：
      官方无加权 PUL 在 observational 下 E_obs[g|x] 随 propensity 反向变化，
      会把 tau 学成 -propensity（实测 Qini=-0.02392）；IPS 加权后
      E_obs[w*g|x]=1+tau(x)，使 sigma(f*)=(1+tau(x))/2 与 RCT 一致。
      --pul-weight-mode none --valid-metric pu 可精确回退官方标准版。
    （官方最终网格选用 lr=1e-1；可加 --lr 0.1 复现其论文设置）

与 benchmark 的统一口径
--------------------------------------------------------------------------------
    - 与 CHAUN / DESCN / M3TN 等完全相同的 train/test (926,669 / 181,669)
    - train median 填补 + z-score；训练集内按 (t,y) 分层划 val 供早停
    - 早停默认监控 PUC AUUQC（官方 valid_metric='pu'），可选 --valid-metric qini
    - test 为 RCT，只评估不训练；tau = y(t=1) - y(t=0)
    - 统一 compare_models + bootstrap CI + 四张图 + test_uplift_preds.npz

冒烟示例
--------
    python lazada/run/run_ptonet.py --nrows 50000 --allow-smoke \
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
from models.ptonet import PtonetModel  # noqa: E402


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
    mu = train_X.mean(axis=0)
    sd = train_X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return ((train_X - mu) / sd).astype(np.float32), ((test_X - mu) / sd).astype(np.float32)


def stratified_val_split(y: np.ndarray, t: np.ndarray, val_frac: float,
                         seed: int) -> Tuple[np.ndarray, np.ndarray]:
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
        description="Lazada Uplift Benchmark: PTONet standard (ICML 2025)")
    # 数据与实验
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true", help="允许小规模数据")
    p.add_argument("--n-experiments", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    # 官方结构与超参
    p.add_argument("--h-dim", type=int, default=16,
                   help="官方网格最终选用 16；parser 默认 32")
    p.add_argument("--num-layers", type=int, default=5, help="官方固定 5")
    p.add_argument("--batch-size", type=int, default=512, help="官方 512")
    p.add_argument("--lr", type=float, default=1e-2,
                   help="官方 parser 默认 1e-2；网格最终选用 1e-1")
    p.add_argument("--weight-decay", type=float, default=0.0, help="官方默认 0")
    p.add_argument("--epochs", type=int, default=50, help="官方 50")
    p.add_argument("--alpha", type=float, default=0.5, help="targeted regularization 权重")
    p.add_argument("--beta", type=float, default=10.0, help="PUL 权重")
    p.add_argument("--patience", type=int, default=10, help="官方早停 patience=10")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--valid-metric", choices=["pu", "qini"], default="pu",
                   help="早停监控：qini=本项目统一 Qini(默认；biased val 上 pu 与 Qini 反向)；"
                        "pu=官方 PUC AUUQC")
    # PUL 去偏加权（本次优化；none 精确回退官方标准版）
    p.add_argument("--pul-weight-mode", choices=["none", "ips", "ra-ips"], default="none",
                   help="PUL 逐样本损失权重：ips=IPTW 去偏(默认)；ra-ips=按 PUL 损失解 RA-IPS；"
                        "none=官方标准版(无加权)")
    p.add_argument("--w-clip", type=float, default=10.0,
                   help="PUL 权重上限；0 表示不截断")
    p.add_argument("--ra-ips-gamma", type=float, default=1.2,
                   help="RA-IPS 未观测混杂强度 Gamma>=1")
    p.add_argument("--ra-ips-lambda", type=float, default=1.0,
                   help="RA-IPS 均值偏差惩罚系数")
    p.add_argument("--ra-ips-sign", choices=["minus", "paper"], default="paper",
                   help="minus=论文命题符号；paper=逐字 Eq.13（上界放大）")
    p.add_argument("--ra-ips-bisect", type=int, default=28)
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
    tag_dir = {"none": "ptonet", "ips": "ptonet_ips", "ra-ips": "ptonet_raips"}[args.pul_weight_mode]
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", tag_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 78)
    print("Lazada Uplift — PTONet + IPS/RA-IPS PUL (ICML 2025, Rethinking Causal Ranking)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"arch: h_dim={args.h_dim} num_layers={args.num_layers} "
          f"x_net->h_net + (hy/ht/e)_net | alpha(TR)={args.alpha} beta(PUL)={args.beta}")
    print(f"train: epochs={args.epochs} bs={args.batch_size} lr={args.lr} "
          f"wd={args.weight_decay} val_frac={args.val_frac} "
          f"patience={args.patience} monitor={args.valid_metric}")
    print(f"PUL weighting: mode={args.pul_weight_mode} w_clip={args.w_clip} "
          f"| ra-ips: gamma={args.ra_ips_gamma} lambda={args.ra_ips_lambda} "
          f"sign={args.ra_ips_sign} | n_experiments={args.n_experiments} seed={args.seed}")
    print("[NOTE] 理论：E_obs[w*g|x]=1+tau(x) -> 加权 PUL 最优 sigma(f*)=(1+tau(x))/2 "
          "与 RCT 一致；e_hat detach 防权重自指。--pul-weight-mode none 回退官方标准版。")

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
    print("\n[3/6] Training PTONet (to_loss + TR + PUL) ...")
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

        model = PtonetModel(
            n_features=X_tr.shape[1],
            h_dim=args.h_dim, num_layers=args.num_layers,
            lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, n_epochs=args.epochs,
            alpha=args.alpha, beta=args.beta,
            patience=args.patience if args.val_frac > 0 else 0,
            monitor=args.valid_metric,
            pul_weight_mode=args.pul_weight_mode, w_clip=args.w_clip,
            ra_ips_gamma=args.ra_ips_gamma, ra_ips_lambda=args.ra_ips_lambda,
            ra_ips_sign=args.ra_ips_sign, ra_ips_bisect=args.ra_ips_bisect,
            seed=seed, use_gpu=not args.no_gpu, verbose=True,
        )
        model.fit(X_fit, y_fit, t_fit, X_val=X_val, y_val=y_val, t_val=t_val)

        comp = model.predict_components(X_te)
        u = comp["tau"]
        uplift_preds[f"PTONet_e{i_exp}"] = u

        # 最终载入的是 best epoch 权重，诊断应取该 epoch 而非早停触发时最后一条
        last = (model.history_[model.best_epoch_ - 1]
                if 0 < model.best_epoch_ <= len(model.history_)
                else model.history_[-1])
        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        corr_t = (float(np.corrcoef(model.tau_train_, t_fit)[0, 1])
                  if np.std(model.tau_train_) > 0 else np.nan)
        corr_t_val = np.nan
        if X_val is not None:
            tau_val = model.predict_uplift(X_val)
            if np.std(tau_val) > 0:
                corr_t_val = float(np.corrcoef(tau_val, t_val)[0, 1])
        rec = dict(
            experiment=i_exp,
            best_epoch=model.best_epoch_,
            n_epochs_run=len(model.history_),
            final_loss=last["loss"],
            final_to_loss=last["to_loss"],
            final_tr_loss=last["tr_loss"],
            final_pul_loss=last["pul_loss"],
            final_eps=last["eps"],
            final_w_mean=last["w_mean"],
            final_w_max=last["w_max"],
            final_g_pos_rate=last["g_pos_rate"],
            final_g_weighted_pos_rate=last["g_weighted_pos_rate"],
            best_val_pu=last.get("val_pu", np.nan),
            best_val_qini=last.get("val_qini", np.nan),
            train_mean_tau=model.mean_tau_train_,
            amplification_vs_rct=amp,
            corr_tau_t_train=corr_t,
            corr_tau_t_val=corr_t_val,
            uplift_mean=float(u.mean()),
            uplift_std=float(u.std()),
            test_p_hat_mean=float(comp["p_hat"].mean()),
            test_p_hat_min=float(comp["p_hat"].min()),
            test_p_hat_max=float(comp["p_hat"].max()),
            test_eps=comp["eps"],
        )
        diag_rows.append(rec)
        print(f"  final loss={rec['final_loss']:.5f} "
              f"(to={rec['final_to_loss']:.5f}, tr={rec['final_tr_loss']:.5f}, "
              f"pul={rec['final_pul_loss']:.5f}, eps={rec['final_eps']:+.5f})")
        print(f"  [diag] g_pos={rec['final_g_pos_rate']:.4f} -> weighted="
              f"{rec['final_g_weighted_pos_rate']:.4f} (理论 0.5) | "
              f"w_mean={rec['final_w_mean']:.3f} w_max={rec['final_w_max']:.2f}")
        print(f"  [diag] corr(tau,t) train={corr_t:+.4f} val={corr_t_val:+.4f} | "
              f"p_hat test min/mean/max={rec['test_p_hat_min']:.4f}/"
              f"{rec['test_p_hat_mean']:.4f}/{rec['test_p_hat_max']:.4f}")
        print(f"  train mean(tau)={model.mean_tau_train_:+.6f} ({amp:+.1f}x RCT) | "
              f"test tau mean={u.mean():+.6f} std={u.std():.6f}")

    mean_key = "PTONet"
    uplift_preds[mean_key] = np.mean(
        [uplift_preds[f"PTONet_e{i}"] for i in range(args.n_experiments)], axis=0)
    print(f"\n  [main] {mean_key} = mean tau over {args.n_experiments} experiments")
    pd.DataFrame(diag_rows).set_index("experiment").to_csv(
        os.path.join(out_dir, "ptonet_diagnostics.csv"))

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
