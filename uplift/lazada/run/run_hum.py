# -*- coding: utf-8 -*-
"""
run_hum.py — Lazada Uplift Benchmark: HUM / HMUM 离线模块（arXiv:2511.18997）
================================================================================
论文
----
    Zhai et al. "Heterogeneous Multi-treatment Uplift Modeling for Trade-off
    Optimization in Short-Video Recommendation", arXiv:2511.18997v2 (2025).
    表 2：单 treatment 的 LAZADA 上 HUM QINI=0.0278 / AUUC=0.0039
          （scikit-uplift 归一化口径，与本项目统一口径不可直接对标）。

为什么只实现 HUM 而不实现 DDM
--------------------------------------------------------------------------------
    HMUM = HUM（离线）+ DDM（在线动态决策）。
    DDM 面向「多个响应指标（观看时长 / 播放量 / 商业化值）之间的个性化权衡」，
    依赖请求级实时上下文与多响应标签。Lazada 只有单一二值响应 label（转化），
    无多目标权衡与实时候选特征，因此 DDM 在此场景下退化：
        w_r ≡ 1  =>  φ_i = δ_i = ŷ_i^{1,*} / ŷ_i^{0,*} − 1
    当 ŷ_i^{0,*}>0 时 φ_i 与 τ̂_i = ŷ_i^{1,*}−ŷ_i^{0,*} 严格单调等价，
    对 Qini / AUUC / uplift@30% 的排序完全相同。
    因此离线 benchmark 只需 HUM；代码提供 --score-mode delta 输出论文 Eq.(7)
    的相对 uplift 供核对（理论上 diff 与 delta 指标完全一致）。

单 treatment 适配要点（详见 models/hum.py 头部）
--------------------------------------------------------------------------------
    1. K 个 treatment 分支 -> K 个「偏好分支」；默认所有分支在同一 treatment
       标签上联合监督（否则 K−1 个 treated 塔无监督）。
    2. MSE -> BCE（二值低正例率 label）。
    3. 无 IPS -> 可选 IPS / RA-IPS 去偏（默认 ra-ips，复用 CHAUN KKT 权重）。
    4. 离散化 Embedding -> 连续逐特征线性嵌入（默认 linear，可切 quant 复现论文）。
    5. Target Attention 提供 paper（样本无关特征权重）/ dot（样本相关）两式。

与 benchmark 的统一口径
--------------------------------------------------------------------------------
    - train=926,669 / test=181,669；test 为无偏 RCT，只评估不训练
    - train median 填补 + z-score；训练集内按 (t,y) 分层划 val 供早停
    - 统一 compare_models + bootstrap CI + 四张图 + test_uplift_preds.npz

冒烟示例
--------
    python lazada/run/run_hum.py --nrows 50000 --allow-smoke \
        --epochs 3 --n-boot 0

论文原式复现配置（无去偏 + MSE + 离散化 + 严格 factual mask）
--------------------------------------------------------------------------------
    python lazada/run/run_hum.py \
        --ips-mode none --outcome-loss mse --embed-mode quant \
        --branch-supervision factual --kl-weight 1.0 \
        --batch-size 4096 --embed-dim 32 --lr 1e-3 --lr-factor 0.6 --lr-patience 2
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
from models.hum import HumModel  # noqa: E402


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
        description="Lazada HUM/HMUM offline module (arXiv:2511.18997)")
    # 数据与实验
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true", help="允许小规模数据")
    p.add_argument("--n-experiments", type=int, default=1,
                   help="重复实验次数（不同 seed 取均值）")
    p.add_argument("--seed", type=int, default=42)
    # HUM 结构（论文 Appendix A: d=32, bs=4096, lr=1e-3, factor=0.6, patience=2）
    p.add_argument("--n-branches", type=int, default=2,
                   help="偏好分支数 K（单 treatment 场景）")
    p.add_argument("--embed-dim", type=int, default=64, help="嵌入维度 d（论文 32）")
    p.add_argument("--n-experts", type=int, default=2,
                   help="每分支专家数 M（Eq.4 PLE 门控）")
    p.add_argument("--expert-dim", type=int, default=64, help="专家隐层维度")
    p.add_argument("--expert-layers", type=int, default=1, help="专家 MLP 隐层数")
    p.add_argument("--tower-layers", type=int, default=1, help="tower MLP 隐层数")
    p.add_argument("--embed-mode", choices=["linear", "quant"], default="linear",
                   help="linear=Eq.(1) 连续逐特征线性嵌入; quant=论文离散化+Embedding")
    p.add_argument("--n-bins", type=int, default=16, help="quant 模式每特征分桶数")
    p.add_argument("--attn-mode", choices=["paper", "dot"], default="paper",
                   help="target attention: paper=Eq.(2) 样本无关; dot=样本相关点积")
    p.add_argument("--score-mode", choices=["diff", "delta"], default="diff",
                   help="diff=τ̂=ŷ¹*−ŷ⁰*; delta=论文 Eq.(7) ŷ¹*/ŷ⁰*−1（排序等价）")
    # 损失与去偏
    p.add_argument("--outcome-loss", choices=["bce", "mse"], default="bce",
                   help="bce=二值 label 适配(默认); mse=论文 Eq.(5) 原式")
    p.add_argument("--branch-supervision", choices=["all", "factual"], default="all",
                   help="all=所有 K 分支在同一 treatment 上联合监督; "
                        "factual=严格 Eq.(5) mask")
    p.add_argument("--ips-mode", choices=["none", "ips", "ra-ips"], default="none",
                   help="none=论文原式; ips=标准逆倾向加权; ra-ips=CHAUN 对抗权重")
    p.add_argument("--gamma", type=float, default=1.2, help="RA-IPS 扰动强度 Gamma>=1")
    p.add_argument("--ra-ips-lambda", type=float, default=1.0)
    p.add_argument("--ra-ips-sign", choices=["minus", "paper"], default="paper")
    p.add_argument("--ra-ips-bisect", type=int, default=28)
    p.add_argument("--w-clip", type=float, default=0.0, help="权重上限，0=不截断")
    p.add_argument("--p-eps", type=float, default=1e-6)
    p.add_argument("--kl-weight", type=float, default=1.0,
                   help="Eq.(5) 跨分支 control gate KL 系数（论文原式 1.0）")
    p.add_argument("--y0-cons-weight", type=float, default=0.0,
                   help="可选 ŷ^{0,k} 分支一致性 MSE 系数（默认关闭）")
    p.add_argument("--alpha", type=float, default=1.0, help="L_prop 权重")
    p.add_argument("--beta", type=float, default=1.0, help="L_prop_reg 权重")
    # 优化与早停
    p.add_argument("--lr", type=float, default=1e-3, help="论文 1e-3")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=2048, help="论文 4096")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=5, help="早停 patience，0=不早停")
    p.add_argument("--lr-factor", type=float, default=0.6, help="论文 ReduceLROnPlateau factor")
    p.add_argument("--lr-patience", type=int, default=2, help="论文 LR 下降 patience")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--monitor", choices=["qini", "loss"], default="loss")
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
    out_name = ("hum_raips" if args.ips_mode == "ra-ips"
                else "hum_ips" if args.ips_mode == "ips" else "hum")
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", out_name)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 78)
    print("Lazada Uplift — HUM / HMUM Offline Module (arXiv:2511.18997)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"arch: K={args.n_branches} branches, d={args.embed_dim}, "
          f"M={args.n_experts} experts, embed={args.embed_mode}, "
          f"attn={args.attn_mode}, tower/expert layers={args.tower_layers}/"
          f"{args.expert_layers}")
    print(f"loss: outcome={args.outcome_loss}, branch_sup={args.branch_supervision}, "
          f"kl_w={args.kl_weight}, y0_cons_w={args.y0_cons_weight}, "
          f"alpha={args.alpha}, beta={args.beta}, score={args.score_mode}")
    print(f"weighting: mode={args.ips_mode} gamma={args.gamma} "
          f"raips_lambda={args.ra_ips_lambda} sign={args.ra_ips_sign} "
          f"w_clip={args.w_clip}")
    print(f"train: epochs={args.epochs} bs={args.batch_size} lr={args.lr} "
          f"wd={args.weight_decay} lr_factor={args.lr_factor}/{args.lr_patience} "
          f"val_frac={args.val_frac} patience={args.patience} monitor={args.monitor} "
          f"| n_experiments={args.n_experiments} seed={args.seed}")
    print("[NOTE] DDM 在 Lazada 单响应下退化为常数权重，φ=δ 与 τ̂ 排序等价，未建在线网络。")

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
    print("\n[3/6] Training HUM (target attention + PLE branches + gate KL) ...")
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

        model = HumModel(
            n_features=X_tr.shape[1],
            n_branches=args.n_branches, embed_dim=args.embed_dim,
            n_experts=args.n_experts, expert_dim=args.expert_dim,
            expert_layers=args.expert_layers, tower_layers=args.tower_layers,
            embed_mode=args.embed_mode, n_bins=args.n_bins,
            attn_mode=args.attn_mode,
            outcome_loss=args.outcome_loss,
            branch_supervision=args.branch_supervision,
            ips_mode=args.ips_mode,
            gamma=args.gamma, ra_ips_lambda=args.ra_ips_lambda,
            ra_ips_sign=args.ra_ips_sign, ra_ips_bisect=args.ra_ips_bisect,
            w_clip=args.w_clip, p_eps=args.p_eps,
            kl_weight=args.kl_weight, y0_cons_weight=args.y0_cons_weight,
            alpha=args.alpha, beta=args.beta,
            lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, n_epochs=args.epochs,
            patience=args.patience if args.val_frac > 0 else 0,
            lr_factor=args.lr_factor, lr_patience=args.lr_patience,
            monitor=args.monitor, monitor_fn=monitor_fn,
            seed=seed, use_gpu=not args.no_gpu, verbose=True,
        )
        model.fit(X_fit, y_fit, t_fit, X_val=X_val, y_val=y_val, t_val=t_val)

        comp = model.predict_components(X_te)
        u = comp["tau" if args.score_mode == "diff" else "delta"]
        uplift_preds[f"HUM_e{i_exp}"] = u

        last = model.history_[-1]
        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        corr_t = (float(np.corrcoef(model.tau_train_, t_fit)[0, 1])
                  if np.std(model.tau_train_) > 0 else np.nan)
        rec = dict(
            experiment=i_exp,
            best_epoch=model.best_epoch_,
            n_epochs_run=len(model.history_),
            final_loss=last["loss"],
            final_outcome=last["outcome"],
            final_kl=last["kl"],
            final_y0_cons=last["y0_cons"],
            final_prop=last["prop"],
            final_prop_reg=last["prop_reg"],
            w_tilde_mean=last["w_tilde_mean"],
            w_hat_mean=last["w_hat_mean"],
            w_hat_excess=last["w_hat_excess"],
            y0_branch_std=last["y0_branch_std"],
            gate_entropy=last["gate_entropy"],
            corr_tau_t_train=corr_t,
            train_mean_tau=model.mean_tau_train_,
            amplification_vs_rct=amp,
            test_mu0_mean=float(comp["mu0"].mean()),
            test_mu1_mean=float(comp["mu1"].mean()),
            test_tau_mean=float(comp["tau"].mean()),
            test_tau_std=float(comp["tau"].std()),
            test_delta_mean=float(comp["delta"].mean()),
            test_y0_branch_std=float(comp["y0_branch_std"].mean()),
            test_gate_entropy=float(comp["gate_entropy"].mean()),
            test_p_hat_mean=float(comp["p_hat"].mean()),
            test_p_hat_min=float(comp["p_hat"].min()),
            test_p_hat_max=float(comp["p_hat"].max()),
        )
        diag_rows.append(rec)
        print(f"  final loss={rec['final_loss']:.5f} "
              f"(out={rec['final_outcome']:.5f}, kl={rec['final_kl']:.5f}, "
              f"prop={rec['final_prop']:.5f}, reg={rec['final_prop_reg']:.5f})")
        print(f"  weights: w_tilde={rec['w_tilde_mean']:.4f} "
              f"w_hat={rec['w_hat_mean']:.4f} excess={rec['w_hat_excess']:+.4f} "
              f"| p_hat test min/mean/max="
              f"{rec['test_p_hat_min']:.4f}/{rec['test_p_hat_mean']:.4f}/"
              f"{rec['test_p_hat_max']:.4f}")
        print(f"  control branch consistency: y0_branch_std={rec['y0_branch_std']:.5f}, "
              f"gate_entropy={rec['gate_entropy']:.4f}, "
              f"test_y0_branch_std={rec['test_y0_branch_std']:.5f}")
        print(f"  train mean(tau)={model.mean_tau_train_:+.6f} ({amp:+.1f}x RCT) | "
              f"corr(tau,t)={corr_t:+.4f}")
        print(f"  test  tau mean={rec['test_tau_mean']:+.6f} "
              f"std={rec['test_tau_std']:.6f} | delta mean={rec['test_delta_mean']:+.5f}")

    mean_key = "HUM"
    uplift_preds[mean_key] = np.mean(
        [uplift_preds[f"HUM_e{i}"] for i in range(args.n_experiments)], axis=0)
    print(f"\n  [main] {mean_key} = mean score over {args.n_experiments} experiments")
    pd.DataFrame(diag_rows).set_index("experiment").to_csv(
        os.path.join(out_dir, "hum_diagnostics.csv"))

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
