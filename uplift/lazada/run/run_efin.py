# -*- coding: utf-8 -*-
"""
run_efin.py — Lazada Uplift Benchmark: EFIN 主流程
================================================================================
论文
----
    Dugang Liu, Xing Tang, Han Gao, Fuyuan Lyu, Xiuqiang He.
    "Explicit Feature Interaction-aware Uplift Network for Online Marketing",
    arXiv:2306.00315 (2023), Tencent.

模型（本 benchmark 为二值 treatment，即论文公共数据集口径）
--------------------------------------------------------------------------------
    特征编码    : e^x_j = W^x_j x_j + b^x_j (j=1..83),  e^t = Embedding(t)
    自交互      : e_bar = softmax(QK^T/sqrt(r))V,  Q=K=V=e^x,  y0 = Linear(flat(e_bar))
    处理感知交互: alpha_j = softmax_j(W_t0^T ReLU(W_t1 e^t + W_t2 e^x_j + b))
                  e_xt = sum_j alpha_j e^x_j,  tau = Linear(e_xt),  y1 = y0 + tau
    干预约束    : t_hat = Linear(e_xt),  L_C = BCE(t_hat, 1 - t)（反转标签）
    损失(Eq.2)  : L = L_S + L_T + constraint_weight*L_C + l2_reg*||theta||^2
                  L_S 仅 control 组内均值，L_T 仅 treated 组内均值
                  --balance-l-c 可让 L_C 按 T/C 等贡献加权（默认关闭，保持论文原式）
    推理分数    : tau_1(x)（§4.2.5 / Eq.10-11，以 treated embedding t=1 计算）
                  --infer-t 0 可回退 control embedding 做消融

官方超参（论文 Table 2 仅给 Optuna 搜索网格，未给分数据集选中值；默认取中档）
--------------------------------------------------------------------------------
    rank in {32,64,128} -> 64 ; bs in {256,512,1024,2048} -> 1024
    lr in {1e-4,1e-3,1e-2,1e-1} -> 1e-3 ; lambda in {1e-5..1e-1} -> 1e-4
    AdamW, max 20 epochs, patience=5；训练集内按 (t,y) 分层划验证集监控 val Qini

与 benchmark 的统一口径
--------------------------------------------------------------------------------
    - 与 DESCN / FlexTENet / EUEN / EEUEN / M3TN / CHAUN 完全相同 train/test
      (926,669 / 181,669)
    - train median 填补 + z-score，test 仅用 train 统计量变换
    - test 为 RCT，只评估不训练
    - 统一 compare_models + bootstrap CI + 四张图 + test_uplift_preds.npz

冒烟示例
--------
    python lazada/run/run_efin.py --nrows 50000 --allow-smoke \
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
from models.efin import EfinModel  # noqa: E402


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
        description="Lazada EFIN uplift (Liu et al., arXiv:2306.00315)")
    # 数据与实验
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true", help="允许小规模数据")
    p.add_argument("--n-experiments", type=int, default=1,
                   help="重复实验次数（不同 seed 取均值）")
    p.add_argument("--seed", type=int, default=42)
    # 官方网格参数
    p.add_argument("--rank", type=int, default=32,
                   help="特征嵌入维度 rank，官方网格 {32,64,128}")
    p.add_argument("--attn-hidden", type=int, default=64,
                   help="treatment-aware attention 隐层宽度（论文未公开）")
    p.add_argument("--l2-reg", type=float, default=1e-3,
                   help="目标函数 lambda*||theta||^2，官方网格 {1e-5..1e-1}")
    p.add_argument("--constraint-weight", type=float, default=1.0,
                   help="干预约束 L_C 权重；0=移除该模块做消融")
    p.add_argument("--stop-grad-y0", action=argparse.BooleanOptionalAction, default=False,
                   help="treated 分支截断层 y0 梯度（论文外消融，对齐 EUEN/M3TN 口径）")
    p.add_argument("--balance-l-c", action="store_true",
                   help="L_C 按 T/C 类数倒数加权至等贡献（防 3.5:1 下 control 主导；默认关闭=论文原式）")
    p.add_argument("--infer-t", type=int, choices=[0, 1], default=1,
                   help="推理时喂给 treatment-aware attention 的 treatment embedding；"
                        "1=treated（Eq.10-11 推断口径，默认），0=control（消融对照）")
    # 优化
    p.add_argument("--lr", type=float, default=1e-3,
                   help="官方网格 {1e-4,1e-3,1e-2,1e-1}")
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="AdamW weight_decay（目标函数已有显式 L2，默认 0）")
    p.add_argument("--batch-size", type=int, default=5000,
                   help="官方网格 {256,512,1024,2048}")
    p.add_argument("--epochs", type=int, default=100,
                   help="最大训练轮数（官方 max iteration count=20）")
    p.add_argument("--patience", type=int, default=10,
                   help="早停 patience（官方 5；0 表示不早停）")
    p.add_argument("--val-frac", type=float, default=0.2,
                   help="训练集内分层验证集比例（论文未指定；0 表示全量 train）")
    p.add_argument("--monitor", choices=["qini", "loss"], default="qini",
                   help="早停监控指标（论文用 QINI 选超参）")
    # 评估
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("xnet", "meta", "dml", "dml2", "cf", "ct", "cfr", "dragon",
                "deepdr", "descn", "flexte", "euen", "eeuen", "m3tn",
                "chaun", "chaun_raips", "efin"):
        p.add_argument(f"--compare-{tag}", action="store_true",
                       help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "efin")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 78)
    print("Lazada Uplift — EFIN (Explicit Feature Interaction-aware Uplift Network)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"arch: rank={args.rank} attn_hidden={args.attn_hidden} "
          f"l2={args.l2_reg} constraint_w={args.constraint_weight} "
          f"stop_grad_y0={args.stop_grad_y0} "
          f"balance_l_c={args.balance_l_c} infer_t={args.infer_t}")
    print(f"train: epochs={args.epochs} bs={args.batch_size} lr={args.lr} "
          f"wd={args.weight_decay} val_frac={args.val_frac} "
          f"patience={args.patience} monitor={args.monitor} | "
          f"n_experiments={args.n_experiments} seed={args.seed}")
    print("[NOTE] 官方 Table 2 仅给超参搜索范围，未公布分数据集最优值；"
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
    print("\n[3/6] Training EFIN (feature-level self-attn + treatment-aware attn) ...")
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

        model = EfinModel(
            n_features=X_tr.shape[1],
            rank=args.rank, attn_hidden=args.attn_hidden,
            l2_reg=args.l2_reg, constraint_weight=args.constraint_weight,
            stop_grad_y0=args.stop_grad_y0, balance_l_c=args.balance_l_c,
            infer_t=args.infer_t,
            lr=args.lr, weight_decay=args.weight_decay,
            batch_size=args.batch_size, n_epochs=args.epochs,
            patience=args.patience if args.val_frac > 0 else 0,
            seed=seed, use_gpu=not args.no_gpu, verbose=True,
            monitor=args.monitor, monitor_fn=monitor_fn,
        )
        model.fit(X_fit, y_fit, t_fit, X_val=X_val, y_val=y_val, t_val=t_val)

        comp = model.predict_components(X_te)
        u = comp["tau"]
        uplift_preds[f"EFIN_e{i_exp}"] = u

        last = model.history_[-1]
        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        corr_t = (float(np.corrcoef(model.tau_train_, t_fit)[0, 1])
                  if np.std(model.tau_train_) > 0 else np.nan)
        rec = dict(
            experiment=i_exp,
            best_epoch=model.best_epoch_,
            n_epochs_run=len(model.history_),
            final_loss=last["loss"],
            final_l_s=last["l_s"],
            final_l_t=last["l_t"],
            final_l_c=last["l_c"],
            final_l_c_ctrl=last["l_c_ctrl"],
            final_l_c_treat=last["l_c_treat"],
            final_l2=last["l2"],
            train_mean_tau=model.mean_tau_train_,
            amplification_vs_rct=amp,
            corr_tau_t_train=corr_t,
            uplift_mean=float(u.mean()),
            uplift_std=float(u.std()),
            alpha_top_mean=float(comp["alpha_top"].mean()),
            alpha_entropy_mean=float(comp["alpha_entropy"].mean()),
            self_attn_mean=float(comp["self_attn_mean"].mean()),
        )
        diag_rows.append(rec)
        print(f"  final loss={rec['final_loss']:.5f} "
              f"(Ls={rec['final_l_s']:.5f}, Lt={rec['final_l_t']:.5f}, "
              f"Lc={rec['final_l_c']:.5f} [c={rec['final_l_c_ctrl']:.4f},"
              f"t={rec['final_l_c_treat']:.4f}], l2={rec['final_l2']:.5f})")
        print(f"  train mean(tau)={model.mean_tau_train_:+.6f} ({amp:+.1f}x RCT) | "
              f"corr(tau,t)={corr_t:+.4f}")
        print(f"  test  tau mean={u.mean():+.6f} std={u.std():.6f} | "
              f"alpha_top={rec['alpha_top_mean']:.4f} "
              f"alpha_entropy={rec['alpha_entropy_mean']:.4f}")

    mean_key = "EFIN"
    uplift_preds[mean_key] = np.mean(
        [uplift_preds[f"EFIN_e{i}"] for i in range(args.n_experiments)], axis=0)
    print(f"\n  [main] {mean_key} = mean tau over {args.n_experiments} experiments")
    pd.DataFrame(diag_rows).set_index("experiment").to_csv(
        os.path.join(out_dir, "efin_diagnostics.csv"))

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
        "efin": os.path.join(SCRIPT_DIR, "output", "efin", "test_uplift_preds.npz"),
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
