# -*- coding: utf-8 -*-
"""
run_m3tn.py — Lazada Uplift Benchmark: M3TN 主流程
================================================================================
论文
----
    Zexu Sun, Xu Chen. "M3TN: Multi-Gate Mixture-of-Experts Based
    Multi-Valued Treatment Network for Uplift Modeling", ICASSP 2024.
    arXiv:2401.14426

模型（本 benchmark 为二值 treatment，即论文 K=1 特例）
--------------------------------------------------------------------------------
    MMoE 表示 : phi_k(x) = sum_n g_{k,n}(x) f_n(x),  g_k = softmax(W_gk x)
    重参数化  : mu_0 = h_0(phi_0), tau = h_1(phi_1), mu_1 = mu_0 + tau
    损失      : E[(1-T)(mu_0-y)^2 + T(sg(mu_0)+tau-y)^2] + lambda*||Theta||_2^2
                （Lazada 默认 sg 截断 mu_0 的 treated 梯度，--no-stop-grad-mu0 回退论文原始口径）
    推理分数  : tau(x) = h_1(phi_1(x))（显式 uplift，不做 sigmoid/clip）

超参说明
--------
    原论文未公开具体网络宽度/学习率/正则系数（仅说明用 Optuna 搜索），且无官方
    开源代码。本脚本默认参考社区复现版 (SZU-AdvTech-2024) 的搜索空间选取，
    全部可由命令行覆盖；act=relu / 线性+softmax gate / 显式 tau 严格对齐论文。

与 benchmark 的统一口径
------------------------
    - 与 DESCN / FlexTENet / EUEN / EEUEN / X-Network / DeepDR 完全相同 train/test
      (926,669 / 181,669)
    - train median 填补 + z-score，test 只用 train 统计量变换
    - test 为 RCT，只评估不训练
    - 统一 compare_models + bootstrap CI + 四张图 + test_uplift_preds.npz

冒烟示例
--------
    python lazada/run/run_m3tn.py --nrows 50000 --allow-smoke \
        --epochs 3 --n-boot 0
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(SCRIPT_DIR, "..")))

from data.data_loader import load_both, group_response_stats, describe_device  # noqa: E402
from metrics.uplift_metrics import (  # noqa: E402
    compare_models, qini_coef, bootstrap_ci, plot_curves,
    plot_gain_by_percentile, plot_actual_vs_predicted_by_percentile,
)
from models.m3tn import M3TNModel  # noqa: E402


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


def parse_args():
    p = argparse.ArgumentParser(
        description="Lazada M3TN uplift (Sun & Chen, ICASSP 2024)")
    # 数据与实验
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true", help="允许小规模数据")
    p.add_argument("--n-experiments", type=int, default=1,
                   help="重复实验次数（不同 seed 取均值）")
    p.add_argument("--seed", type=int, default=42)
    # MMoE 结构
    p.add_argument("--n-experts", type=int, default=4,
                   help="专家数 N（论文 §4.5 敏感性分析超参；复现搜索空间 3..8）")
    p.add_argument("--expert-hidden", type=int, default=64,
                   help="专家 MLP 隐藏层宽度（复现搜索空间 32/64/128）")
    p.add_argument("--expert-out", type=int, default=64,
                   help="专家输出 / 各头输入维度（复现搜索空间 32/64/128）")
    p.add_argument("--head-dims", type=str, default="64,32",
                   help="h_0 / h_1 预测头隐藏维度，逗号分隔；空串表示线性头")
    p.add_argument("--gate-hidden", type=int, default=16,
                   help="门控隐藏层宽度，0=论文标准线性+softmax，>0=非线性消融")
    p.add_argument("--l2-reg", type=float, default=1e-4,
                   help="论文 lambda*||Theta||_2^2 系数（复现搜索 1e-5..1e-1）")
    p.add_argument("--loss-type", choices=["mse", "bce", "huber"], default="huber",
                   help="'mse'=论文官方; 'bce'=BCEWithLogits 对照; 'huber'=Huber 抗离群对照")
    p.add_argument("--huber-delta", type=float, default=2.0,
                   help="Huber 损失 delta（仅 loss=huber 生效，默认 0.5，与 DeepDR 有效配置一致）")
    p.add_argument("--stop-grad-mu0", action=argparse.BooleanOptionalAction, default=True,
                   help="treated 分支对 mu_0 做 stop_gradient（Lazada 默认开启以防 mu_0 吸收 T 效应；"
                        "--no-stop-grad-mu0 回退论文原始口径）")
    # 优化
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=10)
    # 评估
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("xnet", "meta", "dml", "dml2", "cf", "ct", "cfr", "dragon",
                "deepdr", "descn", "flexte", "euen", "eeuen"):
        p.add_argument(f"--compare-{tag}", action="store_true",
                       help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "m3tn")
    os.makedirs(out_dir, exist_ok=True)
    head_dims = ([int(v) for v in args.head_dims.split(",") if v.strip()]
                 if args.head_dims.strip() else [])

    print("=" * 78)
    print("Lazada Uplift — M3TN (Multi-gate MoE Multi-valued Treatment Net, ICASSP 2024)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"arch: N_experts={args.n_experts} expert={args.expert_hidden}->{args.expert_out} "
          f"head={head_dims or 'linear'} gate_hidden={args.gate_hidden} "
          f"l2_reg={args.l2_reg} act=relu")
    loss_tag = (f"huber(d={args.huber_delta:g})" if args.loss_type == "huber"
                else args.loss_type)
    print(f"train: epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
          f"loss={loss_tag} stop_grad_mu0={args.stop_grad_mu0} | "
          f"n_experiments={args.n_experiments} seed={args.seed}")
    print("[NOTE] 原论文未公开具体超参且无官方代码；结构严格按论文 Eq.(3)-(7)，"
          "默认超参参考社区复现版搜索空间。")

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
    print("\n[3/6] Training M3TN (MMoE + explicit uplift reparameterization) ...")
    uplift_preds: dict[str, np.ndarray] = {}
    diag_rows = []
    for i_exp in range(args.n_experiments):
        seed = args.seed + i_exp
        print(f"\n  --- experiment {i_exp}/{args.n_experiments} (seed={seed}) ---")
        model = M3TNModel(
            n_features=X_tr.shape[1], n_treatments=1,
            n_experts=args.n_experts, expert_hidden=args.expert_hidden,
            expert_out=args.expert_out, head_hidden=head_dims,
            gate_hidden=args.gate_hidden, l2_reg=args.l2_reg,
            loss_type=args.loss_type, huber_delta=args.huber_delta,
            stop_grad_mu0=args.stop_grad_mu0,
            lr=args.lr, batch_size=args.batch_size, n_epochs=args.epochs,
            seed=seed, use_gpu=not args.no_gpu, verbose=True,
        )
        model.fit(X_tr, y_tr, t_tr)

        comp = model.predict_components(X_te)
        u = comp["tau"]
        uplift_preds[f"M3TN_e{i_exp}"] = u

        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        corr_t = (float(np.corrcoef(model.tau_train_, t_tr)[0, 1])
                  if np.std(model.tau_train_) > 0 else np.nan)
        gate_c = comp["gate_ctrl"].mean(axis=0)
        gate_t = comp["gate_treat"].mean(axis=0)
        rec = dict(
            experiment=i_exp,
            n_epochs=args.epochs,
            final_loss=model.history_[-1]["loss"],
            final_response=model.history_[-1]["response"],
            final_l2=model.history_[-1]["l2"],
            train_mean_tau=model.mean_tau_train_,
            amplification_vs_rct=amp,
            corr_tau_t_train=corr_t,
            uplift_mean=float(u.mean()),
            uplift_std=float(u.std()),
            gate_ctrl_max=float(gate_c.max()),
            gate_treat_max=float(gate_t.max()),
        )
        diag_rows.append(rec)
        print(f"  final loss={rec['final_loss']:.5f} "
              f"(resp={rec['final_response']:.5f}, l2={rec['final_l2']:.5f})")
        print(f"  train mean(tau)={model.mean_tau_train_:+.6f} ({amp:+.1f}x RCT) | "
              f"corr(tau,t)={corr_t:+.4f}")
        print(f"  test  tau mean={u.mean():+.6f} std={u.std():.6f} | "
              f"gate_ctrl max={rec['gate_ctrl_max']:.3f} "
              f"gate_treat max={rec['gate_treat_max']:.3f}")

    mean_key = "M3TN"
    uplift_preds[mean_key] = np.mean(
        [uplift_preds[f"M3TN_e{i}"] for i in range(args.n_experiments)], axis=0)
    print(f"\n  [main] {mean_key} = mean tau over {args.n_experiments} experiments")
    pd.DataFrame(diag_rows).set_index("experiment").to_csv(
        os.path.join(out_dir, "m3tn_diagnostics.csv"))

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
