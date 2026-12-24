# -*- coding: utf-8 -*-
"""
run_eeuen.py — Lazada Uplift Benchmark: 全新 EEUEN 主流程
================================================================================
论文
----
    Ke et al., "Addressing Exposure Bias in Uplift Modeling for Large-scale
    Online Advertising", ICDM 2021.
    官方实现: https://github.com/aifor/eeuen
        end2end_experiment/eeuen.py  +  helper/models.py::EEUEN

与 benchmark 的统一口径
------------------------
    - 与 DESCN / FlexTENet / EUEN / X-Network / DeepDR 完全相同的 train/test
      (926,669 / 181,669)
    - train median 填补 + z-score，test 只用 train 统计量变换
    - test 为 RCT，只评估不训练
    - 统一 compare_models + bootstrap CI + 四张图 + test_uplift_preds.npz

关于曝光标签 E 的重要说明
----------------------------
    官方 EEUEN 需要 exposure 列（Criteo: exposure，实际曝光率 3.06%）。
    Lazada 数据集只有 data_id / label / is_treat / f0..f82，**没有 exposure 列**。
    本脚本提供两种显式模式：
      --exp-mode treat (默认): e = is_treat，即「收到券视为已曝光」代理，
                               保留 TreatExpNet 的 e_prob 门控与两阶段曝光损失；
                               这是对官方数据条件的适配，不是原始曝光监督。
      --exp-mode none        : 关闭曝光损失与 e_prob 门控 (gate_off=True)，
                               严格退化为 EUEN，用于干净 A/B 对照。

官方 Criteo 默认配置（命令行全部可覆盖）
----------------------------------------
    hc_dim=hu_dim=he_dim=64, is_self=False, l2_reg=0.001, act_type="elu",
    ExpPreFit=1 epoch + EEUENFit=4 epochs, Adam(lr=1e-3), batch_size=512。
    本脚本 Lazada 适配默认: batch_size=5000, epochs=50。

冒烟示例
--------
    python lazada/run/run_eeuen.py --nrows 50000 --allow-smoke \
        --epochs 3 --exp-pretrain-epochs 1 --n-boot 0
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
from models.eeuen import EEUENModel  # noqa: E402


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
    p = argparse.ArgumentParser(description="Lazada EEUEN uplift (Ke et al., ICDM 2021)")
    # 数据与实验
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true", help="允许小规模数据")
    p.add_argument("--n-experiments", type=int, default=1,
                   help="重复实验次数（不同 seed 取均值）")
    p.add_argument("--seed", type=int, default=42)
    # 网络结构（官方 Criteo EEUEN）
    p.add_argument("--hc-dim", type=int, default=64, help="ControlNet 首层宽度（官方 64）")
    p.add_argument("--hu-dim", type=int, default=64, help="UpliftNet 首层宽度（官方 64）")
    p.add_argument("--he-dim", type=int, default=64, help="TreatExpNet 首层宽度（官方 64）")
    p.add_argument("--is-self", action=argparse.BooleanOptionalAction, default=False,
                   help="各网络是否多加一层 h_dim/8（Ali 配置 True；Criteo False）")
    p.add_argument("--l2-reg", type=float, default=0.001,
                   help="官方 EEUEN l2_reg=0.001，作用于除第一层外所有 Linear.weight")
    p.add_argument("--act-type", choices=["elu", "prelu", "relu", "softplus", "tanh"],
                   default="elu", help="官方 Criteo=elu；Ali=prelu")
    p.add_argument("--loss-type", choices=["mse", "bce"], default="mse",
                   help="'mse'=官方 lift_mse_loss(默认); 'bce'=BCEWithLogits 对照")
    # 曝光分支
    p.add_argument("--exp-mode", choices=["treat", "none"], default="treat",
                   help="'treat'=e=is_treat 代理(默认); 'none'=关闭门控与曝光损失(退化 EUEN)")
    p.add_argument("--exp-loss-weight", type=float, default=0.01,
                   help="曝光损失权重（官方 1.0）")
    p.add_argument("--exp-pretrain-epochs", type=int, default=1,
                   help="官方 Step1 ExpPreFit 仅训练 TreatExpNet 的 epoch 数（官方 1）")
    # 优化
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=50, help="官方 Step2 EEUENFit=4")
    # 评估
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("xnet", "meta", "dml", "dml2", "cf", "ct", "cfr", "dragon",
                "deepdr", "descn", "flexte", "euen"):
        p.add_argument(f"--compare-{tag}", action="store_true",
                       help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "eeuen")
    os.makedirs(out_dir, exist_ok=True)
    if args.exp_mode == "none":
        exp_loss_weight = 0.0
        exp_pretrain_epochs = 0
        gate_off = True
    else:
        exp_loss_weight = args.exp_loss_weight
        exp_pretrain_epochs = args.exp_pretrain_epochs
        gate_off = False

    print("=" * 78)
    print("Lazada Uplift — EEUEN (Explicit Uplift Effect Net w/ Exposure, ICDM 2021)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"arch: hc={args.hc_dim} hu={args.hu_dim} he={args.he_dim} "
          f"is_self={args.is_self} act={args.act_type} l2_reg={args.l2_reg}")
    print(f"exp : mode={args.exp_mode} exp_loss_w={exp_loss_weight} "
          f"pretrain_epochs={exp_pretrain_epochs} gate_off={gate_off}")
    print(f"train: epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
          f"loss={args.loss_type} | n_experiments={args.n_experiments} seed={args.seed}")
    if args.exp_mode == "treat":
        print("[NOTE] Lazada 无 exposure 列，使用 e=is_treat 代理；"
              "非官方独立曝光监督，结论需标注该适配差异。")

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
    e_tr = t_tr.copy() if args.exp_mode == "treat" else np.zeros_like(t_tr)
    print(f"Naive ATE on train (BIASED)  = {naive_ate:+.5f} ({naive_ate*100:+.2f} pp)")
    print(f"RCT   ATE on test  (UNBIASED) = {rct_ate:+.5f} ({rct_ate*100:+.2f} pp)")
    print(f"Exposure proxy E on train: mean={e_tr.mean():.5f} "
          f"(treated-only rate={e_tr[t_tr == 1].mean():.5f})")

    # ③ 训练
    print("\n[3/6] Training EEUEN (ExpPreFit + EEUENFit) ...")
    uplift_preds: dict[str, np.ndarray] = {}
    u_tau_preds: dict[str, np.ndarray] = {}
    diag_rows = []
    for i_exp in range(args.n_experiments):
        seed = args.seed + i_exp
        print(f"\n  --- experiment {i_exp}/{args.n_experiments} (seed={seed}) ---")
        model = EEUENModel(
            n_features=X_tr.shape[1],
            hc_dim=args.hc_dim, hu_dim=args.hu_dim, he_dim=args.he_dim,
            is_self=args.is_self, l2_reg=args.l2_reg, act_type=args.act_type,
            loss_type=args.loss_type, exp_loss_weight=exp_loss_weight,
            gate_off=gate_off,
            lr=args.lr, batch_size=args.batch_size, n_epochs=args.epochs,
            exp_pretrain_epochs=exp_pretrain_epochs,
            seed=seed, use_gpu=not args.no_gpu, verbose=True,
        )
        if exp_pretrain_epochs > 0:
            model.fit_exp_pretrain(X_tr, t_tr, e_tr)
        model.fit(X_tr, y_tr, t_tr, e_tr)

        comp = model.predict_components(X_te)
        u = comp["multi_uplift"]
        u_tau_preds[f"EUEN_u_e{i_exp}"] = comp["u_tau"]
        uplift_preds[f"EEUEN_e{i_exp}"] = u

        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        corr_t = (float(np.corrcoef(model.tau_train_, t_tr)[0, 1])
                  if np.std(model.tau_train_) > 0 else np.nan)
        rec = dict(
            experiment=i_exp,
            n_epochs=args.epochs,
            final_loss=model.history_[-1]["loss"],
            final_response=model.history_[-1]["response"],
            final_exposure=model.history_[-1]["exposure"],
            final_l2=model.history_[-1]["l2"],
            train_mean_tau=model.mean_tau_train_,
            amplification_vs_rct=amp,
            corr_tau_t_train=corr_t,
            uplift_mean=float(u.mean()),
            uplift_std=float(u.std()),
            e_prob_mean=float(comp["e_prob"].mean()),
            e_prob_std=float(comp["e_prob"].std()),
            u_tau_mean=float(comp["u_tau"].mean()),
            u_tau_std=float(comp["u_tau"].std()),
        )
        diag_rows.append(rec)
        print(f"  final loss={rec['final_loss']:.5f} "
              f"(resp={rec['final_response']:.5f}, exp={rec['final_exposure']:.5f}, "
              f"l2={rec['final_l2']:.5f})")
        print(f"  train mean(tau)={model.mean_tau_train_:+.6f} ({amp:+.1f}x RCT) | "
              f"corr(tau,t)={corr_t:+.4f}")
        print(f"  test  e_prob mean={rec['e_prob_mean']:.5f} std={rec['e_prob_std']:.5f} | "
              f"u_tau mean={rec['u_tau_mean']:+.6f} std={rec['u_tau_std']:.6f} | "
              f"multi mean={u.mean():+.6f} std={u.std():.6f}")

    mean_key = "EEUEN"
    uplift_preds[mean_key] = np.mean(
        [uplift_preds[f"EEUEN_e{i}"] for i in range(args.n_experiments)], axis=0)
    uplift_preds["EEUEN_u_tau"] = np.mean(
        [u_tau_preds[f"EUEN_u_e{i}"] for i in range(args.n_experiments)], axis=0)
    print(f"\n  [main] {mean_key} = mean(e_prob * u_tau) over {args.n_experiments} experiments")
    pd.DataFrame(diag_rows).set_index("experiment").to_csv(
        os.path.join(out_dir, "eeuen_diagnostics.csv"))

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
