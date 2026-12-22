# -*- coding: utf-8 -*-
"""
run_euen.py — Lazada Uplift Benchmark: 标准 EUEN 主流程
================================================================================
论文
----
    Ke et al., "Addressing Exposure Bias in Uplift Modeling for Large-scale
    Online Advertising", ICDM 2021.
    官方实现: https://github.com/aifor/eeuen
        end2end_experiment/euen.py  +  helper/models.py::EUEN
        end2end_experiment/config/train_config.json

与 benchmark 的统一口径
------------------------
    - 与 DESCN / FlexTENet / X-Network / DeepDR 等完全相同的 train/test
      (926,669 / 181,669)
    - train median 填补 + z-score，test 只用 train 统计量变换
    - test 为 RCT，只评估不训练；不额外加 IPW/MMD 等纠偏（保持标准官方写法）
    - 统一 compare_models + bootstrap CI + 四张图 + test_uplift_preds.npz
    - --compare-* 可把已存的其他模型预测拉进同一张表（含 flexte）

官方默认配置（CRITEO-UPLIFT1, 命令行全部可覆盖）
------------------------------------------------
    hc_dim=64, hu_dim=64, is_self=False, l2_reg=0.01, act_type="elu",
    ControlNet: 64->32->16->1(c_logit)
    UpliftNet : 64->32->16->1(u_tau)
    loss: mean[((1-T)*c_logit + T*(sg[c_logit]+u_tau) - y)^2] + l2_reg*sum(W^2)
    Adam(lr=1e-3), batch_size=512, epochs=4, 无 BN / Dropout / 早停；
    推理分数 = u_tau（logit 空间显式 uplift，不做 sigmoid / clip）。
    本脚本实际默认 (Lazada 适配): is_self=True, l2_reg=0.001,
    batch_size=5000, epochs=100（详见 parse_args，均可用命令行覆盖）。

算力提示
--------
    官方 batch=512 在 Lazada 926k 上每 epoch ~1,810 步（模型很小，GPU 约几秒~十几秒）。
    官方 4 epoch 对应 ~7,240 步，远少于 Criteo 的 4*13.9M/512≈108k 步；
    若欠收敛，建议先试 --epochs 20 或 --epochs 50，不必改结构。

冒烟示例
--------
    python lazada/run/run_euen.py --nrows 50000 --allow-smoke --epochs 2 --n-boot 0
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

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
from models.euen import EuenModel  # noqa: E402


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
    p = argparse.ArgumentParser(description="Lazada EUEN uplift (Ke et al., ICDM 2021)")
    # 数据与实验
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true", help="允许小规模数据")
    p.add_argument("--n-experiments", type=int, default=1,
                   help="不同 seed 重复次数；主结果为各次 ITE 均值（官方为 1 次）")
    p.add_argument("--seed", type=int, default=42)
    # 网络结构（官方 Criteo 默认）
    p.add_argument("--hc-dim", type=int, default=64, help="ControlNet 首层宽度（官方 64）")
    p.add_argument("--hu-dim", type=int, default=64, help="UpliftNet 首层宽度（官方 64）")
    p.add_argument("--is-self", action=argparse.BooleanOptionalAction, default=False,
                   help="两个网络各多加一层 h_dim/8（Ali 配置默认 True；--no-is-self 关掉回 Criteo 3 层）")
    p.add_argument("--l2-reg", type=float, default=0.001,
                   help="官方 l2_reg=0.01，作用于除第一层外所有 Linear.weight 的 sum(W^2)")
    p.add_argument("--act-type", choices=["elu", "prelu", "relu", "softplus", "tanh"],
                   default="elu", help="官方 Criteo=elu；Ali=prelu")
    p.add_argument("--loss-type", choices=["mse", "bce"], default="mse",
                   help="'mse'=官方 lift_mse_loss(默认); 'bce'=BCEWithLogits 对照")
    # 优化（官方默认）
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=100, help="官方 Criteo epochs=4")
    # 评估
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("xnet", "meta", "dml", "dml2", "cf", "ct", "cfr", "dragon",
                "deepdr", "descn", "flexte"):
        p.add_argument(f"--compare-{tag}", action="store_true",
                       help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "euen")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 78)
    print("Lazada Uplift — EUEN (Explicit Uplift Effect Network, ICDM 2021)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"arch: hc_dim={args.hc_dim} hu_dim={args.hu_dim} is_self={args.is_self} "
          f"act={args.act_type} l2_reg={args.l2_reg}")
    print(f"train: epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
          f"loss={args.loss_type} | n_experiments={args.n_experiments} seed={args.seed}")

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
    print("\n[2/6] Preprocessing (train median imputation + z-score) ...")
    X_tr, X_te = zscore(*median_impute(train.X, test.X))
    y_tr, t_tr = train.y, train.t
    print(f"Naive ATE on train (BIASED)  = {naive_ate:+.5f} ({naive_ate*100:+.2f} pp)")
    print(f"RCT   ATE on test  (UNBIASED) = {rct_ate:+.5f} ({rct_ate*100:+.2f} pp)")

    # ③ 训练
    print("\n[3/6] Training EUEN (ControlNet + UpliftNet, stop_gradient on c_logit) ...")
    uplift_preds: dict[str, np.ndarray] = {}
    diag_rows = []
    for i_exp in range(args.n_experiments):
        print(f"\n  --- experiment {i_exp}/{args.n_experiments} (seed={args.seed + i_exp}) ---")
        model = EuenModel(
            n_features=X_tr.shape[1],
            hc_dim=args.hc_dim, hu_dim=args.hu_dim, is_self=args.is_self,
            l2_reg=args.l2_reg, act_type=args.act_type, loss_type=args.loss_type,
            lr=args.lr, batch_size=args.batch_size, n_epochs=args.epochs,
            seed=args.seed + i_exp, use_gpu=not args.no_gpu, verbose=True,
        )
        model.fit(X_tr, y_tr, t_tr)
        u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
        uplift_preds[f"EUEN_e{i_exp}"] = u

        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        corr_t = (float(np.corrcoef(model.tau_train_, t_tr)[0, 1])
                  if np.std(model.tau_train_) > 0 else np.nan)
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
        )
        diag_rows.append(rec)
        print(f"  final loss={rec['final_loss']:.5f} (resp={rec['final_response']:.5f}, "
              f"l2={rec['final_l2']:.5f})")
        print(f"  train mean(tau)={model.mean_tau_train_:+.6f} ({amp:+.1f}x RCT) | "
              f"corr(tau,t)={corr_t:+.4f} | "
              f"uplift mean={u.mean():+.6f} std={u.std():.6f}")

    mean_key = "EUEN"
    uplift_preds[mean_key] = np.mean(
        [uplift_preds[f"EUEN_e{i}"] for i in range(args.n_experiments)], axis=0)
    print(f"\n  [main] {mean_key} = mean uplift score over {args.n_experiments} experiments")
    pd.DataFrame(diag_rows).set_index("experiment").to_csv(
        os.path.join(out_dir, "euen_diagnostics.csv"))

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
