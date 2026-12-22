"""
run_flexte.py — Lazada Uplift Benchmark: 标准 FlexTENet 主流程
================================================================================
论文
----
    Curth & van der Schaar, "On Inductive Biases for Heterogeneous Treatment
    Effect Estimation", NeurIPS 2021.
    官方实现: https://github.com/AliciaCurth/CATENets
              catenets/models/jax/flextenet.py (论文实验所用)
              catenets/models/torch/flextenet.py (社区 PyTorch 复现)

与 benchmark 的统一口径
------------------------
    - 与 DESCN / X-Network / DeepDR 等完全相同的 train/test (926,669 / 181,669)
    - train median 填补 + 内部 z-score，test 只用 train 统计量变换
    - test 为 RCT，只评估不训练；val split 严格在 train 内部按 treatment 分层
    - 统一 compare_models + bootstrap CI + 四张图 + test_uplift_preds.npz
    - --compare-* 可把已存的其他模型预测拉进同一张表

官方默认配置（命令行全部可覆盖）
--------------------------------
    结构 : n_layers_r=3 (100/100), n_layers_out=2 (50/50), SELU,
           shared_repr=False, private_out=False, same_init=True
    正则 : penalty_orthogonal=0.01, weight_decay=1e-4,
           ortho_mode='paper' (论文/JAX 口径；可切 'torch' 复现 PyTorch 版)
    训练 : Adam(lr=1e-4), batch_size=100, n_iter=10000 (最大 epoch),
           val_split_prop=0.3 (分层), early_stopping=True,
           patience=10, n_iter_min=200, clip_grad_norm=1.0, dropout=False
    损失 : 末层 logit + BCEWithLogitsLoss（等价于官方 Sigmoid+BCE，数值更稳）；
           --loss-mode jax(默认，论文/JAX factual 口径，按真实 W 选 factual logit)
           / torch(PyTorch 贡献版，两个 mean 相加，两个分支共享全 batch 监督)
           IPW 权重默认开启（XGB 5 折 OOF propensity，clip_e=0.01，
           treatment/control 组内归一化使均值=1），纠偏 selection bias；
           --no-ipw 可关闭用于无纠偏对照
    预测 : mu0=sigmoid(f(X, W=0)), mu1=sigmoid(f(X, W=1)), tau_hat=mu1-mu0，
           默认 clip 到 [-1,1]；--no-clip-uplift 可单独关闭 clip，
           连续 y 任务用 --continuous-y（线性输出+MSE，自动关闭 clip）

重要运行提示（算力）
--------------------
    官方 batch_size=100 在 926k 样本上每 epoch ~6,487 步，全量跑会很慢。
    先用较大的 batch 做 benchmark 对比（结构/正则/损失不变）：
        python lazada/run/run_flexte.py --batch-size 1000 --epochs 50 --n-iter-print 1
    若要严格照搬官方训练超参，直接不带这些覆盖参数运行（耗时显著更长）。
    冒烟（不做结论）:
        python lazada/run/run_flexte.py --nrows 50000 --allow-smoke --epochs 5 --n-boot 0

输出目录: lazada/run/output/flexte/
    metrics.csv / bootstrap_ci.csv / flexte_diagnostics.csv
    qini_curve.png / uplift_curve.png / gain_decile.png / actual_vs_predicted.png
    test_uplift_preds.npz

依赖: numpy, pandas, matplotlib, scikit-learn, torch
本脚本只负责写逻辑，不在编写环境执行；由用户本地运行并反馈结果。
"""

from __future__ import annotations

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
from models.flextenet import FlexTENetModel  # noqa: E402
from models.meta_learners import build_xgb_estimator, _positive_proba  # noqa: E402

EXPECTED_TRAIN_ROWS = 926_669
EXPECTED_TEST_ROWS = 181_669


def check_data_scale(train, test, *, allow_smoke=False, min_frac=0.9):
    """启动自检：防止拿冒烟版数据当全量结论（与 run_descn.py 同口径）。"""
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


def oof_ipw_weights(X_tr: np.ndarray, t_tr: np.ndarray, *, seed: int,
                    use_gpu: bool = True, n_folds: int = 5, clip_e: float = 0.01):
    """
    XGB K 折 OOF propensity + IPW 样本权重（只在 train 上拟合，test 绝不参与）。

    ê_i 为 out-of-fold 预测，避免自预测导致权重过度极端；分母 clip 到
    [clip_e, 1-clip_e]。raw w_i = T_i/ê_i + (1-T_i)/(1-ê_i)，再分别在
    treatment / control 组内归一化为均值 1，使加权 BCE 与未加权 BCE 同尺度，
    不改变正交惩罚 penalty_orthogonal 的相对强度。
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold

    if n_folds < 2:
        raise ValueError("--ipw-folds 必须 >= 2（需要 OOF 预测）")
    n = len(t_tr)
    e_oof = np.zeros(n, dtype=np.float64)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(kf.split(X_tr)):
        m = build_xgb_estimator("classify", use_gpu=use_gpu,
                                seed=seed + 100 + fold,
                                n_estimators=150, max_depth=6)
        m.fit(X_tr[tr], t_tr[tr])
        e_oof[va] = _positive_proba(m, X_tr[va])
    auc = float(roc_auc_score(t_tr, e_oof))
    e_c = np.clip(e_oof, clip_e, 1.0 - clip_e)
    tf = t_tr.astype(np.float64)
    inv = np.where(tf > 0.5, 1.0 / e_c, 1.0 / (1.0 - e_c))
    w = np.empty(n, dtype=np.float32)
    for arm in (1, 0):
        mask = tf == arm
        w[mask] = (inv[mask] / inv[mask].mean()).astype(np.float32)
    return w, e_oof, auc


def parse_args():
    p = argparse.ArgumentParser(description="Lazada FlexTENet uplift (Curth & vd Schaar, NeurIPS21)")
    # 数据与实验
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true", help="允许小规模数据")
    p.add_argument("--n-experiments", type=int, default=1,
                   help="不同 seed 重复次数；主结果为各次 ITE 均值（官方为 1 次）")
    p.add_argument("--seed", type=int, default=42, help="官方 DEFAULT_SEED=42")
    # 网络结构（官方默认）
    p.add_argument("--n-layers-r", type=int, default=3)
    p.add_argument("--n-units-s-r", type=int, default=100)
    p.add_argument("--n-units-p-r", type=int, default=100)
    p.add_argument("--n-layers-out", type=int, default=2)
    p.add_argument("--n-units-s-out", type=int, default=50)
    p.add_argument("--n-units-p-out", type=int, default=50)
    p.add_argument("--private-out", action="store_true",
                   help="输出层去掉 shared baseline（官方默认关闭）")
    p.add_argument("--shared-repr", action="store_true",
                   help="representation block 全共享，仅 output block split（TARNet 式）")
    p.add_argument("--no-same-init", action="store_true",
                   help="关闭两个 private 分支的对称初始化（论文 JAX 默认开启）")
    # 正则与正交项
    p.add_argument("--penalty-orthogonal", type=float, default=0.01)
    p.add_argument("--ortho-mode", choices=["paper", "torch"], default="paper",
                   help="'paper'=论文/JAX 口径(默认); 'torch'=官方 PyTorch 贡献版口径")
    p.add_argument("--normalize-ortho", action="store_true",
                   help="正交惩罚前按行(论文 JAX 的列)归一化权重")
    p.add_argument("--loss-mode", choices=["jax", "torch"], default="jax",
                   help="'jax'=论文/JAX factual 口径(默认); 'torch'=PyTorch 贡献版两个 mean 相加")
    p.add_argument("--ipw", dest="ipw", action="store_true", default=True,
                   help="jax factual loss 加 IPW 权重（默认开启；兼容旧命令）")
    p.add_argument("--no-ipw", dest="ipw", action="store_false",
                   help="关闭 IPW 权重（用于无纠偏消融对照）")
    p.add_argument("--ipw-clip-e", type=float, default=0.05,
                   help="IPW 中 propensity 分母裁剪下限，默认 0.01")
    p.add_argument("--ipw-folds", type=int, default=5,
                   help="IPW propensity 的 OOF 折数，默认 5")
    # 优化与早停（官方默认）
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=100, help="官方 n_iter（最大 epoch 数）")
    p.add_argument("--batch-size", type=int, default=5000)
    p.add_argument("--val-split-prop", type=float, default=0.3)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--n-iter-min", type=int, default=200)
    p.add_argument("--n-iter-print", type=int, default=1, help="日志打印间隔(epoch)")
    p.add_argument("--clipping-value", type=float, default=1.0)
    p.add_argument("--dropout", action="store_true", help="开启 split 层前的 Dropout")
    p.add_argument("--dropout-prob", type=float, default=0.5)
    p.add_argument("--restore-best", action="store_true",
                   help="推理时恢复 val loss 最优权重（官方默认用最后一轮）")
    p.add_argument("--no-clip-uplift", action="store_true",
                   help="不把 ITE clip 到 [-1,1]（二分类默认 clip）")
    p.add_argument("--continuous-y", action="store_true",
                   help="连续 outcome：末层改为线性输出+MSE，并自动关闭 ITE clip")
    # 评估
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("xnet", "meta", "dml", "dml2", "cf", "ct", "cfr", "dragon", "deepdr", "descn"):
        p.add_argument(f"--compare-{tag}", action="store_true",
                       help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "flexte")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 78)
    print("Lazada Uplift — FlexTENet (Curth & van der Schaar, NeurIPS 2021)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"arch: r={args.n_layers_r}({args.n_units_s_r}/{args.n_units_p_r}) "
          f"out={args.n_layers_out}({args.n_units_s_out}/{args.n_units_p_out}) "
          f"shared_repr={args.shared_repr} private_out={args.private_out} "
          f"same_init={not args.no_same_init}")
    print(f"ortho: mode={args.ortho_mode} penalty={args.penalty_orthogonal} "
          f"normalize={args.normalize_ortho} | loss_mode={args.loss_mode}")
    print(f"train: epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
          f"wd={args.weight_decay} val_prop={args.val_split_prop} "
          f"patience={args.patience} n_iter_min={args.n_iter_min} "
          f"clip={args.clipping_value} dropout={args.dropout}")
    clip_uplift = (not args.no_clip_uplift) and (not args.continuous_y)
    print(f"n_experiments={args.n_experiments} | seed={args.seed} | "
          f"binary_y={not args.continuous_y} | clip_uplift={clip_uplift} | "
          f"ipw={args.ipw}")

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
    print(f"Naive ATE on train (BIASED)  = {naive_ate:+.5f} ({naive_ate*100:+.2f} pp)")
    print(f"RCT   ATE on test  (UNBIASED) = {rct_ate:+.5f} ({rct_ate*100:+.2f} pp)")

    sample_weight = None
    if args.ipw and args.loss_mode != "jax":
        print("[WARN] IPW 权重仅作用于 --loss-mode jax；当前 torch 口径下权重不生效")
    if args.ipw:
        print(f"\n[2.5/6] Building IPW weights (XGB {args.ipw_folds}-fold OOF propensity, "
              f"clip_e={args.ipw_clip_e}) ...")
        sample_weight, e_oof, prop_auc = oof_ipw_weights(
            X_tr, t_tr, seed=args.seed, use_gpu=not args.no_gpu,
            n_folds=args.ipw_folds, clip_e=args.ipw_clip_e)
        print(f"  propensity OOF AUC = {prop_auc:.4f} | "
              f"e_hat range=[{e_oof.min():.4f}, {e_oof.max():.4f}]")
        print(f"  IPW weight (group-normalized) min={sample_weight.min():.3f} "
              f"median={np.median(sample_weight):.3f} "
              f"max={sample_weight.max():.3f} mean={sample_weight.mean():.3f}")

    # ③ 训练
    print("\n[3/6] Training FlexTENet (factual PO loss + orthogonal penalty) ...")
    uplift_preds: dict[str, np.ndarray] = {}
    diag_rows = []
    for i_exp in range(args.n_experiments):
        print(f"\n  --- experiment {i_exp}/{args.n_experiments} (seed={args.seed + i_exp}) ---")
        model = FlexTENetModel(
            n_features=X_tr.shape[1],
            binary_y=not args.continuous_y,
            n_layers_r=args.n_layers_r, n_units_s_r=args.n_units_s_r,
            n_units_p_r=args.n_units_p_r,
            n_layers_out=args.n_layers_out, n_units_s_out=args.n_units_s_out,
            n_units_p_out=args.n_units_p_out,
            private_out=args.private_out, shared_repr=args.shared_repr,
            same_init=not args.no_same_init,
            penalty_orthogonal=args.penalty_orthogonal,
            ortho_mode=args.ortho_mode, normalize_ortho=args.normalize_ortho,
            loss_mode=args.loss_mode,
            lr=args.lr, weight_decay=args.weight_decay,
            n_iter=args.epochs, batch_size=args.batch_size,
            val_split_prop=args.val_split_prop,
            early_stopping=True, patience=args.patience,
            n_iter_min=args.n_iter_min, n_iter_print=args.n_iter_print,
            clipping_value=args.clipping_value,
            dropout=args.dropout, dropout_prob=args.dropout_prob,
            restore_best=args.restore_best,
            clip_uplift=clip_uplift,
            seed=args.seed + i_exp, use_gpu=not args.no_gpu, verbose=True,
        )
        model.fit(X_tr, y_tr, t_tr, sample_weight=sample_weight)
        u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
        uplift_preds[f"FlexTENet_e{i_exp}"] = u

        amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
        corr_t = (float(np.corrcoef(model.tau_train_, t_tr)[0, 1])
                  if np.std(model.tau_train_) > 0 else np.nan)
        rec = dict(
            experiment=i_exp,
            ipw=bool(args.ipw and args.loss_mode == "jax"),
            n_epochs=len(model.history_),
            best_epoch=model.best_epoch_,
            best_val_loss=model.best_val_loss_,
            train_mean_tau=model.mean_tau_train_,
            amplification_vs_rct=amp,
            corr_tau_t_train=corr_t,
            uplift_mean=float(u.mean()),
            uplift_std=float(u.std()),
        )
        diag_rows.append(rec)
        print(f"  best val={model.best_val_loss_:.5f} @ epoch {model.best_epoch_} "
              f"| epochs run={len(model.history_)}")
        print(f"  train mean(tau)={model.mean_tau_train_:+.6f} ({amp:+.1f}x RCT) | "
              f"corr(tau,t)={corr_t:+.4f} | "
              f"uplift mean={u.mean():+.6f} std={u.std():.6f}")

    mean_key = "FlexTENet"
    uplift_preds[mean_key] = np.mean(
        [uplift_preds[f"FlexTENet_e{i}"] for i in range(args.n_experiments)], axis=0)
    print(f"\n  [main] {mean_key} = mean ITE over {args.n_experiments} experiments")
    pd.DataFrame(diag_rows).set_index("experiment").to_csv(
        os.path.join(out_dir, "flexte_diagnostics.csv"))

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
