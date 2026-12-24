"""
run_xnet.py — X-Network 主流程 (DESCN Sec 3.3; Zhong et al., KDD 2022)
================================================================================
目标
----
跑 X-Network（共享表示 + μ1/μ0/PTE 三 head + logit 交叉响应损失），验证它
能否借"一组样本帮另一组学反事实"的机制，缓解 Lazada 干预组仅 22% 的
样本不平衡，从而超过 TARNet(0.0026) / CFRNet(0.0178) 这些双 head 模型。

本脚本回答
----------
1. X-Network 的 Qini 能否逼近 DR 系（XGB-DR 0.0268 / DeepDR 0.026）？
2. PTE 均值 τ' 是否学到非零的隐藏效应？（太久接近 0 = 交叉项没起作用）
3. τ̂ 是否退化成"逆倾向排序"（corr(τ̂,1−2ê) 接近 +1 = CT 陷阱）。

数据前提（重要）
----------------
脚本启动自检数据规模：train 需≈926669 行 / test≈181669 行（全量）。若 dataset/
下的 full_*.csv 被冒烟版覆盖（如 4567/4450 行），默认直接报错终止——因为在
小规模下 bootstrap std≈0.027（全量≈0.009）、RCT ATE 会翻负，Qini/CI 全是噪声。
恢复全量 CSV（455MB / 94MB）到 lazada/dataset/ 后再跑。确需冒烟才加 --allow-smoke。

运行（从仓库根目录）:
    python lazada/run/run_xnet.py --compare-dml2 --compare-deepdr        # 全量对照(默认严格校验)
    python lazada/run/run_xnet.py --cross-weight 0                       # 消融: 纯TARNet
    python lazada/run/run_xnet.py --cross-weight 2.0                     # 消融: 加倍交叉项
    python lazada/run/run_xnet.py --nrows 50000 --allow-smoke -n-boot 0   # 冒烟(显式)

输出目录: lazada/run/output/xnet/
    metrics.csv / bootstrap_ci.csv / xnet_diagnostics.csv
    qini_curve.png / uplift_curve.png / gain_decile.png / actual_vs_predicted.png
    test_uplift_preds.npz

依赖: numpy, pandas, matplotlib, scikit-learn, xgboost, torch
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
from models.meta_learners import build_xgb_estimator, _positive_proba  # noqa: E402
from models.xnet import XNET_MODELS, build_xnetwork  # noqa: E402


# 全量数据的权威规模（来源: LAZADA_voucher_README.md）
# 全量 CSV: full_trainset.csv≈455MB/926669 行, full_testset.csv≈94MB/181669 行
EXPECTED_TRAIN_ROWS = 926_669
EXPECTED_TEST_ROWS = 181_669


def check_data_scale(train, test, *, allow_smoke=False, min_frac=0.9):
    """
    启动自检：确认加载的是全量数据而非冒烟版。

    背景：dataset/full_*.csv 曾被 2.3MB 的冒烟版（4567/4450 行）覆盖，
    在这种规模下 bootstrap std≈0.027（全量≈0.009），RCT ATE 甚至翻负，
    任何 Qini/CI 都是噪声，不能用于模型对比。此检查让脚本在开跑前就暴露问题。

    低于 min_frac（默认 90%）阈值时：
        allow_smoke=False -> 抛错终止（默认，防止误跑）
        allow_smoke=True  -> 仅打印醒目警告，继续跑（显式冒烟时用）
    """
    n_tr, n_te = len(train.y), len(test.y)
    ok_tr = n_tr >= EXPECTED_TRAIN_ROWS * min_frac
    ok_te = n_te >= EXPECTED_TEST_ROWS * min_frac
    ok = bool(ok_tr and ok_te)
    flag = "OK" if ok else "SMOKE/SHORT — NOT FULL DATA"
    print(f"[data-scale] train={n_tr} (expect ~{EXPECTED_TRAIN_ROWS}), "
          f"test={n_te} (expect ~{EXPECTED_TEST_ROWS}) -> {flag}")
    if not ok:
        msg = (
            f"\n检测到数据文件不是全量版：train={n_tr} / test={n_te}，"
            f"而全量应为 {EXPECTED_TRAIN_ROWS} / {EXPECTED_TEST_ROWS}。\n"
            f"  → 当前 full_trainset.csv / full_testset.csv 约 2.3MB（冒烟版），"
            f"全量应为 455MB / 94MB。\n"
            f"  → 在此规模下跑出的 Qini / bootstrap CI 全是噪声，不可用于模型对比。\n"
            f"  → 请恢复全量 CSV 到 lazada/dataset/ 后重跑；"
            f"若确实只想冒烟，显式传 --allow-smoke。"
        )
        if allow_smoke:
            print("[WARN]" + msg)
        else:
            raise RuntimeError(msg)
    return ok


def median_impute(train_X: pd.DataFrame, test_X: pd.DataFrame):
    med = train_X.median(axis=0).fillna(0.0)
    return (train_X.fillna(med).to_numpy(dtype=np.float32),
            test_X.fillna(med).to_numpy(dtype=np.float32),
            med.to_numpy(dtype=np.float32))


def diagnostic_propensity(X_fit, t_fit, *, seed, use_gpu=True, n_estimators=150):
    """
    倾向得分诊断（仅诊断，不参与 X-Network 训练）：**只在 train 上 fit 一次**，
    不做 k-fold。返回的模型可被复用于 predict train 与 test。
    关键：绝不使用 test 的标签 t_te 拟合模型——test 是评估集，用它 fit 会造成
    标签泄露，且 RCT 的 t 与 X 无关，fit 出的 ê 会退化成常数、诊断失真。
    """
    m = build_xgb_estimator("classify", use_gpu=use_gpu, seed=seed,
                            n_estimators=n_estimators, max_depth=6)
    m.fit(X_fit, t_fit)
    return m


def parse_args():
    p = argparse.ArgumentParser(description="Lazada X-Network uplift (DESCN)")
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--allow-smoke", action="store_true",
                   help="允许在小规模(冒烟)数据上跑；默认会因数据非全量而报错终止")
    p.add_argument("--max-train-rows", type=int, default=None, help="train 随机抽样到该行数")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--representation-dim", type=int, default=200)
    p.add_argument("--head-dim", type=int, default=200)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-zero-init-pte", action="store_true",
                   help="关闭 PTE head zero-init（默认开启；关闭用于消融）")
    p.add_argument("--cross-weight", type=float, default=1.0,
                   help="交叉响应项(cross_ctrl+cross_treat)权重，默认1.0(论文等权); 0=纯TARNet")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("meta", "dml", "dml2", "cf", "ct", "cfr", "dragon", "deepdr"):
        p.add_argument(f"--compare-{tag}", action="store_true",
                       help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "xnet")
    os.makedirs(out_dir, exist_ok=True)
    use_gpu = not args.no_gpu
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("Lazada Uplift — X-Network (DESCN Sec 3.3, cross-response)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"epochs={args.epochs} | batch={args.batch_size} | "
          f"repr_dim={args.representation_dim} | "
          f"zero_init_pte={not args.no_zero_init_pte} | "
          f"cross_weight={args.cross_weight} | gpu={use_gpu}")

    # ① 加载
    print("\n[1/6] Loading data ...")
    train, test = load_both(nrows=args.nrows)
    print(f"train: X={train.X.shape}, y={train.y.shape}, t={train.t.shape}")
    print(f"test : X={test.X.shape}, y={test.y.shape}, t={test.t.shape}")
    # 数据规模自检：显式 --nrows 或 --allow-smoke 时降级为警告，否则非全量直接终止
    _smoke_intent = (args.nrows is not None) or args.allow_smoke
    check_data_scale(train, test, allow_smoke=_smoke_intent)
    print("\nTRAIN group stats (biased by production policy):")
    print(group_response_stats(train).round(5).to_string())
    print("\nTEST group stats (randomized RCT):")
    print(group_response_stats(test).round(5).to_string())
    y_te, t_te = test.y, test.t
    rct_ate = float(y_te[t_te == 1].mean() - y_te[t_te == 0].mean())

    # ② 预处理
    print("\n[2/6] Preprocessing (train median imputation + internal z-score) ...")
    X_tr, X_te, _ = median_impute(train.X, test.X)
    y_tr, t_tr = train.y, train.t
    if args.max_train_rows is not None and args.max_train_rows < len(y_tr):
        idx = rng.choice(len(y_tr), size=args.max_train_rows, replace=False)
        X_tr, y_tr, t_tr = X_tr[idx], y_tr[idx], t_tr[idx]
        print(f"Subsampled train to {len(y_tr)} rows")
    naive_ate = float(y_tr[t_tr == 1].mean() - y_tr[t_tr == 0].mean())
    print(f"Naive ATE on train (BIASED)  = {naive_ate:+.5f} ({naive_ate*100:+.2f} pp)")
    print(f"RCT   ATE on test  (UNBIASED) = {rct_ate:+.5f} ({rct_ate*100:+.2f} pp)")

    # ③ propensity 诊断（只在 train 上 fit；test 标签绝不参与，杜绝泄露）
    print("\n[3/6] Diagnostic propensity (XGB on TRAIN only, no k-fold, not used in training) ...")
    prop_model = diagnostic_propensity(X_tr, t_tr, seed=args.seed, use_gpu=use_gpu)
    e_hat = _positive_proba(prop_model, X_tr)
    auc = roc_auc_score(t_tr, e_hat)
    # 用 train 拟合的模型迁移预测 test，test 的 t/y 不触碰
    e_te = _positive_proba(prop_model, X_te)
    print(f"  propensity AUC (train in-sample) = {auc:.4f} "
          f"(no k-fold; OOF ~0.94 for reference)")
    print(f"  ê on test from TRAIN-fitted model (no test-label leakage): "
          f"mean={e_te.mean():.4f}, std={e_te.std():.4f}")

    # ④ 训练
    print("\n[4/6] Training X-Network on BIASED train ...")
    name = "X-Network"
    net_kwargs = dict(batch_size=args.batch_size, epochs=args.epochs,
                      patience=args.patience, representation_dim=args.representation_dim,
                      head_dim=args.head_dim, n_layers=args.n_layers,
                      dropout=args.dropout, lr=args.lr,
                      zero_init_pte=not args.no_zero_init_pte,
                      cross_weight=args.cross_weight)
    print(f"\n  --- {name} (mu1/mu0/PTE heads + logit cross-response) ---")
    model = build_xnetwork(name, n_features=X_tr.shape[1], use_gpu=use_gpu,
                           seed=args.seed, **net_kwargs)
    model.fit(X_tr, y_tr, t_tr)
    u = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
    uplift_preds = {name: u}

    amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
    last = model.history_[-1] if model.history_ else {}
    corr_e = float(np.corrcoef(u, e_te)[0, 1]) if np.std(e_te) > 0 else np.nan
    corr_1m2e = float(np.corrcoef(u, 1.0 - 2.0 * e_te)[0, 1]) if np.std(e_te) > 0 else np.nan
    print(f"  val treatment share={model.val_t_frac_:.4f} (train={float(t_tr.mean()):.4f}) "
          f"— stratified split")
    print(f"  PTE mean(τ')={model.pte_train_mean_:+.6f} "
          f"(≈0 means cross-term inactive)")
    print(f"  final losses: FT={last.get('factual_treat', float('nan')):.5f} "
          f"FC={last.get('factual_ctrl', float('nan')):.5f} "
          f"CC={last.get('cross_ctrl', float('nan')):.5f} "
          f"CT={last.get('cross_treat', float('nan')):.5f}")
    print(f"  train mean(τ̂)={model.mean_tau_train_:+.6f} | amplification vs RCT = {amp:+.1f}x")
    print(f"  corr(τ̂,ê)={corr_e:+.4f} | corr(τ̂,1−2ê)={corr_1m2e:+.4f} "
          f"(CT trap ~+1 on 1−2ê)")
    print(f"  uplift stats: mean={u.mean():+.6f}, std={u.std():.6f}, "
          f"min={u.min():+.5f}, max={u.max():+.5f}")

    pd.DataFrame([dict(
        model=name, pte_mean=model.pte_train_mean_, cross_weight=model.cross_weight,
        mean_tau_train=model.mean_tau_train_, amplification_vs_rct=amp,
        corr_tau_e=corr_e, corr_tau_1m2e=corr_1m2e, prop_auc=auc,
        val_t_frac=model.val_t_frac_,
        factual_treat=last.get("factual_treat", np.nan),
        factual_ctrl=last.get("factual_ctrl", np.nan),
        cross_ctrl=last.get("cross_ctrl", np.nan),
        cross_treat=last.get("cross_treat", np.nan),
        uplift_std=float(u.std()), n_epochs=len(model.history_),
    )]).set_index("model").to_csv(os.path.join(out_dir, "xnet_diagnostics.csv"))
    uplift_preds["Random"] = rng.normal(size=len(y_te))

    # ⑤ 评估（可选拉入已存模型预测，同一把尺子）
    print("\n[5/6] Evaluating on randomized test (unified metrics) ...")
    dir_map = {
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
        print(f"Included {tag} predictions: {added}")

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
        pd.DataFrame(ci_rows).set_index("model").to_csv(os.path.join(out_dir, "bootstrap_ci.csv"))

    # ⑥ 可视化 & 保存
    print("\n[6/6] Saving plots and predictions ...")
    f1 = plot_curves(y_te, uplift_preds, t_te, kind="qini")
    f1.savefig(os.path.join(out_dir, "qini_curve.png"), dpi=120)
    f2 = plot_curves(y_te, uplift_preds, t_te, kind="uplift")
    f2.savefig(os.path.join(out_dir, "uplift_curve.png"), dpi=120)
    f3 = plot_gain_by_percentile(y_te, uplift_preds, t_te, n_bins=10)
    f3.savefig(os.path.join(out_dir, "gain_decile.png"), dpi=120)
    best = table.index[0]
    f4 = plot_actual_vs_predicted_by_percentile(
        y_te, uplift_preds[best], t_te, n_bins=10, title=f"Uplift by deciles — {best}")
    f4.savefig(os.path.join(out_dir, "actual_vs_predicted.png"), dpi=120)
    np.savez_compressed(os.path.join(out_dir, "test_uplift_preds.npz"),
                        y=y_te, t=t_te, ids=test.ids, **uplift_preds)

    print(f"\nDone. Outputs -> {out_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
