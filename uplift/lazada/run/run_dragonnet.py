"""
run_dragonnet.py — DragonNet 主流程（三 head + TMLE targeting）
================================================================================
目标
----
跑 DragonNet（共享表示 + mu0/mu1/e 三 head + targeted regularization），
把 DR-Learner 的 AIPW/TMLE 纠偏写进网络训练目标，验证深度侧能否破 DR 0.026。

本脚本回答
----------
1. 把 TMLE targeting 写进训练目标后，Qini 是否超过 CFR 天花板(0.0178)甚至 DR(0.0268)？
2. targeting 有没有加成？—— untargeted tau=mu1-mu0 与 targeted tau_tilde
   两个口径并排评估，直接看 ε 修正带来的增益。
3. 网络自己的 propensity head 学到了多少选择机制？（AUC vs XGB 0.9367）
4. tau_hat 是否退化成"逆倾向排序"（corr(tau,1-2e) 接近 +1 = CT 陷阱）？

运行（从仓库根目录）:
    python lazada/run/run_dragonnet.py --nrows 50000 --epochs 10 --n-boot 0  # 冒烟
    python lazada/run/run_dragonnet.py                                      # 全量(默认 two_stage)
    python lazada/run/run_dragonnet.py --target-mode detach                  # 梯度截断法对照
    python lazada/run/run_dragonnet.py --target-mode joint                   # 原联合训练对照
    python lazada/run/run_dragonnet.py --no-factual-balance                   # 关闭组间加权对照
    python lazada/run/run_dragonnet.py --beta 1.0                            # 退回原倾向权重对照
    python lazada/run/run_dragonnet.py --target-clip-mult 10                 # 放宽靶向裁剪对照

注：two_stage 阶段2 已改为【验证集闭式解】eps* = ΣH(y-q_obs)/ΣH²，
    --target-epochs/--target-lr 不再生效（仅保留参数兼容旧命令）。
    验证集按 treatment 分层抽样，eps 与 ATE_ref 均在验证集上估计，不回传梯度到权重。

输出目录: lazada/run/output/dragonnet/
    metrics.csv / bootstrap_ci.csv / dragon_diagnostics.csv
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
from models.dragonnet import DRAGON_MODELS, build_dragonnet  # noqa: E402


def median_impute(train_X: pd.DataFrame, test_X: pd.DataFrame):
    med = train_X.median(axis=0).fillna(0.0)
    return (train_X.fillna(med).to_numpy(dtype=np.float32),
            test_X.fillna(med).to_numpy(dtype=np.float32),
            med.to_numpy(dtype=np.float32))


def diagnostic_propensity(X, t, *, seed, use_gpu=True, n_estimators=150):
    """倾向得分诊断（仅诊断，不参与训练）：全量拟合一次，不做 k-fold。"""
    m = build_xgb_estimator("classify", use_gpu=use_gpu, seed=seed,
                            n_estimators=n_estimators, max_depth=6)
    m.fit(X, t)
    return _positive_proba(m, X)


def parse_args():
    p = argparse.ArgumentParser(description="Lazada DragonNet uplift (TMLE targeting)")
    p.add_argument("--nrows", type=int, default=None, help="每 split 只读前 nrows 行(冒烟)")
    p.add_argument("--max-train-rows", type=int, default=None, help="train 随机抽样到该行数")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--representation-dim", type=int, default=200)
    p.add_argument("--head-dim", type=int, default=200)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--beta", type=float, default=None, help="propensity loss 权重(默认注册表0.5)")
    p.add_argument("--gamma", type=float, default=None, help="target loss 权重(默认注册表1.0)")
    p.add_argument("--eps-clip", type=float, default=0.01, help="propensity 裁剪区间")
    p.add_argument("--clever-clip", type=float, default=100.0, help="clever covariate 裁剪(安全网，causalml 不裁剪)")
    p.add_argument("--target-mode", type=str, default="two_stage", choices=["two_stage", "detach", "joint"],
                   help="two_stage=阶段1关target+阶段2验证集闭式解eps(默认,推荐); detach=断梯度只训eps; joint=原联合训练")
    p.add_argument("--target-epochs", type=int, default=100,
                   help="【已废弃】two_stage 改闭式解后不再生效，仅为兼容旧命令保留")
    p.add_argument("--target-lr", type=float, default=1e-2,
                   help="【已废弃】two_stage 改闭式解后不再生效，仅为兼容旧命令保留")
    p.add_argument("--target-clip-mult", type=float, default=None,
                   help="靶向修正项幅度裁剪倍数 ×|ATE_ref|(默认注册表5.0)")
    p.add_argument("--no-factual-balance", action="store_true",
                   help="关闭 factual loss 的组间加权(默认开启，treatment 权重=n_ctrl/n_treat≈3.5)")
    p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--k", type=float, default=0.3)
    p.add_argument("--n-boot", type=int, default=100, help="bootstrap 次数，0 跳过")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default=None)
    for tag in ("meta", "dml", "dml2", "cf", "ct", "tarnet", "cfr"):
        p.add_argument(f"--compare-{tag}", action="store_true", help=f"纳入 {tag} 已存的 test 预测")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(SCRIPT_DIR, "output", "dragonnet")
    os.makedirs(out_dir, exist_ok=True)
    use_gpu = not args.no_gpu
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print("Lazada Uplift — DragonNet (three heads + TMLE targeting)")
    print("=" * 78)
    print("Device:", describe_device())
    print(f"epochs={args.epochs} | batch={args.batch_size} | repr_dim={args.representation_dim} | "
          f"beta={args.beta} | gamma={args.gamma} | eps_clip={args.eps_clip} | gpu={use_gpu}")
    clip_tag = "default(5)" if args.target_clip_mult is None else str(args.target_clip_mult)
    print(f"target_mode={args.target_mode} | target_epochs={args.target_epochs}(deprecated) | "
          f"target_lr={args.target_lr}(deprecated) | target_clip_mult={clip_tag} | "
          f"factual_balance={not args.no_factual_balance}")

    # ① 加载
    print("\n[1/6] Loading data ...")
    train, test = load_both(nrows=args.nrows)
    print(f"train: X={train.X.shape}, y={train.y.shape}, t={train.t.shape}")
    print(f"test : X={test.X.shape}, y={test.y.shape}, t={test.t.shape}")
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

    # ③ propensity 诊断
    print("\n[3/6] Diagnostic propensity (XGB, no k-fold, not used in training) ...")
    e_hat = diagnostic_propensity(X_tr, t_tr, seed=args.seed, use_gpu=use_gpu)
    xgb_auc = roc_auc_score(t_tr, e_hat)
    e_te = (diagnostic_propensity(X_te, t_te, seed=args.seed, use_gpu=use_gpu)
            if len(np.unique(t_te)) > 1 else np.full(len(t_te), float(t_te.mean())))
    print(f"  XGB propensity AUC (in-sample) = {xgb_auc:.4f} (no k-fold; OOF ~0.94 for reference)")

    # ④ 训练
    print("\n[4/6] Training DragonNet on BIASED train ...")
    name = "DragonNet"
    net_kwargs = dict(batch_size=args.batch_size, epochs=args.epochs,
                      patience=args.patience, representation_dim=args.representation_dim,
                      head_dim=args.head_dim, n_layers=args.n_layers,
                      dropout=args.dropout, lr=args.lr,
                      eps_clip=args.eps_clip, clever_clip=args.clever_clip)
    print(f"\n  --- {name} (mu0/mu1/e heads + targeted regularization) ---")
    model = build_dragonnet(name, n_features=X_tr.shape[1], use_gpu=use_gpu,
                            seed=args.seed, beta=args.beta, gamma=args.gamma,
                            target_mode=args.target_mode, target_epochs=args.target_epochs,
                            target_lr=args.target_lr, target_clip_mult=args.target_clip_mult,
                            factual_balance=not args.no_factual_balance, **net_kwargs)
    model.fit(X_tr, y_tr, t_tr)

    # 两个口径都预测
    u_untargeted = np.asarray(model.predict_uplift(X_te), dtype=np.float64)
    u_targeted = np.asarray(model.predict_uplift_targeted(X_te), dtype=np.float64)
    uplift_preds = {"DragonNet": u_untargeted, "DragonNet-T": u_targeted}

    # 诊断
    net_prop_auc = roc_auc_score(t_tr, model.prop_train_)
    corr_e = float(np.corrcoef(u_untargeted, e_te)[0, 1]) if np.std(e_te) > 0 else np.nan
    corr_1m2e = float(np.corrcoef(u_untargeted, 1.0 - 2.0 * e_te)[0, 1]) if np.std(e_te) > 0 else np.nan
    amp = model.mean_tau_train_ / rct_ate if rct_ate != 0 else np.nan
    h_last = model.history_[-1] if model.history_ else dict(bce=np.nan, prop=np.nan, target=np.nan)
    print(f"  factual_balance={model.factual_balance} | w_treatment={model.w_treatment_:.4f} "
          f"(control=1.0)")
    if model.val_t_frac_ is not None:
        print(f"  val treatment share={model.val_t_frac_:.4f} "
              f"(train={float(t_tr.mean()):.4f}) — stratified split")
    print(f"  net propensity head AUC = {net_prop_auc:.4f} (XGB ref={xgb_auc:.4f})")
    print(f"  final bce={h_last['bce']:.5f} prop={h_last['prop']:.5f} target={h_last['target']:.5f}")
    if model.target_mode == "two_stage":
        print(f"  epsilon: stage1(end)={model.epsilon_stage1_:+.6f} -> "
              f"val closed-form={model.epsilon_:+.6f}")
        s2 = model.stage2_history_[0] if model.stage2_history_ else {}
        print(f"  [stage2] split={s2.get('split', '?')} "
              f"ΣH(y-q)={s2.get('numerator', float('nan')):+.6f} "
              f"ΣH²={s2.get('denominator', float('nan')):.4f} "
              f"target={s2.get('target', float('nan')):.6f}")
        print(f"  ATE_ref(AIPW)={model.ate_ref_:+.6f} | "
              f"clip bound=±{model.target_clip_bound_:.6f} "
              f"({model.target_clip_mult:g}x|ATE|)")
        cl = model.last_target_clip_info_ or {}
        if cl:
            print(f"  [target clip] n_clipped={cl['n_clipped']}/{cl['n_total']} | "
                  f"max|raw corr|={cl['max_abs_raw']:.6f}")
    else:
        print(f"  epsilon (TMLE step) = {model.epsilon_:+.6f}")
        print(f"  ATE_ref(AIPW)={model.ate_ref_:+.6f} | "
              f"clip bound=±{model.target_clip_bound_:.6f} "
              f"({model.target_clip_mult:g}x|ATE|)")
    print(f"  train mean(tau)={model.mean_tau_train_:+.6f} | amplification vs RCT = {amp:+.1f}x")
    print(f"  corr(tau,e)={corr_e:+.4f} | corr(tau,1-2e)={corr_1m2e:+.4f} (CT trap ~+1)")
    print(f"  untargeted: mean={u_untargeted.mean():+.6f}, std={u_untargeted.std():.6f}")
    print(f"  targeted  : mean={u_targeted.mean():+.6f}, std={u_targeted.std():.6f}, "
          f"min={u_targeted.min():+.5f}, max={u_targeted.max():+.5f}")

    pd.DataFrame([dict(
        model=name, target_mode=model.target_mode,
        factual_balance=model.factual_balance, w_treatment=model.w_treatment_,
        beta=model.beta, gamma=model.gamma, epsilon=model.epsilon_,
        epsilon_stage1=model.epsilon_stage1_, target_epochs=model.target_epochs,
        val_t_frac=model.val_t_frac_,
        ate_ref=model.ate_ref_, target_clip_mult=model.target_clip_mult,
        target_clip_bound=model.target_clip_bound_,
        target_clip_n=(model.last_target_clip_info_ or {}).get("n_clipped", 0),
        target_clip_total=(model.last_target_clip_info_ or {}).get("n_total", 0),
        target_clip_max_abs_raw=(model.last_target_clip_info_ or {}).get("max_abs_raw", 0.0),
        net_prop_auc=net_prop_auc, xgb_prop_auc=xgb_auc,
        final_bce=h_last["bce"], final_prop=h_last["prop"], final_target=h_last["target"],
        mean_tau_train=model.mean_tau_train_, amplification_vs_rct=amp,
        corr_tau_e=corr_e, corr_tau_1m2e=corr_1m2e,
        untargeted_std=float(u_untargeted.std()), targeted_std=float(u_targeted.std()),
        n_epochs=len(model.history_),
    )]).set_index("model").to_csv(os.path.join(out_dir, "dragon_diagnostics.csv"))
    if model.stage2_history_:
        pd.DataFrame(model.stage2_history_).to_csv(os.path.join(out_dir, "stage2_epsilon_trace.csv"), index=False)
    uplift_preds["Random"] = rng.normal(size=len(y_te))

    # ⑤ 评估
    print("\n[5/6] Evaluating on randomized test (unified metrics) ...")
    flags = {
        "meta": os.path.join(SCRIPT_DIR, "output", "meta_baseline", "test_uplift_preds.npz"),
        "dml": os.path.join(SCRIPT_DIR, "output", "dml", "test_uplift_preds.npz"),
        "dml2": os.path.join(SCRIPT_DIR, "output", "dml2", "test_uplift_preds.npz"),
        "cf": os.path.join(SCRIPT_DIR, "output", "causal_forest", "test_uplift_preds.npz"),
        "ct": os.path.join(SCRIPT_DIR, "output", "ct", "test_uplift_preds.npz"),
        "tarnet": os.path.join(SCRIPT_DIR, "output", "tarnet", "test_uplift_preds.npz"),
        "cfr": os.path.join(SCRIPT_DIR, "output", "cfrnet", "test_uplift_preds.npz"),
    }
    for tag, path in flags.items():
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
            print(f"  {nm:22s} point={ci['point']:+.4f} "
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
