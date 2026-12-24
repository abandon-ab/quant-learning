from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import lightgbm as lgb

from preprocess import winsorize_mad, standardize_zscore
from evaluator import compute_forward_returns, calc_rank_ic, evaluate_single_factor

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FACTOR_DIR = PROCESSED_DIR / "factors"
SIGNAL_DIR = PROCESSED_DIR / "signals"
SIGNAL_DIR.mkdir(parents=True, exist_ok=True)

# 筛选后的 7 个核心低共线性量价因子
SELECTED_FACTORS = [
    "IVOL_20",
    "Ret_Intraday_20",
    "Ret_Overnight_20",
    "Corr_PV_20",
    "Corr_RetV_20",
    "Turn_20",
    "Amihud_20",
]


def load_panel_data(horizon: int = 5):
    """加载 7 个标准化因子、行情与标签宽表"""
    open_df = pd.read_parquet(PROCESSED_DIR / "open.parquet")
    in_pool = pd.read_parquet(PROCESSED_DIR / "in_pool.parquet")
    buyable_mask = pd.read_parquet(PROCESSED_DIR / "buyable_mask.parquet")

    factors = {
        name: pd.read_parquet(FACTOR_DIR / f"{name}.parquet")
        for name in SELECTED_FACTORS
    }

    # 严格无前视偏差的未来 H 日收益率
    raw_fwd_ret = compute_forward_returns(open_df, horizon=horizon)
    buyable_next = buyable_mask.shift(-1, fill_value=False)

    # 预测目标：在可买池内做截面 MAD 去极值 + Z-Score 标准化（剔除大盘 Beta 噪声）
    target_y = raw_fwd_ret.where(in_pool & buyable_next)
    target_y = standardize_zscore(winsorize_mad(target_y, n_sigma=3.0))

    return open_df, in_pool, buyable_mask, factors, raw_fwd_ret, target_y


def build_xy_for_dates(
    dates: pd.DatetimeIndex,
    factors: dict[str, pd.DataFrame],
    target_y: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """将指定日期区间内的因子宽表与标签宽表堆叠为长表 (MultiIndex: date, code)"""
    f_cols = {}
    for name, df in factors.items():
        f_cols[name] = df.loc[dates].stack(future_stack=True)
    X = pd.DataFrame(f_cols)

    if target_y is not None:
        y = target_y.loc[dates].stack(future_stack=True)
        valid = X.notna().all(axis=1) & y.notna()
        return X.loc[valid], y.loc[valid]
    else:
        valid = X.notna().all(axis=1)
        return X.loc[valid], None


def run_walk_forward_models(
    factors: dict[str, pd.DataFrame],
    raw_fwd_ret: pd.DataFrame,
    target_y: pd.DataFrame,
    buyable_mask: pd.DataFrame,
    horizon: int = 5,
    train_days: int = 500,
    val_days: int = 120,
    test_days: int = 120,
) -> tuple[dict[str, pd.DataFrame], pd.Series]:
    """
    带隔离带 (Embargo = horizon + 1) 的严格滚动样本外多因子合成。
    返回 4 个模型的纯样本外预测宽表 + LightGBM 平均特征重要性。
    """
    dates = target_y.index
    n_total = len(dates)
    embargo = horizon + 1  # 防止标签窗口重叠泄露

    # 跳过开头因子预热期（前 60 个交易日）
    start_cursor = 60

    # 预先计算每日单因子 Rank IC，供 EW 和 ICIR 模型滚动读取（严格只切分历史区间）
    buyable_next = buyable_mask.shift(-1, fill_value=False)
    daily_ic = pd.DataFrame({
        name: calc_rank_ic(df, raw_fwd_ret, buyable_next=buyable_next)
        for name, df in factors.items()
    }).reindex(dates)

    model_names = ["EW_Model", "ICIR_Model", "Ridge_Model", "LGBM_Model"]
    preds_buffer = {m: [] for m in model_names}
    lgbm_importances = []

    fold = 0
    cursor = start_cursor
    while True:
        train_start = cursor
        train_end = train_start + train_days
        val_start = train_end + embargo
        val_end = val_start + val_days
        test_start = val_end + embargo
        test_end = min(test_start + test_days, n_total - embargo)

        if test_start >= n_total - embargo:
            break

        fold += 1
        # 训练/验证集按 horizon 非重叠抽样，消除相邻日标签自相关
        train_dates = dates[train_start:train_end:horizon]
        val_dates = dates[val_start:val_end:horizon]
        trainval_dates = dates[train_start:val_end:horizon]
        # 测试集保留每一个交易日，用于完整的日频 IC 与周频分层回测
        test_dates = dates[test_start:test_end]

        X_tr, y_tr = build_xy_for_dates(train_dates, factors, target_y)
        X_va, y_va = build_xy_for_dates(val_dates, factors, target_y)
        X_tv, y_tv = build_xy_for_dates(trainval_dates, factors, target_y)
        X_te, _ = build_xy_for_dates(test_dates, factors, target_y=None)

        # ==================== 1. EW_Model & 2. ICIR_Model ====================
        # 仅使用截至 val_end 前的历史 IC 估计方向与权重
        hist_ic = daily_ic.iloc[train_start:val_end]
        ic_mean = hist_ic.mean()
        ic_std = hist_ic.std().replace(0.0, np.nan)
        icir = (ic_mean / ic_std).fillna(0.0)

        w_ew = np.sign(ic_mean.fillna(0.0))
        w_ew = w_ew / w_ew.abs().sum()

        w_icir = icir / icir.abs().sum()

        preds_buffer["EW_Model"].append(pd.Series(X_te.to_numpy() @ w_ew.to_numpy(), index=X_te.index))
        preds_buffer["ICIR_Model"].append(pd.Series(X_te.to_numpy() @ w_icir.to_numpy(), index=X_te.index))

        # ==================== 3. Ridge_Model (验证集调参 alpha) ====================
        best_alpha, best_val_corr = 100.0, -np.inf
        for alpha in (10.0, 100.0, 1000.0, 10000.0, 50000.0):
            m = Ridge(alpha=alpha)
            m.fit(X_tr, y_tr)
            val_pred = m.predict(X_va)
            corr = np.corrcoef(val_pred, y_va)[0, 1]
            if np.isfinite(corr) and corr > best_val_corr:
                best_val_corr = corr
                best_alpha = alpha

        ridge_final = Ridge(alpha=best_alpha)
        ridge_final.fit(X_tv, y_tv)
        preds_buffer["Ridge_Model"].append(pd.Series(ridge_final.predict(X_te), index=X_te.index))

        # ==================== 4. LGBM_Model (强正则浅树 + Early Stopping) ====================
        lgb_params = {
            "objective": "regression",
            "learning_rate": 0.03,
            "max_depth": 3,
            "num_leaves": 7,
            "min_child_samples": 120,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 10.0,
            "n_estimators": 300,
            "random_state": 42 + fold,
            "n_jobs": -1,
            "verbose": -1,
        }
        lgb_val = lgb.LGBMRegressor(**lgb_params)
        lgb_val.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )
        best_iter = max(int(lgb_val.best_iteration_ or 30), 20)

        # 用验证集锁定的最优棵数在 train + val 上重训，充分利用最新半年数据
        lgb_final_params = dict(lgb_params)
        lgb_final_params["n_estimators"] = best_iter
        lgb_final = lgb.LGBMRegressor(**lgb_final_params)
        lgb_final.fit(X_tv, y_tv)

        preds_buffer["LGBM_Model"].append(pd.Series(lgb_final.predict(X_te), index=X_te.index))
        lgbm_importances.append(
            pd.Series(lgb_final.booster_.feature_importance(importance_type="gain"), index=SELECTED_FACTORS)
        )

        print(
            f"Fold {fold:02d} | OOS: {test_dates[0].date()} ~ {test_dates[-1].date()} "
            f"| Ridge alpha={best_alpha:<7.0f} | LGBM best_iter={best_iter:3d}"
        )

        # 窗口向前滚动 test_days
        cursor += test_days

    # 拼回二维宽表并做截面标准化，保存至 data/processed/signals/
    signals = {}
    all_cols = target_y.columns
    for m in model_names:
        s_all = pd.concat(preds_buffer[m]).sort_index()
        wide_sig = s_all.unstack(level=1).reindex(columns=all_cols)
        wide_sig = standardize_zscore(wide_sig)
        wide_sig.to_parquet(SIGNAL_DIR / f"{m}.parquet")
        signals[m] = wide_sig

    # 归一化计算 LightGBM 各折平均 Gain 重要性占比
    imp_df = pd.DataFrame(lgbm_importances)
    imp_pct = imp_df.div(imp_df.sum(axis=1), axis=0).mean().sort_values(ascending=False)
    return signals, imp_pct


def main():
    print("正在加载 7 个核心因子并构建滚动样本外训练流水线...")
    open_df, in_pool, buyable_mask, factors, raw_fwd_ret, target_y = load_panel_data(horizon=5)

    signals, imp_pct = run_walk_forward_models(
        factors=factors,
        raw_fwd_ret=raw_fwd_ret,
        target_y=target_y,
        buyable_mask=buyable_mask,
        horizon=5,
    )

    # 在完全一致的纯样本外时间区间上横向对比 4 个模型（周频调仓，双边千三扣费）
    oos_dates = signals["EW_Model"].index
    open_oos = open_df.reindex(oos_dates)
    buyable_oos = buyable_mask.reindex(oos_dates)

    rows = []
    for name, sig in signals.items():
        res = evaluate_single_factor(
            sig, open_oos, buyable_oos, name=name, horizon=5, n_groups=5, one_way_cost=0.0015
        )
        ic_s = res["ic_summary"]
        perf = res["perf_table"]
        rows.append({
            "Model": name,
            "IC_Mean": ic_s["IC_Mean"],
            "ICIR": ic_s["ICIR"],
            "ICIR_Ann": ic_s["ICIR_Ann"],
            "t_stat": ic_s["t_stat"],
            "Win_Rate": ic_s["Win_Rate"],
            "Mono": ic_s["Monotonicity"],
            "Q5_Ann": perf.loc["Q5", "Ann_Ret"],
            "Q5_Sharpe": perf.loc["Q5", "Sharpe"],
            "LS_Gross_Ann": perf.loc["LS_Gross", "Ann_Ret"],
            "LS_Gross_Sharpe": perf.loc["LS_Gross", "Sharpe"],
            "LS_Net_Ann": perf.loc["LS_Net", "Ann_Ret"],
            "Q5_Turn": perf.loc["Q5", "Avg_Turnover"],
        })

    comp_df = pd.DataFrame(rows).set_index("Model")
    print(f"\n================ 纯样本外多因子合成模型对比 ({oos_dates[0].date()} ~ {oos_dates[-1].date()}) ================")
    fmt = comp_df.copy()
    for c in ["IC_Mean", "ICIR", "ICIR_Ann", "t_stat", "Mono", "Q5_Sharpe", "LS_Gross_Sharpe"]:
        fmt[c] = fmt[c].map(lambda x: f"{x:.3f}")
    for c in ["Win_Rate", "Q5_Ann", "LS_Gross_Ann", "LS_Net_Ann", "Q5_Turn"]:
        fmt[c] = fmt[c].map(lambda x: f"{x:.2%}")
    print(fmt.to_string())

    print("\n================ LightGBM 滚动平均特征重要性 (Gain 占比) ================")
    for feat, pct in imp_pct.items():
        print(f"  {feat:<18}: {pct:.2%}")
    print("==========================================================================")


if __name__ == "__main__":
    main()