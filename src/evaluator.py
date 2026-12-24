from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
TRADING_DAYS_PER_YEAR = 252


def compute_forward_returns(open_df: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """
    计算严格无前视偏差的未来 H 日收益率：
    T 日收盘出信号 -> T+1 日开盘买入 -> T+1+H 日开盘卖出。
    """
    entry_price = open_df.shift(-1)
    exit_price = open_df.shift(-(horizon + 1))
    fwd_ret = exit_price / entry_price - 1.0
    # 过滤掉异常价格导致的无穷大
    return fwd_ret.replace([np.inf, -np.inf], np.nan)


def calc_rank_ic(
    factor: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    buyable_next: pd.DataFrame | None = None,
    min_samples: int = 30,
) -> pd.Series:
    """
    向量化计算每日截面 Rank IC (Spearman 相关系数)。
    """
    valid = factor.notna() & fwd_ret.notna()
    if buyable_next is not None:
        valid = valid & buyable_next

    # 仅在共同有效样本上做截面排序，再求 Pearson 相关系数，等价于 Spearman
    f_rank = factor.where(valid).rank(axis=1)
    r_rank = fwd_ret.where(valid).rank(axis=1)
    ic_series = f_rank.corrwith(r_rank, axis=1)

    # 有效样本数不足 min_samples 的交易日置为 NaN
    valid_count = valid.sum(axis=1)
    ic_series = ic_series.where(valid_count >= min_samples).dropna()
    ic_series.name = "Rank_IC"
    return ic_series


def summarize_ic(ic_series: pd.Series, horizon: int = 5) -> dict[str, float]:
    """
    汇总 Rank IC 统计指标。
    注：对于日频滚动计算的 H 日前瞻 IC，相邻日存在重叠，
    此处同时给出原始期度 ICIR 与按非重叠频率折算的年化 ICIR。
    """
    ic_mean = float(ic_series.mean())
    ic_std = float(ic_series.std(ddof=1))
    icir = ic_mean / ic_std if ic_std > 0 else np.nan
    t_stat = ic_mean / (ic_std / np.sqrt(len(ic_series))) if ic_std > 0 else np.nan

    # 同向胜率：IC 符号与均值方向一致的比例
    direction = 1.0 if ic_mean >= 0 else -1.0
    win_rate = float(((ic_series * direction) > 0).mean())
    abs_gt_002 = float((ic_series.abs() > 0.02).mean())

    return {
        "n_days": int(len(ic_series)),
        "IC_Mean": ic_mean,
        "IC_Std": ic_std,
        "ICIR": icir,
        "ICIR_Ann": icir * np.sqrt(TRADING_DAYS_PER_YEAR / horizon) if np.isfinite(icir) else np.nan,
        "t_stat": t_stat,
        "Win_Rate": win_rate,
        "|IC|>2%": abs_gt_002,
    }


def calc_ic_decay(
    factor: pd.DataFrame,
    open_df: pd.DataFrame,
    buyable_mask: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 10, 20),
) -> pd.DataFrame:
    """测试因子在不同持有期（1/5/10/20日）下的 Rank IC 衰减特征"""
    buyable_next = buyable_mask.shift(-1, fill_value=False)
    rows = []
    for h in horizons:
        fwd_ret = compute_forward_returns(open_df, horizon=h)
        ic = calc_rank_ic(factor, fwd_ret, buyable_next=buyable_next)
        stats = summarize_ic(ic, horizon=h)
        stats["Horizon"] = h
        rows.append(stats)
    return pd.DataFrame(rows).set_index("Horizon")


def run_quantile_backtest(
    factor: pd.DataFrame,
    open_df: pd.DataFrame,
    buyable_mask: pd.DataFrame,
    n_groups: int = 5,
    rebalance_period: int = 5,
    one_way_cost: float = 0.0015,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    非重叠定期调仓的 N 分层回测：
    - 每隔 rebalance_period 个交易日在收盘出信号，T+1 开盘等权买入，T+1+H 开盘卖出。
    - 返回：
        1. group_rets: 各分层每期毛收益率 (index=信号日期, columns=Q1..QN, LS_Q5_Q1, LS_Net)
        2. turnover_df: 各分层每期单边换手率
        3. perf_table: 各分层年化收益、波动率、夏普比率、最大回撤、平均单边换手率汇总表
    """
    fwd_ret = compute_forward_returns(open_df, horizon=rebalance_period)
    buyable_next = buyable_mask.shift(-1, fill_value=False)

    # 非重叠调仓信号日索引（跳过开头全为空的预热期）
    valid_start = factor.notna().any(axis=1).to_numpy().argmax()
    rebal_positions = range(valid_start, len(factor) - rebalance_period - 1, rebalance_period)

    group_names = [f"Q{i}" for i in range(1, n_groups + 1)]
    ret_records = []
    turn_records = []
    dates_used = []
    prev_weights = {g: pd.Series(dtype=float) for g in group_names}

    for pos in rebal_positions:
        dt = factor.index[pos]
        f_row = factor.iloc[pos]
        r_row = fwd_ret.iloc[pos]
        b_row = buyable_next.iloc[pos]

        valid = f_row.notna() & r_row.notna() & b_row
        if valid.sum() < n_groups * 10:
            continue

        f_v = f_row[valid]
        r_v = r_row[valid]

        # 使用 rank(method="first") 避免大量相同因子值导致 qcut 分箱报错
        labels = pd.qcut(f_v.rank(method="first"), q=n_groups, labels=group_names)

        period_ret = {}
        period_turn = {}
        for g in group_names:
            members = f_v.index[labels == g]
            period_ret[g] = float(r_v.loc[members].mean())

            # 计算等权单边换手率: 0.5 * sum(|w_t - w_{t-1}|)
            curr_w = pd.Series(1.0 / len(members), index=members)
            if prev_weights[g].empty:
                turn = 1.0  # 首次建仓
            else:
                all_idx = curr_w.index.union(prev_weights[g].index)
                w_diff = curr_w.reindex(all_idx, fill_value=0.0) - prev_weights[g].reindex(all_idx, fill_value=0.0)
                turn = float(0.5 * w_diff.abs().sum())
            period_turn[g] = turn
            prev_weights[g] = curr_w

        # 多空组合（固定记为 Q_top - Q_bottom；若因子为负向如反转，则 Q1 - Q5 为正）
        top_g, bot_g = group_names[-1], group_names[0]
        period_ret["LS_Gross"] = period_ret[top_g] - period_ret[bot_g]
        # 多空双边扣费：多头与空头各自按单边换手 * 双边费率(2 * one_way_cost) 扣除
        ls_cost = (period_turn[top_g] + period_turn[bot_g]) * (2.0 * one_way_cost)
        period_ret["LS_Net"] = period_ret["LS_Gross"] - ls_cost

        dates_used.append(dt)
        ret_records.append(period_ret)
        turn_records.append(period_turn)

    group_rets = pd.DataFrame(ret_records, index=pd.DatetimeIndex(dates_used))
    turnover_df = pd.DataFrame(turn_records, index=pd.DatetimeIndex(dates_used))

    # 汇总绩效指标
    periods_per_year = TRADING_DAYS_PER_YEAR / rebalance_period
    perf_rows = []
    for col in group_rets.columns:
        s = group_rets[col]
        nav = (1.0 + s).cumprod()
        n_periods = len(s)
        ann_ret = float(nav.iloc[-1] ** (periods_per_year / n_periods) - 1.0)
        ann_vol = float(s.std(ddof=1) * np.sqrt(periods_per_year))
        sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
        max_dd = float((nav / nav.cummax() - 1.0).min())
        avg_turn = float(turnover_df[col].mean()) if col in turnover_df.columns else np.nan

        perf_rows.append({
            "Group": col,
            "Ann_Ret": ann_ret,
            "Ann_Vol": ann_vol,
            "Sharpe": sharpe,
            "Max_DD": max_dd,
            "Avg_Turnover": avg_turn,
        })

    perf_table = pd.DataFrame(perf_rows).set_index("Group")
    return group_rets, turnover_df, perf_table


def evaluate_single_factor(
    factor: pd.DataFrame,
    open_df: pd.DataFrame,
    buyable_mask: pd.DataFrame,
    name: str = "Factor",
    horizon: int = 5,
    n_groups: int = 5,
    one_way_cost: float = 0.0015,
) -> dict:
    """一键运行单因子完整检验：Rank IC + IC 衰减 + N 分层回测"""
    fwd_ret = compute_forward_returns(open_df, horizon=horizon)
    buyable_next = buyable_mask.shift(-1, fill_value=False)

    ic_series = calc_rank_ic(factor, fwd_ret, buyable_next=buyable_next)
    ic_summary = summarize_ic(ic_series, horizon=horizon)
    ic_decay = calc_ic_decay(factor, open_df, buyable_mask)
    group_rets, turnover_df, perf_table = run_quantile_backtest(
        factor,
        open_df,
        buyable_mask,
        n_groups=n_groups,
        rebalance_period=horizon,
        one_way_cost=one_way_cost,
    )

    # 分组单调性：组号 1..N 与对应年化收益的 Spearman 相关系数
    q_cols = [f"Q{i}" for i in range(1, n_groups + 1)]
    monotonicity = float(
        pd.Series(range(1, n_groups + 1)).corr(
            perf_table.loc[q_cols, "Ann_Ret"].reset_index(drop=True),
            method="spearman",
        )
    )
    ic_summary["Monotonicity"] = monotonicity

    return {
        "name": name,
        "ic_series": ic_series,
        "ic_summary": ic_summary,
        "ic_decay": ic_decay,
        "group_rets": group_rets,
        "turnover_df": turnover_df,
        "perf_table": perf_table,
    }


if __name__ == "__main__":
    # ==================== 快速自检：检验 20 日反转因子 (Ret_20) ====================
    from preprocess import preprocess_factor

    open_df = pd.read_parquet(PROCESSED_DIR / "open.parquet")
    close_df = pd.read_parquet(PROCESSED_DIR / "close.parquet")
    in_pool = pd.read_parquet(PROCESSED_DIR / "in_pool.parquet")
    buyable_mask = pd.read_parquet(PROCESSED_DIR / "buyable_mask.parquet")
    mkt_cap = pd.read_parquet(PROCESSED_DIR / "float_mkt_cap.parquet")
    industry = pd.read_parquet(PROCESSED_DIR / "industry_map.parquet")["industry"]

    # 传统 20 日收益率（注意：A股通常呈反转效应，预期 Rank IC 为负，即 Q1 跑赢 Q5）
    raw_ret20 = close_df.pct_change(20, fill_method=None)
    clean_ret20 = preprocess_factor(raw_ret20, in_pool, mkt_cap, industry)

    res = evaluate_single_factor(
        clean_ret20, open_df, buyable_mask, name="Ret_20", horizon=5, n_groups=5
    )

    print("================ 单因子检验自检: Ret_20 (周频调仓) ================")
    for k, v in res["ic_summary"].items():
        print(f"  {k:<14}: {v:.4f}" if isinstance(v, float) else f"  {k:<14}: {v}")

    print("\n--- 多周期 Rank IC 衰减 ---")
    print(res["ic_decay"][["IC_Mean", "ICIR", "t_stat", "Win_Rate"]].round(4))

    print("\n--- 5 分层回测绩效 (Q1=过去20日跌幅最大, Q5=涨幅最大) ---")
    fmt = res["perf_table"].copy()
    for col in ["Ann_Ret", "Ann_Vol", "Max_DD", "Avg_Turnover"]:
        fmt[col] = fmt[col].map(lambda x: f"{x:.2%}" if pd.notna(x) else "-")
    fmt["Sharpe"] = fmt["Sharpe"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "-")
    print(fmt)
    print("===================================================================")