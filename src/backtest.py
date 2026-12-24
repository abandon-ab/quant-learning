from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SIGNAL_DIR = PROCESSED_DIR / "signals"
BT_DIR = PROCESSED_DIR / "backtest"
BT_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS_PER_YEAR = 252


def run_index_enhanced_backtest(
    signal: pd.DataFrame,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    buyable_mask: pd.DataFrame,
    sellable_mask: pd.DataFrame,
    bench_close: pd.Series,
    top_k: int = 80,
    buffer_k: int = 160,
    rebalance_period: int = 10,
    buy_cost: float = 0.0010,
    sell_cost: float = 0.0015,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    A 股实盘级指数增强（纯多头）逐日盯市回测引擎：
    - 信号在 T-1 日收盘产生，T 日开盘价撮合
    - 严格遵守 buyable_mask (不可买涨停/停牌) 与 sellable_mask (不可卖跌停/停牌)
    - 支持 Rank Buffer (持仓缓冲带) 控制换手率
    """
    dates = signal.index
    open_p = open_df.reindex(dates)
    # 停牌日收盘价前向填充用于逐日盯市估值，避免净值出现 NaN
    close_p = close_df.reindex(dates).ffill()
    buyable = buyable_mask.reindex(dates, fill_value=False)
    sellable = sellable_mask.reindex(dates, fill_value=False)
    bench = bench_close.reindex(dates).ffill()

    # 调仓执行日（第 1 天建仓，之后每隔 rebalance_period 天执行一次，使用前一日收盘信号）
    rebal_days = set(range(1, len(dates), rebalance_period))

    cash = 1.0
    holdings: dict[str, float] = {}  # code -> shares

    nav_list = [1.0]
    turn_list = [0.0]

    for t in range(1, len(dates)):
        dt = dates[t]
        prev_sig = signal.iloc[t - 1].dropna()
        o_row = open_p.iloc[t]
        c_row = close_p.iloc[t]
        b_row = buyable.iloc[t]
        s_row = sellable.iloc[t]

        day_turnover = 0.0

        if t in rebal_days and len(prev_sig) >= top_k:
            # 1. 按前一日收盘信号降序排名 (1 为最高分)
            ranks = prev_sig.rank(ascending=False, method="first")

            # 2. 确定目标持仓（带持仓缓冲带）
            # 老持仓若仍在 buffer_k 之内则保留；若已跌出 buffer_k 但当日不可卖，也只能被动保留
            target_set = set()
            locked_set = set()
            for code in list(holdings.keys()):
                can_sell = bool(s_row.get(code, False)) and pd.notna(o_row.get(code, np.nan)) and o_row[code] > 0
                in_buffer = (code in ranks.index) and (ranks[code] <= buffer_k)
                if in_buffer:
                    target_set.add(code)
                elif not can_sell:
                    # 跌停/停牌锁死，无法卖出
                    locked_set.add(code)

            # 从排名前列的可买股票中补齐剩余名额至 top_k
            slots_needed = max(top_k - len(target_set) - len(locked_set), 0)
            if slots_needed > 0:
                candidates = ranks.sort_values().index
                for code in candidates:
                    if len(target_set) + len(locked_set) >= top_k:
                        break
                    if code in target_set or code in locked_set:
                        continue
                    can_buy = bool(b_row.get(code, False)) and pd.notna(o_row.get(code, np.nan)) and o_row[code] > 0
                    if can_buy:
                        target_set.add(code)

            # 3. 计算当日开盘总资产（停牌股按前收盘价估价）
            def get_exec_price(code: str) -> float:
                p = o_row.get(code, np.nan)
                if pd.notna(p) and p > 0:
                    return float(p)
                return float(c_row.get(code, 0.0))

            equity_open = cash + sum(sh * get_exec_price(c) for c, sh in holdings.items())
            locked_val = sum(holdings[c] * get_exec_price(c) for c in locked_set)
            active_equity = max(equity_open - locked_val, 0.0)
            target_val_each = active_equity / len(target_set) if target_set else 0.0

            sell_notional = 0.0
            buy_notional = 0.0

            # 4. 先执行所有卖出（清仓非目标股 + 减持超配的目标股）
            for code in list(holdings.keys()):
                if code in locked_set:
                    continue
                can_sell = bool(s_row.get(code, False)) and pd.notna(o_row.get(code, np.nan)) and o_row[code] > 0
                if not can_sell:
                    continue

                price = float(o_row[code])
                curr_val = holdings[code] * price

                if code not in target_set:
                    # 全部清仓
                    cash += curr_val * (1.0 - sell_cost)
                    sell_notional += curr_val
                    del holdings[code]
                elif curr_val > target_val_each * 1.05:
                    # 仅当偏离目标权重超 5% 时做小幅再平衡，减少无效碎单换手
                    sell_val = curr_val - target_val_each
                    holdings[code] -= sell_val / price
                    cash += sell_val * (1.0 - sell_cost)
                    sell_notional += sell_val

            # 5. 再执行所有买入（新建仓 + 补足低配的目标股）
            buy_orders: dict[str, float] = {}
            for code in target_set:
                can_buy = bool(b_row.get(code, False)) and pd.notna(o_row.get(code, np.nan)) and o_row[code] > 0
                if not can_buy:
                    continue
                price = float(o_row[code])
                curr_val = holdings.get(code, 0.0) * price
                if code not in holdings or curr_val < target_val_each * 0.95:
                    need_val = max(target_val_each - curr_val, 0.0)
                    if need_val > 0:
                        buy_orders[code] = need_val

            total_buy_need = sum(buy_orders.values())
            if total_buy_need > 0 and cash > 0:
                # 严格现金约束：总买入金额含费率不超过当前可用现金
                scale = min(1.0, cash / (total_buy_need * (1.0 + buy_cost)))
                for code, need_val in buy_orders.items():
                    actual_val = need_val * scale
                    price = float(o_row[code])
                    holdings[code] = holdings.get(code, 0.0) + actual_val / price
                    cash -= actual_val * (1.0 + buy_cost)
                    buy_notional += actual_val

            if equity_open > 0:
                day_turnover = 0.5 * (buy_notional + sell_notional) / equity_open

        # 6. 当日收盘逐日盯市估值
        nav_t = cash + sum(sh * float(c_row.get(c, 0.0)) for c, sh in holdings.items())
        nav_list.append(nav_t)
        turn_list.append(day_turnover)

    # 汇总日频序列
    res_df = pd.DataFrame(index=dates)
    res_df["Port_NAV"] = nav_list
    res_df["Bench_NAV"] = (bench / bench.iloc[0]).to_numpy()
    res_df["Port_Ret"] = res_df["Port_NAV"].pct_change().fillna(0.0)
    res_df["Bench_Ret"] = res_df["Bench_NAV"].pct_change().fillna(0.0)
    res_df["Excess_Ret"] = res_df["Port_Ret"] - res_df["Bench_Ret"]
    res_df["Excess_NAV"] = (1.0 + res_df["Excess_Ret"]).cumprod()
    res_df["Turnover"] = turn_list

    # 计算绩效指标（剔除第 0 天未建仓日）
    eval_df = res_df.iloc[1:]
    n_days = len(eval_df)

    ann_ret = float(res_df["Port_NAV"].iloc[-1] ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)
    bench_ann_ret = float(res_df["Bench_NAV"].iloc[-1] ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)
    ann_vol = float(eval_df["Port_Ret"].std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    max_dd = float((res_df["Port_NAV"] / res_df["Port_NAV"].cummax() - 1.0).min())

    # 超额绩效（指数增强核心指标）
    ann_excess = float(res_df["Excess_NAV"].iloc[-1] ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0)
    tracking_err = float(eval_df["Excess_Ret"].std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    info_ratio = ann_excess / tracking_err if tracking_err > 0 else np.nan
    excess_max_dd = float((res_df["Excess_NAV"] / res_df["Excess_NAV"].cummax() - 1.0).min())
    ann_turnover = float(eval_df["Turnover"].sum() * (TRADING_DAYS_PER_YEAR / n_days))

    metrics = {
        "Ann_Ret": ann_ret,
        "Bench_Ann": bench_ann_ret,
        "Ann_Excess": ann_excess,
        "Tracking_Err": tracking_err,
        "IR": info_ratio,
        "Sharpe": sharpe,
        "Max_DD": max_dd,
        "Excess_MDD": excess_max_dd,
        "Ann_Turn": ann_turnover,
    }
    return res_df, metrics


def format_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    fmt = df.copy()
    pct_cols = ["Ann_Ret", "Bench_Ann", "Ann_Excess", "Tracking_Err", "Max_DD", "Excess_MDD"]
    for c in pct_cols:
        if c in fmt.columns:
            fmt[c] = fmt[c].map(lambda x: f"{x:.2%}")
    for c in ["IR", "Sharpe"]:
        if c in fmt.columns:
            fmt[c] = fmt[c].map(lambda x: f"{x:.3f}")
    if "Ann_Turn" in fmt.columns:
        fmt["Ann_Turn"] = fmt["Ann_Turn"].map(lambda x: f"{x:.2f}x")
    return fmt


def main():
    open_df = pd.read_parquet(PROCESSED_DIR / "open.parquet")
    close_df = pd.read_parquet(PROCESSED_DIR / "close.parquet")
    buyable_mask = pd.read_parquet(PROCESSED_DIR / "buyable_mask.parquet")
    sellable_mask = pd.read_parquet(PROCESSED_DIR / "sellable_mask.parquet")
    bench_close = pd.read_parquet(PROCESSED_DIR / "benchmark.parquet")["close"]

    model_names = ["EW_Model", "ICIR_Model", "Ridge_Model", "LGBM_Model"]
    signals = {m: pd.read_parquet(SIGNAL_DIR / f"{m}.parquet") for m in model_names}

    # ==================== 实验 1：4 模型中证 800 指增横向对比 ====================
    # 配置：持仓 Top 80，缓冲带 160，双周频(10日)调仓，买0.10% / 卖0.15%
    rows = []
    for m in model_names:
        res_df, metrics = run_index_enhanced_backtest(
            signals[m], open_df, close_df, buyable_mask, sellable_mask, bench_close,
            top_k=80, buffer_k=160, rebalance_period=10, buy_cost=0.0010, sell_cost=0.0015,
        )
        res_df.to_parquet(BT_DIR / f"{m}_nav.parquet")
        metrics["Model"] = m
        rows.append(metrics)

    comp_df = pd.DataFrame(rows).set_index("Model")
    print("\n================ 实验 1：中证 800 指数增强对比 (Top80 / 缓冲160 / 双周调仓 / 实盘扣费) ================")
    print(format_metrics_table(comp_df).to_string())

    # ==================== 实验 2：ICIR_Model 调仓频率与缓冲带消融实验 ====================
    ablation_rows = []
    configs = [
        ("周频_无缓冲 (5d, B=80)", 5, 80),
        ("周频_缓冲带 (5d, B=160)", 5, 160),
        ("双周_无缓冲 (10d, B=80)", 10, 80),
        ("双周_缓冲带 (10d, B=160)", 10, 160),
        ("月频_缓冲带 (20d, B=160)", 20, 160),
    ]
    for label, freq, buf in configs:
        _, m = run_index_enhanced_backtest(
            signals["ICIR_Model"], open_df, close_df, buyable_mask, sellable_mask, bench_close,
            top_k=80, buffer_k=buf, rebalance_period=freq, buy_cost=0.0010, sell_cost=0.0015,
        )
        m["Config"] = label
        ablation_rows.append(m)

    ab_df = pd.DataFrame(ablation_rows).set_index("Config")
    print("\n================ 实验 2：ICIR_Model 降频与缓冲带降换手消融实验 ================")
    print(format_metrics_table(ab_df[["Ann_Ret", "Ann_Excess", "IR", "Excess_MDD", "Ann_Turn"]]).to_string())

    # ==================== 实验 3：费率敏感性压力测试 (ICIR_Model, 双周+缓冲160) ====================
    cost_rows = []
    for bps in (0, 10, 15, 25):
        c = bps / 10000.0
        _, m = run_index_enhanced_backtest(
            signals["ICIR_Model"], open_df, close_df, buyable_mask, sellable_mask, bench_close,
            top_k=80, buffer_k=160, rebalance_period=10, buy_cost=c, sell_cost=c,
        )
        m["One_Way_Cost"] = f"{bps} bps"
        cost_rows.append(m)

    cost_df = pd.DataFrame(cost_rows).set_index("One_Way_Cost")
    print("\n================ 实验 3：交易成本敏感性压力测试 (单边费率) ================")
    print(format_metrics_table(cost_df[["Ann_Ret", "Ann_Excess", "IR", "Excess_MDD", "Ann_Turn"]]).to_string())
    print("===========================================================================")


if __name__ == "__main__":
    main()