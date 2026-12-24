from pathlib import Path
import numpy as np
import pandas as pd

from preprocess import preprocess_factor
from evaluator import evaluate_single_factor

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FACTOR_DIR = PROCESSED_DIR / "factors"
FACTOR_DIR.mkdir(parents=True, exist_ok=True)


def load_market_data() -> dict[str, pd.DataFrame | pd.Series]:
    """统一加载预处理宽表数据"""
    data = {
        "open": pd.read_parquet(PROCESSED_DIR / "open.parquet"),
        "high": pd.read_parquet(PROCESSED_DIR / "high.parquet"),
        "low": pd.read_parquet(PROCESSED_DIR / "low.parquet"),
        "close": pd.read_parquet(PROCESSED_DIR / "close.parquet"),
        "volume": pd.read_parquet(PROCESSED_DIR / "volume.parquet"),
        "amount": pd.read_parquet(PROCESSED_DIR / "amount.parquet"),
        "turn": pd.read_parquet(PROCESSED_DIR / "turn.parquet"),
        "ret": pd.read_parquet(PROCESSED_DIR / "ret.parquet"),
        "float_mkt_cap": pd.read_parquet(PROCESSED_DIR / "float_mkt_cap.parquet"),
        "in_pool": pd.read_parquet(PROCESSED_DIR / "in_pool.parquet"),
        "buyable_mask": pd.read_parquet(PROCESSED_DIR / "buyable_mask.parquet"),
        "industry": pd.read_parquet(PROCESSED_DIR / "industry_map.parquet")["industry"],
        "bench_ret": pd.read_parquet(PROCESSED_DIR / "benchmark.parquet")["ret"],
    }
    return data


def compute_all_raw_factors(data: dict) -> dict[str, pd.DataFrame]:
    """
    向量化计算 4 大维度共 10 个经典日频量价因子（均严格仅使用截至 T 日收盘的已知数据）。
    """
    open_df = data["open"]
    close_df = data["close"]
    vol_df = data["volume"]
    amt_df = data["amount"]
    turn_df = data["turn"]
    ret_df = data["ret"]
    bench_ret = data["bench_ret"].reindex(ret_df.index)

    factors = {}

    # ==================== 1. 反转与日内/隔夜拆解 ====================
    # 1.1 传统 20 日收益率
    factors["Ret_20"] = close_df.pct_change(20, fill_method=None)

    # 1.2 日内收益率 20 日均值: Close_t / Open_t - 1 (A股经典强反转)
    intraday_ret = (close_df / open_df.where(open_df > 0) - 1.0).replace([np.inf, -np.inf], np.nan)
    factors["Ret_Intraday_20"] = intraday_ret.rolling(20, min_periods=15).mean()

    # 1.3 隔夜收益率 20 日均值: Open_t / Close_{t-1} - 1 (常含知情交易/动量特征)
    prev_close = close_df.shift(1)
    overnight_ret = (open_df / prev_close.where(prev_close > 0) - 1.0).replace([np.inf, -np.inf], np.nan)
    factors["Ret_Overnight_20"] = overnight_ret.rolling(20, min_periods=15).mean()

    # ==================== 2. 波动率与特质波动率 ====================
    # 2.1 20 日常规收益率标准差
    factors["Std_20"] = ret_df.rolling(20, min_periods=15).std()

    # 2.2 20 日特质波动率 (CAPM 残差标准差的解析闭式解)
    var_i = ret_df.rolling(20, min_periods=15).var()
    var_m = bench_ret.rolling(20, min_periods=15).var().replace(0.0, np.nan)
    cov_im = ret_df.rolling(20, min_periods=15).cov(bench_ret)
    res_var = var_i.sub(cov_im.pow(2).div(var_m, axis=0)).clip(lower=0.0)
    factors["IVOL_20"] = np.sqrt(res_var)

    # ==================== 3. 量价相关性 ====================
    # 3.1 过去 20 日收盘价与换手率的皮尔逊相关系数 (量价背离逻辑)
    factors["Corr_PV_20"] = close_df.rolling(20, min_periods=15).corr(turn_df)

    # 3.2 过去 20 日收益率与对数成交量变化的相关系数
    log_vol_chg = np.log(vol_df.where(vol_df > 0)).diff()
    factors["Corr_RetV_20"] = ret_df.rolling(20, min_periods=15).corr(log_vol_chg)

    # ==================== 4. 流动性与换手率 ====================
    # 4.1 过去 20 日平均换手率
    factors["Turn_20"] = turn_df.rolling(20, min_periods=15).mean()

    # 4.2 异常换手率: 过去 5 日均换手 / 过去 60 日均换手 (取对数使分布对称)
    turn_5 = turn_df.rolling(5, min_periods=4).mean()
    turn_60 = turn_df.rolling(60, min_periods=40).mean()
    abn_ratio = (turn_5 / turn_60.where(turn_60 > 0)).replace([np.inf, -np.inf], np.nan)
    factors["Abn_Turn"] = np.log(abn_ratio.where(abn_ratio > 0))

    # 4.3 Amihud 非流动性因子: mean(|R_t| / Amount_t)
    illiq_daily = ret_df.abs() / amt_df.where(amt_df > 0)
    factors["Amihud_20"] = np.log(illiq_daily.rolling(20, min_periods=15).mean().where(lambda x: x > 0))

    return factors


def calc_factor_correlation_matrix(clean_factors: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """计算各因子在时间序列上的平均截面相关系数矩阵（诊断共线性）"""
    names = list(clean_factors.keys())
    n = len(names)
    corr_mat = pd.DataFrame(np.eye(n), index=names, columns=names)
    for i in range(n):
        for j in range(i + 1, n):
            c = clean_factors[names[i]].corrwith(clean_factors[names[j]], axis=1).mean()
            corr_mat.iloc[i, j] = c
            corr_mat.iloc[j, i] = c
    return corr_mat


def main():
    print("正在加载宽表数据并计算 10 个原始量价因子...")
    data = load_market_data()
    raw_factors = compute_all_raw_factors(data)

    clean_factors = {}
    summary_rows = []

    print("开始逐一执行标准化预处理、落盘及周频单因子检验...")
    for name, raw_f in raw_factors.items():
        clean_f = preprocess_factor(
            raw_f,
            in_pool=data["in_pool"],
            float_mkt_cap=data["float_mkt_cap"],
            industry=data["industry"],
        )
        # 将干净因子落盘，供后续多因子合成 (models.py) 直接读取
        clean_f.to_parquet(FACTOR_DIR / f"{name}.parquet")
        clean_factors[name] = clean_f

        res = evaluate_single_factor(
            clean_f,
            open_df=data["open"],
            buyable_mask=data["buyable_mask"],
            name=name,
            horizon=5,
            n_groups=5,
        )
        ic_s = res["ic_summary"]
        perf = res["perf_table"]

        # 按 IC 方向对齐多空收益（若 IC < 0 则方向为 Q1 - Q5），方便横向对比多空强弱
        direction = 1.0 if ic_s["IC_Mean"] >= 0 else -1.0
        ls_dir_ret = res["group_rets"]["LS_Gross"] * direction
        nav_dir = (1.0 + ls_dir_ret).cumprod()
        periods_per_year = 252 / 5
        ls_dir_ann = float(nav_dir.iloc[-1] ** (periods_per_year / len(ls_dir_ret)) - 1.0)
        ls_dir_sharpe = ls_dir_ann / float(ls_dir_ret.std(ddof=1) * np.sqrt(periods_per_year))

        summary_rows.append({
            "Factor": name,
            "IC_Mean": ic_s["IC_Mean"],
            "ICIR": ic_s["ICIR"],
            "ICIR_Ann": ic_s["ICIR_Ann"],
            "t_stat": ic_s["t_stat"],
            "Win_Rate": ic_s["Win_Rate"],
            "Mono": ic_s["Monotonicity"],
            "Dir_LS_Ann": ls_dir_ann,
            "Dir_LS_Sharpe": ls_dir_sharpe,
            "Top_Turn": perf.loc["Q5" if direction > 0 else "Q1", "Avg_Turnover"],
        })

    summary_df = (
        pd.DataFrame(summary_rows)
        .set_index("Factor")
        .sort_values(by="ICIR_Ann", key=lambda s: s.abs(), ascending=False)
    )

    print("\n==================== 10 个量价单因子全景榜单 (周频, 按|年化ICIR|排序) ====================")
    fmt = summary_df.copy()
    for c in ["IC_Mean", "ICIR", "ICIR_Ann", "t_stat", "Mono", "Dir_LS_Sharpe"]:
        fmt[c] = fmt[c].map(lambda x: f"{x:.3f}")
    for c in ["Win_Rate", "Dir_LS_Ann", "Top_Turn"]:
        fmt[c] = fmt[c].map(lambda x: f"{x:.2%}")
    print(fmt.to_string())

    print("\n==================== 因子平均截面相关性矩阵 (排查共线性) ====================")
    corr_mat = calc_factor_correlation_matrix(clean_factors)
    print(corr_mat.round(2).to_string())
    print("=============================================================================")


if __name__ == "__main__":
    main()