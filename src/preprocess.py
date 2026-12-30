from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def winsorize_mad(factor: pd.DataFrame, n_sigma: float = 3.0) -> pd.DataFrame:
    """
    截面 MAD (Median Absolute Deviation) 去极值。
    对每个交易日横截面计算中位数 m 与 MAD，将值截断至 [m - n*1.4826*MAD, m + n*1.4826*MAD]。
    """
    median = factor.median(axis=1)
    mad = factor.sub(median, axis=0).abs().median(axis=1)
    # 防止某日横截面 MAD 为 0（例如大量重复值）导致把整行压成一个常数
    scaled_mad = (1.4826 * mad).replace(0.0, np.nan)

    lower = median - n_sigma * scaled_mad
    upper = median + n_sigma * scaled_mad
    return factor.clip(lower=lower, upper=upper, axis=0)


def fill_missing_by_industry(
    factor: pd.DataFrame,
    industry: pd.Series,
    in_pool: pd.DataFrame,
) -> pd.DataFrame:
    """
    截面缺失值填充：仅针对池内股票，优先用当日同行业中位数填充，
    若某行业当日全缺失，则回退用当日全市场截面中位数填充。
    """
    ind_clean = industry.reindex(factor.columns).replace("", "Unknown").fillna("Unknown")

    # 按行业分组计算每日中位数并广播回原形状（逐列分组）
    ind_medians = factor.T.groupby(ind_clean).transform("median").T
    filled = factor.fillna(ind_medians)

    # 同行业全缺失时，用当日全截面中位数填充
    cross_median = filled.median(axis=1)
    filled = filled.T.fillna(cross_median).T

    # 严格保持池外为 NaN，避免污染后续截面统计
    return filled.where(in_pool)


def neutralize_industry_size(
    factor: pd.DataFrame,
    float_mkt_cap: pd.DataFrame,
    industry: pd.Series,
) -> pd.DataFrame:
    """
    截面 OLS 行业 + 对数流通市值中性化，返回残差宽表。
    模型: f_i = beta * ln(FloatMktCap_i) + sum_k (gamma_k * D_{i,k}) + eps_i
    """
    # 对齐索引与列
    log_cap = np.log(float_mkt_cap.where(float_mkt_cap > 0)).reindex_like(factor)
    ind_clean = industry.reindex(factor.columns).replace("", "Unknown").fillna("Unknown")

    # 预先构造行业哑变量矩阵 (n_stocks, n_industries)
    ind_dummies = pd.get_dummies(ind_clean, dtype=float).to_numpy()

    f_vals = factor.to_numpy(dtype=float)
    c_vals = log_cap.to_numpy(dtype=float)
    res_vals = np.full_like(f_vals, np.nan, dtype=float)

    n_days = f_vals.shape[0]
    for t in range(n_days):
        y = f_vals[t]
        cap = c_vals[t]
        valid = np.isfinite(y) & np.isfinite(cap)

        # 有效样本太少则跳过当日
        if valid.sum() < 30:
            continue

        y_v = y[valid]
        cap_v = cap[valid]
        # 对当日对数市值做中心化，提升矩阵数值稳定性
        cap_v = cap_v - cap_v.mean()

        # 仅保留当日实际有股票存在的行业列，防止全 0 列引起秩亏
        d_v = ind_dummies[valid]
        active_cols = d_v.sum(axis=0) > 0
        # d_v[:, active_cols]：只保留有效行业列
        X = np.column_stack([cap_v, d_v[:, active_cols]])

        # 最小二乘求解 beta 并计算正交残差
        beta, _, _, _ = np.linalg.lstsq(X, y_v, rcond=None)
        res_vals[t, valid] = y_v - X @ beta

    return pd.DataFrame(res_vals, index=factor.index, columns=factor.columns)


def standardize_zscore(factor: pd.DataFrame) -> pd.DataFrame:
    """截面 Z-Score 标准化，使每个交易日横截面均值为 0、标准差为 1"""
    mean = factor.mean(axis=1)
    std = factor.std(axis=1).replace(0.0, np.nan)
    return factor.sub(mean, axis=0).div(std, axis=0)


def preprocess_factor(
    raw_factor: pd.DataFrame,
    in_pool: pd.DataFrame,
    float_mkt_cap: pd.DataFrame,
    industry: pd.Series,
    n_sigma: float = 3.0,
    fill_na: bool = True,
    neutralize: bool = True,
) -> pd.DataFrame:
    """
    标准单因子预处理流水线：
    1. 仅保留股票池内样本 (in_pool)
    2. MAD 去极值
    3. 行业中位数填充缺失值 (可选)
    4. 行业 + 对数市值 OLS 中性化 (可选)
    5. Z-Score 标准化
    """
    f = raw_factor.where(in_pool)
    f = winsorize_mad(f, n_sigma=n_sigma)

    if fill_na:
        f = fill_missing_by_industry(f, industry=industry, in_pool=in_pool)

    if neutralize:
        f = neutralize_industry_size(f, float_mkt_cap=float_mkt_cap, industry=industry)

    f = standardize_zscore(f)
    return f.where(in_pool)


if __name__ == "__main__":
    # ==================== 快速自检：用 20 日反转因子验证正交性 ====================
    close = pd.read_parquet(PROCESSED_DIR / "close.parquet")
    in_pool = pd.read_parquet(PROCESSED_DIR / "in_pool.parquet")
    mkt_cap = pd.read_parquet(PROCESSED_DIR / "float_mkt_cap.parquet")
    industry = pd.read_parquet(PROCESSED_DIR / "industry_map.parquet")["industry"]

    raw_ret20 = close.pct_change(20, fill_method=None)
    clean_ret20 = preprocess_factor(raw_ret20, in_pool, mkt_cap, industry)

    # 随机抽取最后 1 个交易日检查数学性质
    last_day = clean_ret20.index[-1]
    s = clean_ret20.loc[last_day].dropna()
    log_cap_last = np.log(mkt_cap.loc[last_day]).reindex(s.index)
    ind_last = industry.reindex(s.index).replace("", "Unknown").fillna("Unknown")

    print("================ 预处理模块数学性质自检 ================")
    print(f"检验截面日期: {last_day.date()} (有效股票数: {len(s)})")
    print(f"截面均值 (应 ≈ 0): {s.mean():.6f}")
    print(f"截面标准差 (应 ≈ 1): {s.std():.6f}")
    print(f"与对数市值的相关性 (应 ≈ 0): {s.corr(log_cap_last):.6f}")
    print(f"各行业均值的最大绝对值 (应 ≈ 0): {s.groupby(ind_last).mean().abs().max():.6f}")
    print("========================================================")