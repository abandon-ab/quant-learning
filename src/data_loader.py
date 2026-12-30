import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import baostock as bs
import akshare as ak
from tqdm import tqdm

# ==============================配置全局==========================
START_DATE = "2019-01-01"
END_DATE = "2026-12-23"

BASE_DIR = Path(__file__).resolve().parent.parent       # 获取当前 Python 文件所在目录的上两级目录的绝对路径 并 保存到 BASE_DIR
RAW_STOCK_DIR = BASE_DIR / "data" / "raw" / "stocks"
RAW_META_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# 确保目录存在
for d in [RAW_STOCK_DIR, RAW_META_DIR, PROCESSED_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def get_trading_dates(start_date: str, end_date: str) -> list[str]:
    """获取区间内所有 A 股交易日"""
    rs = bs.query_trade_dates(start_date=start_date, end_date=end_date)
    dates = []
    while (rs.error_code == "0") and rs.next():
        row = rs.get_row_data()     # 获取一整行数据
        if row[1] == "1":  # row[0] 是日期，row[1] 是交易日标记（is_trading_day），"1" 代表当天开市，"0" 代表休市
            dates.append(row[0])
    return dates


def fetch_dynamic_csi800_pool(trading_dates: list[str]) -> tuple[list[str], pd.DataFrame]:
    """
    按半年度（每年6月、12月中下旬调样后）拉取沪深300+中证500历史成分股。
    返回：
      1. union_codes: 历史出现过的所有股票代码
      2. pool_df: 每日成分股布尔宽表 (index=date, columns=code)，严格无前视偏差
    """
    cache_path = RAW_META_DIR / "csi800_snapshots.parquet"
    td_series = pd.Series(pd.to_datetime(trading_dates))

    # 选取起始首日 + 每年6月、12月最后一个交易日作为成分股快照日
    snapshot_dates = [trading_dates[0]]
    for year in range(int(START_DATE[:4]), int(END_DATE[:4]) + 1):
        for month in (6, 12):
            sub = td_series[(td_series.dt.year == year) & (td_series.dt.month == month)]
            if not sub.empty:
                snapshot_dates.append(sub.iloc[-1].strftime("%Y-%m-%d"))
    snapshot_dates = sorted(set(snapshot_dates))

    if cache_path.exists():
        snap_df = pd.read_parquet(cache_path)
    else:
        records = []
        print(f"正在拉取 {len(snapshot_dates)} 个时间截面的中证800历史成分股...")
        for dt in tqdm(snapshot_dates):
            codes_dt = set()
            for query_fn in (bs.query_hs300_stocks, bs.query_zz500_stocks):
                rs = query_fn(date=dt)
                while (rs.error_code == "0") and rs.next():
                    codes_dt.add(rs.get_row_data()[1])      # 获取股票代码并添加到集合中
            for c in codes_dt:
                records.append({"snapshot_date": dt, "code": c})
        snap_df = pd.DataFrame(records)
        snap_df.to_parquet(cache_path, index=False)

    union_codes = sorted(snap_df["code"].unique().tolist())

    # 将半年度快照映射到每个交易日（向前填充：某日仅使用该日及之前已知的成分股名单）
    snap_pivot = (
        snap_df.assign(in_pool=True)
        .pivot(index="snapshot_date", columns="code", values="in_pool")     # 将长表转换成宽表，可以想一下第一列为日期，后面的列为股票代码，值为是否在池子中
        .reindex(columns=union_codes)  # 如果某列在 union_codes 里但原表没有，会自动补出这列并填 NaN；如果原表有多余的列不在 union_codes 里，会被删掉；列的顺序严格按 union_codes（前面已 sorted(...) 排过序）排列。
        .fillna(False)
    )
    snap_pivot.index = pd.to_datetime(snap_pivot.index)

    full_idx = pd.to_datetime(trading_dates)
    pool_mask = snap_pivot.reindex(full_idx, method="ffill").fillna(False)      # 可以想象成一个右连续的阶梯函数
    print(f"中证800历史成分股并集共 {len(union_codes)} 只股票。")
    return union_codes, pool_mask


def _reconnect_baostock(retry_wait: float = 2.0) -> None:
    """断开并重新登录 BaoStock"""
    try:
        bs.logout()
    except Exception:
        pass
    time.sleep(retry_wait)
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"BaoStock 重连失败: {lg.error_msg}")

    
def download_all_stocks(codes: list[str], start_date: str, end_date: str) -> None:
    """
    抓取个股日频后复权行情（支持断点续传与断线重连，已下载的股票自动跳过）。
    adjustflag='1' 为后复权，适合计算真实复权收益且不会出现负股价。
    """
    fields = "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,peTTM,pbMRQ,isST"
    num_cols = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg", "peTTM", "pbMRQ"]

    print(f"开始拉取/校验 {len(codes)} 只股票日线数据...")
    for code in tqdm(codes):
        file_path = RAW_STOCK_DIR / f"{code}.parquet"
        if file_path.exists():
            continue

        rows, fields_ok = [], []
        for attempt in range(2):
            rs = bs.query_history_k_data_plus(
                code,
                fields,
                start_date=start_date,
                end_date=end_date,
                frequency="d",      # frequency：数据类型，默认为d，日k线；d=日k线、w=周、m=月、5=5分钟、15=15分钟、30=30分钟、60=60分钟k线数据，不区分大小写；
                adjustflag="1",     # 复权类型，默认不复权：3；1：后复权；2：前复权。已支持分钟线、日线、周线、月线前后复权。 
            )
            rows = []
            while (rs.error_code == "0") and rs.next():
                rows.append(rs.get_row_data())
            if rs.error_code == "0" and rows:
                fields_ok = rs.fields
                break
            _reconnect_baostock()
        else:
            print(f"跳过 {code} (code={rs.error_code}, msg={rs.error_msg})")
            continue

        df = pd.DataFrame(rows, columns=fields_ok)

        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["tradestatus"] = pd.to_numeric(df["tradestatus"], errors="coerce").fillna(0).astype(int)     # 1 表示正常交易、0 表示停牌
        df["isST"] = pd.to_numeric(df["isST"], errors="coerce").fillna(0).astype(int)                   # 1 表示 ST 股、0 表示非 ST 股
        df.to_parquet(file_path, index=False)
        

def download_industry_and_benchmark(start_date: str, end_date: str) -> None:
    """拉取行业分类与中证800/中证500基准指数（带重连与空结果校验）"""
    # 1. 行业分类（若文件不存在或为空表则重新拉取）
    ind_path = RAW_META_DIR / "stock_industry.parquet"
    need_ind = (not ind_path.exists()) or pd.read_parquet(ind_path).empty
    if need_ind:
        rows, fields = [], []
        for _ in range(2):
            rs = bs.query_stock_industry()
            rows = []
            while (rs.error_code == "0") and rs.next():
                rows.append(rs.get_row_data())
            if rs.error_code == "0" and rows:
                fields = rs.fields
                break
            print(f"行业分类拉取异常 (code={rs.error_code}, msg={rs.error_msg})，重连中...")
            _reconnect_baostock()
        if not rows:
            raise RuntimeError("行业分类拉取失败，请检查网络后重试。")
        ind_df = pd.DataFrame(rows, columns=fields)
        ind_df.to_parquet(ind_path, index=False)
        print(f"行业分类已保存，共 {len(ind_df)} 条记录。")

    # 2. 基准指数（优先 AKShare 新接口，失败则重连 BaoStock 拉取中证500）
    bench_path = PROCESSED_DIR / "benchmark.parquet"
    if not bench_path.exists():
        ak_ok = False
        try:
            # 根据第 2 步 ak.interface_info("index_zh_daily_sina") 的输出核对参数和列名
            b_df = ak.index_zh_daily_sina(symbol="sh000906")
            if b_df is None or b_df.empty or not {"date", "open", "close"}.issubset(b_df.columns):      # 最后一个条件表示是否同时包含 "date"、"open"、"close" 这三个必需的列名
                raise ValueError(f"返回为空或缺少必要列，实际列为: {None if b_df is None else list(b_df.columns)}")
            b_df["date"] = pd.to_datetime(b_df["date"])
            for c in ["open", "close"]:
                b_df[c] = pd.to_numeric(b_df[c], errors="coerce")
            b_df = (
                b_df[(b_df["date"] >= start_date) & (b_df["date"] <= end_date)]
                .set_index("date")
                .sort_index()
            )
            if b_df.empty:
                raise ValueError("筛选日期区间后数据为空")
            b_df["ret"] = b_df["close"].pct_change()
            b_df[["open", "close", "ret"]].to_parquet(bench_path)       # 以 Parquet 格式保存到硬盘的 bench_path 路径
            print("基准指数 (sh000906 中证800) 已通过 AKShare 保存。")
            ak_ok = True
        except Exception as e:
            print(f"AKShare 拉取基准失败 ({e})，重连并回退至 BaoStock 拉取中证500 (sh.000905)...")

        if not ak_ok:
            rows, fields = [], []
            for attempt in range(3):
                _reconnect_baostock()
                rs = bs.query_history_k_data_plus(
                    "sh.000905",
                    "date,open,close,pctChg",
                    start_date=start_date,
                    end_date=end_date,
                    frequency="d",
                )
                rows = []
                while (rs.error_code == "0") and rs.next():
                    rows.append(rs.get_row_data())
                if rs.error_code == "0" and rows:
                    fields = rs.fields
                    break
                print(f"第 {attempt + 1} 次拉取 sh.000905 失败 (code={rs.error_code}, msg={rs.error_msg})")

            if not rows:
                raise RuntimeError("BaoStock 拉取基准指数 sh.000905 失败，请稍后重试。")

            b_df = pd.DataFrame(rows, columns=fields)
            b_df["date"] = pd.to_datetime(b_df["date"])
            for c in ["open", "close", "pctChg"]:
                b_df[c] = pd.to_numeric(b_df[c], errors="coerce")
            b_df = b_df.set_index("date").sort_index()
            b_df["ret"] = b_df["pctChg"] / 100.0
            b_df[["open", "close", "ret"]].to_parquet(bench_path)
            print("基准指数 (sh.000905 中证500) 已通过 BaoStock 保存。")


def build_wide_tables(trading_dates: list[str], pool_mask: pd.DataFrame) -> None:
    """将所有个股 parquet 拼接并转换为对齐的宽表，同时生成可交易掩码"""
    print("正在合并宽表并计算衍生字段...")
    files = sorted(RAW_STOCK_DIR.glob("*.parquet"))
    dfs = [pd.read_parquet(f) for f in files]
    panel = pd.concat(dfs, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])

    # 反推近似流通市值：流通市值 ≈ 成交额 / (换手率 / 100)
    valid_turn = panel["turn"].where(panel["turn"] > 0)
    panel["float_mkt_cap"] = panel["amount"] / (valid_turn / 100.0)

    full_idx = pd.to_datetime(trading_dates)
    all_codes = sorted(panel["code"].unique().tolist())

    fields_to_pivot = [
        "open", "high", "low", "close", "preclose",
        "volume", "amount", "turn", "pctChg",
        "float_mkt_cap", "tradestatus", "isST"
    ]

    wide = {}
    for col in fields_to_pivot:
        w = panel.pivot(index="date", columns="code", values=col)
        w = w.reindex(index=full_idx, columns=all_codes)
        wide[col] = w

    # 对停牌日的流通市值做短窗口前向填充（最多5个交易日），防止无谓缺失
    wide["float_mkt_cap"] = wide["float_mkt_cap"].ffill(limit=5)
    # 收益率统一转为小数形式
    wide["ret"] = wide["pctChg"] / 100.0

    # ==================== 生成可交易掩码 ====================
    # 1. 非停牌且有成交、非 ST
    not_suspended = (wide["tradestatus"] == 1) & (wide["volume"] > 0)
    not_st = wide["isST"] == 0

    # 2. 剔除上市不满 60 个交易日的新股（按有效收盘价累计天数判断）
    listed_days = wide["close"].notna().cumsum()
    mature_stock = listed_days >= 60

    # 3. 区分 10% 与 20% 涨跌停板（科创板688全时段20%；创业板300自2020-08-24起20%）
    limit_df = pd.DataFrame(0.10, index=full_idx, columns=all_codes)
    is_kcb = [c.startswith("sh.688") for c in all_codes]
    is_cyb = [c.startswith("sz.300") or c.startswith("sz.301") for c in all_codes]
    limit_df.loc[:, is_kcb] = 0.20
    limit_df.loc[limit_df.index >= "2020-08-24", is_cyb] = 0.20

    # 开盘相对昨收涨幅（用于判断 T+1 开盘撮合是否被一字涨跌停锁死）
    open_ret = wide["open"] / wide["preclose"] - 1.0
    not_limit_up_open = open_ret < (limit_df - 0.005)
    not_limit_down_open = open_ret > -(limit_df - 0.005)

    # 对齐动态成分股掩码
    pool_aligned = pool_mask.reindex(index=full_idx, columns=all_codes).fillna(False)

    # 最终保存三个核心布尔宽表
    wide["in_pool"] = pool_aligned
    wide["buyable_mask"] = pool_aligned & not_suspended & not_st & mature_stock & not_limit_up_open
    wide["sellable_mask"] = not_suspended & not_limit_down_open  # 卖出不限制是否在当前成分股池内

    # 落盘保存
    save_keys = [
        "open", "high", "low", "close", "preclose", "volume", "amount",
        "turn", "ret", "float_mkt_cap", "in_pool", "buyable_mask", "sellable_mask"
    ]
    for k in save_keys:
        wide[k].to_parquet(PROCESSED_DIR / f"{k}.parquet")

    # 保存对齐后的行业映射表（code -> industry）
    ind_df = pd.read_parquet(RAW_META_DIR / "stock_industry.parquet")
    ind_map = ind_df.set_index("code")["industry"].reindex(all_codes).fillna("Unknown")
    ind_map.to_frame("industry").to_parquet(PROCESSED_DIR / "industry_map.parquet")

    run_data_health_check(wide)


def run_data_health_check(wide: dict[str, pd.DataFrame]) -> None:
    """数据落盘后的自动化体检"""
    close = wide["close"]
    in_pool = wide["in_pool"]
    buyable = wide["buyable_mask"]

    print("\n================ 数据底座体检报告 ================")
    print(f"时间区间: {close.index.min().date()} 至 {close.index.max().date()} (共 {len(close)} 个交易日)")
    print(f"股票并集数: {close.shape[1]} 只")
    print(f"日均成分股数 (in_pool): {in_pool.sum(axis=1).mean():.1f} 只")
    print(f"日均开盘可买股票数 (buyable_mask): {buyable.sum(axis=1).mean():.1f} 只")

    # 检查池内股票的关键字段缺失率
    for field in ["close", "turn", "float_mkt_cap", "ret"]:
        pool_missing = (wide[field].isna() & in_pool).sum().sum() / in_pool.sum().sum()
        print(f"池内 {field:<14} 缺失率: {pool_missing:.2%}")

    # 检查极端异常收益率（绝对值 > 25%，用于排查复权跳空或新股首日残留）
    extreme_ret = (wide["ret"].abs() > 0.25) & buyable
    print(f"可买池内极端日收益(|ret|>25%)样本数: {int(extreme_ret.sum().sum())}")
    print("==================================================")

    
def main():
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"BaoStock 登录失败: {lg.error_msg}")

    try:
        t0 = time.time()
        trading_dates = get_trading_dates(START_DATE, END_DATE)
        union_codes, pool_mask = fetch_dynamic_csi800_pool(trading_dates)
        download_all_stocks(union_codes, START_DATE, END_DATE)
        download_industry_and_benchmark(START_DATE, END_DATE)
        build_wide_tables(trading_dates, pool_mask)
        print(f"全部数据流程完成，耗时 {(time.time() - t0) / 60:.1f} 分钟。")
    finally:
        bs.logout()


if __name__ == "__main__":
    main()