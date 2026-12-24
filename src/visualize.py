from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from evaluator import compute_forward_returns, calc_rank_ic, summarize_ic
from backtest import run_index_enhanced_backtest

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FACTOR_DIR = PROCESSED_DIR / "factors"
SIGNAL_DIR = PROCESSED_DIR / "signals"
BT_DIR = PROCESSED_DIR / "backtest"
FIG_DIR = BASE_DIR / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 统一研报绘图风格（支持 Windows 常见中文字体并修复负号显示）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

COLORS = {
    "EW_Model": "#1f77b4",
    "ICIR_Model": "#d62728",
    "Ridge_Model": "#2ca02c",
    "LGBM_Model": "#ff7f0e",
    "Bench": "#7f7f7f",
}

SELECTED_7 = {
    "IVOL_20", "Ret_Intraday_20", "Ret_Overnight_20",
    "Corr_PV_20", "Corr_RetV_20", "Turn_20", "Amihud_20"
}


def load_nav_dict() -> dict[str, pd.DataFrame]:
    models = ["EW_Model", "ICIR_Model", "Ridge_Model", "LGBM_Model"]
    return {m: pd.read_parquet(BT_DIR / f"{m}_nav.parquet") for m in models}


def plot_01_nav_and_excess(navs: dict[str, pd.DataFrame]) -> None:
    """图 1：4 模型绝对净值 vs 中证800基准 + 纯超额收益净值曲线"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})

    bench_nav = navs["ICIR_Model"]["Bench_NAV"]
    ax1.plot(bench_nav.index, bench_nav, label="中证800基准 (CSI 800)", color=COLORS["Bench"], ls="--", lw=1.6)

    for m, df in navs.items():
        lw = 2.0 if m in ("Ridge_Model", "ICIR_Model") else 1.4
        ax1.plot(df.index, df["Port_NAV"], label=m, color=COLORS[m], lw=lw)
        ax2.plot(df.index, df["Excess_NAV"], label=m, color=COLORS[m], lw=lw)

    ax1.set_title("中证 800 指数增强组合净值走势 (Top80 / 缓冲160 / 双周调仓 / 实盘扣费)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("累计净值")
    ax1.legend(loc="upper left", ncol=3, frameon=True, fontsize=9)
    ax1.grid(alpha=0.3)

    ax2.axhline(1.0, color="#444444", ls=":", lw=1.0)
    ax2.set_title("相对中证 800 累计超额净值 (Pure Alpha NAV)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("累计超额净值")
    ax2.legend(loc="upper left", ncol=4, frameon=True, fontsize=9)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_nav_and_excess.png", dpi=300)
    plt.close(fig)


def plot_02_drawdown_and_annual(navs: dict[str, pd.DataFrame]) -> None:
    """图 2：超额动态回撤曲线 + 分年度超额收益对比柱状图，并打印归因数据"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), gridspec_kw={"height_ratios": [1, 1.1]})

    # 上图：Ridge 与 ICIR 的超额水下回撤图
    for m in ("Ridge_Model", "ICIR_Model", "LGBM_Model"):
        ex_nav = navs[m]["Excess_NAV"]
        dd = ex_nav / ex_nav.cummax() - 1.0
        ax1.plot(dd.index, dd, label=f"{m} 超额回撤", color=COLORS[m], lw=1.5)
        if m == "Ridge_Model":
            ax1.fill_between(dd.index, dd, 0, color=COLORS[m], alpha=0.12)

    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax1.set_title("策略相对基准动态超额回撤 (Excess Underwater Plot)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("超额回撤幅度")
    ax1.legend(loc="lower left", fontsize=9)
    ax1.grid(alpha=0.3)

    # 下图：分年度超额收益（按复利计算每年相对超额）
    annual_excess = {}
    annual_bench = {}
    for m in ("EW_Model", "ICIR_Model", "Ridge_Model", "LGBM_Model"):
        df = navs[m].iloc[1:]
        yr_ex = df.groupby(df.index.year)["Excess_Ret"].apply(lambda s: (1.0 + s).prod() - 1.0)
        annual_excess[m] = yr_ex
    df_ref = navs["ICIR_Model"].iloc[1:]
    annual_bench = df_ref.groupby(df_ref.index.year)["Bench_Ret"].apply(lambda s: (1.0 + s).prod() - 1.0)

    ann_df = pd.DataFrame(annual_excess)
    # 仅在图中展示完整或主要年份（排除 2021 年仅 1 个多月的残缺尾段，但在终端全量打印）
    plot_years = [y for y in ann_df.index if y >= 2022]
    ann_plot = ann_df.loc[plot_years]

    x = np.arange(len(plot_years))
    width = 0.2
    for idx, m in enumerate(["EW_Model", "ICIR_Model", "Ridge_Model", "LGBM_Model"]):
        ax2.bar(x + (idx - 1.5) * width, ann_plot[m], width=width, label=m, color=COLORS[m], alpha=0.9)

    ax2.axhline(0.0, color="#333333", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(y) for y in plot_years])
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax2.set_title("各自然年度超额收益率对比 (2022–2026)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("年度超额收益")
    ax2.legend(loc="upper right", ncol=4, fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_drawdown_and_annual.png", dpi=300)
    plt.close(fig)

    # 终端打印：分年度收益表 + 最大超额回撤归因
    ann_report = ann_df.copy()
    ann_report.insert(0, "CSI800_Bench", annual_bench)
    print("\n================ 分年度基准收益与各模型超额收益明细 ================")
    print(ann_report.map(lambda v: f"{v:+.2%}").to_string())

    print("\n================ 最大超额回撤精确归因 (Peak -> Trough) ================")
    for m in ("Ridge_Model", "ICIR_Model"):
        df = navs[m]
        ex_nav = df["Excess_NAV"]
        roll_max = ex_nav.cummax()
        dd = ex_nav / roll_max - 1.0
        trough_dt = dd.idxmin()
        peak_dt = ex_nav.loc[:trough_dt].idxmax()
        mdd = dd.loc[trough_dt]
        bench_chg = df.loc[trough_dt, "Bench_NAV"] / df.loc[peak_dt, "Bench_NAV"] - 1.0
        port_chg = df.loc[trough_dt, "Port_NAV"] / df.loc[peak_dt, "Port_NAV"] - 1.0
        print(
            f"  {m:<11} | 峰值日: {peak_dt.date()} -> 谷底日: {trough_dt.date()} "
            f"| 超额回撤: {mdd:.2%} | 同期策略: {port_chg:+.2%} | 同期中证800: {bench_chg:+.2%}"
        )


def plot_03_factor_ic_and_corr() -> None:
    """图 3：10 个量价因子年化 ICIR 对比 + 因子平均截面相关性热力图"""
    open_df = pd.read_parquet(PROCESSED_DIR / "open.parquet")
    buyable = pd.read_parquet(PROCESSED_DIR / "buyable_mask.parquet").shift(-1, fill_value=False)
    fwd_ret = compute_forward_returns(open_df, horizon=5)

    factor_files = sorted(FACTOR_DIR.glob("*.parquet"))
    factors = {f.stem: pd.read_parquet(f) for f in factor_files}

    icir_dict = {}
    for name, df in factors.items():
        ic = calc_rank_ic(df, fwd_ret, buyable_next=buyable)
        icir_dict[name] = summarize_ic(ic, horizon=5)["ICIR_Ann"]

    icir_s = pd.Series(icir_dict).sort_values(key=lambda s: s.abs(), ascending=True)

    # 计算相关性矩阵
    names = list(icir_s.index)[::-1]
    n = len(names)
    corr_mat = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            c = factors[names[i]].corrwith(factors[names[j]], axis=1).mean()
            corr_mat[i, j] = corr_mat[j, i] = c

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.15]})

    bar_colors = ["#1f77b4" if k in SELECTED_7 else "#bbbbbb" for k in icir_s.index]
    ax1.barh(icir_s.index, icir_s.values, color=bar_colors, edgecolor="#333333", lw=0.6)
    ax1.axvline(0, color="#333333", lw=0.9)
    for idx, val in enumerate(icir_s.values):
        ha = "left" if val >= 0 else "right"
        offset = 0.06 if val >= 0 else -0.06
        ax1.text(val + offset, idx, f"{val:.2f}", va="center", ha=ha, fontsize=8.5)
    ax1.set_xlim(icir_s.min() - 0.65, icir_s.max() + 0.65)
    ax1.set_title("10 个量价因子年化 ICIR (蓝色为入模 7 因子)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("年化 Rank ICIR (周频)")
    ax1.grid(axis="x", alpha=0.3)

    im = ax2.imshow(corr_mat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax2.set_xticks(range(n))
    ax2.set_yticks(range(n))
    ax2.set_xticklabels(names, rotation=45, ha="right", fontsize=8.5)
    ax2.set_yticklabels(names, fontsize=8.5)
    for i in range(n):
        for j in range(n):
            val = corr_mat[i, j]
            txt_color = "white" if abs(val) > 0.55 else "black"
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7.5)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    ax2.set_title("因子平均截面相关性热力图", fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_factor_ic_and_corr.png", dpi=300)
    plt.close(fig)


def plot_04_ablation_and_cost() -> None:
    """图 4：缓冲带降换手消融实验 + 费率敏感性压力测试"""
    open_df = pd.read_parquet(PROCESSED_DIR / "open.parquet")
    close_df = pd.read_parquet(PROCESSED_DIR / "close.parquet")
    buyable = pd.read_parquet(PROCESSED_DIR / "buyable_mask.parquet")
    sellable = pd.read_parquet(PROCESSED_DIR / "sellable_mask.parquet")
    bench_close = pd.read_parquet(PROCESSED_DIR / "benchmark.parquet")["close"]
    sig_icir = pd.read_parquet(SIGNAL_DIR / "ICIR_Model.parquet")

    ab_configs = [
        ("5d\n无缓冲", 5, 80),
        ("5d\n缓冲160", 5, 160),
        ("10d\n无缓冲", 10, 80),
        ("10d\n缓冲160", 10, 160),
        ("20d\n缓冲160", 20, 160),
    ]
    ab_labels, ab_ir, ab_turn = [], [], []
    for lbl, freq, buf in ab_configs:
        _, m = run_index_enhanced_backtest(
            sig_icir, open_df, close_df, buyable, sellable, bench_close,
            top_k=80, buffer_k=buf, rebalance_period=freq, buy_cost=0.0010, sell_cost=0.0015,
        )
        ab_labels.append(lbl)
        ab_ir.append(m["IR"])
        ab_turn.append(m["Ann_Turn"])

    bps_list = [0, 10, 15, 25]
    cost_excess, cost_ir = [], []
    for bps in bps_list:
        c = bps / 10000.0
        _, m = run_index_enhanced_backtest(
            sig_icir, open_df, close_df, buyable, sellable, bench_close,
            top_k=80, buffer_k=160, rebalance_period=10, buy_cost=c, sell_cost=c,
        )
        cost_excess.append(m["Ann_Excess"])
        cost_ir.append(m["IR"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # 左图：双轴展示 IR（柱）与年化换手（折线）
    x1 = np.arange(len(ab_labels))
    bars = ax1.bar(x1, ab_ir, width=0.5, color="#1f77b4", alpha=0.85, label="信息比率 (IR)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(ab_labels, fontsize=9)
    ax1.set_ylabel("信息比率 (IR)", color="#1f77b4")
    ax1.set_ylim(0, max(ab_ir) * 1.25)
    for b, v in zip(bars, ab_ir):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)

    ax1_r = ax1.twinx()
    ax1_r.plot(x1, ab_turn, color="#d62728", marker="o", lw=2.0, label="年化单边换手 (倍)")
    ax1_r.set_ylabel("年化单边换手 (倍)", color="#d62728")
    ax1_r.set_ylim(0, max(ab_turn) * 1.25)
    ax1.set_title("降频与缓冲带消融实验 (ICIR_Model)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    # 右图：单边费率敏感性
    x2 = np.arange(len(bps_list))
    bars2 = ax2.bar(x2, cost_excess, width=0.45, color="#2ca02c", alpha=0.85, label="年化超额收益")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{b} bps" for b in bps_list], fontsize=9.5)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax2.set_ylabel("年化超额收益", color="#2ca02c")
    ax2.set_ylim(0, max(cost_excess) * 1.25)
    for b, v in zip(bars2, cost_excess):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.2%}", ha="center", va="bottom", fontsize=8.5)

    ax2_r = ax2.twinx()
    ax2_r.plot(x2, cost_ir, color="#ff7f0e", marker="s", lw=2.0, label="信息比率 (IR)")
    ax2_r.set_ylabel("信息比率 (IR)", color="#ff7f0e")
    ax2_r.set_ylim(0, max(cost_ir) * 1.25)
    ax2.set_title("单边交易成本敏感性压力测试 (10d, B=160)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_ablation_and_cost.png", dpi=300)
    plt.close(fig)


def main():
    print("正在生成 4 张研报高清图表与归因统计...")
    navs = load_nav_dict()
    plot_01_nav_and_excess(navs)
    plot_02_drawdown_and_annual(navs)
    plot_03_factor_ic_and_corr()
    plot_04_ablation_and_cost()
    print(f"\n全部图表已保存至: {FIG_DIR}")


if __name__ == "__main__":
    main()