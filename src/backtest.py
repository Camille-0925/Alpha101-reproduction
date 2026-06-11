# -*- coding: utf-8 -*-
"""
分层回测与因子评价
================
  - rank_ic        : 逐日 Spearman Rank IC 序列、均值、IC_IR
  - decile_returns : 十分组每组的日收益（检验单调性）
  - long_short     : 多空组合（top decile 多 / bottom decile 空），h 日持仓、扣费后净值
  - evaluate_factor: 给定持仓期，输出 IC/分组/多空全套指标
  - compare_holding: 对比不同持仓期

交易成本：按换手扣双边费率（默认单边 15bp，含佣金+印花税+冲击的粗略估计）。
持仓期 h 的实现：对每日目标权重做 h 日滚动平均（等价于每日换 1/h 仓位、持有 h 日），
这是因子研究中标准的“平滑权重”做法，可得到平滑的日度损益并显著降低换手。
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def forward_return(close: pd.DataFrame, h: int) -> pd.DataFrame:
    """未来 h 日简单收益：close(t+h)/close(t) - 1。"""
    return close.shift(-h) / close - 1.0


def next_day_return(close: pd.DataFrame) -> pd.DataFrame:
    """t 日索引上的“持有至次日”收益：close(t+1)/close(t)-1，避免同期信息错配。"""
    return close.pct_change().shift(-1)


def rank_ic(factor: pd.DataFrame, fwd_ret: pd.DataFrame):
    """逐日横截面 Spearman Rank IC。返回 (ic_series, mean_ic, icir, icir_annual)。"""
    common = factor.index.intersection(fwd_ret.index)
    ic = factor.loc[common].corrwith(fwd_ret.loc[common], axis=1, method="spearman")
    ic = ic.dropna()
    mean_ic = ic.mean()
    icir = mean_ic / ic.std() if ic.std() > 0 else np.nan
    icir_annual = icir * np.sqrt(TRADING_DAYS)
    return ic, mean_ic, icir, icir_annual


def rank_ic_nonoverlap(factor: pd.DataFrame, close: pd.DataFrame, h: int):
    """非重叠 h 日 Rank IC 的信息比率（严谨版，避免重叠日 IC 自相关导致年化高估）。
    每隔 h 个交易日取一次 IC，IC_IR_年化 = mean/std * sqrt(252/h)。"""
    fwd = forward_return(close, h)
    common = factor.index.intersection(fwd.index)
    f = factor.loc[common].iloc[::h]
    r = fwd.loc[common].iloc[::h]
    ic = f.corrwith(r, axis=1, method="spearman").dropna()
    mean_ic, std_ic = ic.mean(), ic.std()
    icir = mean_ic / std_ic if std_ic > 0 else np.nan
    return mean_ic, icir, icir * np.sqrt(TRADING_DAYS / h)


def decile_returns(factor: pd.DataFrame, ret_next: pd.DataFrame, n_groups: int = 10) -> pd.Series:
    """按因子分 n_groups 组，返回每组的平均日收益（等权，次日收益）。"""
    common = factor.index.intersection(ret_next.index)
    f = factor.loc[common]
    r = ret_next.loc[common]
    group_ret = {g: [] for g in range(n_groups)}
    for dt in f.index:
        row = f.loc[dt].dropna()
        if len(row) < n_groups * 2:
            continue
        labels = pd.qcut(row.rank(method="first"), n_groups, labels=False)
        rr = r.loc[dt]
        for g in range(n_groups):
            members = labels.index[labels == g]
            group_ret[g].append(rr.reindex(members).mean())
    means = pd.Series({g: np.nanmean(v) for g, v in group_ret.items()})
    return means * TRADING_DAYS  # 年化


def _smoothed_weights(factor: pd.DataFrame, h: int, top_q: float = 0.1) -> pd.DataFrame:
    """构造多空目标权重并做 h 日平滑。多头(top decile)权重和=+1，空头(bottom)和=-1。"""
    w = pd.DataFrame(0.0, index=factor.index, columns=factor.columns)
    for dt in factor.index:
        row = factor.loc[dt].dropna()
        n = len(row)
        if n < 20:
            continue
        k = max(1, int(round(n * top_q)))
        order = row.sort_values()
        shorts = order.index[:k]
        longs = order.index[-k:]
        w.loc[dt, longs] = 1.0 / k
        w.loc[dt, shorts] = -1.0 / k
    if h > 1:
        w = w.rolling(h, min_periods=1).mean()
    return w


def long_short(factor: pd.DataFrame, ret_next: pd.DataFrame, h: int,
               fee_one_way: float = 0.0015, top_q: float = 0.1):
    """多空组合回测。返回指标 dict 与净值曲线。"""
    w = _smoothed_weights(factor, h, top_q)
    common = w.index.intersection(ret_next.index)
    w = w.loc[common]
    r = ret_next.loc[common].reindex(columns=w.columns)

    # w(t) 为 t 日收盘后持仓，r(t) 已是 t->t+1 的持有收益（next_day_return）
    gross = (w * r).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    cost = turnover * fee_one_way
    net = (gross - cost).dropna()

    equity = (1 + net).cumprod()
    n = len(net)
    ann_return = equity.iloc[-1] ** (TRADING_DAYS / n) - 1 if n > 0 else np.nan
    ann_vol = net.std() * np.sqrt(TRADING_DAYS)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
    dd = (equity / equity.cummax() - 1)
    max_dd = dd.min()
    avg_turnover = turnover.mean()

    return {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "avg_daily_turnover": avg_turnover,
        "n_days": n,
    }, equity


def evaluate_factor(factor: pd.DataFrame, close: pd.DataFrame, h: int,
                    fee_one_way: float = 0.0015):
    """单因子在持仓期 h 下的全套评价。

    因子方向统一：先按 5 日 Rank IC 的符号把因子调成正向（IC>0），
    使多空恒为“多高分组、空低分组”，便于跨因子比较。报告的 rank_ic 为正向后的值。
    """
    fwd = forward_return(close, h)
    ret_next = next_day_return(close)
    _, mean_ic0, _, _ = rank_ic(factor, fwd)
    direction = 1.0 if mean_ic0 >= 0 else -1.0
    factor = factor * direction
    ic, mean_ic, icir, icir_ann = rank_ic(factor, fwd)
    _, icir_no, icir_no_ann = rank_ic_nonoverlap(factor, close, h)
    ls_stats, equity = long_short(factor, ret_next, h, fee_one_way)
    deciles = decile_returns(factor, ret_next)
    return {
        "rank_ic": mean_ic,
        "direction": direction,
        "icir": icir,
        "icir_annual": icir_ann,
        "icir_nonoverlap": icir_no,
        "icir_nonoverlap_annual": icir_no_ann,
        "ann_return": ls_stats["ann_return"],
        "ann_vol": ls_stats["ann_vol"],
        "sharpe": ls_stats["sharpe"],
        "max_drawdown": ls_stats["max_drawdown"],
        "avg_daily_turnover": ls_stats["avg_daily_turnover"],
        "n_days": ls_stats["n_days"],
        "_ic_series": ic,
        "_equity": equity,
        "_deciles": deciles,
    }


def compare_holding(factor: pd.DataFrame, close: pd.DataFrame, holdings=(1, 3, 5, 10),
                    fee_one_way: float = 0.0015) -> pd.DataFrame:
    """对比不同持仓期的核心指标。"""
    rows = {}
    for h in holdings:
        res = evaluate_factor(factor, close, h, fee_one_way)
        rows[h] = {k: v for k, v in res.items() if not k.startswith("_")}
    df = pd.DataFrame(rows).T
    df.index.name = "holding_days"
    return df
