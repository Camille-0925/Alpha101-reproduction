# -*- coding: utf-8 -*-
"""
Alpha101 因子实现（精选 9 个，分三大类）
=====================================
全部严格按照 Kakushadze 2015《101 Formulaic Alphas》附录 A.1 的公式复现，
输入为 data_loader 构建的面板字典 panel = {field: DataFrame}。

三大类（与简历口径一致）：
  波动率反转  : Alpha#1, Alpha#18, Alpha#34
  量价背离    : Alpha#2, Alpha#3,  Alpha#6
  短期动量    : Alpha#9, Alpha#19, Alpha#101
"""
import numpy as np
import operators as op


def _fields(panel):
    return (panel["open"], panel["high"], panel["low"], panel["close"],
            panel["volume"], panel["vwap"], panel["returns"])


# ============ 波动率反转 ============
def alpha001(panel):
    """Alpha#1: (rank(ts_argmax(signedpower(returns<0 ? stddev(returns,20):close, 2), 5)) - 0.5)
    收益为负时用 20 日波动率、否则用收盘价的平方，取近 5 日极大值位置后做截面排名——高波动后反转。"""
    _, _, _, close, _, _, returns = _fields(panel)
    inner = op.stddev(returns, 20).where(returns < 0, close)
    return op.rank(op.ts_argmax(op.signedpower(inner, 2.0), 5)) - 0.5


def alpha018(panel):
    """Alpha#18: (-1 * rank((stddev(abs(close-open),5) + (close-open)) + correlation(close,open,10)))
    日内波动(|close-open| 的 5 日波动) + 价差 + 开收相关性，取负——波动放大则看空。"""
    open_, _, _, close, _, _, _ = _fields(panel)
    co = close - open_
    val = (op.stddev(op.abs_(co), 5) + co) + op.correlation(close, open_, 10)
    return -1 * op.rank(val)


def alpha034(panel):
    """Alpha#34: rank((1-rank(stddev(returns,2)/stddev(returns,5))) + (1-rank(delta(close,1))))
    短期/中期波动比 + 昨日涨跌反转。"""
    _, _, _, close, _, _, returns = _fields(panel)
    vol_ratio = op.stddev(returns, 2) / op.stddev(returns, 5)
    return op.rank((1 - op.rank(vol_ratio)) + (1 - op.rank(op.delta(close, 1))))


# ============ 量价背离 ============
def alpha002(panel):
    """Alpha#2: (-1 * correlation(rank(delta(log(volume),2)), rank((close-open)/open), 6))
    成交量变化与日内收益的截面排名在 6 日窗口内的负相关——量价背离。"""
    open_, _, _, close, volume, _, _ = _fields(panel)
    x = op.rank(op.delta(op.log(volume), 2))
    y = op.rank((close - open_) / open_)
    return -1 * op.correlation(x, y, 6)


def alpha003(panel):
    """Alpha#3: (-1 * correlation(rank(open), rank(volume), 10))
    开盘价排名与成交量排名的 10 日负相关。"""
    open_, _, _, _, volume, _, _ = _fields(panel)
    return -1 * op.correlation(op.rank(open_), op.rank(volume), 10)


def alpha006(panel):
    """Alpha#6: (-1 * correlation(open, volume, 10))
    开盘价与成交量的 10 日负相关——最朴素的量价背离。"""
    open_, _, _, _, volume, _, _ = _fields(panel)
    return -1 * op.correlation(open_, volume, 10)


# ============ 短期动量 ============
def alpha009(panel):
    """Alpha#9: 若近 5 日 delta(close,1) 全正(>0)则顺势取 delta，全负则顺势取 delta，否则反向。
    ((0<ts_min(delta(close,1),5)) ? delta : ((ts_max(delta(close,1),5)<0) ? delta : -delta))"""
    _, _, _, close, _, _, _ = _fields(panel)
    d1 = op.delta(close, 1)
    trending = (op.ts_min(d1, 5) > 0) | (op.ts_max(d1, 5) < 0)
    return d1.where(trending, -1 * d1)


def alpha019(panel):
    """Alpha#19: (-1*sign((close-delay(close,7))+delta(close,7))) * (1+rank(1+sum(returns,250)))
    7 日动量方向 × 年度累计收益排名。"""
    _, _, _, close, _, _, returns = _fields(panel)
    mom = op.sign((close - op.delay(close, 7)) + op.delta(close, 7))
    return (-1 * mom) * (1 + op.rank(1 + op.sum_(returns, 250)))


def alpha101(panel):
    """Alpha#101: ((close - open) / ((high - low) + 0.001))
    最朴素的日内动量：实体相对全幅的占比。"""
    open_, high, low, close, _, _, _ = _fields(panel)
    return (close - open_) / ((high - low) + 0.001)


# 因子注册表：名称 -> (函数, 类别)
ALPHAS = {
    "alpha001": (alpha001, "波动率反转"),
    "alpha018": (alpha018, "波动率反转"),
    "alpha034": (alpha034, "波动率反转"),
    "alpha002": (alpha002, "量价背离"),
    "alpha003": (alpha003, "量价背离"),
    "alpha006": (alpha006, "量价背离"),
    "alpha009": (alpha009, "短期动量"),
    "alpha019": (alpha019, "短期动量"),
    "alpha101": (alpha101, "短期动量"),
}


def compute_all(panel):
    """计算全部因子，返回 {name: DataFrame}。"""
    return {name: fn(panel) for name, (fn, _) in ALPHAS.items()}
