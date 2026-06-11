# -*- coding: utf-8 -*-
"""
Alpha101 算子库（向量化实现）
============================
所有算子的输入/输出均为宽表 DataFrame：index=交易日，columns=股票代码。

约定（与 Kakushadze 2015《101 Formulaic Alphas》附录 A.2 一致）：
  - rank(x)              : 截面排序（按行，对每个交易日做横截面 pct-rank，落在 [0,1]）
  - delay(x, d)          : d 个交易日前的值
  - delta(x, d)          : x - delay(x, d)
  - correlation(x, y, d) : 过去 d 日 x 与 y 的时序相关系数
  - covariance(x, y, d)  : 过去 d 日 x 与 y 的时序协方差
  - stddev(x, d)         : 过去 d 日的时序标准差
  - sum(x, d)            : 过去 d 日滚动求和
  - product(x, d)        : 过去 d 日滚动连乘
  - ts_min/ts_max(x, d)  : 过去 d 日时序最小/最大
  - ts_argmax(x, d)      : 过去 d 日内最大值距今的天数（0=今天）
  - ts_argmin(x, d)      : 过去 d 日内最小值距今的天数
  - ts_rank(x, d)        : 今天的值在过去 d 日中的时序分位
  - scale(x, a)          : 截面缩放，使每行 sum(|x|)=a
  - signedpower(x, a)    : sign(x) * |x|^a
  - decay_linear(x, d)   : 过去 d 日线性衰减加权平均（权重 d, d-1, ..., 1 归一化）
  - 逐元素函数           : abs / log / sign
"""
import numpy as np
import pandas as pd


# ---------- 逐元素 ----------
def abs_(x):
    return x.abs()


def log(x):
    return np.log(x)


def sign(x):
    return np.sign(x)


def signedpower(x, a):
    return np.sign(x) * (np.abs(x) ** a)


# ---------- 截面（按行）----------
def rank(x):
    """横截面百分位排名，落在 (0,1]。"""
    return x.rank(axis=1, pct=True)


def scale(x, a=1.0):
    """按行缩放使 sum(|x|)=a。"""
    denom = x.abs().sum(axis=1).replace(0, np.nan)
    return x.mul(a).div(denom, axis=0)


# ---------- 时序（滚动）----------
def delay(x, d):
    return x.shift(d)


def delta(x, d):
    return x - x.shift(d)


def ts_sum(x, d):
    return x.rolling(d, min_periods=d).sum()


# 论文里写作 sum(x, d)
sum_ = ts_sum


def product(x, d):
    return x.rolling(d, min_periods=d).apply(np.prod, raw=True)


def stddev(x, d):
    return x.rolling(d, min_periods=d).std()


def ts_min(x, d):
    return x.rolling(d, min_periods=d).min()


def ts_max(x, d):
    return x.rolling(d, min_periods=d).max()


# 论文里也写作 min(x, d) / max(x, d)
def min_(x, d):
    return ts_min(x, d)


def max_(x, d):
    return ts_max(x, d)


def ts_argmax(x, d):
    """最大值距今天数：0=今天达到最大，d-1=窗口最早一天。"""
    return x.rolling(d, min_periods=d).apply(lambda a: d - 1 - np.argmax(a), raw=True)


def ts_argmin(x, d):
    return x.rolling(d, min_periods=d).apply(lambda a: d - 1 - np.argmin(a), raw=True)


def ts_rank(x, d):
    """今天值在过去 d 日窗口内的时序分位（0~1）。"""
    def _last_rank(a):
        return (a <= a[-1]).sum() / len(a)
    return x.rolling(d, min_periods=d).apply(_last_rank, raw=True)


def correlation(x, y, d):
    """过去 d 日 x、y 的时序相关系数（按列对齐）。"""
    res = x.rolling(d, min_periods=d).corr(y)
    return res.replace([np.inf, -np.inf], np.nan)


def covariance(x, y, d):
    res = x.rolling(d, min_periods=d).cov(y)
    return res.replace([np.inf, -np.inf], np.nan)


def decay_linear(x, d):
    """线性衰减加权移动平均，权重 (d, d-1, ..., 1) 归一化。"""
    w = np.arange(d, 0, -1, dtype=float)
    w /= w.sum()

    def _wma(a):
        return np.dot(a, w)
    return x.rolling(d, min_periods=d).apply(_wma, raw=True)


def adv(volume, d):
    """过去 d 日平均成交量（adv{d}）。"""
    return volume.rolling(d, min_periods=d).mean()
