# -*- coding: utf-8 -*-
"""
因子预处理流程（去极值 -> 行业市值中性化 -> 截面标准化）
====================================================
全部按交易日做横截面处理，封装为可复用函数接口，便于流水线串联与扩展。

  winsorize_mad : 中位数绝对偏差(MAD)法去极值
  neutralize    : 对行业哑变量 + ln(流通市值) 做截面 OLS 回归取残差
  standardize   : 截面 z-score 标准化
  preprocess    : 串联上述三步的统一入口
"""
import numpy as np
import pandas as pd


def winsorize_mad(factor: pd.DataFrame, k: float = 3.0) -> pd.DataFrame:
    """逐日 MAD 去极值：median ± k * 1.4826 * MAD 截断。"""
    med = factor.median(axis=1)
    mad = (factor.sub(med, axis=0)).abs().median(axis=1)
    scale = 1.4826 * mad
    upper = med + k * scale
    lower = med - k * scale
    return factor.clip(lower=lower, upper=upper, axis=0)


def standardize(factor: pd.DataFrame) -> pd.DataFrame:
    """逐日 z-score 标准化。"""
    mu = factor.mean(axis=1)
    sd = factor.std(axis=1).replace(0, np.nan)
    return factor.sub(mu, axis=0).div(sd, axis=0)


def _build_industry_dummies(columns, industry_map):
    """构造 股票 x 行业 的哑变量矩阵（DataFrame）。"""
    inds = pd.Series({c: industry_map.get(c, "未知") for c in columns})
    dummies = pd.get_dummies(inds).astype(float)  # index=code, columns=industry
    return dummies.reindex(columns)


def neutralize(factor: pd.DataFrame, industry_map: dict, cap: pd.DataFrame) -> pd.DataFrame:
    """对 [行业哑变量, ln(市值)] 做逐日截面回归，返回残差（行业市值中性化后的因子）。"""
    dummies = _build_industry_dummies(factor.columns, industry_map)
    ind_mat = dummies.values  # (N_stock, N_ind)
    log_cap_all = np.log(cap.replace(0, np.nan))

    out = pd.DataFrame(np.nan, index=factor.index, columns=factor.columns)
    codes = factor.columns

    for dt in factor.index:
        y = factor.loc[dt].values.astype(float)
        lc = log_cap_all.loc[dt].values.astype(float) if dt in log_cap_all.index else np.full_like(y, np.nan)
        valid = np.isfinite(y) & np.isfinite(lc)
        if valid.sum() < 20:
            continue
        # 设计矩阵：行业哑变量 + 标准化后的 ln(市值)（哑变量已含截距，故不再单列常数）
        lcz = lc.copy()
        lcz[valid] = (lc[valid] - lc[valid].mean()) / (lc[valid].std() + 1e-12)
        X = np.column_stack([ind_mat[valid], lcz[valid]])
        yy = y[valid]
        # 去掉全 0 的行业列，避免奇异
        nz = X.sum(axis=0) != 0
        Xr = X[:, nz]
        beta, _, _, _ = np.linalg.lstsq(Xr, yy, rcond=None)
        resid = yy - Xr @ beta
        out.loc[dt, codes[valid]] = resid
    return out


def preprocess(factor: pd.DataFrame, industry_map: dict, cap: pd.DataFrame,
               do_winsorize=True, do_neutralize=True, do_standardize=True,
               k: float = 3.0) -> pd.DataFrame:
    """统一预处理入口：去极值 -> 中性化 -> 标准化。各步可单独开关。"""
    f = factor
    if do_winsorize:
        f = winsorize_mad(f, k=k)
    if do_neutralize:
        f = neutralize(f, industry_map, cap)
    if do_standardize:
        f = standardize(f)
    return f
