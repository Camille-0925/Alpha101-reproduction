# -*- coding: utf-8 -*-
"""
数据下载与加载模块
=================
通过 akshare 的 sina / 申万接口下载沪深300成分股的真实日线数据、申万一级行业分类，
并组织成回测所需的宽表（日期 x 股票）面板。

数据通路说明（针对海外 IP 实测可用的接口）：
  - 成分股列表 : ak.index_stock_cons('000300')          (sina)
  - 日线行情   : ak.stock_zh_a_daily(symbol, adjust='qfq') (sina, 前复权)
                 自带 amount(成交额) 与 outstanding_share(流通股本)
  - 行业分类   : ak.sw_index_first_info() + ak.index_component_sw(code) (申万)

字段衍生：
  - vwap   = amount / volume        （成交量加权均价的近似）
  - 流通市值 = close * outstanding_share
  - returns = close.pct_change()
"""
import os
import time
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PANEL_PATH = os.path.join(DATA_DIR, "panel.pkl")
INDUSTRY_PATH = os.path.join(DATA_DIR, "industry.csv")

# 数据字段（面板维度）
FIELDS = ["open", "high", "low", "close", "volume", "amount", "vwap", "cap", "returns"]


def _to_sina_symbol(code: str) -> str:
    """6位代码 -> sina 代码（sh/sz 前缀）。"""
    code = str(code).zfill(6)
    if code.startswith(("5", "6", "9")):
        return "sh" + code
    return "sz" + code


def get_index_members(index_code="000300"):
    """指数成分股 6 位代码列表。000300=沪深300, 000905=中证500。"""
    import akshare as ak
    df = ak.index_stock_cons(symbol=index_code)
    return [str(c).zfill(6) for c in df["品种代码"].tolist()]


def get_universe(index_codes=("000300", "000905")):
    """多指数成分股并集，作为回测股票池。"""
    members = []
    for code in index_codes:
        members += get_index_members(code)
    return sorted(set(members))


def get_industry_map(members):
    """返回 {6位代码: 申万一级行业名称}。仅保留落在 members 内的股票。"""
    import akshare as ak
    if os.path.exists(INDUSTRY_PATH):
        s = pd.read_csv(INDUSTRY_PATH, dtype={"code": str})
        return dict(zip(s["code"].str.zfill(6), s["industry"]))

    members_set = set(members)
    info = ak.sw_index_first_info()
    mapping = {}
    for _, row in info.iterrows():
        code = str(row["行业代码"]).split(".")[0]  # 801010.SI -> 801010
        name = row["行业名称"]
        for attempt in range(3):
            try:
                cons = ak.index_component_sw(symbol=code)
                for c in cons["证券代码"].tolist():
                    c = str(c).zfill(6)
                    if c in members_set:
                        mapping[c] = name
                break
            except Exception as e:
                print(f"  [industry] {name}({code}) retry {attempt+1}: {type(e).__name__}")
                time.sleep(1.5)
        time.sleep(0.3)

    out = pd.DataFrame({"code": list(mapping.keys()), "industry": list(mapping.values())})
    os.makedirs(DATA_DIR, exist_ok=True)
    out.to_csv(INDUSTRY_PATH, index=False)
    print(f"  [industry] 映射 {len(mapping)}/{len(members)} 只股票到 {out['industry'].nunique()} 个行业")
    return mapping


def _download_one(code, start, end, retries=3):
    import akshare as ak
    sym = _to_sina_symbol(code)
    for attempt in range(retries):
        try:
            df = ak.stock_zh_a_daily(symbol=sym, start_date=start, end_date=end, adjust="qfq")
            if df is None or df.empty:
                return None
            df = df.rename(columns={"date": "date"})
            df["date"] = pd.to_datetime(df["date"])
            return df
        except Exception as e:
            if attempt == retries - 1:
                print(f"  [daily] {code} FAIL: {type(e).__name__} {str(e)[:60]}")
            time.sleep(1.0 + attempt)
    return None


def download_all(start="20180101", end="20241231"):
    """下载全部成分股日线到 data/raw/{code}.csv（断点续传：已存在则跳过）。"""
    os.makedirs(RAW_DIR, exist_ok=True)
    members = get_universe(("000300", "000905"))
    print(f"沪深300+中证500 并集 {len(members)} 只，下载区间 {start}~{end}")

    get_industry_map(members)  # 预先拉行业映射并缓存

    ok, skip, fail = 0, 0, 0
    for i, code in enumerate(members, 1):
        path = os.path.join(RAW_DIR, f"{code}.csv")
        if os.path.exists(path):
            skip += 1
            continue
        df = _download_one(code, start, end)
        if df is not None and len(df) > 0:
            df.to_csv(path, index=False)
            ok += 1
        else:
            fail += 1
        if i % 25 == 0:
            print(f"  进度 {i}/{len(members)}  新下载{ok} 跳过{skip} 失败{fail}")
        time.sleep(0.2)
    print(f"下载完成：新下载{ok} 跳过{skip} 失败{fail}")


def build_panel(min_obs=400):
    """把 data/raw/*.csv 组装成 {field: DataFrame(index=date, columns=code)} 面板并缓存。"""
    files = [f for f in os.listdir(RAW_DIR) if f.endswith(".csv")]
    frames = {}
    for f in files:
        code = f[:-4]
        df = pd.read_csv(os.path.join(RAW_DIR, f), parse_dates=["date"]).set_index("date")
        if len(df) < min_obs:
            continue
        df = df[~df.index.duplicated(keep="last")].sort_index()
        vol = df["volume"].astype(float).replace(0, np.nan)
        df["vwap"] = df["amount"].astype(float) / vol
        df["cap"] = (df["close"] * df["outstanding_share"]).astype(float)
        df["returns"] = df["close"].pct_change()
        frames[code] = df

    panel = {}
    for field in ["open", "high", "low", "close", "volume", "amount", "vwap", "cap", "returns"]:
        panel[field] = pd.DataFrame({code: frames[code][field] for code in frames}).sort_index()

    # 对齐到所有股票的并集交易日，按列(股票)保留
    os.makedirs(DATA_DIR, exist_ok=True)
    pd.to_pickle(panel, PANEL_PATH)
    print(f"面板构建完成：{len(frames)} 只股票，{panel['close'].shape[0]} 个交易日 -> {PANEL_PATH}")
    return panel


def load_panel():
    """加载已缓存的面板，返回 {field: DataFrame}。"""
    return pd.read_pickle(PANEL_PATH)


def load_industry():
    s = pd.read_csv(INDUSTRY_PATH, dtype={"code": str})
    return dict(zip(s["code"].str.zfill(6), s["industry"]))


if __name__ == "__main__":
    download_all()
    build_panel()
