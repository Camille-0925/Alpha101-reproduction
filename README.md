# WorldQuant Alpha101 因子复现与回测

基于 Zura Kakushadze (2015)《101 Formulaic Alphas》，用 Python 向量化独立复现其中
**三大类共 9 个**价量因子，搭建去极值 / 行业市值中性化 / 截面标准化的可复用流水线，
并以十分组分层回测对比不同持仓期，输出 Rank IC、IC_IR、多空扣费后年化、最大回撤等指标。

## 因子选型（均出自原文附录 A.1）

| 类别 | 因子 | 公式要点 |
|------|------|----------|
| 波动率反转 | Alpha#1 | `rank(ts_argmax(signedpower(returns<0?stddev(returns,20):close,2),5))-0.5` |
| 波动率反转 | Alpha#18 | `-1*rank(stddev(abs(close-open),5)+(close-open)+correlation(close,open,10))` |
| 波动率反转 | Alpha#34 | `rank((1-rank(stddev(returns,2)/stddev(returns,5)))+(1-rank(delta(close,1))))` |
| 量价背离 | Alpha#2 | `-1*correlation(rank(delta(log(volume),2)),rank((close-open)/open),6)` |
| 量价背离 | Alpha#3 | `-1*correlation(rank(open),rank(volume),10)` |
| 量价背离 | Alpha#6 | `-1*correlation(open,volume,10)` |
| 短期动量 | Alpha#9 | 近 5 日价差全正/全负顺势、否则反向 |
| 短期动量 | Alpha#19 | `-1*sign((close-delay(close,7))+delta(close,7))*(1+rank(1+sum(returns,250)))` |
| 短期动量 | Alpha#101 | `(close-open)/((high-low)+0.001)` |

## 数据

- **股票池**：沪深300 + 中证500 成分股并集（去重后约 690 只，覆盖大/中盘）
- **区间**：2018-01-02 ~ 2024-12-31，1699 个交易日
- **行情**：akshare（新浪源）前复权日线 OHLCV，自带成交额(amount)与流通股本(outstanding_share)
  - `vwap = amount / volume`，`流通市值 = close × outstanding_share`
- **行业**：申万一级行业（31 个），用于中性化

> 说明：股票池采用当前成分股，存在一定幸存者偏差；属个人复现项目的常见简化。

## 流水线

```
原始因子 → 去极值(MAD, ±3σ) → 行业市值中性化(行业哑变量+ln市值 截面OLS取残差) → 截面z-score
        → 十分组分层回测 → Rank IC / IC_IR / 多空扣费后净值 / 最大回撤
```

- **方向统一**：按 5 日 Rank IC 符号把每个因子调成正向，多空恒为「多高分组、空低分组」。
- **持仓期 h**：对每日目标权重做 h 日滚动平均（等价每日换 1/h 仓、持有 h 日），降低换手。
- **交易成本**：单边 5bp（2023 年后印花税单边 0.05% + 佣金约 0.025%，对流通性好的成分股的粗估），按换手扣双边。

## 主要结果（5 日持仓，单边 5bp）

最优因子 **Alpha#19（短期动量）**：

| 指标 | 数值 |
|------|------|
| 5 日 Rank IC | **0.020**（IC>0 占比 58.7%） |
| IC_IR（日度） | 0.22 |
| IC_IR（非重叠 5 日年化） | **1.42** |
| 多空扣费后年化 | **+7.55%** |
| 最大回撤 | **-10.73%** |
| 夏普 | 0.93 |
| 日均换手 | 0.54 |

不同持仓期对比（Alpha#19）显示 **5 日为最优持仓期**（夏普 0.93），1 日因换手过高扣费后转负：

| 持仓 | Rank IC | 多空年化 | 最大回撤 | 夏普 | 日均换手 |
|------|---------|----------|----------|------|----------|
| 1 日 | 0.019 | -2.9% | -25.8% | -0.27 | 1.70 |
| 3 日 | 0.019 | +6.9% | -12.8% | 0.76 | 0.79 |
| **5 日** | **0.020** | **+7.6%** | **-10.7%** | **0.93** | 0.54 |
| 10 日 | 0.019 | +5.6% | -16.2% | 0.86 | 0.29 |

完整结果见 [`results/REPORT.md`](results/REPORT.md) 及图表 `results/*.png`。

## 项目结构

```
src/
  data_loader.py   # akshare 下载 + 缓存 + 面板构建
  operators.py     # Alpha101 算子库（rank/delta/correlation/ts_rank/decay_linear ...）
  alphas.py        # 9 个因子实现 + 注册表（便于扩展新因子）
  preprocess.py    # 去极值 / 中性化 / 标准化（可单独开关的统一入口）
  backtest.py      # Rank IC / IC_IR / 十分组 / 多空扣费回测 / 持仓期对比
run.py             # 主流程，一键产出指标表、图、REPORT.md
data/              # 缓存（raw 个股 csv、panel.pkl、industry.csv）
results/           # 输出（summary、对比表、净值/分组/IC 图、REPORT.md）
```

## 复现

```bash
pip install -r requirements.txt
python src/data_loader.py   # 首次：下载并构建面板（约 10 分钟，断点续传）
python run.py               # 计算因子 + 回测 + 出图
```

> 注：`data/` 为下载缓存，不入库，首次运行会自动生成。

## 参考文献

Zura Kakushadze, *101 Formulaic Alphas*, 2015.
Wilmott Magazine 2016(84): 72–80. arXiv: [1601.00991](https://arxiv.org/abs/1601.00991)

本项目仅为个人学习性质的独立复现，与 WorldQuant LLC、Quantigic Solutions LLC 无关。

## 免责声明

本仓库代码与结果仅供学习与研究，不构成任何投资建议。

