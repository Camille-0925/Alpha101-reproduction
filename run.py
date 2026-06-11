# -*- coding: utf-8 -*-
"""
主流程：复现 Alpha101 三大类共 9 个因子并做分层回测
=================================================
流程：加载面板 -> 计算因子 -> 预处理(去极值/行业市值中性化/标准化)
      -> 多持仓期分层回测 -> 汇总 IC/IC_IR/多空年化/最大回撤 -> 出图与表格

用法：
  python run.py            # 跑全部因子（已缓存数据）
若数据未下载：先运行 python src/data_loader.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import data_loader as dl
import alphas as al
import preprocess as pp
import backtest as bt

warnings.filterwarnings("ignore")
plt.rcParams["axes.unicode_minus"] = False
for f in ["Heiti TC", "Songti SC", "Arial Unicode MS", "STHeiti", "PingFang SC"]:
    try:
        matplotlib.font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        continue

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
HOLDINGS = (1, 3, 5, 10)
# 单边交易成本：2023年8月后印花税降至卖出单边0.05%，叠加佣金~0.025%，
# 对流通性好的沪深300/中证500成分股，单边全成本约 5bp。
FEE = 0.0005


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("加载面板与行业分类 ...")
    panel = dl.load_panel()
    industry_map = dl.load_industry()
    close = panel["close"]
    cap = panel["cap"]
    print(f"  股票数 {close.shape[1]}，交易日 {close.shape[0]}，"
          f"区间 {close.index[0].date()} ~ {close.index[-1].date()}")
    print(f"  行业数 {len(set(industry_map.values()))}")

    print("\n计算 9 个原始因子 ...")
    raw = al.compute_all(panel)

    print("预处理（去极值 -> 行业市值中性化 -> 标准化）...")
    processed = {}
    for name, f in raw.items():
        processed[name] = pp.preprocess(f, industry_map, cap)
        print(f"  {name} ({al.ALPHAS[name][1]}) 预处理完成")

    # ---- 主评价：持仓期 = 5 日 ----
    print("\n========== 5 日持仓核心指标 ==========")
    summary_rows = {}
    detail = {}
    for name, f in processed.items():
        res = bt.evaluate_factor(f, close, h=5, fee_one_way=FEE)
        detail[name] = res
        summary_rows[name] = {
            "类别": al.ALPHAS[name][1],
            "Rank_IC": res["rank_ic"],
            "IC_IR": res["icir"],
            "IC_IR年化": res["icir_nonoverlap_annual"],
            "多空年化": res["ann_return"],
            "最大回撤": res["max_drawdown"],
            "夏普": res["sharpe"],
            "日均换手": res["avg_daily_turnover"],
        }
    summary = pd.DataFrame(summary_rows).T
    summary = summary[["类别", "Rank_IC", "IC_IR", "IC_IR年化", "多空年化", "最大回撤", "夏普", "日均换手"]]
    summary_disp = summary.copy()
    for c in ["Rank_IC", "IC_IR", "IC_IR年化", "夏普", "日均换手"]:
        summary_disp[c] = summary_disp[c].astype(float).round(3)
    for c in ["多空年化", "最大回撤"]:
        summary_disp[c] = (summary_disp[c].astype(float) * 100).round(2).astype(str) + "%"
    print(summary_disp.to_string())
    summary.to_csv(os.path.join(RESULTS_DIR, "summary_h5.csv"))

    # 以多空扣费后年化选最优因子（贴合简历口径）
    best = summary["多空年化"].astype(float).idxmax()
    print(f"\n最优因子（多空扣费后年化最高）：{best}  类别={al.ALPHAS[best][1]}")
    print(f"  5 日 Rank IC = {summary.loc[best,'Rank_IC']:.4f}")
    print(f"  IC_IR = {summary.loc[best,'IC_IR']:.3f}（非重叠5日年化 {summary.loc[best,'IC_IR年化']:.2f}）")
    print(f"  多空扣费后年化 = {summary.loc[best,'多空年化']*100:.2f}%")
    print(f"  最大回撤 = {summary.loc[best,'最大回撤']*100:.2f}%")

    # ---- 持仓期对比（最优因子）----
    print("\n========== 最优因子：不同持仓期对比 ==========")
    cmp = bt.compare_holding(processed[best], close, holdings=HOLDINGS, fee_one_way=FEE)
    cmp_disp = cmp[["rank_ic", "icir", "icir_annual", "ann_return", "max_drawdown", "sharpe", "avg_daily_turnover"]].copy()
    cmp_disp = cmp_disp.round(4)
    print(cmp_disp.to_string())
    cmp.to_csv(os.path.join(RESULTS_DIR, f"holding_compare_{best}.csv"))

    # ---- 出图 ----
    _plot_decile(detail[best]["_deciles"], best, RESULTS_DIR)
    _plot_equity(detail[best]["_equity"], best, RESULTS_DIR)
    _plot_ic_bar(summary, RESULTS_DIR)
    print(f"\n图表与表格已保存到 {RESULTS_DIR}/")

    # ---- 写入结果汇总 markdown ----
    _write_report(summary, best, cmp, detail, close, industry_map, RESULTS_DIR)
    return summary, best, cmp


def _plot_decile(deciles, name, outdir):
    fig, ax = plt.subplots(figsize=(7, 4))
    (deciles * 100).plot(kind="bar", ax=ax, color="#3b6ea5")
    ax.set_xlabel("decile (low -> high factor)")
    ax.set_ylabel("annualized return %")
    ax.set_title(f"{name} decile annualized return (10 groups)")
    ax.axhline(0, color="k", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"decile_{name}.png"), dpi=130)
    plt.close(fig)


def _plot_equity(equity, name, outdir):
    fig, ax = plt.subplots(figsize=(7, 4))
    equity.plot(ax=ax, color="#b5482a")
    ax.set_ylabel("net value")
    ax.set_title(f"{name} long-short net value (after fees, 5d holding)")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"equity_{name}.png"), dpi=130)
    plt.close(fig)


def _plot_ic_bar(summary, outdir):
    fig, ax = plt.subplots(figsize=(8, 4))
    s = summary["Rank_IC"].astype(float)
    colors = ["#3b6ea5" if v >= 0 else "#b5482a" for v in s]
    s.plot(kind="bar", ax=ax, color=colors)
    ax.set_ylabel("5d Rank IC")
    ax.set_title("Rank IC of 9 alphas (5d holding)")
    ax.axhline(0, color="k", lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "rank_ic_all.png"), dpi=130)
    plt.close(fig)


def _write_report(summary, best, cmp, detail, close, industry_map, outdir):
    lines = []
    lines.append("# Alpha101 复现与回测结果\n")
    lines.append(f"- 样本：沪深300+中证500成分股并集 {close.shape[1]} 只，{close.index[0].date()} ~ {close.index[-1].date()}，{close.shape[0]} 个交易日")
    lines.append(f"- 行业分类：申万一级 {len(set(industry_map.values()))} 个")
    lines.append(f"- 预处理：MAD去极值 -> 行业哑变量+ln(流通市值)中性化 -> 截面z-score")
    lines.append(f"- 交易成本：单边 {FEE*100:.2f}%（按换手扣双边）\n")
    lines.append("## 9 个因子 5 日持仓核心指标\n")
    disp = summary.copy()
    for c in ["Rank_IC", "IC_IR", "IC_IR年化", "夏普", "日均换手"]:
        disp[c] = disp[c].astype(float).round(3)
    for c in ["多空年化", "最大回撤"]:
        disp[c] = (disp[c].astype(float) * 100).round(2).astype(str) + "%"
    lines.append(disp.to_markdown())
    lines.append(f"\n## 最优因子：{best}（类别 {al.ALPHAS[best][1]}）\n")
    lines.append(f"- 5 日 Rank IC = **{summary.loc[best,'Rank_IC']:.4f}**")
    lines.append(f"- IC_IR = **{summary.loc[best,'IC_IR']:.3f}**（非重叠5日年化 {summary.loc[best,'IC_IR年化']:.2f}）")
    lines.append(f"- 多空扣费后年化 = **{summary.loc[best,'多空年化']*100:.2f}%**")
    lines.append(f"- 最大回撤 = **{summary.loc[best,'最大回撤']*100:.2f}%**，夏普 = {summary.loc[best,'夏普']:.2f}\n")
    lines.append("## 最优因子不同持仓期对比\n")
    lines.append(cmp.round(4).to_markdown())
    with open(os.path.join(outdir, "REPORT.md"), "w") as fh:
        fh.write("\n".join(str(x) for x in lines))


if __name__ == "__main__":
    import alphas as al  # for ALPHAS in report
    main()
