"""库存经济批量图

展示订货成本、持有成本、总成本曲线与库存变化。

数据列（data/data.csv，示例为模拟数据）：annual_demand, order_cost, holding_cost, lead_time_days, safety_stock
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
DATA_FILE = HERE / "data" / "data.csv"
OUTPUT_FILE = HERE / "output" / "preview.png"

PALETTE = ["#23609E", "#E39A2D", "#138D7D", "#CF5440", "#7C62B8", "#5C9E31", "#C95F93", "#3AA0C9"]
INK, MUTED, HAIR = "#1E2A36", "#6B7785", "#E3E8ED"
_fonts = {f.name for f in font_manager.fontManager.ttflist}
_wanted = ["Arial", "Liberation Sans", "Microsoft YaHei", "PingFang SC", "SimHei",
           "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams.update({
    "font.family": [name for name in _wanted if name in _fonts],
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#9AA5B1",
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.unicode_minus": False, "grid.color": HAIR, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8,
    "axes.prop_cycle": plt.cycler(color=PALETTE), "pdf.fonttype": 42, "svg.fonttype": "none",
})


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    return pd.DataFrame({"annual_demand": [12000], "order_cost": [180.0], "holding_cost": [3.2], "lead_time_days": [9], "safety_stock": [150]})


def draw(data):
    D, K, h, lead, safe = data.iloc[0].astype(float)
    q = np.linspace(200, 3200, 300)
    best = np.sqrt(2 * D * K / h)
    order, hold = D / q * K, q / 2 * h
    cost = np.sqrt(2 * D * K * h)
    fig, (left, right) = canvas(f"Order {best:,.0f} units every {best / D * 365:.0f} days", "Economic order quantity and the resulting stock cycle", (9, 4.4), ncols=2)
    near = (order + hold) <= cost * 1.05
    left.fill_between(q[near], 0, (order + hold)[near], color=PALETTE[1], alpha=.16, lw=0)
    left.plot(q, order, color=PALETTE[0], lw=1.7)
    left.plot(q, hold, color=PALETTE[2], lw=1.7)
    left.plot(q, order + hold, color=INK, lw=2.6)
    left.scatter(best, cost, s=80, color=PALETTE[3], edgecolor="white", zorder=4)
    left.annotate(f"minimum {cost:,.0f}", (best, cost), (0, 14), textcoords="offset points", ha="center", weight="bold")
    left.text(q[-1], order[-1] + cost * .03, "ordering", ha="right", color=PALETTE[0])
    left.text(q[-1], hold[-1] - cost * .16, "holding", ha="right", color=PALETTE[2])
    left.set(xlabel="Order quantity (band = within 5% of minimum)", ylabel="Annual cost", ylim=(0, cost * 2.6), xlim=(q[0], q[-1]))
    panel(left, "Cost trade-off")
    cycle, point = best / D * 365, safe + D / 365 * lead
    for k in range(4):
        t = np.array([k, k + 1]) * cycle
        right.fill_between(t, safe, [safe + best, safe], color=PALETTE[0], alpha=.15, lw=0)
        right.plot([t[0], t[1], t[1]], [safe + best, safe, safe + best if k < 3 else safe], color=PALETTE[0])
        right.scatter(t[1] - lead, point, s=40, color=PALETTE[3], edgecolor="white", zorder=3)
    right.axhspan(0, safe, color=MUTED, alpha=.18, lw=0)
    right.axhline(point, color=PALETTE[3], lw=1, ls="--")
    right.text(0, point + best * .02, f" reorder at {point:,.0f}", color=PALETTE[3], size=8.5)
    right.text(0, safe * .4, f" safety stock {safe:.0f}", size=8.5)
    right.set(xlabel="Day", ylabel="Stock on hand", ylim=(0, None), xlim=(0, 4 * cycle))
    panel(right, "Stock cycle")
    return fig


def main():
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        demo_data().to_csv(DATA_FILE, index=False)
    figure = draw(pd.read_csv(DATA_FILE))
    figure.savefig(OUTPUT_FILE, dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
