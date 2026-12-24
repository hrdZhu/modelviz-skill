"""优化求解综合报告图

组合展示收敛过程、最优方案、约束余量与敏感性。

数据列（data/data.csv，示例为模拟数据）：product, profit, Labour, Steel, Energy, demand, Labour_cap, Steel_cap, Energy_cap
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.optimize import linprog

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
    return pd.DataFrame({"product": ["P1", "P2", "P3", "P4"], "profit": [42, 55, 38, 61], "Labour": [3, 5, 2, 6], "Steel": [4, 3, 5, 6],
                         "Energy": [2, 4, 3, 5], "demand": [90, 70, 80, 60], "Labour_cap": [620] * 4, "Steel_cap": [780] * 4, "Energy_cap": [560] * 4})


def draw(data):
    resource = [c[:-4] for c in data if c.endswith("_cap")]
    A, cap = data[resource].to_numpy(float).T, np.array([data[f"{r}_cap"][0] for r in resource], float)
    bounds = [(0, d) for d in data["demand"]]

    def solve(limit):
        return linprog(-data["profit"], A_ub=A, b_ub=limit, bounds=bounds)

    best = solve(cap)
    rng, x = np.random.default_rng(0), np.zeros(len(data))
    trace = []
    for step in range(1500):  # random-restart hill climb shown for comparison with the LP bound
        trial = np.clip(x + rng.normal(0, 14 * .998 ** step, len(x)), 0, data["demand"])
        if (A @ trial <= cap).all() and data["profit"] @ trial > data["profit"] @ x:
            x = trial
        trace.append(data["profit"] @ x)
    fig, axes = canvas(f"Optimal profit is {-best.fun:,.0f}", "Linear programme: heuristic convergence, production plan, resource use and capacity sensitivity", (8.8, 5.8), nrows=2, ncols=2)
    a, b, c, d = axes.flat
    a.plot(trace, color=PALETTE[0])
    a.axhline(-best.fun, color=PALETTE[3], ls="--", lw=1.2)
    a.text(1500, -best.fun * .975, "LP optimum", ha="right", va="top", color=PALETTE[3])
    a.set(xlabel="Heuristic iteration", ylabel="Profit", ylim=(0, None))
    panel(a, "a  Convergence")
    b.bar(data["product"], data["demand"], width=.6, color="#E6ECF1")
    b.bar(data["product"], best.x, width=.6, color=PALETTE[2])
    for i, v in enumerate(best.x):
        b.text(i, v + 1.5, f"{v:.0f}", ha="center", weight="bold")
    b.set_ylabel("Units (pale = demand limit)")
    panel(b, "b  Production plan")
    use = A @ best.x / cap
    c.barh(resource, [1] * len(cap), height=.5, color="#E6ECF1")
    c.barh(resource, use, height=.5, color=np.where(use > .999, PALETTE[3], PALETTE[0]))
    for i, v in enumerate(use):
        c.text(1.02, i, f"{v:.0%}{'  binding' if v > .999 else ''}", va="center")
    c.set(xlim=(0, 1.35), xticks=[])
    panel(c, "c  Resource use")
    change = np.linspace(-.3, .3, 13)
    for i, name in enumerate(resource):
        gain = [-solve(cap * np.where(np.arange(len(cap)) == i, 1 + e, 1)).fun / -best.fun - 1 for e in change]
        d.plot(change * 100, np.array(gain) * 100, color=PALETTE[i], marker="o", ms=3.5, label=name)
    d.axhline(0, color=INK, lw=.8)
    d.axvline(0, color=INK, lw=.8)
    d.set(xlabel="Capacity change, %", ylabel="Profit change, %")
    d.legend()
    panel(d, "d  Sensitivity")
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
