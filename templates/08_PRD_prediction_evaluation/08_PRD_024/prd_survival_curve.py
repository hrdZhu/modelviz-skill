"""生存分析曲线图

用 Kaplan-Meier 曲线、置信带和风险表比较组间生存差异。

数据列（data/data.csv，示例为模拟数据）：arm, time, event
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats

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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def demo_data():
    rng = np.random.default_rng(24)
    life = np.r_[rng.weibull(1.2, 90) * 26, rng.weibull(1.2, 95) * 44]
    stop = rng.uniform(12, 60, 185)
    return pd.DataFrame({"arm": ["Standard"] * 90 + ["New"] * 95, "time": np.minimum(life, stop).round(2) + .01, "event": (life <= stop).astype(int)})


def draw(data):
    arms = data["arm"].unique()
    fig, (ax, table) = canvas("The new therapy prolongs survival", "", (7, 5.4), nrows=2, sharex=True, height_ratios=[4, .75])
    ticks = np.arange(0, data["time"].max(), 12)
    for i, arm in enumerate(arms):
        part, color = data[data["arm"] == arm], PALETTE[[3, 0][i % 2]]
        t = np.sort(part.loc[part["event"] == 1, "time"].unique())
        risk = np.array([(part["time"] >= u).sum() for u in t])
        dead = np.array([((part["time"] == u) & (part["event"] == 1)).sum() for u in t])
        s = np.cumprod(1 - dead / risk)
        var = np.cumsum(dead / np.maximum(risk * (risk - dead), 1e-9))
        se = np.sqrt(var) / np.maximum(np.abs(np.log(np.clip(s, 1e-9, 1 - 1e-9))), 1e-9)
        low, high = s ** np.exp(1.96 * se), s ** np.exp(-1.96 * se)
        x = np.r_[0, t, part["time"].max()]
        ax.fill_between(x, np.r_[1, low, low[-1]], np.r_[1, high, high[-1]], step="post", color=color, alpha=.15, lw=0)
        ax.step(x, np.r_[1, s, s[-1]], where="post", color=color, lw=2.2, label=arm)
        lost = part.loc[part["event"] == 0, "time"]
        ax.plot(lost, np.r_[1, s][np.searchsorted(t, lost, "right")], "|", color=color, ms=7)
        if s.min() < .5:
            m = t[s <= .5][0]
            ax.plot([m, m], [0, .5], color=color, lw=1, ls=":")
            ax.text(m + .4, .03, f"{m:.0f} mo", color=color, weight="bold", size=8.5)
        for u in ticks:
            table.text(u, -i, (part["time"] >= u).sum(), ha="center", va="center", size=8.5)
        table.text(-.045, -i, arm, transform=table.get_yaxis_transform(), ha="right", va="center", color=color, weight="bold", size=8.5)
    first, second = (data[data["arm"] == a] for a in arms[:2])
    test = stats.logrank(*(stats.CensoredData(uncensored=p.loc[p["event"] == 1, "time"], right=p.loc[p["event"] == 0, "time"]) for p in (first, second)))
    fig.texts[1].set_text(f"Kaplan-Meier estimate with 95% band; ticks = censored; log-rank p = {test.pvalue:.1e}")
    ax.set(ylim=(0, 1.02), xlim=(0, data["time"].max()), ylabel="Survival probability")
    ax.legend(loc="upper right")
    table.set(ylim=(-len(arms) + .4, .6), yticks=[], xticks=ticks, xlabel="Months")
    table.set_title("Number at risk", loc="left", size=8.5, color=MUTED)
    bare(table)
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
