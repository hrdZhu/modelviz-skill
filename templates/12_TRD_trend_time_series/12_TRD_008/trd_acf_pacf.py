"""自相关与偏自相关图

展示时间序列的 ACF 与 PACF 及显著性界限以确定模型阶数。

数据列（data/data.csv，示例为模拟数据）：t, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import signal, stats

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
    rng = np.random.default_rng(7)
    v = signal.lfilter([1], [1, -.75, .35], rng.normal(size=460))[60:]
    return pd.DataFrame({"t": np.arange(400), "value": 20 + v}).round(4)


def draw(data):
    longest, v, n = 24, data["value"].to_numpy(), len(data)
    z = v - v.mean()
    acf = np.array([z[:n - k] @ z[k:] for k in range(longest + 1)]) / (z @ z)
    pacf = [np.linalg.solve(acf[np.abs(np.subtract.outer(range(k), range(k)))], acf[1:k + 1])[-1] for k in range(1, longest + 1)]
    lags, bound = np.arange(1, longest + 1), 1.96 / np.sqrt(n)
    bartlett = 1.96 * np.sqrt((1 + 2 * np.r_[0, np.cumsum(acf[1:-1] ** 2)]) / n)
    order = next((k for k, v in enumerate(pacf) if abs(v) < bound), longest)
    q = n * (n + 2) * (acf[1:13] ** 2 / (n - lags[:12])).sum()
    fig, ax = canvas(f"Partial autocorrelation cuts off after lag {order}: an AR({order}) model fits", f"Blue lags are significant at 5%; shaded = confidence limits; Ljung-Box Q(12) = {q:.0f}, p = {stats.chi2.sf(q, 12):.1e}", (8.4, 5.4), mosaic="ss;ap", height_ratios=[1, 1.6])
    ax["s"].plot(data["t"], v, color=INK, lw=1)
    ax["s"].axhline(v.mean(), color=PALETTE[1], lw=1.4)
    ax["s"].set(ylabel="Value", xlabel="Time", xlim=(0, n))
    for key, r, lim, name in (("a", acf[1:], bartlett, "Autocorrelation"), ("p", np.array(pacf), np.full(longest, bound), "Partial autocorrelation")):
        a = ax[key]
        a.fill_between(lags, -lim, lim, color="#E8EEF3", lw=0)
        color = np.where(np.abs(r) > lim, PALETTE[0], "#A9B8C5")
        a.vlines(lags, 0, r, color=color, lw=3)
        a.scatter(lags, r, s=26, color=color, zorder=3)
        a.axhline(0, color=INK, lw=.9)
        a.set(ylim=(-.6, .8), xlabel="Lag", xticks=range(0, longest + 1, 4), xlim=(0, longest + 1))
        panel(a, name)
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
