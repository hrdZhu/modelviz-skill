"""滞后相关性分析图

用滞后相关性曲线分析遥感变量相对目标变量的最佳滞后时间。

数据列（data/data.csv，示例为模拟数据）：month, NDVI, Rainfall, Temperature, Soil moisture
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy import signal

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

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(1)
    t = np.arange(240)
    noise = lambda: signal.lfilter([1], [1, -.6], rng.normal(size=300))
    rain, temp, sm = noise(), noise(), noise()
    ndvi = .8 * rain[60 - 3:-3] - .45 * temp[60 - 1:-1] + .5 * sm[60 - 6:-6] + 1.1 * rng.normal(size=240)
    return pd.DataFrame({"month": t, "NDVI": ndvi, "Rainfall": rain[60:], "Temperature": temp[60:], "Soil moisture": sm[60:]}).round(4)


def draw(data):
    longest, target, drivers = 14, data.columns[1], data.columns[2:]
    y, n, lags = data[target].to_numpy(), len(data), np.arange(15)
    acf = lambda v: np.array([np.corrcoef(v[:n - k], v[k:])[0, 1] if k else 1 for k in range(20)])
    table, limit = {}, {}
    for c in drivers:
        x = data[c].to_numpy()
        table[c] = np.array([np.corrcoef(x[:n - k], y[k:])[0, 1] for k in lags])
        eff = n / max(1 + 2 * (acf(x) * acf(y))[1:].sum(), 1)  # autocorrelation-adjusted sample size
        limit[c] = 1.96 / np.sqrt(eff)
    best = {c: int(np.abs(r).argmax()) for c, r in table.items()}
    fig, ax = canvas("Vegetation answers rainfall after three months", f"Correlation of each driver with {target} k months later; band = 95% limit adjusted for autocorrelation; ring = strongest lag", (9, 5.2), mosaic="abc;hhh", height_ratios=[1.7, 1])
    top = max(np.abs(r).max() for r in table.values()) * 1.25
    for k, (key, c) in enumerate(zip("abc", drivers)):
        a, r, b = ax[key], table[c], best[c]
        a.axhspan(-limit[c], limit[c], color="#EEF2F5", lw=0)
        a.axhline(0, color=INK, lw=.9)
        a.vlines(lags, 0, r, color=PALETTE[k], lw=2.4, alpha=.5)
        a.plot(lags, r, color=PALETTE[k], marker="o", ms=5, mec="white")
        a.scatter(b, r[b], s=130, facecolor="none", edgecolor=INK, lw=1.8, zorder=3)
        a.annotate(f"lag {b}: r = {r[b]:.2f}", (b, r[b]), (9, 6 if r[b] > 0 else -12), textcoords="offset points", weight="bold")
        a.set(ylim=(-top, top), xlabel="Lag, months", xticks=range(0, longest + 1, 2))
        panel(a, c)
    ax["a"].set_ylabel("Correlation")
    M, h = np.array(list(table.values())), ax["h"]
    image = h.imshow(M, cmap=DIV, vmin=-top, vmax=top, aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        h.text(j, i, f"{v:.2f}", ha="center", va="center", size=8, color=ink_on(DIV(v / top / 2 + .5)), weight="bold" if best[drivers[i]] == j else "normal")
    h.set(yticks=range(len(drivers)), yticklabels=drivers, xticks=lags, xlabel="Lag, months")
    bare(h)
    h.tick_params(axis="y", labelcolor=INK)
    scale_bar(fig, image, h, "r", shrink=.9)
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
