"""小波功率谱图

用 Morlet 小波功率谱展示周期成分随时间的变化。

数据列（data/data.csv，示例为模拟数据）：year, index
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def demo_data():
    rng = np.random.default_rng(14)
    t = np.arange(1900, 2024)
    v = 1.2 * np.sin(2 * np.pi * t / 11) * (t > 1950) + 1.3 * np.sin(2 * np.pi * t / 4.2) * np.exp(-((t - 1930) / 18) ** 2) + .4 * np.sin(2 * np.pi * t / 30) + rng.normal(0, .55, len(t))
    return pd.DataFrame({"year": t, "index": v}).round(3)


def draw(data):
    t, y = data["year"].to_numpy(float), stats.zscore(data["index"].to_numpy())
    n, w0 = len(y), 6
    period = 2 * 2 ** np.arange(0, np.log2(n / 4), 1 / 12)
    scale = period * (w0 + np.sqrt(2 + w0 ** 2)) / (4 * np.pi)
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    omega = 2 * np.pi * np.fft.fftfreq(size)
    mother = np.pi ** -.25 * np.sqrt(2 * np.pi * scale)[:, None] * np.exp(-.5 * (scale[:, None] * omega - w0) ** 2) * (omega > 0)
    power = np.abs(np.fft.ifft(np.fft.fft(y, size) * mother, axis=1)[:, :n]) ** 2
    r = np.corrcoef(y[1:], y[:-1])[0, 1]
    red = (1 - r ** 2) / (1 + r ** 2 - 2 * r * np.cos(2 * np.pi / period))
    signif = power / (red[:, None] * stats.chi2.ppf(.95, 2) / 2)
    edge = np.minimum(t - t[0], t[-1] - t) / np.sqrt(2) * period[0] / scale[0]
    inside = period[:, None] <= edge
    mean = np.where(inside, power, np.nan)
    overall = np.array([np.nanmean(m) if np.isfinite(m).any() else np.nan for m in mean])
    lead = period[np.nanargmax(overall)]
    fig, ax = canvas(f"The dominant cycle lasts {lead:.0f} years, but only in part of the record", "Morlet wavelet power; black contour = 95% significance against red noise; pale zone = edge effects", (9.2, 5.6), mosaic="s.;wg", width_ratios=[4, 1], height_ratios=[1, 2.4])
    ax["s"].fill_between(t, y, where=y > 0, color=PALETTE[3], alpha=.7, lw=0, interpolate=True)
    ax["s"].fill_between(t, y, where=y < 0, color=PALETTE[0], alpha=.7, lw=0, interpolate=True)
    ax["s"].set(ylabel="Std. index", xlim=(t[0], t[-1]))
    w = ax["w"]
    w.contourf(t, period, np.log2(power + 1e-6), levels=np.linspace(-3, np.log2(power.max()), 14), cmap=SEQ, extend="min")
    w.contour(t, period, signif, levels=[1], colors=[INK], linewidths=1.4)
    w.fill_between(t, np.maximum(edge, period[0]), period[-1], color="white", alpha=.6, lw=0)
    w.axhline(lead, color=PALETTE[1], lw=1.4, ls="--")
    g = ax["g"]
    g.plot(overall, period, color=PALETTE[0], lw=2)
    g.plot(red * stats.chi2.ppf(.95, 2) / 2, period, color=MUTED, lw=1, ls="--")
    g.axhline(lead, color=PALETTE[1], lw=1.4, ls="--")
    for a in (w, g):
        a.set_yscale("log", base=2)
        a.set(ylim=(period[-1], period[0]), yticks=[2, 4, 8, 16, 32], yticklabels=[2, 4, 8, 16, 32])
    w.set(xlabel="Year", ylabel="Period, years", xlim=(t[0], t[-1]))
    g.set(xlabel="Mean power", xlim=(0, None))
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
