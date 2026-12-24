"""泰勒图

用泰勒图同时比较模型的相关系数、标准差和中心化误差。

数据列（data/data.csv，示例为模拟数据）：Observed, ERA, WRF, RegCM, CNN, LSTM, Linear
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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
    rng = np.random.default_rng(6)
    t = np.arange(240)
    ref = 10 * np.sin(t / 19) + 3 * np.sin(t / 5) + rng.normal(0, 2, 240)
    frame = {"Observed": ref}
    for n, a, s in (("ERA", .97, 2), ("WRF", 1.1, 4.4), ("RegCM", .74, 3), ("CNN", .9, 1.4), ("LSTM", .95, 2.9), ("Linear", .55, 3.8)):
        frame[n] = a * ref + rng.normal(0, s, 240)
    return pd.DataFrame(frame).round(3)


def draw(data):
    ref, models = data.iloc[:, 0], data.columns[1:]
    base = ref.std()
    ratio = data[models].std() / base
    corr = data[models].corrwith(ref)
    rms = np.sqrt(1 + ratio ** 2 - 2 * ratio * corr)
    top = max(1.35, ratio.max() * 1.12)
    fig, ax = canvas(f"{rms.idxmin()} lies closest to the observations", "Taylor diagram: angle = correlation, radius = normalised s.d., arcs around OBS = centred RMS error", (6.8, 5.8), subplot_kw={"projection": "polar"})
    ax.set(thetamin=0, thetamax=90, ylim=(0, top))
    gt, gr = np.meshgrid(np.linspace(0, np.pi / 2, 160), np.linspace(0, top, 160))
    field = np.sqrt(1 + gr ** 2 - 2 * gr * np.cos(gt))
    ax.contourf(gt, gr, field, levels=np.arange(0, 1.61, .2), cmap=SEQ.reversed(), alpha=.3)
    lines = ax.contour(gt, gr, field, levels=np.arange(.2, 1.41, .2), colors=PALETTE[0], linewidths=.7)
    ax.clabel(lines, fontsize=7, fmt="%.1f")
    ax.plot(np.linspace(0, np.pi / 2, 90), np.ones(90), color=INK, lw=1.2, ls="--")
    ticks = np.array([0, .2, .4, .6, .7, .8, .9, .95, .99, 1])
    ax.set_xticks(np.arccos(ticks), [f"{v:g}" for v in ticks])
    ax.set_yticks(np.arange(0, top, .25))
    ax.grid(color="white", lw=.8)
    ax.scatter(0, 1, marker="*", s=240, color=INK, clip_on=False, zorder=5)
    ax.text(.03, 1.03, "OBS", weight="bold")
    for i, m in enumerate(models):
        ax.scatter(np.arccos(corr[m]), ratio[m], s=95, color=PALETTE[i], edgecolor="white", lw=1.2, zorder=5, clip_on=False, label=f"{m}  r = {corr[m]:.2f}, RMS = {rms[m]:.2f}")
    ax.text(np.pi / 4, top * 1.15, "Correlation", rotation=-45, ha="center", va="center", color=MUTED)
    ax.set_xlabel("Normalised standard deviation", labelpad=14)
    ax.legend(loc="upper left", bbox_to_anchor=(.86, 1.05))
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
