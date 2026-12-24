"""局部放大嵌入图

用嵌入放大窗展示曲线整体与关键局部差异。

数据列（data/data.csv，示例为模拟数据）：time, Reference, PID, Fuzzy PID, MPC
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


def demo_data():
    t = np.linspace(0, 10, 400)
    rng = np.random.default_rng(15)
    base = 1 - np.exp(-t) * (np.cos(2.4 * t) + .4 * np.sin(2.4 * t))
    return pd.DataFrame({"time": t, "Reference": base, "PID": base + .06 * np.exp(-.3 * t) * np.sin(5 * t), "Fuzzy PID": base + .03 * np.exp(-.5 * t) * np.sin(5 * t + 1),
                         "MPC": base + .012 * np.exp(-.3 * t) * np.sin(6 * t) + rng.normal(0, .001, 400)}).round(5)


def draw(data):
    t, names = data["time"], data.columns[1:]
    x0, x1 = 1.0, 2.2
    here = (t >= x0) & (t <= x1)
    low, high = data.loc[here, names].to_numpy().min(), data.loc[here, names].to_numpy().max()
    error = {n: np.sqrt(((data[n] - data[names[0]]) ** 2).mean()) for n in names[1:]}
    best = min(error, key=error.get)
    fig, ax = canvas(f"{best} follows the reference most closely", f"Step response; root-mean-square error of {best} = {error[best]:.4f}", (7.4, 4.8))
    zoom = ax.inset_axes([.42, .1, .55, .5])
    for target in (ax, zoom):
        for i, name in enumerate(names):
            target.plot(t, data[name], color=INK if i == 0 else PALETTE[i - 1], lw=1.2 if i == 0 else 1.9, ls="--" if i == 0 else "-", label=name if i == 0 else f"{name}  ({error[name]:.4f})")
    pad = (high - low) * .08
    zoom.set(xlim=(x0, x1), ylim=(low - pad, high + pad))
    zoom.tick_params(labelsize=7.5)
    zoom.set_facecolor("#F7F9FB")
    zoom.spines[:].set(visible=True, color=MUTED)
    ax.indicate_inset_zoom(zoom, edgecolor=MUTED, lw=1)
    ax.set(xlabel="Time, s", ylabel="Response", xlim=(0, t.max()))
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(-.02, 1), columnspacing=1.2, title=None)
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
