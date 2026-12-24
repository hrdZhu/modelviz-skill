"""目标图偏差分解

用偏差与中心化均方根误差的二维位置评价多模型。

数据列（data/data.csv，示例为模拟数据）：Observed, M1, M2, M3, M4, M5, M6
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Circle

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
    rng = np.random.default_rng(26)
    ref = rng.normal(15, 6, 300)
    frame = {"Observed": ref}
    for n, a, b, s in (("M1", .5, .95, 1.8), ("M2", 4, .9, 2.4), ("M3", -2.5, 1.2, 2), ("M4", 1, .6, 3.4), ("M5", -5, .98, 2.2), ("M6", 6.5, .75, 3)):
        frame[n] = 15 + a + b * (ref - 15) + rng.normal(0, s, 300)
    return pd.DataFrame(frame).round(3)


def draw(data):
    ref, models = data.iloc[:, 0], data.columns[1:]
    sd = ref.std(ddof=0)
    bias = (data[models].mean() - ref.mean()) / sd
    centred = data[models].sub(data[models].mean()).sub(ref - ref.mean(), axis=0)
    u = np.sqrt((centred ** 2).mean()) / sd * np.sign(data[models].std(ddof=0) - sd)
    total = np.hypot(bias, u)
    reach = max(1.15, total.max() * 1.15)
    fig, ax = canvas(f"{total.idxmin()} is nearest the bull's-eye", "x = signed centred RMS error, y = bias, both in units of the observed s.d.; inside 1 beats the mean", (6.2, 6))
    for r, alpha in ((1, .10), (.75, .12), (.5, .16), (.25, .22)):
        ax.add_patch(Circle((0, 0), r, fc=PALETTE[2], alpha=alpha, lw=0))
        ax.text(0, r, f"{r:g}", ha="center", va="center", size=7.5, color=MUTED, bbox={"fc": "white", "ec": "none", "pad": .6, "alpha": .8})
    ax.axhline(0, color=MUTED, lw=.9)
    ax.axvline(0, color=MUTED, lw=.9)
    for i, m in enumerate(models):
        ax.plot([0, u[m]], [0, bias[m]], color=PALETTE[i], lw=1, alpha=.6)
        ax.scatter(u[m], bias[m], s=130, color=PALETTE[i], edgecolor="white", lw=1.4, zorder=3)
        ax.annotate(f"{m} {total[m]:.2f}", (u[m], bias[m]), (9, 6), textcoords="offset points", weight="bold", size=8.8)
    for x, text, ha in ((-reach * .98, "too little variability", "left"), (reach * .98, "too much variability", "right")):
        ax.text(x, -reach * .96, text, ha=ha, size=8, color=MUTED)
    ax.set(xlim=(-reach, reach), ylim=(-reach, reach), aspect="equal", xlabel="Centred RMS error × sign(s.d. difference)", ylabel="Bias")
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
