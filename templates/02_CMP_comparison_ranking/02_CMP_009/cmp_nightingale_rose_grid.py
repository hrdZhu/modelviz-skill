"""自由组合南丁格尔玫瑰图

用多组南丁格尔玫瑰图展示类别占比或数值在多个对象中的径向分布。

数据列（data/data.csv，示例为模拟数据）：zone, crop, area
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
    rng = np.random.default_rng(9)
    kinds = ["Rice", "Wheat", "Maize", "Soy", "Cotton", "Rape", "Tea", "Fruit"]
    return pd.DataFrame([[z, k, rng.gamma(3, 12)] for z in ["Zone I", "Zone II", "Zone III", "Zone IV"] for k in kinds],
                        columns=["zone", "crop", "area"]).round(1)


def draw(data):
    zones, crops = data["zone"].unique(), data["crop"].unique()
    fig, axes = canvas("Crop structure of four zones", "Sector area is proportional to planted area, 10³ ha", (7, 7),
                       nrows=2, ncols=2, subplot_kw={"projection": "polar"})
    limit, step = np.sqrt(data["area"].max()), 2 * np.pi / len(crops)
    for ax, zone in zip(axes.flat, zones):
        value = data[data["zone"] == zone].set_index("crop")["area"].reindex(crops)
        angle = np.arange(len(crops)) * step
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.bar(angle, np.sqrt(value), width=step * .94, bottom=1.2, color=PALETTE[:len(crops)])
        for a, v, crop in zip(angle, value, crops):
            ax.text(a, 1.2 + np.sqrt(v) + 1.2, f"{crop}\n{v:.0f}", ha="center", va="center", size=7.5)
        ax.text(0, 0, zone.split()[-1], ha="center", va="center", weight="bold")
        ax.set_ylim(0, limit + 2.6)
        ax.axis("off")
        ax.set_title(f"{zone} · total {value.sum():.0f}", size=9.5, weight="bold")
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
