"""哑铃对比图

用哑铃图比较各对象在两个时点或两种方案下的差距与方向。

数据列（data/data.csv，示例为模拟数据）：item, before, after
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D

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
    names = ["Anhui", "Fujian", "Gansu", "Hebei", "Hunan", "Jiangxi", "Shaanxi", "Sichuan", "Zhejiang"]
    return pd.DataFrame({"item": names, "before": [54, 61, 38, 47, 52, 49, 57, 50, 66], "after": [68, 72, 41, 43, 70, 58, 55, 69, 83]})


def draw(data):
    data = data.assign(gain=data["after"] - data["before"]).sort_values("gain").reset_index(drop=True)
    fig, ax = canvas("Seven of nine provinces improved", "Coordination index before and after the policy, sorted by change", (6.6, 4.8))
    for y, row in data.iterrows():
        color = PALETTE[0] if row["gain"] >= 0 else PALETTE[3]
        ax.annotate("", (row["after"], y), (row["before"], y),
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 4, "alpha": .3, "shrinkA": 0, "shrinkB": 0})
        ax.scatter(row["before"], y, s=70, facecolor="white", edgecolor=color, lw=1.8, zorder=3)
        ax.scatter(row["after"], y, s=80, color=color, zorder=3)
        ax.text(data[["before", "after"]].max().max() + 4, y, f"{row['gain']:+d}", va="center", weight="bold")
    ax.set(yticks=range(len(data)), yticklabels=data["item"], xlabel="Index")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="Before"),
                       Line2D([], [], marker="o", ls="", color=INK, label="After")], loc="lower right", ncols=2,
              bbox_to_anchor=(1, 1))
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
