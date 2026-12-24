"""加权得分贡献堆叠图

把综合得分拆成各指标的加权贡献，展示排名差距来源。

数据列（data/data.csv，示例为模拟数据）：option, Quality:0.30, Price:0.25, Delivery:0.20, Service:0.15, Green:0.10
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
    rng = np.random.default_rng(18)
    frame = pd.DataFrame(rng.uniform(30, 98, (8, 5)), columns=["Quality:0.30", "Price:0.25", "Delivery:0.20", "Service:0.15", "Green:0.10"]).round(1)
    frame.insert(0, "option", [f"Vendor {c}" for c in "ABCDEFGH"])
    return frame


def draw(data):
    weight = np.array([float(c.split(":")[1]) for c in data.columns[1:]])
    names = [c.split(":")[0] for c in data.columns[1:]]
    part = data.set_index("option") * weight
    part = part.loc[part.sum(axis=1).sort_values().index]
    total, y = part.sum(axis=1), np.arange(len(part))
    lead = part.iloc[-1] - part.iloc[-2]
    fig, ax = canvas(f"{part.index[-1]} wins, mainly on {names[int(lead.argmax())].lower()}", "Weighted contribution to the composite score; pale end = points lost", (7.6, 4.8))
    left = np.zeros(len(part))
    for k, name in enumerate(names):
        value = part.iloc[:, k].to_numpy()
        ax.barh(y, value, left=left, height=.6, color=PALETTE[k], edgecolor="white", lw=1.4, label=f"{name} ({weight[k]:.0%})")
        for i, (v, x) in enumerate(zip(value, left)):
            ax.text(x + v / 2, i, f"{v:.0f}", ha="center", va="center", size=8, color=INK if k == 1 else "white")
        left += value
    ax.barh(y, 100 - left, left=left, height=.6, color="#F0F3F6")
    for i, v in enumerate(total):
        ax.text(101, i, f"{v:.1f}", va="center", weight="bold")
    ax.set(yticks=y, yticklabels=part.index, xlim=(0, 108), xlabel="Composite score")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.legend(ncols=5, loc="lower left", bbox_to_anchor=(-.02, 1), columnspacing=1, handlelength=1)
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
