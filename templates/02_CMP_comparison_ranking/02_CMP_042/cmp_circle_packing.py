"""圆形填充图

用紧密排列的圆面积比较类别规模，并用颜色区分大类。

数据列（data/data.csv，示例为模拟数据）：item, group, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Circle, Patch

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
    return pd.DataFrame({"item": [f"C{i + 1}" for i in range(28)], "group": rng.choice(["Core", "Growth", "Emerging"], 28),
                         "value": rng.lognormal(3, .8, 28).round(1)})


def pack(radii):
    """Greedy packing: each circle takes the free tangent spot closest to the origin."""
    spots = [(0.0, 0.0)]
    for i in range(1, len(radii)):
        r, options = radii[i], []
        for j in range(i):
            for a in np.linspace(0, 2 * np.pi, 72, endpoint=False):
                x = spots[j][0] + (radii[j] + r) * np.cos(a)
                y = spots[j][1] + (radii[j] + r) * np.sin(a)
                if all((x - u) ** 2 + (y - v) ** 2 >= (r + q) ** 2 * .9999 for (u, v), q in zip(spots, radii)):
                    options.append((x * x + y * y, x, y))
        spots.append(min(options)[1:])
    return np.array(spots)


def draw(data):
    data = data.sort_values("value", ascending=False).reset_index(drop=True)
    radius = np.sqrt(data["value"].to_numpy())
    xy = pack(radius * 1.05)
    share = data["value"].head(5).sum() / data["value"].sum()
    fig, ax = canvas(f"Five cities hold {share:.0%} of the total", "Circle area = output, billion", (6.2, 5.8))
    groups = data["group"].unique()
    for (x, y), r, row in zip(xy, radius, data.itertuples()):
        color = PALETTE[int(np.flatnonzero(groups == row.group)[0])]
        ax.add_patch(Circle((x, y), r, fc=color, alpha=.85, lw=0))
        if r > radius.max() * .28:
            ax.text(x, y, f"{row.item}\n{row.value:.0f}", ha="center", va="center", size=5 + 7 * r / radius.max(),
                    color=INK if color == PALETTE[1] else "white")
    reach = (np.hypot(*xy.T) + radius).max()
    ax.set(xlim=(-reach, reach), ylim=(-reach, reach), aspect="equal")
    ax.axis("off")
    ax.legend(handles=[Patch(color=PALETTE[i], label=g) for i, g in enumerate(groups)], loc="upper right")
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
