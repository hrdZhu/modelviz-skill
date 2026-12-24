"""结构方程模型效应分解图

用结构方程模型效应分解图展示直接、间接和总效应大小。

数据列（data/data.csv，示例为模拟数据）：Climate, Terrain, Human, Soil, Vegetation, Carbon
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(20)
    e = rng.normal(size=(300, 6))
    climate, terrain, human = e[:, 0], e[:, 1], .3 * e[:, 0] + e[:, 2]
    soil = .55 * climate - .3 * terrain + .7 * e[:, 3]
    veg = .4 * climate + .45 * soil - .35 * human + .6 * e[:, 4]
    carbon = .1 * climate + .3 * soil + .5 * veg - .15 * human - .1 * terrain + .5 * e[:, 5]
    return pd.DataFrame(np.c_[climate, terrain, human, soil, veg, carbon], columns=["Climate", "Terrain", "Human", "Soil", "Vegetation", "Carbon"]).round(4)


def draw(data):
    paths = {"Human": ["Climate"], "Soil": ["Climate", "Terrain"], "Vegetation": ["Climate", "Soil", "Human"], "Carbon": ["Climate", "Terrain", "Human", "Soil", "Vegetation"]}
    names, target = list(data), "Carbon"

    def effects(frame):
        Z, B = (frame - frame.mean()) / frame.std(), pd.DataFrame(0., names, names)
        for child, parents in paths.items():
            B.loc[parents, child] = np.linalg.lstsq(Z[parents].to_numpy(), Z[child].to_numpy(), rcond=None)[0]
        total = np.linalg.inv(np.eye(len(names)) - B.to_numpy()) - np.eye(len(names))
        direct = B[target].to_numpy()
        return np.array([direct, total[:, names.index(target)] - direct, total[:, names.index(target)]])

    point = effects(data)
    rng = np.random.default_rng(0)
    boot = np.array([effects(data.iloc[rng.integers(0, len(data), len(data))]) for _ in range(300)])
    low, high = np.quantile(boot, [.025, .975], axis=0)
    order = [i for i in np.abs(point[2]).argsort() if names[i] != target]
    fig, axes = canvas(f"{names[order[-1]]} has the largest total effect on carbon storage", "Path model fitted by least squares; whiskers = 95% bootstrap interval; pale = interval includes zero", (8.8, 4.5), ncols=3, sharex=True, sharey=True)
    for k, (ax, title) in enumerate(zip(axes, ("Direct", "Indirect", "Total"))):
        for row, i in enumerate(order):
            sure = low[k, i] * high[k, i] > 0
            ax.barh(row, point[k, i], height=.55, color=PALETTE[0] if point[k, i] > 0 else PALETTE[3], alpha=1 if sure else .3)
            ax.plot([low[k, i], high[k, i]], [row, row], color=INK, lw=1)
            if abs(point[k, i]) > 1e-9:
                right = point[k, i] > 0
                ax.text((high if right else low)[k, i] + (.03 if right else -.03), row, f"{point[k, i]:.2f}", va="center", ha="left" if right else "right", size=8.5)
        ax.axvline(0, color=INK, lw=.9)
        ax.set(yticks=range(len(order)), yticklabels=[names[i] for i in order], xlabel="Standardised effect", xlim=(low.min() - .2, high.max() + .2))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        panel(ax, title)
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
