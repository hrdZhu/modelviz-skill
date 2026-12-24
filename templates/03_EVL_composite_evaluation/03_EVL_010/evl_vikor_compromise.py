"""VIKOR 折衷排序图

用群体效用、个体遗憾和折衷指数展示 VIKOR 评价结果。

数据列（data/data.csv，示例为模拟数据）：option, speed, comfort, coverage, safety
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(4)
    return pd.DataFrame({"option": [f"Route {i + 1}" for i in range(7)], "speed": rng.uniform(50, 95, 7), "comfort": rng.uniform(3, 9, 7),
                         "coverage": rng.uniform(40, 90, 7), "safety": rng.uniform(60, 98, 7)}).round(2)


def draw(data):
    score = data.set_index("option")
    loss = (score.max() - score) / (score.max() - score.min()) / score.shape[1]
    S, R = loss.sum(axis=1), loss.max(axis=1)
    parts = [(v - v.min()) / (v.max() - v.min()) for v in (S, R)]
    vs = np.linspace(0, 1, 60)
    Q = pd.DataFrame({v: v * parts[0] + (1 - v) * parts[1] for v in vs})
    middle = (.5 * parts[0] + .5 * parts[1]).sort_values()
    fig, (left, right) = canvas(f"{middle.index[0]} is the compromise choice", "VIKOR with equal weights; lower S, R and Q are better", (8.4, 4.5), ncols=2)
    left.scatter(S, R, s=100, c=middle.reindex(S.index), cmap=SEQ.reversed(), edgecolor=INK)
    for name in S.index:
        left.annotate(name, (S[name], R[name]), (7, 5), textcoords="offset points", size=8.5)
    left.set(xlabel="Group utility S", ylabel="Individual regret R")
    left.margins(.14)
    panel(left, "Utility versus regret")
    for i, name in enumerate(middle.index):
        color = PALETTE[i] if i < 3 else "#BFC9D2"
        right.plot(vs, Q.loc[name], color=color, lw=2.4 if i < 3 else 1.2, label=name if i < 3 else None)
    right.axvline(.5, color=INK, lw=.9, ls="--")
    right.set(xlabel="Weight on group utility v", ylabel="Compromise index Q", xlim=(0, 1), ylim=(-.03, 1.03))
    right.legend(title="Top three at v = 0.5", loc="upper center", bbox_to_anchor=(.5, -.17), ncols=3)
    panel(right, "Rank stability")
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
