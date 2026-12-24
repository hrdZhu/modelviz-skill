"""TOPSIS 贴近度评价图

用正负理想解距离和相对贴近度展示 TOPSIS 综合评价排名。

数据列（data/data.csv，示例为模拟数据）：plan, +income, +green, +access, -cost, -risk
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
    rng = np.random.default_rng(3)
    return pd.DataFrame({"plan": [f"Site {c}" for c in "ABCDEFGHI"], "+income": rng.uniform(40, 95, 9), "+green": rng.uniform(20, 60, 9),
                         "+access": rng.uniform(3, 9, 9), "-cost": rng.uniform(100, 260, 9), "-risk": rng.uniform(.1, .6, 9)}).round(2)


def draw(data):
    raw = data.drop(columns="plan")  # a leading "-" marks a cost-type indicator
    unit = raw / np.sqrt((raw ** 2).sum())
    gain = np.array([c.startswith("+") for c in raw])
    ideal, worst = np.where(gain, unit.max(), unit.min()), np.where(gain, unit.min(), unit.max())
    near, far = np.sqrt(((unit - ideal) ** 2).sum(axis=1)), np.sqrt(((unit - worst) ** 2).sum(axis=1))
    score = far / (near + far)
    order = score.argsort()
    fig, (left, right) = canvas(f"{data['plan'][order.iloc[-1]]} is closest to the ideal", "TOPSIS with equal weights: distances to the ideal points and closeness",
                                (8.4, 4.7), ncols=2, width_ratios=[1.15, 1])
    top = max(near.max(), far.max()) * 1.12
    gx, gy = np.meshgrid(np.linspace(0.001, top, 200), np.linspace(0.001, top, 200))
    left.contourf(gx, gy, gy / (gx + gy), levels=np.linspace(0, 1, 11), cmap=SEQ, alpha=.35)
    left.scatter(near, far, s=90, c=score, cmap=SEQ, vmin=0, vmax=1, edgecolor=INK)
    for x, y, name in zip(near, far, data["plan"]):
        left.annotate(name, (x, y), (7, 5), textcoords="offset points", size=8.5)
    left.set(xlabel="Distance to ideal (smaller is better)", ylabel="Distance to anti-ideal", xlim=(near.min() * .6, top), ylim=(far.min() * .6, top))
    y = np.arange(len(data))
    right.barh(y, score.iloc[order], height=.62, color=SEQ(score.iloc[order]))
    for i, v in enumerate(score.iloc[order]):
        right.text(v + .01, i, f"{v:.3f}", va="center", size=8.5)
    right.set(yticks=y, yticklabels=data["plan"].iloc[order], xlabel="Closeness", xlim=(0, 1))
    right.tick_params(axis="y", length=0, labelcolor=INK)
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
