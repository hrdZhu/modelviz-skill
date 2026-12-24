"""桑基流向图

用宽度守恒的流带展示多阶段能量、物质或资金流向。

数据列（data/data.csv，示例为模拟数据）：source, target, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Rectangle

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


def ribbon(ax, x0, x1, low0, high0, low1, high1, color, alpha=0.45):
    """Smooth horizontal band joining two vertical intervals."""
    t = np.linspace(0, 1, 50)
    s = t * t * (3 - 2 * t)
    ax.fill_between(x0 + (x1 - x0) * t, low0 + (low1 - low0) * s, high0 + (high1 - high0) * s,
                    color=color, alpha=alpha, lw=0)


def demo_data():
    rows = [("Coal", "Power", 42), ("Gas", "Power", 14), ("Gas", "Heat", 11), ("Wind", "Power", 13), ("Oil", "Transport", 29), ("Power", "Industry", 27),
            ("Power", "Homes", 15), ("Power", "Losses", 27), ("Heat", "Homes", 8), ("Heat", "Losses", 3), ("Transport", "Mobility", 9), ("Transport", "Losses", 20)]
    return pd.DataFrame(rows, columns=["source", "target", "value"])


def draw(data):
    level = {}
    for _ in range(len(data)):
        for s, t in zip(data["source"], data["target"]):
            level.setdefault(s, 0)
            level[t] = max(level.get(t, 0), level[s] + 1)
    into, out = data.groupby("target")["value"].sum(), data.groupby("source")["value"].sum()
    depth = max(level.values())
    for name in level:
        if name not in out.index:
            level[name] = depth
    size = {n: max(into.get(n, 0), out.get(n, 0)) for n in level}
    tallest = max(sum(size[n] for n in level if level[n] == d) for d in range(depth + 1))
    gap, bottom = tallest * .06, {}
    for d in range(depth + 1):
        members = [n for n in level if level[n] == d]
        y = (sum(size[n] for n in members) + gap * (len(members) - 1)) / 2
        for n in members:
            y -= size[n]
            bottom[n] = y
            y -= gap
    lost = size.get("Losses", 0) / out[[n for n in level if level[n] == 0]].sum()
    fig, ax = canvas(f"{lost:.0%} of primary energy never reaches a user", "Energy flows, EJ; band width is proportional to the flow", (8.2, 5))
    leave, arrive = {n: bottom[n] + size[n] for n in level}, {n: bottom[n] + size[n] for n in level}
    color = {n: "#A5B0BA" if n == "Losses" else PALETTE[i % 8] for i, n in enumerate(level)}
    w = .035
    for s, t, v in data.sort_values("target", key=lambda c: -c.map(bottom)).itertuples(index=False):
        a = leave[s]
        leave[s] -= v
        b = arrive[t]
        arrive[t] -= v
        ribbon(ax, level[s] + w, level[t] - w, a - v, a, b - v, b, color[t] if t == "Losses" else color[s], .4)
    for n in level:
        ax.add_patch(Rectangle((level[n] - w, bottom[n]), 2 * w, size[n], fc=color[n], lw=0))
        last = level[n] == depth
        ax.text(level[n] + (w + .02) * (1 if last else -1 if level[n] == 0 else 0), bottom[n] + size[n] / 2 if last or level[n] == 0 else bottom[n] + size[n] + gap * .15,
                f"{n}  {size[n]}", ha="left" if last else "right" if level[n] == 0 else "center", va="center" if last or level[n] == 0 else "bottom", weight="bold", size=9)
    ax.set(xlim=(-.3, depth + .32), ylim=(min(bottom.values()) - gap, max(bottom[n] + size[n] for n in level) + gap))
    ax.axis("off")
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
