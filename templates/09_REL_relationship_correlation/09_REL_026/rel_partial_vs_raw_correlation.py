"""偏相关对比图

对比控制混杂变量前后的相关系数变化。

数据列（data/data.csv，示例为模拟数据）：Drownings, control:Temperature, control:Population, Ice cream, Swimming, Crowding, Air con, Tourism, Alcohol, Pool fences
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch
from scipy import stats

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


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def demo_data():
    rng = np.random.default_rng(26)
    z = rng.normal(size=(160, 2))
    load = {"Ice cream": (1, 0, 0), "Swimming": (.9, .1, .2), "Crowding": (.3, .8, .4), "Air con": (.9, 0, 0), "Tourism": (.6, .3, .3), "Alcohol": (.1, .1, .6), "Pool fences": (.1, .3, -.6)}
    e = {k: rng.normal(size=160) for k in load}
    y = z @ [.8, .4] + sum(v[2] * e[k] for k, v in load.items()) + rng.normal(0, .7, 160)
    return pd.DataFrame({"Drownings": y, "control:Temperature": z[:, 0], "control:Population": z[:, 1]} | {k: z @ v[:2] + .6 * e[k] for k, v in load.items()}).round(4)


def draw(data):
    control = [c for c in data if c.startswith("control:")]
    target, names = data.columns[0], [c for c in data.columns[1:] if c not in control]
    C = np.c_[np.ones(len(data)), data[control]]
    clean = data - C @ np.linalg.lstsq(C, data, rcond=None)[0]
    raw = np.array([stats.pearsonr(data[target], data[c])[0] for c in names])
    part = np.array([stats.pearsonr(clean[target], clean[c])[0] for c in names])
    dof = len(data) - 2 - len(control)
    p = 2 * stats.t.sf(np.abs(part) * np.sqrt(dof / (1 - part ** 2)), dof)
    order = (raw - part).argsort()
    fig, ax = canvas(f"{names[order[-1]]} loses its link with {target.lower()} after adjustment", f"Open = raw correlation, filled = partial correlation controlling {' and '.join(c[8:].lower() for c in control)}", (7.2, 4.7))
    for y, i in enumerate(order):
        color = PALETTE[0] if p[i] < .05 else "#A9B4BE"
        ax.annotate("", (part[i], y), (raw[i], y), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2, "shrinkA": 6, "shrinkB": 7})
        ax.scatter(raw[i], y, s=75, facecolor="white", edgecolor=color, lw=2, zorder=3)
        ax.scatter(part[i], y, s=95, color=color, edgecolor="white", zorder=3)
        ax.text(1.02, y, f"{raw[i]:+.2f} → {part[i]:+.2f}{stars(p[i])}", transform=ax.get_yaxis_transform(), va="center")
    ax.axvline(0, color=INK, lw=1)
    ax.set(yticks=range(len(names)), yticklabels=[names[i] for i in order], xlabel=f"Correlation with {target.lower()}")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y")
    fig.legend(handles=[Patch(color=PALETTE[0], label="partial p < 0.05"), Patch(color="#A9B4BE", label="not significant")], loc="outside lower center", ncols=2)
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
