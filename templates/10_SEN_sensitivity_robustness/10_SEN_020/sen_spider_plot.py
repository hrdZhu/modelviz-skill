"""蛛网敏感性曲线图

用多条曲线展示各参数按比例变化时输出的相对变化。

数据列（data/data.csv，示例为模拟数据）：parameter, base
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
    return pd.DataFrame({"parameter": ["Price", "Output", "Material cost", "Energy cost", "Capital", "Rate"], "base": [12.0, 80, 4.5, 1.6, 1500, .07]})


def model(p):  # replace with your own scalar model
    margin = p["Price"] - p["Material cost"] - p["Energy cost"]
    return margin * p["Output"] * (1 - (1 + p["Rate"]) ** -12) / p["Rate"] - p["Capital"]


def draw(data):
    base, change = data.set_index("parameter")["base"].to_dict(), np.linspace(-.3, .3, 25)
    centre = model(base)
    curves = {n: np.array([model(base | {n: v * (1 + c)}) for c in change]) / centre - 1 for n, v in base.items()}
    slope = {n: (c[13] - c[11]) / (change[13] - change[11]) for n, c in curves.items()}
    lead = max(slope, key=lambda n: abs(slope[n]))
    fig, ax = canvas(f"A 10% change in {lead.lower()} moves the value by {abs(slope[lead]) * 10:.0f}%", "Each line varies one parameter; numbers = elasticity at the base case; dashed = value falls to zero", (7.4, 4.9))
    ends = sorted(curves, key=lambda n: curves[n][-1])
    place = np.array([curves[n][-1] for n in ends])
    gap = .06 * np.ptp(np.array(list(curves.values())))
    for i in range(1, len(place)):
        place[i] = max(place[i], place[i - 1] + gap)
    for i, n in enumerate(curves):
        ax.plot(change * 100, curves[n] * 100, color=PALETTE[i], lw=2.8 if n == lead else 1.7)
        at = place[ends.index(n)] * 100
        ax.plot([30, 31.5], [curves[n][-1] * 100, at], color=PALETTE[i], lw=.8)
        ax.text(32, at, f"{n}  {slope[n]:+.2f}", va="center", weight="bold" if n == lead else "normal")
    ax.axhline(0, color=INK, lw=.9)
    ax.axvline(0, color=INK, lw=.9)
    ax.axhline(-100, color=PALETTE[3], lw=1, ls="--")
    ax.set(xlabel="Change in parameter, %", ylabel="Change in net value, %", xlim=(-31, 50), xticks=range(-30, 31, 10))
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
