"""龙卷风敏感性图

用龙卷风图展示各参数取高低值时模型输出的变化幅度。

数据列（data/data.csv，示例为模拟数据）：parameter, low, base, high
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch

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
    return pd.DataFrame({"parameter": ["Price", "Volume", "Unit cost", "Discount rate", "Investment", "Fixed cost", "Tax rate"],
                         "low": [9.0, 90, 5.4, .06, 900, 95, .20], "base": [10.0, 110, 6.0, .08, 1000, 110, .25], "high": [11.0, 125, 6.8, .11, 1200, 130, .28]})


def model(p):  # replace with your own scalar model
    cash = ((p["Price"] - p["Unit cost"]) * p["Volume"] - p["Fixed cost"]) * (1 - p["Tax rate"])
    return -p["Investment"] + cash * (1 - (1 + p["Discount rate"]) ** -10) / p["Discount rate"]


def draw(data):
    base = data.set_index("parameter")["base"].to_dict()
    centre = model(base)
    for side in ("low", "high"):
        data[f"at_{side}"] = [model(base | {r["parameter"]: r[side]}) for _, r in data.iterrows()]
    data["span"] = (data["at_high"] - data["at_low"]).abs()
    data = data.sort_values("span").reset_index(drop=True)
    fig, ax = canvas(f"{data['parameter'].iloc[-1]} is the most influential assumption", f"Net present value when one parameter moves to its low or high value; base case = {centre:,.0f}", (7.8, 4.8))
    for i, r in data.iterrows():
        for side, color in (("low", PALETTE[1]), ("high", PALETTE[0])):
            ax.barh(i, r[f"at_{side}"] - centre, left=centre, height=.62, color=color)
            up = r[f"at_{side}"] >= centre
            ax.annotate(f"{r[side]:g}", (r[f"at_{side}"], i), (4 if up else -4, 0), textcoords="offset points", ha="left" if up else "right", va="center", size=8.5)
    ax.axvline(centre, color=INK, lw=1.2)
    if data[["at_low", "at_high"]].min().min() < 0:
        ax.axvline(0, color=PALETTE[3], lw=1.2, ls="--")
        ax.text(0, -.75, "break-even", color=PALETTE[3], ha="center", va="top", size=8)
    ax.set(yticks=range(len(data)), yticklabels=data["parameter"], xlabel="Net present value", ylim=(-1.1, len(data) - .4))
    ax.margins(x=.1)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.legend(handles=[Patch(color=PALETTE[1], label="low value"), Patch(color=PALETTE[0], label="high value")], loc="lower right")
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
