"""多项式拟合对比图

比较不同阶数拟合曲线并用交叉验证和 AIC 选择模型。

数据列（data/data.csv，示例为模拟数据）：dose, yield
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
    rng = np.random.default_rng(29)
    x = np.sort(rng.uniform(0, 10, 45))
    return pd.DataFrame({"dose": x, "yield": 2 + 2.4 * x - .3 * x ** 2 + .009 * x ** 3 + rng.normal(0, .7, 45)}).round(3)


def draw(data):
    x, y = data["dose"].to_numpy(), data["yield"].to_numpy()
    n, degrees = len(x), np.arange(1, 9)
    fold = np.random.default_rng(0).permutation(n) % 9
    t = lambda v: (np.asarray(v) - x.mean()) / x.std()
    cv, aicc = [], []
    for d in degrees:
        miss = [y[fold == k] - np.polyval(np.polyfit(t(x[fold != k]), y[fold != k], d), t(x[fold == k])) for k in range(9)]
        cv.append(np.sqrt((np.concatenate(miss) ** 2).mean()))
        rss, k = ((y - np.polyval(np.polyfit(t(x), y, d), t(x))) ** 2).sum(), d + 2
        aicc.append(n * np.log(rss / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1))
    best = degrees[np.argmin(aicc)]
    fig, (ax, side) = canvas(f"A degree-{best} polynomial balances fit and complexity", "Left: candidate curves; right: AICc difference (bars) and nine-fold error (line, relative to its minimum)", (8.8, 4.5), ncols=2, width_ratios=[1.4, 1])
    grid = np.linspace(x.min(), x.max(), 300)
    ax.scatter(x, y, s=30, color="#A9B6C2", edgecolor="white", lw=.6, zorder=2)
    for d, color, style in ((1, PALETTE[3], "--"), (best, PALETTE[0], "-"), (degrees[-1], PALETTE[1], "-.")):
        ax.plot(grid, np.polyval(np.polyfit(t(x), y, d), t(grid)), color=color, ls=style, lw=2.8 if d == best else 1.5, label=f"degree {d}", zorder=3)
    ax.set(xlabel="Dose", ylabel="Yield")
    ax.legend(loc="lower right")
    delta = np.array(aicc) - min(aicc)
    side.barh(degrees, np.minimum(delta, 30), height=.6, color=np.where(degrees == best, PALETTE[0], "#C5D0DA"))
    for d, v in zip(degrees, delta):
        side.text(min(v, 30) + .5, d, f"{v:.1f}" + (" (cut)" if v > 30 else ""), va="center", size=8.3)
        side.text(1.02, d, f"{cv[d - 1]:.2f}", transform=side.get_yaxis_transform(), va="center", size=8.3, weight="bold" if d - 1 == np.argmin(cv) else "normal")
    side.text(1.02, .25, "CV RMSE", transform=side.get_yaxis_transform(), color=MUTED, size=8)
    side.set(ylim=(8.6, .1), yticks=degrees, xlabel="ΔAICc", ylabel="Degree", xlim=(0, 38))
    fig.texts[1].set_text("Left: candidate curves; right: ΔAICc bars with the nine-fold cross-validated RMSE listed alongside")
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
