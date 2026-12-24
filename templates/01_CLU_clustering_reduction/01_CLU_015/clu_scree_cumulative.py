"""碎石图与累计方差图

用特征值碎石图和累计解释方差确定保留的主成分个数。

数据列（data/data.csv，示例为模拟数据）：x1, x2, x3, x4, x5, x6, x7, x8, x9, x10
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.preprocessing import StandardScaler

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
    rng = np.random.default_rng(15)
    X = rng.normal(size=(120, 4)) @ rng.normal(size=(4, 10)) + rng.normal(0, .9, (120, 10))
    return pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(10)]).round(3)


def draw(data):
    Z = StandardScaler().fit_transform(data)
    value = np.sort(np.linalg.eigvalsh(np.corrcoef(Z.T)))[::-1]
    rng = np.random.default_rng(0)
    noise = [np.sort(np.linalg.eigvalsh(np.corrcoef(rng.normal(size=Z.shape).T)))[::-1] for _ in range(100)]
    limit = np.quantile(noise, .95, axis=0)
    keep, k = int((value > limit).cumprod().sum()), np.arange(1, len(value) + 1)
    total = value.cumsum() / value.sum()
    fig, (top, low) = canvas(f"Retain {keep} components, {total[keep - 1]:.0%} of variance",
                             "Observed eigenvalues against the 95% limit from parallel analysis", (6.4, 5.4),
                             nrows=2, sharex=True, height_ratios=[1.5, 1])
    top.vlines(k, 0, value, color=np.where(k <= keep, PALETTE[0], "#C3CCD5"), lw=9)
    top.plot(k, limit, color=PALETTE[3], ls="--", marker=".", label="Random data, 95%")
    for x, y in zip(k[:keep], value):
        top.text(x, y + .1, f"{y:.2f}", ha="center", size=8)
    top.set(ylabel="Eigenvalue", ylim=(0, value[0] * 1.15))
    top.legend()
    low.step(k, total, where="mid", color=PALETTE[2])
    low.fill_between(k, total, step="mid", color=PALETTE[2], alpha=.15)
    low.axhline(.8, color=MUTED, lw=.9, ls=":")
    low.text(k[-1] + .4, .81, "80%", ha="right", va="bottom", size=8, color=MUTED)
    low.set(xlabel="Component", ylabel="Cumulative share", ylim=(0, 1.05), xticks=k)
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
