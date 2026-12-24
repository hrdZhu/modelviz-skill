"""多分类 ROC 曲线图

用一对多 ROC 曲线与宏平均、微平均 AUC 评价多分类模型。

数据列（data/data.csv，示例为模拟数据）：p_Normal, p_Mild, p_Moderate, p_Severe, label
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.metrics import auc, roc_curve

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
    rng = np.random.default_rng(21)
    y = rng.choice(4, 700, p=[.4, .3, .2, .1])
    z = rng.normal(size=(700, 4)) + np.array([2.4, 1.7, 1.2, 2.0])[y][:, None] * np.eye(4)[y]
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    names = ["Normal", "Mild", "Moderate", "Severe"]
    return pd.DataFrame(p, columns=[f"p_{n}" for n in names]).round(5).assign(label=[names[k] for k in y])


def draw(data):
    names = [c[2:] for c in data if c.startswith("p_")]
    score = data[[f"p_{n}" for n in names]].to_numpy()
    truth = (data["label"].to_numpy()[:, None] == np.array(names)).astype(int)
    grid, curves = np.linspace(0, 1, 200), [roc_curve(truth[:, k], score[:, k])[:2] for k in range(len(names))]
    macro = np.mean([np.interp(grid, *c) for c in curves], axis=0)
    micro = roc_curve(truth.ravel(), score.ravel())[:2]
    area = [auc(*c) for c in curves]
    fig, axes = canvas(f"{names[int(np.argmin(area))]} cases are hardest to recognise", f"One-versus-rest ROC; macro AUC = {np.mean(area):.3f}, micro AUC = {auc(*micro):.3f}; dashed = macro average", (9.2, 3.7), ncols=len(names), sharey=True)
    for k, (ax, (f, t)) in enumerate(zip(axes, curves)):
        ax.plot([0, 1], [0, 1], color=HAIR, lw=1.2)
        ax.fill_between(f, t, color=PALETTE[k], alpha=.15, lw=0)
        ax.plot(f, t, color=PALETTE[k], lw=2.2)
        ax.plot(grid, macro, color=INK, lw=1.1, ls="--")
        ax.text(.95, .08, f"AUC {area[k]:.3f}\nn = {truth[:, k].sum()}", ha="right", transform=ax.transAxes, weight="bold")
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1.01), xticks=[0, .5, 1], yticks=[0, .5, 1], xlabel="False positive rate")
        panel(ax, names[k])
    axes[0].set_ylabel("True positive rate")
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
