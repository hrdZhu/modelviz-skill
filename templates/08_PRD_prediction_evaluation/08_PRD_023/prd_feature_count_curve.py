"""特征数量—性能曲线图

展示逐步加入特征时交叉验证得分的变化与最优特征数。

数据列（data/data.csv，示例为模拟数据）：F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11, F12, F13, F14, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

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
    rng = np.random.default_rng(23)
    X = rng.normal(size=(240, 14))
    y = 2.2 * X[:, 0] + 1.5 * X[:, 3] - 1.2 * X[:, 5] + .8 * X[:, 8] * (X[:, 8] > 0) + .5 * X[:, 10] + rng.normal(0, 1.1, 240)
    return pd.DataFrame(np.c_[X, y], columns=[f"F{i + 1}" for i in range(14)] + ["target"]).round(4)


def draw(data):
    X, y = data.drop(columns="target"), data["target"]
    folds, left, chosen, scores = KFold(5, shuffle=True, random_state=0), list(X), [], []
    while left:
        trial = {c: cross_val_score(LinearRegression(), X[[*chosen, c]], y, cv=folds, scoring="r2") for c in left}
        pick = max(trial, key=lambda c: trial[c].mean())
        chosen.append(pick)
        left.remove(pick)
        scores.append(trial[pick])
    scores = np.array(scores)
    mean, err = scores.mean(1), scores.std(1) / np.sqrt(scores.shape[1])
    top = mean.argmax()
    lean = int(np.flatnonzero(mean >= mean[top] - err[top])[0])
    k = np.arange(1, len(mean) + 1)
    fig, ax = canvas(f"{lean + 1} features are enough (R² = {mean[lean]:.2f})", f"Forward selection, five-fold CV ± 1 s.e.; the one-standard-error rule trims {top - lean} features from the maximum", (7.4, 4.5))
    ax.axhspan(mean[top] - err[top], mean[top], color=PALETTE[2], alpha=.15, lw=0)
    ax.fill_between(k, mean - err, mean + err, color=PALETTE[0], alpha=.17, lw=0)
    ax.plot(k, mean, color=PALETTE[0], marker="o", mec="white", ms=7)
    ax.scatter(k[top], mean[top], s=120, facecolor="none", edgecolor=PALETTE[2], lw=2, label="Highest score", zorder=3)
    ax.scatter(k[lean], mean[lean], s=120, color=PALETTE[1], edgecolor="white", label="Recommended", zorder=3)
    ax.set_xticks(k, [f"{i}\n+{c}" for i, c in zip(k, chosen)], size=8)
    ax.set(xlabel="Number of features (added feature below)", ylabel="Cross-validated R²")
    ax.legend(loc="lower right")
    ax.grid(axis="y")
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
