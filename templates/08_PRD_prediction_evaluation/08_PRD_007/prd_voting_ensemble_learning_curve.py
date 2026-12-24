"""投票集成学习验证图

用学习曲线评估投票集成模型在不同训练样本量下的表现。

数据列（data/data.csv，示例为模拟数据）：a, b, c, d, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, learning_curve
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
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


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 4))
    y = 2 * X[:, 0] + np.where(X[:, 1] > 0, 2, -1) * X[:, 2] + rng.normal(0, .9, 300)
    return pd.DataFrame(np.c_[X, y], columns=["a", "b", "c", "d", "target"]).round(4)


def draw(data):
    X, y = data.drop(columns="target").to_numpy(), data["target"].to_numpy()
    parts = [("Ridge", Ridge()), ("KNN", make_pipeline(StandardScaler(), KNeighborsRegressor(7))), ("Forest", RandomForestRegressor(50, random_state=0))]
    models = dict(parts) | {"Voting": VotingRegressor(parts)}
    folds, sizes = KFold(5, shuffle=True, random_state=1), np.linspace(.15, 1, 6)
    curve = {n: learning_curve(m, X, y, train_sizes=sizes, cv=folds, scoring="r2")[:3] for n, m in models.items()}
    size, train, test = curve["Voting"]
    single = max(curve[n][2][-1].mean() for n, _ in parts)
    fig, (ax, bar) = canvas(f"Voting changes R² by {test[-1].mean() - single:+.3f} against the best single model", "Learning curves on five folds; bars = final validation score with fold spread", (8.6, 4.5), ncols=2, width_ratios=[1.8, 1])
    for name, (s, _, v) in curve.items():
        if name != "Voting":
            ax.plot(s, v.mean(1), color="#A9B6C2", lw=1.4)
            ax.text(s[-1] * 1.015, v[-1].mean(), name, va="center", size=8, color=MUTED)
    ax.fill_between(size, train.mean(1), test.mean(1), color=PALETTE[1], alpha=.14, lw=0)
    ax.plot(size, train.mean(1), color=PALETTE[1], ls="--", label="Voting, training")
    ax.errorbar(size, test.mean(1), test.std(1), color=PALETTE[0], marker="o", mec="white", ms=8, lw=2.6, elinewidth=1.2, label="Voting, validation")
    ax.set(xlabel="Training samples", ylabel="R²", xlim=(size[0] * .8, size[-1] * 1.14))
    ax.legend(loc="lower right", bbox_to_anchor=(.92, 0))
    ax.grid(axis="y")
    names = sorted(curve, key=lambda n: curve[n][2][-1].mean())
    for i, n in enumerate(names):
        v = curve[n][2][-1]
        bar.barh(i, v.mean(), height=.55, color=PALETTE[0] if n == "Voting" else "#C5D0DA")
        bar.scatter(v, [i] * 5, s=14, color=INK, zorder=3, lw=0)
        bar.text(v.max() + .02, i, f"{v.mean():.3f}", va="center")
    bar.set(yticks=range(len(names)), yticklabels=names, xlim=(0, 1.15), xlabel="Validation R²")
    bar.tick_params(axis="y", length=0, labelcolor=INK)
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
