"""多模型回归学习曲线与预测评估

用学习曲线和预测评估面板展示多模型回归的训练样本效应与泛化性能。

数据列（data/data.csv，示例为模拟数据）：x1, x2, x3, x4, x5, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict, learning_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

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
    rng = np.random.default_rng(3)
    X = rng.uniform(-2, 2, (320, 5))
    y = 3 * np.sin(1.6 * X[:, 0]) + X[:, 1] ** 2 + 1.5 * X[:, 2] + rng.normal(0, .8, 320)
    return pd.DataFrame(np.c_[X, y], columns=["x1", "x2", "x3", "x4", "x5", "target"]).round(4)


def draw(data):
    X, y = data.drop(columns="target").to_numpy(), data["target"].to_numpy()
    models = {"Ridge": Ridge(), "SVR": make_pipeline(StandardScaler(), SVR(C=20)), "Forest": RandomForestRegressor(60, min_samples_leaf=2, random_state=0), "Boosting": GradientBoostingRegressor(random_state=0)}
    curves = {n: learning_curve(m, X, y, train_sizes=np.linspace(.12, 1, 7), cv=KFold(5, shuffle=True, random_state=0), scoring="r2") for n, m in models.items()}
    final = {n: c[2][-1].mean() for n, c in curves.items()}
    best = max(final, key=final.get)
    fig, ax = canvas(f"{best} generalises best; more data still helps", "Five-fold R²: solid = validation, dashed = training, band = ± 1 s.d. of folds", (9.2, 5.2), mosaic="01v;23v", width_ratios=[1, 1, 1.25], sharex=False)
    for i, (name, (size, train, test)) in enumerate(curves.items()):
        a = ax[str(i)]
        a.fill_between(size, test.mean(1) - test.std(1), test.mean(1) + test.std(1), color=PALETTE[i], alpha=.2, lw=0)
        a.plot(size, test.mean(1), color=PALETTE[i], marker="o", ms=5, mec="white")
        a.plot(size, train.mean(1), color=PALETTE[i], ls="--", lw=1.3)
        a.text(size[-1], test[-1].mean() - .06, f"{final[name]:.2f}", ha="right", va="top", weight="bold")
        a.set(ylim=(0, 1.04), xlabel="Training samples" if i > 1 else "", ylabel="R²" if i % 2 == 0 else "")
        a.grid(axis="y")
        panel(a, f"{name}  gap {train[-1].mean() - final[name]:.2f}")
    guess = cross_val_predict(models[best], X, y, cv=KFold(5, shuffle=True, random_state=0))
    span = [min(y.min(), guess.min()), max(y.max(), guess.max())]
    ax["v"].plot(span, span, color=INK, lw=1, ls="--")
    ax["v"].scatter(y, guess, s=16, color=PALETTE[list(models).index(best)], alpha=.6, lw=0)
    ax["v"].set(xlabel="Observed", ylabel="Out-of-fold prediction")
    panel(ax["v"], f"{best}: held-out predictions")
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
