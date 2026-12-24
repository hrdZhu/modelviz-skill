"""分类决策边界图

用概率底色与边界线比较不同分类器在二维特征上的划分。

数据列（data/data.csv，示例为模拟数据）：x1, x2, label
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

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

DIV = LinearSegmentedColormap.from_list(
    "polar", ["#9E3322", "#DE8D78", "#F3F2EF", "#7FABCB", "#1B4F86"])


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
    rng = np.random.default_rng(22)
    t = rng.uniform(0, np.pi, 180)
    X = np.r_[np.c_[np.cos(t[:90]), np.sin(t[:90])], np.c_[1 - np.cos(t[90:]), .5 - np.sin(t[90:])]] + rng.normal(0, .19, (180, 2))
    return pd.DataFrame(X, columns=["x1", "x2"]).round(4).assign(label=np.repeat([0, 1], 90))


def draw(data):
    X, y = data[["x1", "x2"]].to_numpy(), data["label"].to_numpy()
    models = {"Logistic": LogisticRegression(), "k-NN": KNeighborsClassifier(9), "RBF SVM": SVC(C=5), "Forest": RandomForestClassifier(150, min_samples_leaf=3, random_state=0)}
    low, high = X.min(0) - .4, X.max(0) + .4
    gx, gy = np.meshgrid(np.linspace(low[0], high[0], 180), np.linspace(low[1], high[1], 180))
    score = {n: cross_val_score(m, X, y, cv=KFold(5, shuffle=True, random_state=0)).mean() for n, m in models.items()}
    fig, axes = canvas("Flexible models bend around the two moons", "Background = decision score, line = boundary, crosses = training errors; accuracy from five-fold CV", (8, 6.4), nrows=2, ncols=2, sharex=True, sharey=True)
    for ax, (name, model) in zip(axes.flat, models.items()):
        model.fit(X, y)
        flat = np.c_[gx.ravel(), gy.ravel()]
        z = 1 / (1 + np.exp(-1.6 * model.decision_function(flat))) if name == "RBF SVM" else model.predict_proba(flat)[:, 1]
        z = z.reshape(gx.shape)
        ax.contourf(gx, gy, z, levels=np.linspace(0, 1, 11), cmap=DIV, alpha=.55)
        ax.contour(gx, gy, z, levels=[.5], colors=[INK], linewidths=1.8)
        wrong = model.predict(X) != y
        for k in (0, 1):
            ax.scatter(*X[(y == k) & ~wrong].T, s=16, color=PALETTE[[3, 0][k]], edgecolor="white", lw=.4)
        ax.scatter(*X[wrong].T, s=36, marker="x", color=INK, lw=1.5)
        ax.set(xticks=[], yticks=[])
        panel(ax, f"{name}  {score[name]:.0%}")
    fig.supxlabel("Feature 1", size=9)
    fig.supylabel("Feature 2", size=9)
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
