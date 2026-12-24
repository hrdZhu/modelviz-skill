"""样本贡献对比图

并排对比多个样本的特征贡献，解释预测差异来源。

数据列（data/data.csv，示例为模拟数据）：Area, Age, Distance, Rooms, School, Floor, price
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import Patch
from sklearn.ensemble import GradientBoostingRegressor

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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def shapley(predict, X, rounds=24, seed=0):
    """Permutation-sampling Shapley values (row x feature), background drawn from ``X``."""
    rng, X = np.random.default_rng(seed), np.asarray(X, float)
    n, p = X.shape
    total = np.zeros((n, p))
    for _ in range(rounds):
        mixed = X[rng.integers(0, n, n)].copy()
        before = predict(mixed)
        for j in rng.permutation(p):
            mixed[:, j] = X[:, j]
            after = predict(mixed)
            total[:, j] += after - before
            before = after
    return total / rounds


def demo_data():
    rng = np.random.default_rng(20)
    X = np.c_[rng.uniform(30, 160, 300), rng.uniform(0, 40, 300), rng.uniform(1, 20, 300), rng.integers(1, 6, 300), rng.uniform(0, 10, 300), rng.uniform(1, 30, 300)]
    y = 3.1 * X[:, 0] - 2.2 * X[:, 1] - 5 * X[:, 2] + 12 * X[:, 3] + 6 * X[:, 4] + 1.5 * X[:, 5] + .02 * X[:, 0] * X[:, 4] * 3 + rng.normal(0, 12, 300)
    return pd.DataFrame(X, columns=["Area", "Age", "Distance", "Rooms", "School", "Floor"]).assign(price=y).round(2)


def draw(data):
    X, y = data.drop(columns="price"), data["price"]
    model = GradientBoostingRegressor(random_state=0).fit(X.to_numpy(), y)
    guess = model.predict(X.to_numpy())
    cases = [int(np.abs(guess - np.quantile(guess, q)).argmin()) for q in (.1, .5, .95)]
    phi = shapley(model.predict, X, 60)[cases]
    base = guess.mean()
    order = np.abs(phi).sum(0).argsort()[::-1]
    reach = np.abs(np.r_[phi.clip(0).sum(1), phi.clip(None, 0).sum(1)]).max()
    fig, ax = canvas(f"{X.columns[order[0]]} explains most of the gap between homes", f"Feature contributions relative to the average prediction of {base:.0f}", (8.6, 5.8))
    for i, (c, row) in enumerate(zip(cases, phi)):
        right = left = 0
        for j in order:
            v = row[j]
            start = right if v > 0 else left
            ax.barh(i, v, left=start, height=.4, color=PALETTE[j], edgecolor="white", lw=1.6)
            if abs(v) > .07 * reach:
                ax.text(start + v / 2, i, f"{v:+.0f}", ha="center", va="center", color=ink_on(Patch(color=PALETTE[j]).get_facecolor()), size=8.5)
            right, left = (right + v, left) if v > 0 else (right, left + v)
        ax.plot([row.sum()] * 2, [i - .28, i + .28], color=INK, lw=3)
        ax.text(row.sum(), i - .3, f"{guess[c]:.0f}", ha="center", va="bottom", weight="bold")
        ax.text(.5, i + .26, "   ".join(f"{X.columns[j]} {X.iloc[c, j]:.0f}" for j in order), transform=ax.get_yaxis_transform(), ha="center", va="top", size=8, color=MUTED, zorder=4, bbox={"fc": "white", "ec": "none", "pad": 1})
    ax.axvline(0, color=INK, lw=.9)
    ax.set(yticks=range(3), yticklabels=[f"Home {c}\n({t})" for c, t in zip(cases, ("cheap", "typical", "expensive"))], ylim=(2.65, -.65), xlabel="Contribution to predicted price")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    fig.legend(handles=[Patch(color=PALETTE[j], label=X.columns[j]) for j in order], loc="outside lower center", ncols=len(order))
    fig.texts[1].set_text(f"Feature contributions relative to the average prediction of {base:.0f}; black mark = net prediction")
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
