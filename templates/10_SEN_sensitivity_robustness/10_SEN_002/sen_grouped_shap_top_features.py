"""分组SHAP重要性与头部特征图

用分组 SHAP 重要性条形图和头部特征占比展示关键变量贡献。

数据列（data/data.csv，示例为模拟数据）：Clinic:Age, Clinic:BMI, Clinic:SBP, Blood:Glucose, Blood:LDL, Blood:CRP, Blood:Urea, Gene:APOE, Gene:TCF7, Gene:FTO, Life:Smoking, Life:Exercise, Life:Sleep, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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
    rng = np.random.default_rng(2)
    cols = ["Clinic:Age", "Clinic:BMI", "Clinic:SBP", "Blood:Glucose", "Blood:LDL", "Blood:CRP", "Blood:Urea", "Gene:APOE", "Gene:TCF7", "Gene:FTO", "Life:Smoking", "Life:Exercise", "Life:Sleep"]
    X = rng.normal(size=(280, 13))
    y = X @ [1.4, .7, .8, 1.7, .5, .9, .1, .6, .2, .1, .8, -.5, -.1] + rng.normal(0, .7, 280)
    return pd.DataFrame(X, columns=cols).assign(target=y).round(4)


def draw(data):
    top_n = 8
    X, y = data.drop(columns="target"), data["target"]
    model = GradientBoostingRegressor(random_state=0).fit(X.to_numpy(), y)
    weight = pd.Series(np.abs(shapley(model.predict, X, 20)).mean(0), X.columns).sort_values(ascending=False)
    weight = weight / weight.sum() * 100
    kinds = list(dict.fromkeys(c.split(":")[0] for c in weight.index))
    color = lambda c: PALETTE[kinds.index(c.split(":")[0])]
    head = weight.iloc[:top_n]
    fig, (ax, ring) = canvas(f"The top {top_n} features supply {head.sum():.0f}% of the explanation", "Share of mean |Shapley value|; line = running total; ring = total by feature group", (9, 4.8), ncols=2, width_ratios=[1.7, 1])
    ax.barh(range(top_n), head, height=.62, color=[color(c) for c in head.index])
    run = head.cumsum()
    top = ax.twiny()
    top.plot(run, range(top_n), color=INK, marker="o", ms=5, mec="white", lw=1.3)
    top.set(xlim=(0, 100), xlabel="Running total, %")
    top.spines[["top"]].set_visible(True)
    for i, (c, v) in enumerate(head.items()):
        ax.text(v + .4, i, f"{v:.1f}%", va="center", weight="bold")
    ax.set(yticks=range(top_n), yticklabels=[c.split(":")[1] for c in head.index], ylim=(top_n - .4, -.6), xlabel="Share of explanation, %", xlim=(0, head.max() * 1.9))
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    total = weight.groupby([c.split(":")[0] for c in weight.index]).sum()[kinds]
    parts, _ = ring.pie(total, colors=PALETTE[:len(kinds)], startangle=90, counterclock=False, wedgeprops={"width": .34, "edgecolor": "white", "linewidth": 2.5})
    for w, (g, v) in zip(parts, total.items()):
        a = np.radians((w.theta1 + w.theta2) / 2)
        ring.text(1.24 * np.cos(a), 1.2 * np.sin(a), f"{g}\n{v:.0f}%", ha="center", va="center", weight="bold")
    ring.text(0, 0, f"{len(weight)}\nfeatures", ha="center", va="center", size=11)
    ring.set(xlim=(-1.5, 1.5), ylim=(-1.4, 1.4))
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
