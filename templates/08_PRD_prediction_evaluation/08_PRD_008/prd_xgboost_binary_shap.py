"""XGBoost二分类评估图

用 XGBoost 二分类 SHAP 瀑布或贡献图解释单个样本的分类驱动因素。

数据列（data/data.csv，示例为模拟数据）：Income, Debt, Age, Late, Tenure, Loans, label
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def demo_data():
    rng = np.random.default_rng(8)
    X = pd.DataFrame({"Income": rng.normal(55, 15, 400), "Debt": rng.gamma(2, 12, 400), "Age": rng.uniform(20, 70, 400), "Late": rng.poisson(1.1, 400), "Tenure": rng.uniform(0, 15, 400), "Loans": rng.integers(0, 6, 400)})
    z = -.05 * (X["Income"] - 55) + .055 * (X["Debt"] - 24) + .8 * (X["Late"] - 1.1) - .1 * (X["Tenure"] - 7) - .4
    return X.round(1).assign(label=rng.binomial(1, 1 / (1 + np.exp(-z))))


def draw(data):
    X, y = data.drop(columns="label").astype(float), data["label"]
    model = xgb.train({"objective": "binary:logistic", "max_depth": 3, "eta": .1, "seed": 0}, xgb.DMatrix(X, y), 120)
    part = model.predict(xgb.DMatrix(X), pred_contribs=True)  # exact TreeSHAP, last column = base value
    case = int(part.sum(1).argmax())
    phi, base = part[case, :-1], part[case, -1]
    order = np.abs(phi).argsort()
    total = part[case].sum()
    prob = lambda v: 1 / (1 + np.exp(-v))
    fig, (ax, side) = canvas(f"Case {case} is flagged with probability {prob(total):.0%}", "XGBoost TreeSHAP in log-odds: from the base rate to this case; right = mean |SHAP| over all cases", (9, 4.8), ncols=2, width_ratios=[2, 1], sharey=True)
    level, reach = base, np.ptp(np.r_[base, base + np.cumsum(phi[order])])
    for i, j in enumerate(order):
        color = PALETTE[3] if phi[j] > 0 else PALETTE[0]
        ax.barh(i, phi[j], left=level, height=.58, color=color)
        ax.text(max(level, level + phi[j]) + reach * .015, i, f"{phi[j]:+.2f}", va="center", weight="bold", color=color)
        ax.plot([level + phi[j]] * 2, [i - .29, i + 1.29 if i < len(order) - 1 else i + .5], color=MUTED, lw=.9)
        level += phi[j]
    ax.axvline(base, color=INK, lw=1, ls=":")
    ax.text(base, -.72, f"base {prob(base):.0%}", ha="center", va="top", size=8.5)
    ax.text(total, len(order) - .38, f"final {prob(total):.0%}", ha="center", size=8.5, weight="bold")
    ax.set(yticks=range(len(order)), yticklabels=[f"{X.columns[j]} = {X.iloc[case, j]:g}" for j in order], ylim=(-1.1, len(order)), xlabel="Log-odds")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    side.barh(range(len(order)), np.abs(part[:, :-1]).mean(0)[order], height=.58, color="#B7C5D1")
    side.set_xlabel("Mean |SHAP|")
    side.tick_params(axis="y", length=0)
    panel(side, "All cases")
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
