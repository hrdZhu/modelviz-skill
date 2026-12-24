"""精确率—召回率曲线图

用 PR 曲线和等 F1 线比较类别不平衡下的分类模型。

数据列（data/data.csv，示例为模拟数据）：label, Rule based, Forest, Boosting
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from sklearn.metrics import average_precision_score, precision_recall_curve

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
    rng = np.random.default_rng(11)
    y = rng.binomial(1, .08, 3000)
    return pd.DataFrame({"label": y} | {n: (rng.normal(size=3000) + g * y) for n, g in (("Rule based", 1.2), ("Forest", 2.0), ("Boosting", 2.6))}).round(4)


def draw(data):
    y = data["label"]
    ap = {m: average_precision_score(y, data[m]) for m in data.columns[1:]}
    best = max(ap, key=ap.get)
    fig, ax = canvas(f"{best} keeps precision longest (AP = {ap[best]:.2f})", f"Positives are {y.mean():.0%} of cases; grey curves join equal F1; dots mark each model's best F1", (6.6, 5.2))
    r = np.linspace(.01, 1, 300)
    for f in (.2, .4, .6, .8):
        p = f * r / (2 * r - f)
        ok = (p > 0) & (p <= 1)
        ax.plot(r[ok], p[ok], color="#D3DBE2", lw=1)
        ax.text(1.005, f / (2 - f), f"F1 {f}", size=7.5, color=MUTED, va="center")
    ax.axhline(y.mean(), color=MUTED, ls="--", lw=1)
    ax.text(.01, y.mean() + .015, "random guess", size=8, color=MUTED)
    for i, m in enumerate(ap):
        p, q, _ = precision_recall_curve(y, data[m])
        f1 = 2 * p * q / np.maximum(p + q, 1e-9)
        ax.step(q, p, where="post", color=PALETTE[i], lw=2.6 if m == best else 1.6, label=f"{m}  AP = {ap[m]:.2f}")
        ax.scatter(q[f1.argmax()], p[f1.argmax()], s=80, color=PALETTE[i], edgecolor="white", zorder=4)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
    ax.legend(loc="upper right")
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
