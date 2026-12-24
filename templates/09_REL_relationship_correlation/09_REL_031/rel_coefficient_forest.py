"""分组回归系数森林图

用森林图并排比较多个模型或子样本的回归系数与置信区间。

数据列（data/data.csv，示例为模拟数据）：Digital finance, Urbanisation, Education, Openness, Industry share, growth, region
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats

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
    rng = np.random.default_rng(31)
    names = ["Digital finance", "Urbanisation", "Education", "Openness", "Industry share"]
    out = []
    for g, b in (("East", [.5, .3, .25, .2, -.05]), ("Central", [.3, .22, .3, .05, .12]), ("West", [.1, .12, .33, -.08, .3])):
        X = rng.normal(size=(130, 5))
        out.append(pd.DataFrame(X, columns=names).assign(growth=X @ b + rng.normal(0, 1, 130), region=g))
    return pd.concat(out).round(4)


def draw(data):
    names = [c for c in data if c not in ("growth", "region")]
    parts = {"All": data} | dict(list(data.groupby("region", sort=False)))
    rows = {}
    for g, d in parts.items():
        Z = np.c_[np.ones(len(d)), stats.zscore(d[names])]
        y = stats.zscore(d["growth"].to_numpy())
        inv = np.linalg.inv(Z.T @ Z)
        b = inv @ Z.T @ y
        dof = len(d) - Z.shape[1]
        se = np.sqrt(((y - Z @ b) ** 2).sum() / dof * np.diag(inv))
        rows[g] = b[1:], stats.t.ppf(.975, dof) * se[1:], stats.t.ppf(.95, dof) * se[1:]
    fig, ax = canvas(f"The effect of {names[0].lower()} fades from east to west", "Standardised coefficients; thin line = 95% interval, thick = 90%; open marker = 95% interval includes zero", (7.6, 5.6))
    colors = [INK, *PALETTE]
    for i, name in enumerate(names):
        if i % 2 == 0:
            ax.axhspan(i - .5, i + .5, color="#F5F7F9", lw=0, zorder=0)
        for k, (g, (b, wide, narrow)) in enumerate(rows.items()):
            y = i + (k - (len(rows) - 1) / 2) * .2
            ax.plot([b[i] - wide[i], b[i] + wide[i]], [y, y], color=colors[k], lw=1.3)
            ax.plot([b[i] - narrow[i], b[i] + narrow[i]], [y, y], color=colors[k], lw=3.4, alpha=.6)
            ax.scatter(b[i], y, s=48, marker="D" if k == 0 else "o", facecolor=colors[k] if abs(b[i]) > wide[i] else "white", edgecolor=colors[k], lw=1.5, zorder=3, label=f"{g} (n = {len(parts[g])})" if i == 0 else None)
    ax.axvline(0, color=INK, lw=1, ls="--")
    ax.set(yticks=range(len(names)), yticklabels=names, ylim=(len(names) - .5, -.5), xlabel="Standardised coefficient")
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=4)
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
