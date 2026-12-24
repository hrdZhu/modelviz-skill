"""Mantel网络相关热图

用 Mantel 网络和相关热图组合展示距离矩阵或变量组之间的关联。

数据列（data/data.csv，示例为模拟数据）：env:pH, env:SOC, env:TN, env:TP, env:Moisture, env:Salinity, env:Temp, env:Clay, Bacteria:1, Bacteria:2, Bacteria:3, Bacteria:4, Bacteria:5, Fungi:1, Fungi:2, Fungi:3, Fungi:4, Fungi:5, Protists:1, Protists:2, Protists:3, Protists:4, Protists:5
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import stats
from scipy.spatial.distance import pdist, squareform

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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(13)
    f = rng.normal(size=(46, 4))
    env = ["pH", "SOC", "TN", "TP", "Moisture", "Salinity", "Temp", "Clay"]
    E = f[:, [0, 1, 1, 2, 2, 0, 3, 3]] * [1, 1, 1, 1, 1, -1, 1, 1] + rng.normal(0, .55, (46, 8))
    frame = {f"env:{n}": E[:, k] for k, n in enumerate(env)}
    for g, w in (("Bacteria", [1.4, .4, 0, .1]), ("Fungi", [.1, 1.4, .3, 0]), ("Protists", [0, .1, .6, .5])):
        for k in range(5):
            frame[f"{g}:{k + 1}"] = f @ (np.array(w) * rng.choice([-1, 1], 4)) + rng.normal(0, .7, 46)
    return pd.DataFrame(frame).round(4)


def draw(data):
    group = np.array([c.split(":")[0] for c in data])
    env, sets = data.loc[:, group == "env"], [g for g in dict.fromkeys(group) if g != "env"]
    n, rng, rounds = env.shape[1], np.random.default_rng(0), 499
    R = env.corr().to_numpy()
    upper = np.triu_indices(len(data), 1)
    rank = lambda M: stats.zscore(stats.rankdata(M[upper]))
    tests = {}
    for g in sets:
        A = squareform(pdist(data.loc[:, group == g]))
        shuffled = [rank(A[np.ix_(k, k)]) for k in (rng.permutation(len(A)) for _ in range(rounds))]
        a = rank(A)
        for j in range(n):
            b = rank(np.abs(np.subtract.outer(env.iloc[:, j].to_numpy(), env.iloc[:, j].to_numpy())))
            r = (a * b).mean()
            tests[g, j] = r, (1 + sum((s * b).mean() >= r for s in shuffled)) / (rounds + 1)
    best = max(tests, key=lambda k: tests[k][0])
    fig, ax = canvas(f"{best[0]} respond most to {env.columns[best[1]][4:]} (Mantel r = {tests[best][0]:.2f})", f"Squares = Pearson r between soil factors; curves = Mantel tests with {rounds} permutations", (8.8, 6))
    for i in range(n):
        for j in range(i + 1, n):
            size = .92 * np.sqrt(abs(R[i, j]))
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc="none", ec=HAIR, lw=.8))
            ax.add_patch(Rectangle((j - size / 2, i - size / 2), size, size, fc=DIV((R[i, j] + 1) / 2), lw=0))
            p = stats.pearsonr(env.iloc[:, i], env.iloc[:, j])[1]
            ax.text(j, i + .04, stars(p), ha="center", va="center", color=ink_on(DIV((R[i, j] + 1) / 2)), size=8)
        ax.text(n - .35, i, env.columns[i][4:], va="center") if i < n - 1 else None
        ax.text(i, -.65, env.columns[i][4:], rotation=45, ha="left", va="bottom") if i else None
        ax.scatter(i, i, s=30, color=INK, zorder=4)
    for k, g in enumerate(sets):
        home = np.array([-2.4 + 1.9 * k, n - 3.9 + 1.55 * k])
        for j in range(n):
            r, p = tests[g, j]
            sure = p < .05
            curve(ax, home, (j, j), (home + [j, j]) / 2 + [-.25, .5], color=PALETTE[k] if sure else "#CDD5DC", lw=1 + 9 * max(r, 0) if sure else .8, alpha=.85, zorder=3 if sure else 2)
        ax.scatter(*home, s=250, marker="D", color=PALETTE[k], edgecolor="white", zorder=5)
        ax.text(home[0] - .1, home[1] + .5, g, ha="center", va="top", weight="bold")
    ax.set(xlim=(-3.3, n + .6), ylim=(n + .2, -1.6), aspect="equal")
    ax.set_axis_off()
    fig.legend(handles=[Line2D([], [], color=INK, lw=1 + 9 * v, label=f"Mantel r {v}") for v in (.1, .3, .5)] + [Line2D([], [], color="#CDD5DC", lw=1, label="p ≥ 0.05")], loc="outside lower left", ncols=4)
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), DIV), ax, "Pearson r", shrink=.5)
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
