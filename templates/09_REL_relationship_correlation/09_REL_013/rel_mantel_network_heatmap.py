"""Mantel网络相关热图

用 Mantel 网络和相关热图组合展示距离矩阵或变量组之间的关联。

数据列（data/data.csv，示例为模拟数据）：env:pH, env:SOC, env:TN, env:TP, env:TK, env:NH4, env:NO3, env:Moist, env:Temp, env:Rain, env:Clay, env:CEC, env:EC, env:Fe, env:Mn, env:Zn, Bacteria:1, Bacteria:2, Bacteria:3, Bacteria:4, Bacteria:5, Bacteria:6, Fungi:1, Fungi:2, Fungi:3, Fungi:4, F …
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
    n, f = 46, None
    f = rng.normal(size=(n, 4))
    names = ["pH", "SOC", "TN", "TP", "TK", "NH4", "NO3", "Moist", "Temp", "Rain", "Clay", "CEC", "EC", "Fe", "Mn", "Zn"]
    env = {f"env:{c}": f[:, i % 4] * (-1) ** (i // 6) + .6 * f[:, (i // 3) % 4] + rng.normal(0, .8, n) for i, c in enumerate(names)}
    bio = {f"{g}:{k + 1}": 1.5 * f[:, i] * (k % 3 - .6) + .5 * f[:, (i + 1) % 4] + rng.normal(0, .7, n)
           for i, g in enumerate(["Bacteria", "Fungi", "Protists", "Archaea"]) for k in range(6)}
    return pd.DataFrame(env | bio).round(3)


def draw(data):
    rng = np.random.default_rng(0)
    env = [c for c in data if c.startswith("env:")]
    groups = list(dict.fromkeys(c.split(":")[0] for c in data if c not in env))
    n, z = len(env), (data - data.mean()) / data.std()
    leaf = LinearSegmentedColormap.from_list("leaf", ["#6A2C70", "#B983BD", "#F7F3F5", "#7CC6A4", "#0F6B5C"])
    links = []
    for g in groups:
        far = squareform(pdist(z[[c for c in z if c.startswith(g + ":")]]))
        for j, e in enumerate(env):
            other = pdist(z[[e]])
            r = np.corrcoef(squareform(far), other)[0, 1]
            null = [np.corrcoef(squareform(far[np.ix_(q, q)]), other)[0, 1] for q in (rng.permutation(len(z)) for _ in range(199))]
            links.append((g, j, r, (np.sum(np.array(null) >= r) + 1) / 200))
    best = max(links, key=lambda t: t[2])
    fig, ax = canvas(f"{best[0]} respond most to {env[best[1]][4:]} (Mantel r = {best[2]:.2f})", "Squares = Pearson r between drivers; curves = Mantel r between community and driver distances", (8.6, 7.2))
    for i in range(n):
        for j in range(i + 1):
            r, p = stats.pearsonr(data[env[i]], data[env[j]]) if i != j else (1, 0)
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc="#FAFBFB", ec="#D5DCE2", lw=.6))
            side = .22 + .72 * abs(r)
            ax.add_patch(Rectangle((j - side / 2, i - side / 2), side, side, fc=leaf((r + 1) / 2), lw=0))
            if i != j:
                ax.text(j, i + .06, stars(p), ha="center", va="center", size=7, color=ink_on(leaf((r + 1) / 2)))
        ax.text(-.7, i, env[i][4:], ha="right", va="center", size=8.5)
        ax.text(i, n - .2, env[i][4:], ha="center", va="top", size=8.5, rotation=90)
    spot = {g: (n * (.62 + .13 * k), n * (-.02 + .19 * k)) for k, g in enumerate(groups)}
    for g, j, r, p in links:
        tint = "#C9D0D7" if p >= .05 else PALETTE[1] if p >= .01 else PALETTE[3]
        curve(ax, spot[g], (j + .55, j - .45), (j + 3.5, j - 1.5), color=tint, lw=.6 if p >= .05 else .8 + 7 * max(r, 0), alpha=.85, zorder=2 + (p < .05))
    ax.scatter(np.arange(n) + .55, np.arange(n) - .45, s=22, color=INK, zorder=5)
    for k, g in enumerate(groups):
        ax.scatter(*spot[g], s=120, color=PALETTE[[0, 4, 2, 6][k]], edgecolor="white", lw=1.5, zorder=6)
        ax.text(spot[g][0] + .5, spot[g][1], g, weight="bold", size=9.5, va="center")
    ax.set(xlim=(-2.6, n + 2.4), ylim=(n + 1.6, -1.2))
    ax.axis("off")
    first = ax.legend(handles=[Line2D([], [], color=c, lw=3, label=t) for c, t in ((PALETTE[3], "p < 0.01"), (PALETTE[1], "0.01–0.05"), ("#C9D0D7", "≥ 0.05"))], title="Mantel p", loc="lower right", bbox_to_anchor=(1, .02))
    ax.add_artist(first)
    ax.legend(handles=[Line2D([], [], color=MUTED, lw=.8 + 7 * r, label=f"{r:.1f}") for r in (.1, .3, .5)], title="Mantel r", loc="lower right", bbox_to_anchor=(1, .22))
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-1, 1), leaf), ax, "Pearson r", shrink=.5, location="left")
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
