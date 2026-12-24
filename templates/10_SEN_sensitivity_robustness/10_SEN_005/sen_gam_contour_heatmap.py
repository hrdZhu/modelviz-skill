"""GAM非线性影响等高线热力图

用 GAM 二维等高线热力图展示两个变量交互下的非线性响应。

数据列（data/data.csv，示例为模拟数据）：site, Temp, Moisture, Nitrogen, Light, Growth
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import SplineTransformer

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


def smooth(x, y, grid, width):
    """Local-linear kernel regression evaluated on ``grid``."""
    x, y, curve = np.asarray(x, float), np.asarray(y, float), []
    for g in grid:
        w = np.exp(-0.5 * ((x - g) / width) ** 2) + 1e-12
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        slope = (w * (x - mx) * (y - my)).sum() / ((w * (x - mx) ** 2).sum() + 1e-9)
        curve.append(my + slope * (g - mx))
    return np.array(curve)


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(5)
    out = []
    for k, site in enumerate(["Forest", "Shrub", "Grass", "Crop"]):
        X = rng.uniform(0, 1, (260, 4))
        a, b, c, d = X.T
        y = np.sin(2.6 * a + k) * np.cos(3.4 * b - .6 * k) + (1 - .4 * k) * (c - .5) * (d - .4) * 3 + .9 * np.exp(-((a - .3 - .12 * k) ** 2 + (d - .6) ** 2) / .06) + rng.normal(0, .14, 260)
        out.append(pd.DataFrame({"site": site, "Temp": 5 + 30 * a, "Moisture": 100 * b, "Nitrogen": 200 * c, "Light": 2 + 14 * d, "Growth": y}))
    return pd.concat(out).round(3)


def draw(data):
    sites, names, target = data["site"].unique(), list(data.columns[1:5]), data.columns[5]
    pairs = [(0, 1), (0, 3), (2, 3), (1, 2)]
    lagoon = LinearSegmentedColormap.from_list("lagoon", ["#2B2F77", "#2F7FB5", "#8FD3C8", "#FBF6DC", "#F6B65F", "#DB5A4A", "#7A1F4B"])
    fields, score = {}, {}
    for s in sites:
        X, y = data.loc[data["site"] == s, names].to_numpy(), data.loc[data["site"] == s, target].to_numpy()
        splines = [SplineTransformer(6, degree=3, include_bias=False).fit(X[:, [k]]) for k in range(4)]

        def terms(Z):  # smooth main effects plus one tensor product per plotted pair
            B = [t.transform(Z[:, [k]]) for k, t in enumerate(splines)]
            return np.hstack([*B, *(np.einsum("ij,ik->ijk", B[a], B[b]).reshape(len(Z), -1) for a, b in pairs)])

        model = Ridge(.08).fit(terms(X), y)
        score[s] = r2_score(y, model.predict(terms(X)))
        for a, b in pairs:
            ga, gb = (np.linspace(X[:, k].min(), X[:, k].max(), 50) for k in (a, b))
            Z = np.tile(np.median(X, 0), (2500, 1))
            Z[:, a], Z[:, b] = (v.ravel() for v in np.meshgrid(ga, gb))
            fields[s, a, b] = ga, gb, model.predict(terms(Z)).reshape(50, 50)
    values = np.concatenate([f[2].ravel() for f in fields.values()])
    levels = np.linspace(*np.quantile(values, [.005, .995]), 19)
    fig, axes = canvas(f"The best conditions for {target.lower()} shift between land covers", "Spline GAM with pairwise terms, one row per site; other variables at their median; cross = maximum", (9.4, 8), nrows=len(sites), ncols=len(pairs), gridspec_kw={"wspace": .02, "hspace": .02})
    for i, s in enumerate(sites):
        for j, (a, b) in enumerate(pairs):
            ax, (ga, gb, f) = axes[i, j], fields[s, a, b]
            mesh = ax.contourf(ga, gb, f, levels=levels, cmap=lagoon, extend="both")
            ax.contour(ga, gb, f, levels=levels[::2], colors="white", linewidths=.6)
            r, c = np.unravel_index(f.argmax(), f.shape)
            ax.scatter(ga[c], gb[r], marker="+", s=70, color=INK, lw=1.8, clip_on=False, zorder=4)
            ax.set_title(f"{s}  R² = {score[s]:.2f}", size=8, pad=3, weight="bold")
            ax.tick_params(labelsize=7)
            ax.set_ylabel(names[b], size=8, labelpad=1)
            if i == len(sites) - 1:
                ax.set_xlabel(names[a], size=8.5)
            else:
                ax.set_xticklabels([])
    scale_bar(fig, mesh, axes, f"Predicted {target.lower()}", format="%.1f", location="top", shrink=.6, aspect=36)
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
