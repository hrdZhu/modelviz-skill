"""逐像元标准化与多元线性回归

用逐像元标准化和多元线性回归计算栅格时间序列的驱动系数与主导因子。

数据列（data/data.csv，示例为模拟数据）：year, row, col, Rainfall, Temperature, Grazing, NDVI
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage, stats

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


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def demo_data():
    rng = np.random.default_rng(1)
    rows, cols, years = 26, 36, 20
    gy, gx = np.mgrid[0:rows, 0:cols]
    field = lambda s: ndimage.gaussian_filter(rng.normal(size=(rows, cols)), s) * s * 3
    beta = [1.1 * gx / cols - .2 + field(4) * .3, .9 * (1 - gy / rows) - .5 + field(4) * .3, .5 * np.exp(-((gx - 9) ** 2 + (gy - 18) ** 2) / 60)]
    drive = [rng.normal(size=years)[:, None, None] + .7 * np.array([ndimage.gaussian_filter(rng.normal(size=(rows, cols)), 2) * 5 for _ in range(years)]) for _ in beta]
    y = sum(b * d for b, d in zip(beta, drive)) + rng.normal(0, .5, (years, rows, cols))
    land = ((gx - 18) / 18) ** 2 + ((gy - 13) / 13) ** 2 + field(3) * .25 < 1
    t, r, c = np.nonzero(np.broadcast_to(land, y.shape))
    return pd.DataFrame({"year": 2001 + t, "row": r, "col": c, "Rainfall": drive[0][t, r, c], "Temperature": drive[1][t, r, c], "Grazing": drive[2][t, r, c], "NDVI": y[t, r, c]}).round(3)


def draw(data):
    drivers, target = ["Rainfall", "Temperature", "Grazing"], "NDVI"
    data = data.sort_values(["row", "col", "year"])
    cells = data[["row", "col"]].drop_duplicates().to_numpy()
    cube = data[[*drivers, target]].to_numpy().reshape(len(cells), -1, len(drivers) + 1)
    cube = (cube - cube.mean(1, keepdims=True)) / cube.std(1, keepdims=True)
    X, y, n = cube[..., :-1], cube[..., -1:], cube.shape[1]
    inv = np.linalg.inv(np.einsum("pti,ptj->pij", X, X))
    beta = inv @ np.einsum("pti,ptj->pij", X, y)
    rss, dof = ((y - X @ beta) ** 2).sum((1, 2)), n - len(drivers) - 1
    beta = beta[..., 0]
    p = 2 * stats.t.sf(np.abs(beta) / np.sqrt(rss[:, None] / dof * np.diagonal(inv, axis1=1, axis2=2)), dof)

    def grid(v):
        out = np.full(cells.max(0) + 1, np.nan)
        out[cells[:, 0], cells[:, 1]] = v
        return out

    lead = np.where((p < .05).any(1), np.abs(beta).argmax(1), np.nan)
    share = pd.Series(lead).value_counts(normalize=True)
    top = int(share.index[0])
    fig, axes = canvas(f"{drivers[top]} is the leading driver on {share.iloc[0]:.0%} of significant pixels", f"Standardised regression of {target} on {len(drivers)} drivers at each pixel; dots = p < 0.05", (9.4, 6.4), nrows=2, ncols=2)
    for k, (ax, name) in enumerate(zip(axes.flat, drivers)):
        mesh = ax.imshow(grid(beta[:, k]), cmap=DIV, vmin=-1, vmax=1)
        sure = cells[(p[:, k] < .05) & (cells.sum(1) % 2 == 0)]
        ax.scatter(sure[:, 1], sure[:, 0], s=1.6, color=INK, lw=0)
        panel(ax, f"{name}  mean β = {beta[:, k].mean():+.2f}")
    scale_bar(fig, mesh, axes[0, 1], "Standardised β", shrink=.9)
    ax = axes[1, 1]
    ax.imshow(grid(np.zeros(len(cells))), cmap=ListedColormap(["#E6EAEE"]))
    ax.imshow(grid(lead), cmap=ListedColormap(PALETTE[:len(drivers)]), vmin=-.5, vmax=len(drivers) - .5)
    panel(ax, f"Dominant driver  mean R² = {1 - rss.mean() / n:.2f}")
    ax.legend(handles=[Patch(color=PALETTE[k], label=d) for k, d in enumerate(drivers)] + [Patch(color="#E6EAEE", label="none")], loc="center left", bbox_to_anchor=(1, .5))
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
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
