"""动态规划网格路径图

展示动态规划的单元成本、累计最优值与回溯路径。

数据列（data/data.csv，示例为模拟数据）：row, col, cost
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage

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

SEQ = LinearSegmentedColormap.from_list(
    "mineral", ["#EFF5F9", "#A9C9DE", "#5690BA", "#23609E", "#0E2F55"])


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


def bare(ax):
    """Hide the frame and tick marks but keep tick labels."""
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(21)
    z = np.clip(5 + 9 * ndimage.gaussian_filter(rng.normal(size=(9, 13)), 1) + rng.normal(0, .8, (9, 13)), 1, 12).round().astype(int)
    r, c = np.indices(z.shape)
    return pd.DataFrame({"row": r.ravel(), "col": c.ravel(), "cost": z.ravel()})


def draw(data):
    C = data.pivot(index="row", columns="col", values="cost").to_numpy(float)
    n, m = C.shape
    V, back = np.full((n, m), np.inf), np.zeros((n, m), int)
    V[:, 0] = C[:, 0]
    for j in range(1, m):
        for i in range(n):
            options = [k for k in (i - 1, i, i + 1) if 0 <= k < n]
            back[i, j] = min(options, key=lambda k: V[k, j - 1])
            V[i, j] = C[i, j] + V[back[i, j], j - 1]
    path = [int(V[:, -1].argmin())]
    for j in range(m - 1, 0, -1):
        path.append(back[path[-1], j])
    path = path[::-1]
    fig, (top, low) = canvas(f"Cheapest crossing costs {V[:, -1].min():.0f}", "Moves go right, straight or diagonal; left panel = cell cost, right panel = cumulative optimum V", (9.6, 4.1), ncols=2)
    for ax, M, name in ((top, C, "Cell cost"), (low, V, "Cumulative optimum")):
        mesh = ax.imshow(M, cmap=SEQ)
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", size=7.5, color=ink_on(SEQ((v - M.min()) / np.ptp(M))))
        ax.plot(range(m), path, color=PALETTE[1], lw=3, alpha=.9, zorder=3)
        ax.scatter(range(m), path, s=190, facecolor="none", edgecolor=PALETTE[1], lw=2, zorder=4)
        ax.set(xticks=range(0, m, 2), yticks=range(0, n, 2), xlabel="Stage")
        bare(ax)
        panel(ax, name)
    top.set_ylabel("State")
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
