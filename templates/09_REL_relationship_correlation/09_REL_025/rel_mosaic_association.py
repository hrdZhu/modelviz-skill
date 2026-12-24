"""马赛克关联残差图

用马赛克面积与标准化残差颜色展示两个分类变量的关联。

数据列（data/data.csv，示例为模拟数据）：age, mode
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rng = np.random.default_rng(25)
    table = {"18-29": [.45, .3, .15, .1], "30-44": [.3, .35, .22, .13], "45-59": [.18, .3, .34, .18], "60+": [.1, .2, .38, .32]}
    modes = ["Transit", "Bicycle", "Car", "Walk"]
    return pd.DataFrame([[a, m] for a, n in zip(table, (180, 240, 200, 130)) for m in rng.choice(modes, n, p=table[a])], columns=["age", "mode"])


def draw(data):
    table = pd.crosstab(data["age"], data["mode"])
    table = table[table.sum().sort_values(ascending=False).index]
    chi, p, dof, expected = stats.chi2_contingency(table)
    total = table.to_numpy().sum()
    row, col = table.sum(axis=1).to_numpy() / total, table.sum().to_numpy() / total
    resid = (table - expected) / np.sqrt(expected * np.outer(1 - row, 1 - col))
    v = np.sqrt(chi / total / (min(table.shape) - 1))
    fig, ax = canvas("Travel mode depends clearly on age", f"Area = share of people; colour = adjusted residual; χ² = {chi:.1f}, df = {dof}, p = {p:.1e}, Cramér's V = {v:.2f}", (7.6, 5))
    gap, x = .012, 0
    for i, a in enumerate(table.index):
        share, y = table.iloc[i] / table.iloc[i].sum(), 0
        for j, m in enumerate(table):
            shade = DIV(np.clip(resid.iloc[i, j] / 12 + .5, 0, 1))
            ax.add_patch(Rectangle((x, y), row[i], share.iloc[j], fc=shade, lw=0))
            ax.text(x + row[i] / 2, y + share.iloc[j] / 2, f"{share.iloc[j]:.0%}", ha="center", va="center", color=ink_on(shade), weight="bold" if abs(resid.iloc[i, j]) > 2.6 else "normal")
            if i == 0:
                ax.text(-.015, y + share.iloc[j] / 2, m, ha="right", va="center")
            y += share.iloc[j] + gap
        ax.text(x + row[i] / 2, y + .02, f"{a}\nn = {table.iloc[i].sum()}", ha="center", va="bottom", weight="bold", size=9)
        x += row[i] + gap
    ax.set(xlim=(-.02, x), ylim=(0, y + .13))
    ax.set_axis_off()
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-6, 6), DIV), ax, "Adjusted residual")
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
