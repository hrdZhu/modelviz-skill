"""多组学验证环形热图

用环形热图展示多组学验证指标在多层分类中的强弱和一致性。

数据列（data/data.csv，示例为模拟数据）：pathway, gene, mRNA, Protein, Methylation, Metabolite, neg_log_p
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize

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


def wedge_text(ax, angle, radius, text, **style):
    """Label on a polar axis, rotated to stay readable (angle in radians, zero at the right)."""
    degree = np.degrees(angle) % 360
    flip = 90 < degree < 270
    ax.text(angle, radius, text, rotation=degree + 180 * flip, rotation_mode="anchor",
            ha="right" if flip else "left", va="center", **style)


def demo_data():
    rng = np.random.default_rng(2)
    rows = []
    for path, n in (("Lipid", 13), ("Immune", 11), ("Cell cycle", 14), ("Signalling", 10)):
        for i in range(n):
            core = rng.normal(0, 1)
            rows.append([path, f"{path[:2].upper()}{i + 1:02d}", *(core + rng.normal(0, .6, 4)), abs(core) * 2 + rng.gamma(2, .5)])
    return pd.DataFrame(rows, columns=["pathway", "gene", "mRNA", "Protein", "Methylation", "Metabolite", "neg_log_p"]).round(3)


def draw(data):
    layers = ["mRNA", "Protein", "Methylation", "Metabolite"]
    code = pd.factorize(data["pathway"])[0]
    slots = len(data) + 2 * (code.max() + 1) + 2
    angle, width = np.pi / 2 - 2 * np.pi * (np.arange(len(data)) + 2 * code + 2) / slots, 2 * np.pi / slots
    agree = np.abs(np.sign(data[layers]).sum(axis=1)) == len(layers)
    fig, ax = canvas(f"{agree.sum()} genes agree across all four omics layers", "Rings = log2 fold change; outer bars = −log10 p; dots mark concordant direction",
                     (7, 7.2), subplot_kw={"projection": "polar"})
    for k, layer in enumerate(layers):
        ax.bar(angle, .95, width=width * .94, bottom=4 + k, color=DIV(np.clip(data[layer] / 4 + .5, 0, 1)))
        ax.text(np.pi / 2, 4.5 + k, layer[:6], ha="center", va="center", size=7, color=MUTED)
    ax.bar(angle, data["neg_log_p"] / data["neg_log_p"].max() * 2.2, width=width * .7, bottom=8.2, color=[PALETTE[c] for c in code])
    ax.scatter(angle[agree], np.full(agree.sum(), 3.6), s=14, color=INK)
    for a, gene in zip(angle, data["gene"]):
        wedge_text(ax, a, 10.7, gene, size=6.8)
    for c, name in enumerate(data["pathway"].unique()):
        here = angle[code == c]
        ax.plot(np.linspace(here[0], here[-1], 30), [3.15] * 30, color=PALETTE[c], lw=4)
        ax.text(here.mean(), 1.9, name, ha="center", va="center", weight="bold", size=8.5, color=PALETTE[c])
    ax.set_ylim(0, 12)
    ax.axis("off")
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-2, 2), DIV), ax, "log2 fold change", location="bottom", shrink=.35)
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
