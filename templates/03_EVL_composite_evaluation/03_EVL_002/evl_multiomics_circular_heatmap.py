"""多组学验证环形热图

用环形热图展示多组学验证指标在多层分类中的强弱和一致性。

数据列（data/data.csv，示例为模拟数据）：pathway, gene, mRNA, Protein, Methyl., Metabol., Acetyl., Phospho., neg_log_p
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
    for path, n in (("Lipid", 26), ("Immune", 22), ("Cell cycle", 28), ("Signalling", 20), ("Repair", 18)):
        for i in range(n):
            core = rng.normal(0, 1.1)
            rows.append([path, f"{path[:2].upper()}{i + 1:02d}", *(core + rng.normal(0, .7, 6)), abs(core) * 2 + rng.gamma(2, .5)])
    return pd.DataFrame(rows, columns=["pathway", "gene", "mRNA", "Protein", "Methyl.", "Metabol.", "Acetyl.", "Phospho.", "neg_log_p"]).round(3)


def draw(data):
    layers = list(data.columns[2:-1])
    code, paths = pd.factorize(data["pathway"])
    slots = len(data) + 2 * len(paths) + 5
    angle, width = np.pi / 2 - 2 * np.pi * (np.arange(len(data)) + 2 * code + 5) / slots, 2 * np.pi / slots
    agree = np.abs(np.sign(data[layers]).sum(axis=1)) == len(layers)
    tones = ["#3D6FB6", "#E58A2E", "#2A9D8F", "#C2456B", "#7B4EA3"]
    aurora = LinearSegmentedColormap.from_list("aurora", ["#1E3A7B", "#4C9CC9", "#C9E6E4", "#FBF6EA", "#F9C98B", "#E3664F", "#7E1946"])
    fig, ax = canvas(f"{agree.sum()} of {len(data)} genes agree across all {len(layers)} omics layers", "Rings = log2 fold change; outer bars = −log10 p; dots mark a concordant direction; inner line = mean of all layers",
                     (7.6, 7.8), subplot_kw={"projection": "polar"})
    inner = 4.6
    for k, layer in enumerate(layers):
        ax.bar(angle, .96, width=width * .97, bottom=inner + k, color=aurora(np.clip(data[layer] / 5 + .5, 0, 1)), lw=0)
        ax.text(np.pi / 2 - .01, inner + .48 + k, layer, ha="right", va="center", size=6.5)
    edge = inner + len(layers)
    for level in (1, 2):
        ax.plot(np.linspace(0, 2 * np.pi, 300), np.full(300, edge + .3 + level * 1.25), color=HAIR, lw=.7, zorder=0)
    ax.bar(angle, data["neg_log_p"] / data["neg_log_p"].max() * 2.5, width=width * .8, bottom=edge + .3, color=[tones[c] for c in code])
    ax.scatter(angle[agree], np.full(agree.sum(), inner - .35), s=7, color=INK)
    for a, gene in zip(angle, data["gene"]):
        wedge_text(ax, a, edge + 3, gene, size=5.6, color=MUTED)
    for c, name in enumerate(paths):
        here, mean = angle[code == c], data.loc[code == c, layers].mean(axis=1)
        ax.fill_between(here, 3.1, 3.1 + mean.to_numpy() * .3, color=tones[c], alpha=.6, lw=0)
        ax.plot(here, np.full(len(here), 3.1), color=INK, lw=.6)
        ax.plot(np.linspace(here[0], here[-1], 30), [2.15] * 30, color=tones[c], lw=4)
        ax.text(here.mean(), 1.2, name, ha="center", va="center", weight="bold", size=7.5, color=tones[c])
    ax.set_ylim(0, edge + 4.2)
    ax.axis("off")
    scale_bar(fig, plt.cm.ScalarMappable(Normalize(-2.5, 2.5), aurora), ax, "log2 fold change", location="bottom", shrink=.45)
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
