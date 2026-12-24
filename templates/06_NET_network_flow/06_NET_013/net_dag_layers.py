"""分层有向流程图

用分层布局展示有向无环图、技术路线或建模流程。

数据列（data/data.csv，示例为模拟数据）：source, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.linear_model import Ridge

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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def demo_data():
    rows = [("Raw data", "Cleaning"), ("Raw data", "Outlier test"), ("Cleaning", "Features"), ("Outlier test", "Features"), ("Features", "Forest"), ("Features", "Boosting"), ("Features", "Ridge"),
            ("Forest", "Stacking"), ("Boosting", "Stacking"), ("Ridge", "Stacking"), ("Stacking", "Validation"), ("Stacking", "Explanation"), ("Validation", "Decision"), ("Explanation", "Decision")]
    return pd.DataFrame(rows, columns=["source", "target"])


def draw(data):
    G = nx.from_pandas_edgelist(data, create_using=nx.DiGraph)
    layers = list(nx.topological_generations(G))
    pos = {n: (d, (len(layer) - 1) / 2 - i) for d, layer in enumerate(layers) for i, n in enumerate(layer)}
    fig, ax = canvas("From raw data to a decision in seven steps", "Each column can run once every arrow into it is complete", (9.2, 3.9))
    for a, b in G.edges:
        ax.add_patch(FancyArrowPatch((pos[a][0] + .37, pos[a][1]), (pos[b][0] - .37, pos[b][1]), connectionstyle="arc3,rad=0", arrowstyle="-|>", mutation_scale=11, color="#8C9AA7", lw=1.3))
    for d, layer in enumerate(layers):
        shade = SEQ(.12 + .78 * d / max(len(layers) - 1, 1))
        for n in layer:
            x, y = pos[n]
            ax.add_patch(FancyBboxPatch((x - .36, y - .24), .72, .48, boxstyle="round,pad=0,rounding_size=.1", fc=shade, lw=0))
            ax.text(x, y, n, ha="center", va="center", size=8.5, weight="bold", color=ink_on(shade))
        ax.text(d, max(len(k) for k in layers) / 2 + .1, f"Step {d + 1}", ha="center", color=MUTED, size=8.5)
    tall = max(len(k) for k in layers) / 2
    ax.set(xlim=(-.5, len(layers) - .5), ylim=(-tall, tall + .4))
    ax.axis("off")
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
