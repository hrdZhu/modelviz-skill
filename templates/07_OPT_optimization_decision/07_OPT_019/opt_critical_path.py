"""关键路径网络图

展示项目活动网络、最早最迟时间、时差与关键路径。

数据列（data/data.csv，示例为模拟数据）：id, activity, days, after
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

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
    rows = [("A", "Survey", 4, ""), ("B", "Design", 6, "A"), ("C", "Permits", 9, "A"), ("D", "Order steel", 7, "B"), ("E", "Foundation", 8, "B;C"), ("F", "Structure", 10, "D;E"), ("G", "Electrics", 6, "E"), ("H", "Fit-out", 5, "F;G")]
    return pd.DataFrame(rows, columns=["id", "activity", "days", "after"])


def draw(data):
    before = {r.id: [] if pd.isna(r.after) or r.after == "" else r.after.split(";") for r in data.itertuples()}
    days, name = dict(zip(data["id"], data["days"])), dict(zip(data["id"], data["activity"]))
    G = nx.DiGraph([(p, k) for k, ps in before.items() for p in ps])
    G.add_nodes_from(days)
    order, early, late = list(nx.topological_sort(G)), {}, {}
    for k in order:
        early[k] = max((early[p] + days[p] for p in before[k]), default=0)
    total = max(early[k] + days[k] for k in order)
    for k in reversed(order):
        late[k] = min((late[s] for s in G.successors(k)), default=total) - days[k]
    slack = {k: late[k] - early[k] for k in order}
    critical = [k for k in order if slack[k] == 0]
    pos = {k: (1.6 * d, (len(layer) - 1) / 2 * 1.35 - 1.35 * i) for d, layer in enumerate(nx.topological_generations(G)) for i, k in enumerate(sorted(layer, key=lambda n: slack[n]))}
    fig, ax = canvas(f"The project needs {total} days along {' → '.join(critical)}", "Boxes: earliest start, duration, earliest finish / latest start, slack, latest finish", (9.4, 4.4))
    for a, b in G.edges:
        hot = a in critical and b in critical and early[b] == early[a] + days[a]
        ax.add_patch(FancyArrowPatch((pos[a][0] + .56, pos[a][1]), (pos[b][0] - .56, pos[b][1]), arrowstyle="-|>", mutation_scale=13, color=PALETTE[3] if hot else "#A3AFBA", lw=2.6 if hot else 1.2, shrinkA=0, shrinkB=0))
    for k, (x, y) in pos.items():
        color = PALETTE[3] if slack[k] == 0 else PALETTE[0]
        ax.add_patch(FancyBboxPatch((x - .54, y - .42), 1.08, .84, boxstyle="round,pad=0,rounding_size=.08", fc="white", ec=color, lw=1.8))
        ax.add_patch(Rectangle((x - .54, y - .14), 1.08, .28, fc=color, lw=0))
        ax.text(x, y, f"{k}  {name[k]}", ha="center", va="center", color="white", weight="bold", size=8.5)
        for dx, up, down in ((-.4, early[k], late[k]), (0, days[k], slack[k]), (.4, early[k] + days[k], late[k] + days[k])):
            ax.text(x + dx, y + .27, up, ha="center", va="center", size=8.5)
            ax.text(x + dx, y - .28, down, ha="center", va="center", size=8.5, color=MUTED)
    xs, ys = zip(*pos.values())
    ax.set(xlim=(min(xs) - .7, max(xs) + .7), ylim=(min(ys) - .6, max(ys) + .6))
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
