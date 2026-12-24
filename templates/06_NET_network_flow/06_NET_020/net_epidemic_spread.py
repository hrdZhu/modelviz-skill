"""网络传播扩散图

在接触网络上展示 SIR 传播的时间切片与感染曲线。

数据列（data/data.csv，示例为模拟数据）：source, target, source_infected, source_recovered, target_infected, target_recovered
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib import font_manager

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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    G = nx.connected_watts_strogatz_graph(110, 5, .12, seed=20)
    rng = np.random.default_rng(20)
    start, end = {0: 0, 55: 0}, {}
    for t in range(1, 40):
        for n in [k for k in start if start[k] < t and k not in end]:
            for m in G[n]:
                if m not in start and rng.random() < .24:
                    start[m] = t
            if rng.random() < .2:
                end[n] = t
    return pd.DataFrame([[a, b, start.get(a, -1), end.get(a, -1), start.get(b, -1), end.get(b, -1)] for a, b in G.edges],
                        columns=["source", "target", "source_infected", "source_recovered", "target_infected", "target_recovered"])


def draw(data):
    G = nx.from_pandas_edgelist(data)
    start = dict(zip(data["source"], data["source_infected"])) | dict(zip(data["target"], data["target_infected"]))
    stop = dict(zip(data["source"], data["source_recovered"])) | dict(zip(data["target"], data["target_recovered"]))
    last = max(max(start.values()), max(stop.values()))

    def state(n, t):
        return 0 if start[n] < 0 or t < start[n] else 2 if 0 <= stop[n] <= t else 1

    count = np.array([[sum(state(n, t) == s for n in G) for s in range(3)] for t in range(last + 1)]) / len(G)
    peak = count[:, 1].argmax()
    times = [max(1, peak // 3), peak, min(last, peak * 2 + 2)]
    colors = ["#C9D3DC", PALETTE[3], PALETTE[2]]
    pos = nx.kamada_kawai_layout(G)
    fig, ax = canvas(f"Infections peak on day {peak} at {count[peak, 1]:.0%} of the network", "Contact network at three moments, with the epidemic curve below", (8.8, 5.6), mosaic="abc;ddd", height_ratios=[1.7, 1])
    for key, t in zip("abc", times):
        for a, b in G.edges:
            ax[key].plot(*zip(pos[a], pos[b]), color="#E1E6EB", lw=.7, zorder=1)
        ax[key].scatter(*zip(*(pos[n] for n in G)), s=24, color=[colors[state(n, t)] for n in G], edgecolor="white", lw=.4, zorder=2)
        ax[key].set(aspect="equal")
        ax[key].axis("off")
        panel(ax[key], f"Day {t}")
        ax["d"].axvline(t, color=MUTED, lw=.9, ls=":")
    for s, name in enumerate(("Susceptible", "Infected", "Recovered")):
        ax["d"].plot(count[:, s], color=[MUTED, *colors[1:]][s], lw=2.2, label=name)
    ax["d"].set(xlabel="Day", ylabel="Share of nodes", ylim=(0, 1), xlim=(0, last))
    ax["d"].legend(loc="center left", bbox_to_anchor=(1, .5))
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
