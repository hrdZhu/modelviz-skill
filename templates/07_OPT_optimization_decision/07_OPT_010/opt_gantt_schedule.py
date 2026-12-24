"""甘特排程图

按机器展示作业的加工时段、工期与空闲时间。

数据列（data/data.csv，示例为模拟数据）：machine, job, start, duration
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Patch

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
    rng = np.random.default_rng(10)
    machines, ready, free, rows = [f"M{i + 1}" for i in range(5)], np.zeros(6), np.zeros(5), []
    route = [rng.permutation(5) for _ in range(6)]
    for step in range(5):
        for job in np.argsort(ready):
            m = route[job][step]
            begin = max(ready[job], free[m])
            length = int(rng.integers(3, 10))
            rows.append([machines[m], f"Job {job + 1}", int(begin), length])
            ready[job] = free[m] = begin + length
    return pd.DataFrame(rows, columns=["machine", "job", "start", "duration"])


def draw(data):
    machines, jobs = sorted(data["machine"].unique()), sorted(data["job"].unique())
    end = (data["start"] + data["duration"]).max()
    use = data.groupby("machine")["duration"].sum() / end
    late = data.loc[(data["start"] + data["duration"]).idxmax()]
    fig, ax = canvas(f"All jobs finish by hour {end}", f"{late['job']} on {late['machine']} ends last; right labels = machine utilisation", (8.4, 4.4))
    for row in data.itertuples():
        y, k = machines.index(row.machine), jobs.index(row.job)
        ax.add_patch(FancyBboxPatch((row.start + .08, y - .33), row.duration - .16, .66, boxstyle="round,pad=0,rounding_size=.18", mutation_aspect=.4, fc=PALETTE[k % 8], lw=0))
        ax.text(row.start + row.duration / 2, y, row.job.split()[-1], ha="center", va="center", color=INK if k == 1 else "white", weight="bold")
    for y, m in enumerate(machines):
        ax.text(end * 1.015, y, f"{use[m]:.0%}", va="center", color=MUTED)
    ax.axvline(end, color=PALETTE[3], lw=1.4, ls="--")
    ax.set(xlim=(0, end * 1.06), ylim=(len(machines) - .4, -.6), yticks=range(len(machines)), yticklabels=machines, xlabel="Hour")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.legend(handles=[Patch(color=PALETTE[k % 8], label=j) for k, j in enumerate(jobs)], ncols=len(jobs), loc="lower left", bbox_to_anchor=(0, 1), handlelength=1, columnspacing=1)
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
