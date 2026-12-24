"""三维瀑布图

用三维瀑布图展示多组分布曲线在连续维度上的层叠变化。

数据列（data/data.csv，示例为模拟数据）：wavelength, Dye A|5 mg, Dye A|10 mg, Dye A|20 mg, Dye A|40 mg, Dye A|80 mg, Dye B|5 mg, Dye B|10 mg, Dye B|20 mg, Dye B|40 mg, Dye B|80 mg, Dye C|5 mg, Dye C|10 mg, Dye C|20 mg, Dye C|40 mg, Dye C|80 mg, Dye D|5 mg, Dye D|10 mg, Dye D|20 mg, Dye D|40 …
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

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
    rng = np.random.default_rng(14)
    x = np.linspace(380, 820, 180)
    peak = lambda m, w: np.exp(-((x - m) / w) ** 2 / 2)
    out = {"wavelength": x}
    for g, (m, side) in enumerate(((505, 640), (545, 690), (590, 470), (640, 520))):
        for k, dose in enumerate((5, 10, 20, 40, 80)):
            out[f"Dye {'ABCD'[g]}|{dose} mg"] = (.25 + .19 * k) * (peak(m + 6 * k, 22 + 2 * k) + .45 * peak(side + 4 * k, 34)) * (.8 + .12 * g) + rng.normal(0, .004, 180) + .01
    return pd.DataFrame(out).round(4)


def draw(data):
    x, series = data.iloc[:, 0].to_numpy(), list(data.columns[1:])
    groups = list(dict.fromkeys(s.split("|")[0] for s in series))
    fig, ax = canvas("Emission grows with dose in every dye", f"{len(series)} stacked spectra; colour = dye, darker = higher dose; lines on the floor trace the peak position", (8, 6.8), subplot_kw={"projection": "3d"})
    ramps = [("#FBD38A", "#E8590C"), ("#F7A8B8", "#B5174B"), ("#C9B4EA", "#4C2A92"), ("#A5DDE0", "#0B6E7F")]
    tops = {g: [] for g in groups}
    for i in reversed(range(len(series))):
        g, dose = series[i].split("|")
        k, members = groups.index(g), [s for s in series if s.startswith(g + "|")]
        shade = LinearSegmentedColormap.from_list("dye", ramps[k])(members.index(series[i]) / max(len(members) - 1, 1))
        y = data[series[i]].to_numpy()
        ax.fill_between(x, i, y, x, i, 0, color=shade, alpha=.68)
        ax.plot(x, i, y, color=shade, lw=1.3)
        ax.plot(x, i, y, color="white", lw=.35)
        tops[g].append((x[y.argmax()], i))
    for k, g in enumerate(groups):
        ax.plot(*np.array(tops[g]).T, 0, color=INK, lw=1, marker="o", ms=2.5)
    ax.set(xlabel="Wavelength, nm", zlabel="Intensity", box_aspect=(1.45, 1.55, .85), zlim=(0, data[series].to_numpy().max()))
    ax.set_yticks(range(len(series)), [s.split("|")[1] for s in series], size=6.5, ha="left", va="center")
    ax.legend(handles=[Patch(color=ramps[k][1], label=g) for k, g in enumerate(groups)], loc="upper left", bbox_to_anchor=(.02, .9))
    ax.view_init(30, -62)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((.975, .98, .985, 1))
        axis._axinfo["grid"]["color"] = HAIR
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
