"""绘图结果后处理

用图像后处理方式把已有绘图结果统一裁切、拼接成多面板报告。

数据列（data/data.csv，示例为模拟数据）：file, caption
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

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


def demo_data():
    """Renders six small stand-in images next to the manifest; replace them with your own figures."""
    rng, folder = np.random.default_rng(3), DATA_FILE.parent
    gx, gy = np.meshgrid(np.linspace(-3, 3, 240), np.linspace(-2, 2, 160))
    rows = []
    for i, name in enumerate(["Observed", "Model A", "Model B", "Bias A", "Bias B", "Ensemble"]):
        z = np.sin(gx + i * .5) * np.cos(gy * 1.4 + i * .3) + rng.normal(0, .02, gx.shape)
        page = np.ones((220, 330, 4))
        page[30:190, 45:285] = (DIV if "Bias" in name else SEQ)((z + 1.1) / 2.2)
        plt.imsave(folder / f"panel_{i + 1}.png", page)
        rows.append([f"panel_{i + 1}.png", name])
    return pd.DataFrame(rows, columns=["file", "caption"])


def trim(image, limit=.985):
    """Crop the uniform near-white border of an RGB image."""
    ink = (image[..., :3] < limit).any(-1)
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    return image[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] if len(rows) else image


def draw(data):
    images = [trim(plt.imread(DATA_FILE.parent / name)) for name in data["file"]]
    cols = 3
    rows = -(-len(images) // cols)
    ratio = np.mean([im.shape[0] / im.shape[1] for im in images])
    fig, axes = canvas("Six model outputs on one page", "Existing figures trimmed to their content, aligned and lettered", (8.4, .9 + rows * (8.4 / cols * ratio + .3)), nrows=rows, ncols=cols, squeeze=False)
    for ax in axes.flat[len(images):]:
        ax.axis("off")
    for i, (ax, image, caption) in enumerate(zip(axes.flat, images, data["caption"])):
        ax.imshow(image, aspect="auto")
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_visible(False)
        ax.text(0, 1, f" {'abcdefghijkl'[i]} ", transform=ax.transAxes, va="top", weight="bold", color="white", bbox={"fc": INK, "ec": "none", "pad": 2.5})
        ax.set_title(caption, loc="left", size=9)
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
