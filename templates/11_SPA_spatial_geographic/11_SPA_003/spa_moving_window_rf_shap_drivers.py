"""空间移动窗口随机森林与SHAP驱动因子分析

用空间移动窗口随机森林和 SHAP 识别栅格时间序列中的局部主导驱动因子。

数据列（data/data.csv，示例为模拟数据）：year, row, col, Rain, Heat, Nitrogen, Radiation, Yield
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
from scipy import ndimage
from sklearn.ensemble import RandomForestRegressor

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


def ink_on(rgba):
    """Readable text colour for a filled cell."""
    r, g, b = rgba[:3]
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.56 else INK


def shapley(predict, X, rounds=24, seed=0):
    """Permutation-sampling Shapley values (row x feature), background drawn from ``X``."""
    rng, X = np.random.default_rng(seed), np.asarray(X, float)
    n, p = X.shape
    total = np.zeros((n, p))
    for _ in range(rounds):
        mixed = X[rng.integers(0, n, n)].copy()
        before = predict(mixed)
        for j in rng.permutation(p):
            mixed[:, j] = X[:, j]
            after = predict(mixed)
            total[:, j] += after - before
            before = after
    return total / rounds


def demo_data():
    rng = np.random.default_rng(3)
    n, m, years = 18, 26, 12
    gy, gx = np.mgrid[0:n, 0:m]
    rows = []
    weight = np.stack([np.exp(-((gx - 4) / 8) ** 2), np.exp(-((gx - 22) / 7) ** 2) * (gy > 7), 1.1 * np.exp(-((gx - 14) / 8) ** 2 - ((gy - 3) / 7) ** 2), .35 * np.ones((n, m))])
    for t in range(years):
        d = np.stack([ndimage.gaussian_filter(rng.normal(size=(n, m)), 1) * 2 + rng.normal() * .5 for _ in range(4)])
        y = (weight * np.stack([d[0], np.tanh(2 * d[1]), d[2], d[3]])).sum(0) + rng.normal(0, .15, (n, m))
        rows.append(np.c_[np.full(n * m, 2010 + t), gy.ravel(), gx.ravel(), d.reshape(4, -1).T, y.ravel()])
    return pd.DataFrame(np.vstack(rows), columns=["year", "row", "col", "Rain", "Heat", "Nitrogen", "Radiation", "Yield"]).round(3).astype({"year": int, "row": int, "col": int})


def draw(data):
    names, half, step = list(data.columns[3:-1]), 2, 2
    rows, cols = data["row"].max() + 1, data["col"].max() + 1
    cube = data.sort_values(["year", "row", "col"])[[*names, data.columns[-1]]].to_numpy().reshape(-1, rows, cols, len(names) + 1)
    at_r, at_c = np.arange(half, rows - half, step), np.arange(half, cols - half, step)
    weight, score = np.zeros((len(at_r), len(at_c), len(names))), np.zeros((len(at_r), len(at_c)))
    for i, r in enumerate(at_r):
        for j, c in enumerate(at_c):
            block = cube[:, r - half:r + half + 1, c - half:c + half + 1].reshape(-1, len(names) + 1)
            model = RandomForestRegressor(25, min_samples_leaf=4, oob_score=True, random_state=0).fit(block[:, :-1], block[:, -1])
            score[i, j] = max(model.oob_score_, 0)
            weight[i, j] = np.abs(shapley(model.predict, block[::3, :-1], 6)).mean(0)
    share = weight / weight.sum(2, keepdims=True)
    lead = share.argmax(2)
    count = np.bincount(lead.ravel(), minlength=len(names)) / lead.size
    fig, ax = canvas("The main driver of yield changes across the region", f"Random forest and sampled Shapley values in {2 * half + 1} × {2 * half + 1} windows over {cube.shape[0]} years; colour strength = model accuracy", (10, 5.4), mosaic="mmab;mmcd", width_ratios=[1, 1, .8, .8])
    m = ax["m"]
    rgb = np.array([[int(PALETTE[k][q:q + 2], 16) / 255 for q in (1, 3, 5)] for k in range(len(names))])[lead]
    strength = np.clip(score / np.quantile(score, .9), .15, 1)[..., None]
    m.imshow(rgb * strength + .97 * (1 - strength))
    for (i, j), k in np.ndenumerate(lead):
        m.text(j, i, f"{share[i, j, k] * 100:.0f}", ha="center", va="center", size=7.5, color=ink_on(rgb[i, j] * strength[i, j] + .97 * (1 - strength[i, j])))
    panel(m, f"Dominant driver and its share, %   median OOB R² = {np.median(score):.2f}")
    m.legend(handles=[Patch(color=PALETTE[k], label=f"{n} {count[k]:.0%}") for k, n in enumerate(names)], loc="upper center", bbox_to_anchor=(.5, -.02), ncols=len(names))
    for k, key in enumerate("abcd"):
        image = ax[key].imshow(share[..., k], cmap=LinearSegmentedColormap.from_list("d", ["#F6F8FA", PALETTE[k]]), vmin=0, vmax=share.max())
        panel(ax[key], names[k])
        ax[key].set_title(f"max {share[..., k].max():.0%}", loc="right", size=8, color=MUTED)
    for a in ax.values():
        a.set(xticks=[], yticks=[])
        a.spines[:].set_visible(False)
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
