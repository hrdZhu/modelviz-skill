"""XGBoost与GeoShapley解释图

用 XGBoost 与 GeoShapley 解释空间坐标和环境变量对预测结果的贡献。

数据列（data/data.csv，示例为模拟数据）：lon, lat, Income, Transit time, Green cover, target
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial.distance import cdist
from sklearn.metrics import r2_score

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


def panel(ax, text):
    ax.set_title(text, loc="left", size=9.5, weight="bold", pad=7)


def scale_bar(fig, artist, ax, label, **options):
    bar = fig.colorbar(artist, ax=ax, **{"shrink": 0.7, "aspect": 24, "pad": 0.02, **options})
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    bar.set_label(label, size=8.5, color=MUTED)
    return bar


def smooth(x, y, grid, width):
    """Local-linear kernel regression evaluated on ``grid``."""
    x, y, curve = np.asarray(x, float), np.asarray(y, float), []
    for g in grid:
        w = np.exp(-0.5 * ((x - g) / width) ** 2) + 1e-12
        mx, my = np.average(x, weights=w), np.average(y, weights=w)
        slope = (w * (x - mx) * (y - my)).sum() / ((w * (x - mx) ** 2).sum() + 1e-9)
        curve.append(my + slope * (g - mx))
    return np.array(curve)


def curve(ax, start, end, bend, **style):
    """Quadratic arc between two points, pulled towards ``bend``."""
    t = np.linspace(0, 1, 40)[:, None]
    path = (1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(bend) + t ** 2 * np.array(end)
    ax.plot(path[:, 0], path[:, 1], **style)


def demo_data():
    rng = np.random.default_rng(4)
    n = 420
    lon, lat = rng.uniform(110, 122, n), rng.uniform(24, 34, n)
    X = np.c_[rng.gamma(3, 2, n), rng.uniform(0, 60, n), rng.normal(20, 6, n)]
    y = 6 * np.exp(-((lon - 119) / 3) ** 2 - ((lat - 31) / 3) ** 2) + .55 * X[:, 0] * (1 + .12 * (lon - 116)) - .05 * X[:, 1] + 2 * np.tanh((X[:, 2] - 20) / 5) + rng.normal(0, .4, n)
    return pd.DataFrame(np.c_[lon, lat, X], columns=["lon", "lat", "Income", "Transit time", "Green cover"]).assign(target=y).round(3)


def draw(data):
    place, names = ["lon", "lat"], [c for c in data if c not in ("lon", "lat", "target")]
    X = data[place + names].astype(float)
    model = xgb.train({"max_depth": 4, "eta": .08, "subsample": .8, "seed": 0}, xgb.DMatrix(X, data["target"]), 220)
    values, Z = X.to_numpy(), None
    predict = lambda A: model.predict(xgb.DMatrix(pd.DataFrame(A, columns=X.columns)))
    # location (lon, lat) enters every coalition as one player, following the GeoShapley idea
    players = [[0, 1]] + [[2 + k] for k in range(len(names))]
    p, n = len(players), len(X)
    rng, coalition = np.random.default_rng(0), {}
    for mask in range(2 ** p):
        cols = [c for k in range(p) if mask >> k & 1 for c in players[k]]
        total = np.zeros(n)
        for _ in range(16):
            Z = values[rng.permutation(n)].copy()
            Z[:, cols] = values[:, cols]
            total += predict(Z)
        coalition[mask] = total / 16
    size = lambda m: bin(m).count("1")
    fact = [1, 1, 2, 6, 24, 120]
    phi = np.array([sum(fact[size(m)] * fact[p - size(m) - 1] / fact[p] * (coalition[m | 1 << k] - coalition[m]) for m in range(2 ** p) if not m >> k & 1) for k in range(p)])
    joint = np.array([sum(fact[size(m)] * fact[p - size(m) - 2] / fact[p - 1] * (coalition[m | 1 | 1 << k] - coalition[m | 1] - coalition[m | 1 << k] + coalition[m]) for m in range(2 ** p) if not m & 1 and not m >> k & 1) for k in range(1, p)])
    weight = dict(zip(["Location", *names], np.abs(phi).mean(1))) | {f"Location × {c}": v for c, v in zip(names, np.abs(joint).mean(1))}
    rank = pd.Series(weight).sort_values()
    fig, ax = canvas(f"Location alone shifts predictions by {weight['Location']:.1f} units on average", f"XGBoost with GeoShapley-style values; coordinates act as one feature; training R² = {r2_score(data['target'], predict(values)):.2f}", (10, 6), mosaic="mb;xy", height_ratios=[1.3, 1])
    m, limit = ax["m"], np.abs(phi[0]).max()
    dots = m.scatter(data["lon"], data["lat"], c=phi[0], cmap=DIV, vmin=-limit, vmax=limit, s=30, edgecolor="white", lw=.4)
    m.set(xlabel="Longitude, °E", ylabel="Latitude, °N")
    m.grid()
    panel(m, "Intrinsic location effect")
    scale_bar(fig, dots, m, "Shapley value")
    b = ax["b"]
    b.barh(rank.index, rank, height=.6, color=[PALETTE[2] if "×" in c else PALETTE[0] if c == "Location" else "#C5D0DA" for c in rank.index])
    for i, v in enumerate(rank):
        b.text(v + rank.max() * .02, i, f"{v:.2f}", va="center", size=8.5)
    b.tick_params(axis="y", length=0, labelcolor=INK)
    b.set(xlabel="Mean |Shapley value|", xlim=(0, rank.max() * 1.15))
    panel(b, "Global importance")
    k = int(np.abs(phi[1:]).mean(1).argmax())
    grid = np.linspace(*np.quantile(data[names[k]], [.01, .99]), 60)
    ax["x"].axhline(0, color=INK, lw=.8)
    ax["x"].scatter(data[names[k]], phi[k + 1], s=12, color=PALETTE[1], alpha=.6, lw=0)
    ax["x"].plot(grid, smooth(data[names[k]], phi[k + 1], grid, np.ptp(grid) / 20), color=INK)
    ax["x"].set(xlabel=names[k], ylabel="Shapley value")
    panel(ax["x"], f"Effect of {names[k].lower()}")
    slope = phi[k + 1] + joint[k] / 2
    x = data[names[k]] - data[names[k]].mean()
    local = np.array([np.polyfit(x[i], slope[i], 1)[0] for i in cdist(values[:, :2], values[:, :2]).argsort(1)[:, :45]])
    spots = ax["y"].scatter(data["lon"], data["lat"], c=local, cmap=SEQ, s=20, lw=0)
    ax["y"].set(xlabel="Longitude, °E", ylabel="Latitude, °N")
    panel(ax["y"], f"Local slope of {names[k].lower()}")
    scale_bar(fig, spots, ax["y"], "Effect per unit")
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
