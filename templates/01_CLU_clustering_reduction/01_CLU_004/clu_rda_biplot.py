"""RDA冗余分析

用 RDA 双标图展示样本、性状和环境因子之间的约束排序关系。

数据列（data/data.csv，示例为模拟数据）：site, env_MAT, env_MAP, env_pH, env_SOC, env_TN, env_Light, sp_Height, sp_SLA, sp_LDMC, sp_LeafN, sp_RootD, sp_SeedM, sp_Wood, sp_LeafP
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import stats
from sklearn.preprocessing import StandardScaler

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


def cloud(ax, x, y, color, scale=2.0):
    """Covariance ellipse at ``scale`` standard deviations."""
    values, vectors = np.linalg.eigh(np.cov(x, y))
    turn = np.linspace(0, 2 * np.pi, 100)
    ring = vectors @ (scale * np.sqrt(values)[:, None] * np.array([np.cos(turn), np.sin(turn)]))
    ax.fill(ring[0] + np.mean(x), ring[1] + np.mean(y), color=color, alpha=0.12, lw=0)
    ax.plot(ring[0] + np.mean(x), ring[1] + np.mean(y), color=color, lw=1.1)


def demo_data():
    rng = np.random.default_rng(4)
    rows = []
    for k, site in enumerate(["Boreal", "Temperate", "Subtropical", "Tropical"]):
        env = rng.normal([-1.2 + .8 * k, -.9 + .7 * k, .7 - .5 * k, .8 - .3 * k, .2 * k, -.4 + .3 * k], .55, (42, 6))
        load = np.array([[.9, .1, -.5, .8, .2, -.3, .5, .1], [.3, .8, -.3, .6, .1, .4, -.2, .6], [-.2, .3, .6, -.1, .8, .2, .1, -.5], [.1, -.7, .5, .2, .4, -.6, .3, .2], [.4, .2, .1, -.4, -.3, .5, .6, .1], [0, .4, -.2, .1, .5, .1, -.6, .5]])
        rows.append(pd.DataFrame(np.c_[env, env @ load + rng.normal(0, .75, (42, 8))]).assign(site=site))
    out = pd.concat(rows)
    out.columns = [f"env_{c}" for c in ["MAT", "MAP", "pH", "SOC", "TN", "Light"]] + [f"sp_{c}" for c in ["Height", "SLA", "LDMC", "LeafN", "RootD", "SeedM", "Wood", "LeafP"]] + ["site"]
    return out[["site", *out.columns[:-1]]].round(3)


def draw(data):
    env, traits = data.filter(like="env_"), data.filter(like="sp_")
    X, Y = StandardScaler().fit_transform(env), StandardScaler().fit_transform(traits)
    fitted = X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    u, s, vt = np.linalg.svd(fitted, full_matrices=False)
    share = s ** 2 / (Y ** 2).sum()
    score = Y @ vt[:2].T
    score /= np.abs(score).max(0)
    arrows = np.array([[np.corrcoef(x, score[:, k])[0, 1] for k in range(2)] for x in X.T])
    trait = vt[:2].T / np.abs(vt[:2]).max() * .85
    tones = ["#3A6EA5", "#35A29F", "#F2A93B", "#D1495B"]
    fig, ax = canvas(f"Climate and soil constrain {share.sum():.0%} of trait variation", "RDA biplot: points = plots (size = first trait), solid arrows = drivers, dashed = traits; margins = site densities", (8.2, 7), mosaic="t.;mr", width_ratios=[6, 1], height_ratios=[1, 6])
    main, sites = ax["m"], data["site"].unique()
    size = 14 + 70 * traits.iloc[:, 0].rank(pct=True)
    grid = np.linspace(-1.2, 1.2, 200)
    main.axhline(0, color="#B8C2CB", lw=.8, zorder=0), main.axvline(0, color="#B8C2CB", lw=.8, zorder=0)
    for site, c, m in zip(sites, tones, "osD^"):
        here = (data["site"] == site).to_numpy()
        main.scatter(*score[here].T, s=size[here], color=c, alpha=.72, marker=m, edgecolor="white", lw=.5, label=site)
        cloud(main, *score[here].T, c)
        for key, k in (("t", 0), ("r", 1)):
            d = stats.gaussian_kde(score[here, k])(grid)
            (ax[key].fill_between if key == "t" else ax[key].fill_betweenx)(grid, d, color=c, alpha=.45, lw=0)
    for vector, name in zip(arrows, env.columns):
        main.annotate("", vector, (0, 0), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.6, "shrinkA": 0, "shrinkB": 0})
        main.text(*(vector * 1.1), name[4:], weight="bold", ha="center", va="center")
    for vector, name in zip(trait, traits.columns):
        main.annotate("", vector, (0, 0), arrowprops={"arrowstyle": "->", "color": "#8A2F6B", "lw": 1, "ls": "--", "shrinkA": 0, "shrinkB": 0})
        main.text(*(vector * 1.1), name[3:], color="#8A2F6B", style="italic", size=8.5, ha="center", va="center")
    main.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), xlabel=f"RDA1 ({share[0]:.1%})", ylabel=f"RDA2 ({share[1]:.1%})")
    main.spines[:].set_visible(True)
    main.legend(loc="lower left", ncols=2, markerscale=.9)
    ax["t"].set(xlim=main.get_xlim(), ylim=(0, None)), ax["r"].set(ylim=main.get_ylim(), xlim=(0, None))
    ax["t"].axis("off"), ax["r"].axis("off")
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
