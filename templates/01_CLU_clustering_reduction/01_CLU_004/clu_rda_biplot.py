"""RDA冗余分析

用 RDA 双标图展示样本、性状和环境因子之间的约束排序关系。

数据列（data/data.csv，示例为模拟数据）：site, env_MAT, env_MAP, env_pH, env_SOC, sp_Height, sp_SLA, sp_LDMC, sp_LeafN, sp_RootD, sp_SeedM
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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


def demo_data():
    rng = np.random.default_rng(41)
    env = rng.normal(size=(60, 4))
    beta = rng.normal(0, .8, (4, 6))
    traits = env @ beta + rng.normal(0, .9, (60, 6))
    frame = pd.DataFrame(np.c_[env, traits], columns=[
        "env_MAT", "env_MAP", "env_pH", "env_SOC", "sp_Height", "sp_SLA", "sp_LDMC", "sp_LeafN",
        "sp_RootD", "sp_SeedM"]).round(3)
    frame.insert(0, "site", np.where(env[:, 0] > .3, "Warm", np.where(env[:, 0] < -.4, "Cold", "Mild")))
    return frame


def draw(data):
    env, traits = data.filter(like="env_"), data.filter(like="sp_")
    X, Y = StandardScaler().fit_transform(env), StandardScaler().fit_transform(traits)
    fitted = X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    u, s, vt = np.linalg.svd(fitted, full_matrices=False)
    share = s ** 2 / (Y ** 2).sum()
    sites = Y @ vt[:2].T
    sites /= np.abs(sites).max()
    arrows = np.array([[np.corrcoef(X[:, j], u[:, k])[0, 1] for k in range(2)] for j in range(X.shape[1])])
    species = vt[:2].T / np.abs(vt[:2]).max() * .75
    fig, ax = canvas("Climate and soil constrain trait variation",
                     f"RDA biplot; constrained axes explain {fitted.var() / Y.var():.0%} of total variance",
                     (6.4, 5.4))
    for i, name in enumerate(["Cold", "Mild", "Warm"]):
        inside = (data["site"] == name).to_numpy()
        ax.scatter(*sites[inside].T, s=30, color=PALETTE[[0, 1, 3][i]], alpha=.75, label=name, edgecolor="white")
    for (x, y), name in zip(arrows, env):
        ax.annotate("", (x, y), (0, 0), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.6})
        ax.text(x * 1.1, y * 1.1, name[4:], weight="bold", ha="center", va="center")
    for (x, y), name in zip(species, traits):
        ax.plot([0, x], [0, y], color=PALETTE[2], lw=.9, ls=(0, (4, 3)))
        ax.text(x, y, name[3:], color=PALETTE[2], size=8.5, style="italic", ha="center")
    ax.axhline(0, color=HAIR, zorder=0)
    ax.axvline(0, color=HAIR, zorder=0)
    ax.set(xlabel=f"RDA1 ({share[0]:.1%})", ylabel=f"RDA2 ({share[1]:.1%})", xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
    ax.legend(title="Climate zone", loc="lower left")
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
