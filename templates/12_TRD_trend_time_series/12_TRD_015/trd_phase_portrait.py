"""微分方程相图

用向量场、零增长线和轨线展示动力系统的演化与平衡点。

数据列（data/data.csv，示例为模拟数据）：name, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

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


def demo_data():
    return pd.DataFrame({"name": ["r1", "r2", "K1", "K2", "a12", "a21"], "value": [1.0, .8, 100, 80, .6, .5]})


def field(p, u, v):  # competitive Lotka-Volterra; replace with another planar system
    return p["r1"] * u * (1 - (u + p["a12"] * v) / p["K1"]), p["r2"] * v * (1 - (v + p["a21"] * u) / p["K2"])


def draw(data):
    p = data.set_index("name")["value"]
    top = np.array([p["K1"] * 1.2, p["K2"] * 1.3])
    gx, gy = np.meshgrid(*(np.linspace(0, m, 140) for m in top))
    du, dv = field(p, gx, gy)
    found = []
    for start in np.stack(np.meshgrid(*(np.linspace(0, m, 6) for m in top)), -1).reshape(-1, 2):  # Newton search for equilibria
        s = start + 1e-3
        for _ in range(60):
            f = np.array(field(p, *s))
            J = np.array([[(field(p, *(s + e))[i] - field(p, *(s - e))[i]) / 2e-4 for e in np.eye(2) * 1e-4] for i in (0, 1)])
            s = s - np.linalg.pinv(J) @ f
        if np.abs(field(p, *s)).max() < 1e-6 and (s > -1e-3).all() and (s <= top).all() and all(np.hypot(*(s - q[0])) > .5 for q in found):
            found.append((s, np.linalg.eigvals(J)))
    stable = [q for q, w in found if (w.real < 0).all()]
    fig, ax = canvas(f"Both species coexist at ({stable[0][0]:.0f}, {stable[0][1]:.0f})" if len(stable) == 1 and stable[0].min() > 1 else f"The system has {len(stable)} stable states", "Background = speed of change; dashed = zero-growth lines; filled dot = stable equilibrium, open = unstable", (7, 5.7))
    ax.contourf(gx, gy, np.log1p(np.hypot(du, dv)), 12, cmap=SEQ, alpha=.45)
    ax.streamplot(gx, gy, du, dv, color="#8FA3B4", density=1, linewidth=.7, arrowsize=.8)
    ax.contour(gx, gy, p["K1"] - gx - p["a12"] * gy, levels=[0], colors=[PALETTE[3]], linewidths=2, linestyles="--")
    ax.contour(gx, gy, p["K2"] - gy - p["a21"] * gx, levels=[0], colors=[PALETTE[2]], linewidths=2, linestyles="--")
    for s in ((5, 4), (4, 95), (112, 6), (115, 95), (60, 4)):
        path = solve_ivp(lambda _, z: field(p, *z), (0, 40), s, max_step=.2).y
        ax.plot(*path, color=INK, lw=1.9)
        ax.scatter(*s, s=26, color=INK, zorder=4)
    for q, w in found:
        good = (w.real < 0).all()
        ax.scatter(*q, s=130, color=PALETTE[1] if good else "white", edgecolor=INK, lw=1.6, zorder=5, clip_on=False)
    ax.set(xlabel="Species 1", ylabel="Species 2", xlim=(0, top[0]), ylim=(0, top[1]))
    fig.legend(handles=[Line2D([], [], color=PALETTE[3], lw=2, ls="--", label="species 1 stops growing"), Line2D([], [], color=PALETTE[2], lw=2, ls="--", label="species 2 stops growing"), Line2D([], [], color=INK, label="trajectory")], loc="outside lower center", ncols=3)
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
