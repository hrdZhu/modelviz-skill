"""参数扰动稳健性带图

展示参数随机扰动不同幅度时模型轨迹的包络带。

数据列（data/data.csv，示例为模拟数据）：parameter, value
替换数据时保持列名，或在 draw() 开头重命名。
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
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


def canvas(title, subtitle="", size=(6.6, 4.6), mosaic=None, **grid):
    """Figure with a left-aligned headline; axes come from ``mosaic`` or ``subplots`` kwargs."""
    fig = plt.figure(figsize=size, layout="constrained")
    head = 0.66 / size[1]
    fig.get_layout_engine().set(rect=(0.012, 0.012, 0.976, 0.985 - head), w_pad=0.07, h_pad=0.07)
    fig.text(0.16 / size[0], 1 - 0.14 / size[1], title, size=13, weight="bold", va="top")
    fig.text(0.16 / size[0], 1 - 0.41 / size[1], subtitle, size=8.8, color=MUTED, va="top")
    return fig, fig.subplot_mosaic(mosaic, **grid) if mosaic else fig.subplots(**grid)


def swarm(values, bins=28, width=0.36):
    """Deterministic jitter whose spread follows the local point density."""
    values = np.asarray(values, float)
    slot = np.digitize(values, np.linspace(values.min(), values.max(), bins))
    counts, offset = np.bincount(slot), np.zeros(len(values))
    for s in np.unique(slot):
        idx = np.flatnonzero(slot == s)
        ranks = np.arange(len(idx)) - (len(idx) - 1) / 2
        offset[idx] = ranks / max(counts.max() - 1, 1) * 2 * width
    return offset


def demo_data():
    return pd.DataFrame({"parameter": ["growth", "capacity", "predation", "conversion", "mortality"], "value": [.9, 100, .05, .5, .45]})


def model(p, t):  # replace with your own trajectory
    def flow(_, s):
        prey, pred = s
        eaten = p["predation"] * prey * pred / (1 + .012 * prey)
        return p["growth"] * prey * (1 - prey / p["capacity"]) - eaten, p["conversion"] * eaten - p["mortality"] * pred
    return solve_ivp(flow, (t[0], t[-1]), [40, 9], t_eval=t, rtol=1e-6).y[0]


def draw(data):
    base, t, rng = data.set_index("parameter")["value"], np.linspace(0, 60, 181), np.random.default_rng(0)
    ref, result = model(base, t), {}
    for spread in (.02, .05, .10):
        result[spread] = np.array([model(base * rng.uniform(1 - spread, 1 + spread, len(base)), t) for _ in range(120)])
    error = {s: np.sqrt(((r - ref) ** 2).mean(1)) / ref.mean() for s, r in result.items()}
    fig, (ax, side) = canvas(f"±5% parameter error changes the trajectory by {np.median(error[.05]):.0%}", "Bands hold 95% of 120 runs with all parameters perturbed together; right = relative RMSE per run", (8.8, 4.5), ncols=2, width_ratios=[2.3, 1])
    shades = {.10: "#DCE8F1", .05: "#AECBE0", .02: "#6E9FC6"}
    for s in (.10, .05, .02):
        ax.fill_between(t, *np.quantile(result[s], [.025, .975], axis=0), color=shades[s], lw=0, label=f"±{s:.0%}")
    ax.plot(t, ref, color=INK, lw=1.8, label="baseline")
    ax.set(xlabel="Time", ylabel="Prey population", xlim=(0, t[-1]), ylim=(0, None))
    ax.legend(loc="upper right", ncols=4)
    for i, (s, e) in enumerate(error.items()):
        side.scatter(i + swarm(e, 24, .32), e * 100, s=12, color=shades[s], edgecolor=PALETTE[0], lw=.4)
        side.plot([i - .36, i + .36], [np.median(e) * 100] * 2, color=INK, lw=2.4)
        side.text(i, e.max() * 100, f"{np.median(e):.1%}\n", ha="center", va="bottom", weight="bold", linespacing=.6)
    side.set(xticks=range(3), xticklabels=[f"±{s:.0%}" for s in error], xlabel="Perturbation", ylabel="Relative RMSE, %", ylim=(0, None))
    side.margins(y=.12)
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
