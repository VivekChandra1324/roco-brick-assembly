"""Draw docs/media/results_{light,dark}.png (numbers from docs/results.md).

    python docs/media/make_results_chart.py        (needs matplotlib)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# final model, 30 runs (5 held-out structures x 3 seeds, twice)
PER_STRUCTURE = [("hand_robot_01 (14 bricks)", 71.4), ("wall_000 (19)", 74.6), ("J (9)", 77.8),
                 ("corner_012 (12)", 90.3), ("pyramid_006 (18)", 92.6)]
OVERALL = 81.5
# first 15-run set; ACT absolute and Diffusion: shorter runs on seed 11
COMPARE = [("Diffusion Policy", 29.2, False), ("ACT, absolute joint actions", 72.2, False),
           ("ACT, relative actions", 81.9, False), ("ACT, relative + augmentation (final)", 82.4, True),
           ("scripted teacher (controller alone)", 84.2, False)]

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e6e6e6", accent="#257de0", neutral="#b8b8b8"),
    "dark": dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#333333", accent="#338ced", neutral="#5c5c5c"),
}


def bars(ax, names, values, colors, t, fmt="{:.1f} %"):
    y = range(len(names))
    ax.barh(y, values, height=0.56, color=colors, edgecolor=t["surface"], linewidth=2)
    for yi, v in zip(y, values):
        ax.text(v + 1.2, yi, fmt.format(v), va="center", ha="left", fontsize=10, color=t["text"], zorder=4,
                bbox=dict(facecolor=t["surface"], edgecolor="none", pad=1.5))
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=10, color=t["text"])
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100 %"], fontsize=9, color=t["text2"])
    ax.xaxis.grid(True, color=t["grid"], linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(length=0)
    ax.set_facecolor(t["surface"])


for mode, t in THEMES.items():
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.5, 6.6), gridspec_kw={"hspace": 0.55})
    fig.patch.set_facecolor(t["surface"])
    names, vals = zip(*PER_STRUCTURE)
    bars(a, names, vals, [t["accent"]] * len(vals), t)
    a.axvline(OVERALL, color=t["text2"], linewidth=1.2, linestyle=(0, (3, 3)), zorder=3)
    a.text(OVERALL, len(vals) - 0.35, f"all: {OVERALL} %", ha="center", va="bottom", fontsize=9, color=t["text2"])
    a.set_title("Bricks placed per held-out structure\nfinal model, 30 runs", fontsize=11, color=t["text"], loc="left")
    names, vals, hi = zip(*COMPARE)
    bars(b, names, vals, [t["accent"] if h else t["neutral"] for h in hi], t)
    b.set_title("Bricks placed: the learned policies and the teacher\nsame 5 structures", fontsize=11,
                color=t["text"], loc="left")
    fig.text(0.99, 0.01, "ACT absolute and Diffusion: shorter runs on one seed. Details: docs/results.md",
             ha="right", fontsize=8, color=t["text2"])
    fig.savefig(os.path.join(HERE, f"results_{mode}.png"), dpi=150, bbox_inches="tight", facecolor=t["surface"])
    plt.close(fig)
    print("wrote", f"results_{mode}.png")
