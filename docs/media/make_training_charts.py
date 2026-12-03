"""Draw the training charts of docs/training.md from the logs in docs/media/training_logs/ (light and dark versions).

    python docs/media/make_training_charts.py        (needs matplotlib)

The CSVs are the runs' metrics.jsonl (written by run/hpc/train_policy.py) reduced to one row per 5,000 steps:
mean training loss (ACT: the L1 action loss; Diffusion Policy: the MSE noise-prediction loss), the largest gradient
norm in the window, the learning rate, and the last validation loss in the window.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "training_logs")
CHOSEN = 1_050_000
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e6e6e6",
                  s1="#257de0", s2="#f47230", s3="#00b894", mark="#666666"),
    "dark": dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#333333",
                 s1="#338ced", s2="#e76624", s3="#00a888", mark="#9c9c9c"),
}
steps_fmt = FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else (f"{v / 1e3:.0f}k" if v else "0"))


def load(*runs):
    out = []
    for r in runs:
        with open(os.path.join(LOGS, f"{r}.csv")) as f:
            for row in csv.DictReader(f):
                out.append({k: (float(v) if v else None) for k, v in row.items()})
    out.sort(key=lambda x: x["step"])
    return out


def lineage(*segments):
    """One training history from runs that restart each other: (run, last step used); the next run starts there."""
    out, start = [], 0
    for run, end in segments:
        out += [r for r in load(run) if r["step"] > start and (end is None or r["step"] <= end)]
        start = end if end is not None else start
    return out


def style(ax, t, ylabel, log=False):
    ax.set_facecolor(t["surface"])
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel, color=t["text2"], fontsize=9.5)
    ax.tick_params(colors=t["text2"], labelsize=9, length=0)
    ax.xaxis.set_major_formatter(steps_fmt)
    ax.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["grid"])


def end_label(ax, xs, ys, text, color, t, dy=0):
    ax.annotate(text, (xs[-1], ys[-1]), xytext=(6, dy), textcoords="offset points", va="center",
                fontsize=9, color=t["text"])


def chosen(ax, t, label=True):
    ax.axvline(CHOSEN, color=t["mark"], linewidth=1, linestyle=(0, (3, 3)))
    if label:
        ax.annotate("chosen checkpoint\n(best in the simulator)", (CHOSEN, 1), xycoords=("data", "axes fraction"),
                    xytext=(6, -4), textcoords="offset points", ha="left", va="top", fontsize=8.5, color=t["text2"])


def save(fig, name, mode, t):
    fig.savefig(os.path.join(HERE, f"{name}_{mode}.png"), dpi=150, bbox_inches="tight", facecolor=t["surface"])
    plt.close(fig)


for mode, t in THEMES.items():
    # 1. the final model: ACT, relative actions + augmentation, lr 4e-5 to 975k, then a cool-down at 2e-5
    a = load("act_b32_relm_aug")
    b = load("act_b32_relm_aug_b")
    run = [r for r in a if r["step"] <= 975_000] + b
    fig, axs = plt.subplots(3, 1, figsize=(9, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.3, 0.9], "hspace": 0.18})
    fig.patch.set_facecolor(t["surface"])
    x = [r["step"] for r in run]
    tr = [r["train_loss"] for r in run]
    vr = [(r["step"], r["val_loss"]) for r in run if r["val_loss"] is not None]
    axs[0].plot(x, tr, color=t["s1"], linewidth=2, label="training L1 loss")
    axs[0].plot([s for s, _ in vr], [v for _, v in vr], color=t["s2"], linewidth=2, label="validation L1 loss (5 held-out structures)")
    style(axs[0], t, "L1 loss (normalised actions)", log=True)
    tail = [r for r in a if r["step"] > 975_000]          # the lr 4e-5 run after 975k: abandoned at the spike
    axs[0].plot([r["step"] for r in tail], [r["train_loss"] for r in tail], color=t["mark"], linewidth=1.4,
                linestyle=(0, (2, 2)), label="first run at lr 4e-5 after 975k (abandoned)")
    axs[0].legend(frameon=False, fontsize=9, labelcolor=t["text"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    end_label(axs[0], x, tr, "train", t["s1"], t)
    end_label(axs[0], [s for s, _ in vr], [v for _, v in vr], "validation", t["s2"], t)
    axs[0].set_title("Training the final ACT model (relative actions + image augmentation, batch 32)",
                     loc="left", fontsize=11.5, color=t["text"], pad=34)
    chosen(axs[0], t)
    axs[1].plot(x, [r["grad_norm_max"] for r in run], color=t["s1"], linewidth=1.6)
    axs[1].plot([r["step"] for r in tail], [r["grad_norm_max"] for r in tail], color=t["mark"], linewidth=1.4,
                linestyle=(0, (2, 2)))
    style(axs[1], t, "largest gradient norm\nper 5k steps", log=True)
    spike = max((r for r in a if r["step"] <= 1_005_000), key=lambda r: r["grad_norm_max"])
    axs[1].annotate(f"spike {spike['grad_norm_max']:.0f} at lr 4e-5:\nrestart from 975k at lr 2e-5",
                    (spike["step"], spike["grad_norm_max"]), xytext=(-12, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8.5, color=t["text2"])
    chosen(axs[1], t, label=False)
    axs[2].step(x, [r["lr"] for r in run], where="post", color=t["s1"], linewidth=2)
    style(axs[2], t, "learning rate")
    axs[2].set_ylim(0, 5e-5)
    axs[2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}" if v else "0"))
    axs[2].set_xlabel("training steps", color=t["text2"], fontsize=9.5)
    chosen(axs[2], t, label=False)
    save(fig, "training_final", mode, t)

    # 2. the ACT variants (all relative actions, so their validation losses share one scale)
    lines = [("relative actions", load("act_b32_relm"), t["s1"]),
             ("+ image augmentation", lineage(("act_b32_relm_aug", 975_000), ("act_b32_relm_aug_b", None)), t["s2"]),
             ("+ augmentation + 2x wrist images", lineage(("act_b32_relm_aug_w2", 200_000), ("act_b32_relm_aug_w2b", 450_000),
                                                          ("act_b32_relm_aug_w2c", None)), t["s3"])]
    fig, axs = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.15})
    fig.patch.set_facecolor(t["surface"])
    for name, rows, c in lines:
        vr = [(r["step"], r["val_loss"]) for r in rows if r["val_loss"] is not None]
        axs[0].plot([s for s, _ in vr], [v for _, v in vr], color=c, linewidth=2, label=name)
        end_label(axs[0], [s for s, _ in vr], [v for _, v in vr], name, c, t)
        axs[1].step([r["step"] for r in rows], [r["lr"] for r in rows], where="post", color=c, linewidth=2, label=name)
    style(axs[0], t, "validation L1 loss", log=True)
    axs[0].set_title("ACT variants: validation loss on 5 held-out structures, and the learning rate",
                     loc="left", fontsize=11.5, color=t["text"], pad=34)
    axs[0].legend(frameon=False, fontsize=9, labelcolor=t["text"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    style(axs[1], t, "learning rate")
    axs[1].set_ylim(0, 5e-5)
    axs[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}" if v else "0"))
    axs[1].set_xlabel("training steps (a run that became unstable was restarted from an earlier checkpoint at a lower learning rate)",
                      color=t["text2"], fontsize=9.5)
    save(fig, "act_variants", mode, t)

    # 3. Diffusion Policy: MSE noise-prediction loss, warm-up + cosine learning rate
    d = load("diffusion_b64_v1")
    fig, axs = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.15})
    fig.patch.set_facecolor(t["surface"])
    x = [r["step"] for r in d]
    axs[0].plot(x, [r["train_loss"] for r in d], color=t["s1"], linewidth=2, label="training MSE loss")
    vr = [(r["step"], r["val_loss"]) for r in d if r["val_loss"] is not None]
    axs[0].plot([s for s, _ in vr], [v for _, v in vr], color=t["s2"], linewidth=2, label="validation MSE loss")
    style(axs[0], t, "MSE loss (noise prediction)", log=True)
    axs[0].legend(frameon=False, fontsize=9, labelcolor=t["text"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    axs[0].set_title("Diffusion Policy (batch 64): a low loss, but only 29 % of bricks placed in the simulator",
                     loc="left", fontsize=11.5, color=t["text"], pad=34)
    axs[1].plot(x, [r["lr"] for r in d], color=t["s1"], linewidth=2)
    style(axs[1], t, "learning rate")
    axs[1].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1e}" if v else "0"))
    axs[1].set_xlabel("training steps (warm-up, then cosine decay)", color=t["text2"], fontsize=9.5)
    save(fig, "diffusion", mode, t)

    # 4. training speed of ACT on one H100 (s per step, batch 32): each fix of the input pipeline
    stages = [("LeRobot loader, frames on the shared file system", 2.0),
              ("frames copied to the node's local disk", 0.096),
              ("vectorised batch loader (run/hpc/fast_loader.py)", 0.044)]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    fig.patch.set_facecolor(t["surface"])
    ys = list(range(len(stages)))[::-1]
    ax.barh(ys, [s for _, s in stages], height=0.55, color=t["s1"], edgecolor=t["surface"], linewidth=2)
    for y, (_, s) in zip(ys, stages):
        ax.text(s * 1.08, y, f"{s:g} s/step", va="center", fontsize=9.5, color=t["text"])
    ax.set_xscale("log")
    ax.set_xlim(0.02, 5)
    style(ax, t, "")
    ax.set_yticks(ys)
    ax.set_yticklabels([n for n, _ in stages], fontsize=9.5, color=t["text"])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
    ax.set_title("ACT training speed on one H100: 45x faster (data wait 98 % -> 1.4 %)", loc="left",
                 fontsize=11.5, color=t["text"])
    ax.grid(True, axis="x", color=t["grid"])
    ax.grid(False, axis="y")
    save(fig, "training_speed", mode, t)
    print("wrote the", mode, "charts")
