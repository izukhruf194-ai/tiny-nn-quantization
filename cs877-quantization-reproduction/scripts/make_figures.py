"""Regenerate every figure in the D3 report from the raw CSVs in results/.

Usage (from the repository root):
    python scripts/make_figures.py

Writes figures/fig*.png (300 dpi). Figures whose input CSV is missing are skipped.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

R, F = "results", "figures"
os.makedirs(F, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"       # categorical slots 1-3 (validated order)
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "legend.frameon": False, "savefig.dpi": 300, "savefig.facecolor": "white"})
CFG = {"32-bit": 32, "8-bit (w8,a8)": 8, "4-bit w + 8-bit act": 4}
PAPER = {"NSL-KDD": {32: 83.4, 8: 80.5, 4: 81.5}, "CIFAR-10": {32: 84.4, 8: 70.8, 4: 23.2},
         "Speech Commands": {32: 83.2, 8: 84.8, 4: 84.5}}
PARAMS = {"NSL-KDD": 2663, "CIFAR-10": 2914, "Speech Commands": 2805}
# Training-set row counts of each class in KDDTrain+ (used only to order and group classes)
TRAIN_ROWS = {"normal": 67343, "neptune": 41214, "satan": 3633, "ipsweep": 3599, "portsweep": 2931, "smurf": 2646,
              "nmap": 1493, "back": 956, "teardrop": 892, "pod": 201, "guess_passwd": 53, "buffer_overflow": 30,
              "warezmaster": 20, "land": 18, "imap": 11, "rootkit": 10, "loadmodule": 9, "ftp_write": 8,
              "multihop": 7, "phf": 4, "perl": 3}


def clean(ax):
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def ok(name):
    if not os.path.exists(f"{R}/{name}"):
        print(f"MISSING {R}/{name} -> figure skipped"); return False
    return True


# ------------------------------------------------ Fig 1: accuracy vs memory, three tasks
files = [("NSL-KDD", "results_nsl.csv"), ("CIFAR-10", "results_cifar_thrifty.csv"), ("Speech Commands", "results_speech_res8n.csv")]
if all(ok(f) for _, f in files):
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=False)
    for ax, (ds, f) in zip(axs, files):
        d = pd.read_csv(f"{R}/{f}"); d["bits"] = d.config.map(CFG); d["acc"] = d.test_acc * 100
        for meth, col, mk, dx in [("QAT", BLUE, "o", 0.97), ("KD", ORANGE, "s", 1.03)]:
            g = d[d.method == meth].groupby("bits").acc.agg(["mean", "std"]).sort_index(ascending=False)
            mem = g.index.values * PARAMS[ds] / 8 / 1000 * dx
            ax.errorbar(mem, g["mean"], yerr=g["std"], color=col, marker=mk, ms=6, lw=2, capsize=3,
                        label=f"{meth} (mine, mean ± std)", mec="white", mew=1)
        pb = sorted(PAPER[ds]); pm = [PAPER[ds][b] * 1 for b in pb]
        ax.plot(np.array(pb) * PARAMS[ds] / 8 / 1000, pm, color=INK2, ls=":", marker="D", ms=5, lw=1.2,
                label="Paper, QAT (median of 8)")
        ax.set_xscale("log"); ax.set_xticks([1.4, 2.8, 11.2]); ax.set_xticklabels(["4-bit\n≈1.4", "8-bit\n≈2.8", "32-bit\n≈11"])
        ax.minorticks_off(); ax.set_xlabel("Weight memory (kB, log scale)"); ax.set_title(ds); clean(ax)
    axs[0].set_ylabel("Test accuracy (%)  ↑ better")
    axs[0].legend(loc="lower right", fontsize=7.5)
    plt.tight_layout(); plt.savefig(f"{F}/fig1_accuracy_vs_memory.png"); plt.close()
    print("wrote fig1_accuracy_vs_memory.png")

# ------------------------------------------------ Fig 2: per-seed spread (instability)
if all(ok(f) for _, f in files):
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0))
    rng = np.random.default_rng(0)
    for ax, (ds, f) in zip(axs, files):
        d = pd.read_csv(f"{R}/{f}")
        groups = [("QAT", "32-bit"), ("QAT", "8-bit (w8,a8)"), ("KD", "8-bit (w8,a8)"), ("QAT", "4-bit w + 8-bit act"), ("KD", "4-bit w + 8-bit act")]
        labels = ["32\nQAT", "8\nQAT", "8\nKD", "4\nQAT", "4\nKD"]
        for i, (m, c) in enumerate(groups):
            v = d[(d.method == m) & (d.config == c)].test_acc.values * 100
            col = BLUE if m == "QAT" else ORANGE
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=28, color=col, edgecolor="white", lw=0.8, zorder=3)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color=INK, lw=1.5, zorder=4)
        ax.set_xticks(range(5)); ax.set_xticklabels(labels); ax.set_title(ds); clean(ax)
        ax.set_xlabel("Weight bits and training method")
    axs[0].set_ylabel("Test accuracy (%)  ↑ better")
    plt.tight_layout(); plt.savefig(f"{F}/fig2_seed_spread.png"); plt.close()
    print("wrote fig2_seed_spread.png")

# ------------------------------------------------ Fig 4: per-class recall heatmap
if ok("per_class_recall_by_bits.csv"):
    p = pd.read_csv(f"{R}/per_class_recall_by_bits.csv").rename(columns={"Unnamed: 0": "cls"})
    p["train"] = p.cls.map(TRAIN_ROWS); p = p.sort_values("train", ascending=False)
    cols = ["32", "8", "6", "5", "4", "3"]
    M = p[cols].values
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(6.2, 6.4))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 60 else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"{c}-bit" for c in cols])
    ax.set_yticks(range(len(p))); ax.set_yticklabels([f"{c}  ({t:,} / {n:,})" for c, t, n in zip(p.cls, p.train, p.test_rows)], fontsize=7.5)
    ax.set_xlabel("Weight bit width (activations 8-bit)"); ax.set_ylabel("Attack class  (training rows / test rows)")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Recall (%)  ↑ better"); cb.outline.set_visible(False)
    plt.tight_layout(); plt.savefig(f"{F}/fig4_per_class_recall.png"); plt.close()
    print("wrote fig4_per_class_recall.png")

# ------------------------------------------------ Fig 5: recall by training-frequency group
if ok("per_class_recall_by_bits.csv"):
    p = pd.read_csv(f"{R}/per_class_recall_by_bits.csv").rename(columns={"Unnamed: 0": "cls"})
    p["train"] = p.cls.map(TRAIN_ROWS)
    p["group"] = pd.cut(p.train, [0, 99, 999, 10 ** 7], labels=["rare (<100 training rows, 11 classes)",
                                                               "medium (100–999, 3 classes)", "frequent (≥1,000, 7 classes)"])
    bits = [32, 8, 6, 5, 4, 3]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for (g, sub), col, mk, off in zip(p.groupby("group", observed=True), [ORANGE, AQUA, BLUE], ["s", "^", "o"], [4, -4, 4]):
        y = [sub[str(b)].mean() for b in bits]
        ax.plot(range(len(bits)), y, color=col, marker=mk, ms=6, lw=2, mec="white", mew=1)
        ax.text(len(bits) - 0.85, y[-1] + off, g, color=INK, fontsize=7.5, va="center")
    ax.set_xticks(range(len(bits))); ax.set_xticklabels([f"{b}" for b in bits])
    ax.set_xlim(-0.3, len(bits) + 2.6); ax.set_ylim(-2, 100)
    ax.set_xlabel("Weight bit width"); ax.set_ylabel("Mean per-class recall (%)  ↑ better"); clean(ax)
    plt.tight_layout(); plt.savefig(f"{F}/fig5_recall_by_frequency.png"); plt.close()
    print("wrote fig5_recall_by_frequency.png")

# ------------------------------------------------ Fig 3: bit sweep, mean ± std (needs results_bit_sweep.csv)
if ok("results_bit_sweep.csv"):
    res = pd.read_csv(f"{R}/results_bit_sweep.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    styles = {("plain", "per-tensor"): (BLUE, "o", "-", -0.12), ("plain", "per-channel"): (BLUE, "s", "--", -0.04),
              ("weighted", "per-tensor"): (ORANGE, "o", "-", 0.04), ("weighted", "per-channel"): (ORANGE, "s", "--", 0.12)}
    bits = [8, 6, 5, 4, 3]
    for ax, col, title in zip(axs, ["acc", "macro_f1"], ["Accuracy", "Macro-F1"]):
        for (l, sc), (c, mk, ls, dx) in styles.items():
            g = res[(res.loss == l) & (res.scale == sc)].groupby("bits")[col].agg(["mean", "std"]).reindex(bits) * 100
            ax.errorbar(np.arange(len(bits)) + dx, g["mean"], yerr=g["std"], color=c, marker=mk, ls=ls, lw=1.8, ms=5.5, capsize=2.5,
                        mec="white", mew=1, label=f"{l} loss, {sc}")
        b32 = res[(res.bits == 32) & (res.loss == "plain")][col] * 100
        ax.axhspan(b32.mean() - b32.std(), b32.mean() + b32.std(), color=GRID, zorder=0)
        ax.axhline(b32.mean(), color=INK2, ls=":", lw=1.2, label="32-bit, plain loss (band = ±1 std)")
        ax.set_xticks(range(len(bits))); ax.set_xticklabels(bits); ax.set_xlabel("Weight bit width (activations 8-bit)")
        ax.set_ylabel(f"{title} (%)  ↑ better"); ax.set_title(f"{title}, mean ± std of 5 seeds"); clean(ax)
    axs[1].legend(fontsize=7.5, loc="lower left")
    plt.tight_layout(); plt.savefig(f"{F}/fig3_bit_sweep.png"); plt.close()
    print("wrote fig3_bit_sweep.png")
