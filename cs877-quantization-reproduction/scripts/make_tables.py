"""Regenerate every table in the D3 report from the raw CSVs in results/.

Usage (from the repository root):
    python scripts/make_tables.py

Writes tables/*.csv and prints each table. Files that are not in results/ yet are
reported as MISSING and their tables are skipped; nothing is filled in by hand.
"""
import os
import pandas as pd

R, T = "results", "tables"
os.makedirs(T, exist_ok=True)
CFG = {"32-bit": "32-bit", "8-bit (w8,a8)": "8-bit", "4-bit w + 8-bit act": "4-bit w"}
# Paper medians of eight runs read from Figs. 2-4 of Tumialis et al. (2025), Electronics 14(1):14.
PAPER = {("NSL-KDD", "32-bit"): 83.4, ("NSL-KDD", "8-bit"): 80.5, ("NSL-KDD", "4-bit w"): 81.5,
         ("CIFAR-10", "32-bit"): 84.4, ("CIFAR-10", "8-bit"): 70.8, ("CIFAR-10", "4-bit w"): 23.2,
         ("Speech Commands", "32-bit"): 83.2, ("Speech Commands", "8-bit"): 84.8, ("Speech Commands", "4-bit w"): 84.5}


def have(name):
    ok = os.path.exists(f"{R}/{name}")
    if not ok:
        print(f"MISSING {R}/{name} -> table skipped")
    return ok


def ms(s, scale=100, nd=1):
    """mean ± sample std (ddof=1) as text."""
    return f"{s.mean() * scale:.{nd}f} ± {s.std(ddof=1) * scale:.{nd}f}"


def save(df, name, title):
    df.to_csv(f"{T}/{name}", index=False)
    print(f"\n== {title}  ->  {T}/{name}\n{df.to_string(index=False)}")


# ---------------------------------------------------------------- Table 1: reproduction
rows = []
for ds, f, model in [("NSL-KDD", "results_nsl.csv", "3x24 MLP"),
                     ("CIFAR-10", "results_cifar_thrifty.csv", "ThriftyNet"),
                     ("Speech Commands", "results_speech_res8n.csv", "ResNet-8-Narrow")]:
    if not have(f):
        continue
    d = pd.read_csv(f"{R}/{f}")
    for (meth, cfg), g in d.groupby(["method", "config"], sort=False):
        p = CFG[cfg]
        rows.append({"dataset": ds, "model": model, "method": meth, "precision": p, "seeds": len(g),
                     "test_acc_mean": round(g.test_acc.mean() * 100, 2), "test_acc_std": round(g.test_acc.std(ddof=1) * 100, 2),
                     "test_acc": ms(g.test_acc), "val_acc": ms(g.val_acc),
                     "paper_median": PAPER[(ds, p)] if meth == "QAT" else None})
t1 = pd.DataFrame(rows)
t1["gap_pp"] = (t1.test_acc_mean - t1.paper_median).round(1)
save(t1, "table1_reproduction.csv", "Table 1. Reproduction, mean ± std over seeds (test accuracy %)")

# 4-bit drop relative to each seed's own 32-bit model (paired)
drops = []
for ds, f in [("NSL-KDD", "results_nsl.csv"), ("CIFAR-10", "results_cifar_thrifty.csv"), ("Speech Commands", "results_speech_res8n.csv")]:
    if not have(f):
        continue
    d = pd.read_csv(f"{R}/{f}")
    q = d[d.method == "QAT"].pivot(index="seed", columns="config", values="test_acc") * 100
    for c in ["8-bit (w8,a8)", "4-bit w + 8-bit act"]:
        x = q[c] - q["32-bit"]
        drops.append({"dataset": ds, "precision": CFG[c], "paired_change_pp": f"{x.mean():+.1f} ± {x.std(ddof=1):.1f}", "seeds": len(x)})
    k = d[d.method == "KD"].pivot(index="seed", columns="config", values="test_acc") * 100
    for c in ["8-bit (w8,a8)", "4-bit w + 8-bit act"]:
        x = k[c] - q[c]
        drops.append({"dataset": ds, "precision": CFG[c] + " (KD minus QAT)", "paired_change_pp": f"{x.mean():+.1f} ± {x.std(ddof=1):.1f}", "seeds": len(x)})
save(pd.DataFrame(drops), "table1b_paired_changes.csv", "Table 1b. Paired change in test accuracy (pp), same seed")

# ---------------------------------------------------------------- Table 2: cost
MEM = {"NSL-KDD": (10.65, 2.95, 1.66), "CIFAR-10": None, "Speech Commands": None}
cost = [
    # params from the notebooks' parameter counts; MACs counted analytically per input (see README)
    {"dataset": "NSL-KDD", "model": "3x24 MLP", "params": 2663, "MACs_per_input": 36 * 24 + 24 * 24 * 2 + 24 * 23,
     "train_s_per_epoch": 1.8, "train_device": "Colab T4 GPU"},
    {"dataset": "CIFAR-10", "model": "ThriftyNet", "params": 2914,
     "MACs_per_input": (9 * 38 + 38 * 38) * (2 * 32 * 32 + 2 * 16 * 16 + 2 * 8 * 8 + 2 * 4 * 4 + 2 * 2) + 38 * 10,
     "train_s_per_epoch": 9.9, "train_device": "Kaggle/Colab GPU"},
    {"dataset": "Speech Commands", "model": "ResNet-8-Narrow", "params": 2805,
     "MACs_per_input": 9 * 7 * 40 * 101 + 6 * 9 * 7 * 7 * (13 * 25) + 7 * 12,
     "train_s_per_epoch": 1.6, "train_device": "Kaggle/Colab GPU"},
]
c = pd.DataFrame(cost)
for b, lab in [(32, "mem_kB_32"), (8, "mem_kB_8"), (4, "mem_kB_4")]:
    # quantized weights at b bits; the paper's convention (params x bits) for comparison
    c[lab] = (c.params * b / 8 / 1000).round(2)
if have("results_cost_nsl.csv"):
    n = pd.read_csv(f"{R}/results_cost_nsl.csv"); print("\nNSL-KDD measured cost:\n", n.to_string(index=False))
if have("results_cost_gpu_models.csv"):
    g = pd.read_csv(f"{R}/results_cost_gpu_models.csv"); print("\nThriftyNet / ResNet measured cost:\n", g.to_string(index=False))
save(c, "table2_cost.csv", "Table 2. Cost per model (memory = params x bits / 8)")

# ---------------------------------------------------------------- Table 3: ThriftyNet ablation
if have("results_thrifty_improved_3seeds.csv"):
    d = pd.read_csv(f"{R}/results_thrifty_improved_3seeds.csv")
    t3 = (d.groupby(["config", "variant"], sort=False)
           .agg(seeds=("seed", "nunique"), test_mean=("test", lambda s: round(s.mean() * 100, 2)),
                test_std=("test", lambda s: round(s.std(ddof=1) * 100, 2)), val_mean=("val", lambda s: round(s.mean() * 100, 2)))
           .reset_index())
    save(t3, "table3_thrifty_improved.csv", "Table 3. ThriftyNet with improved training (CIFAR-10 test %)")
    q = d[d.config == "4-bit w"].pivot(index="seed", columns="variant", values="test") * 100
    if q.shape[1] == 2:
        x = q["per-channel, warm start 30 ep"] - q["per-tensor, warm start 30 ep"]
        print("ThriftyNet 4-bit paired per-channel minus per-tensor:", f"{x.mean():+.1f} ± {x.std(ddof=1):.1f}")

# ---------------------------------------------------------------- Table 4: speech 4-bit scale
if have("results_speech_res8n_4bit_5seeds.csv"):
    d = pd.read_csv(f"{R}/results_speech_res8n_4bit_5seeds.csv")
    col = "test_acc" if "test_acc" in d else "test"
    t4 = d.groupby("scale").agg(seeds=("seed", "nunique"), test=(col, ms)).reset_index()
    pp = d.pivot(index="seed", columns="scale", values=col) * 100
    print("paired per-channel minus per-tensor:", f"{(pp['per-channel'] - pp['per-tensor']).mean():+.1f} ± {(pp['per-channel'] - pp['per-tensor']).std(ddof=1):.1f}")
    save(t4, "table4_speech_scale.csv", "Table 4. ResNet-8-Narrow 4-bit, per-tensor vs per-channel (test %)")

# ---------------------------------------------------------------- Table 5: bit sweep (novelty)
if have("results_bit_sweep.csv"):
    d = pd.read_csv(f"{R}/results_bit_sweep.csv")
    t5 = (d.groupby(["bits", "loss", "scale"]).agg(seeds=("seed", "nunique"), acc=("acc", ms), macro_f1=("macro_f1", ms),
                                                   macro_recall=("macro_recall", ms)).reset_index()
           .sort_values(["bits", "loss", "scale"], ascending=[False, True, True]))
    save(t5, "table5_bit_sweep.csv", "Table 5. NSL-KDD bit sweep, mean ± std over 5 seeds (%)")

# ---------------------------------------------------------------- Table 6: baselines for imbalance
if have("results_baselines.csv"):
    b = pd.read_csv(f"{R}/results_baselines.csv")[["bits", "method", "scale", "seed", "acc", "macro_f1"]]
    if os.path.exists(f"{R}/results_bit_sweep.csv"):
        s = pd.read_csv(f"{R}/results_bit_sweep.csv").rename(columns={"loss": "method"})
        b = pd.concat([s[s.bits.isin([8, 4, 3])][["bits", "method", "scale", "seed", "acc", "macro_f1"]], b])
    t6 = (b.groupby(["bits", "method", "scale"]).agg(seeds=("seed", "nunique"), acc=("acc", ms), macro_f1=("macro_f1", ms))
           .reset_index().sort_values(["bits", "scale", "method"], ascending=[False, True, True]))
    save(t6, "table6_imbalance_methods.csv", "Table 6. Imbalance handling under quantization, NSL-KDD (%)")

# ---------------------------------------------------------------- Error analysis from confusion matrices (seed 0)
if have("per_class_recall_by_bits.csv"):
    TR = {"guess_passwd": 53, "buffer_overflow": 30, "warezmaster": 20, "land": 18, "imap": 11, "rootkit": 10,
          "loadmodule": 9, "ftp_write": 8, "multihop": 7, "phf": 4, "perl": 3}          # classes with <100 training rows
    nine = [c for c in TR if c not in ("guess_passwd", "warezmaster")]
    rows_true = pd.read_csv(f"{R}/per_class_recall_by_bits.csv", index_col=0).test_rows
    out = []
    for f, lab in [("32bit_plain", "32-bit, plain"), ("4bit_plain_pertensor", "4-bit, plain, per-tensor"),
                   ("4bit_weighted_perchannel", "4-bit, weighted, per-channel")]:
        if not have(f"{f}_confusion.csv"):
            continue
        c = pd.read_csv(f"{R}/{f}_confusion.csv", index_col=0)
        n_norm = rows_true["normal"]
        out.append({"model (seed 0)": lab, "rare-9 rows": int(rows_true[nine].sum()),
                    "rare-9 correct": int(sum(c.loc[k, k] for k in nine)), "rare-9 -> normal": int(c.loc[nine, "normal"].sum()),
                    "normal recall %": round(c.loc["normal", "normal"] / n_norm * 100, 1),
                    "normal -> attack (false alarms)": int(n_norm - c.loc["normal", "normal"]),
                    "satan -> normal": int(c.loc["satan", "normal"]),
                    "warezmaster -> warezclient (outside test labels)": int(rows_true["warezmaster"] - c.loc["warezmaster"].sum())})
    if out:
        save(pd.DataFrame(out), "table_error_analysis.csv", "Error analysis from confusion matrices (seed 0)")

# ---------------------------------------------------------------- Table 7: per-class recall
if have("per_class_recall_by_bits.csv"):
    p = pd.read_csv(f"{R}/per_class_recall_by_bits.csv").rename(columns={"Unnamed: 0": "class"})
    # KDDTrain+ training rows per class (public distribution), used to group classes by how often they were seen
    TRAIN = {"normal": 67343, "neptune": 41214, "satan": 3633, "ipsweep": 3599, "portsweep": 2931, "smurf": 2646,
             "nmap": 1493, "back": 956, "teardrop": 892, "pod": 201, "guess_passwd": 53, "buffer_overflow": 30,
             "warezmaster": 20, "land": 18, "imap": 11, "rootkit": 10, "loadmodule": 9, "ftp_write": 8,
             "multihop": 7, "phf": 4, "perl": 3}
    p.insert(2, "train_rows", p["class"].map(TRAIN))
    p["group"] = pd.cut(p.train_rows, [0, 99, 999, 10 ** 7], labels=["rare (<100 training rows)", "medium (100-999)", "frequent (>=1000)"])
    grp = p.groupby("group", observed=True)[["3", "4", "5", "6", "8", "32"]].mean().round(1).reset_index()
    grp.insert(1, "classes", p.groupby("group", observed=True).size().values)
    save(p, "table7_per_class_recall.csv", "Table 7. Per-class recall by weight bits (plain loss, per-tensor, mean of 5 seeds, %)")
    save(grp, "table7b_recall_by_frequency.csv", "Table 7b. Mean recall by class-frequency group (%)")
    mr = p[["3", "4", "5", "6", "8", "32"]].mean().round(1)
    print("\nmacro-recall over the 21 test classes:", mr.to_dict())

# ---------------------------------------------------------------- Table 8: test protocol
if have("results_test_protocol.csv"):
    d = pd.read_csv(f"{R}/results_test_protocol.csv")
    t8 = d.groupby("precision", sort=False).agg(**{k: (k, ms) for k in ["acc_known", "acc_full_strict", "binary_acc_full", "unseen_flagged"]}).reset_index()
    pu = d.pivot(index="seed", columns="precision", values="unseen_flagged") * 100
    print("paired change in unseen rows flagged as attack, 4-bit minus 32-bit:", f"{(pu['4-bit w'] - pu['32-bit']).mean():+.1f} ± {(pu['4-bit w'] - pu['32-bit']).std(ddof=1):.1f}")
    save(t8, "table8_test_protocol.csv", "Table 8. NSL-KDD test protocol check (%)")

# ---------------------------------------------------------------- Table 9: architecture sensitivity
rows = []
for ds, f1, f2 in [("CIFAR-10", "results_cifar_plaincnn.csv", "results_cifar_thrifty.csv"),
                   ("Speech Commands", "results_speech_plaincnn.csv", "results_speech_res8n.csv")]:
    for arch, f in [("plain CNN", f1), ("paper architecture", f2)]:
        if not have(f):
            continue
        d = pd.read_csv(f"{R}/{f}")
        for (meth, cfg), g in d.groupby(["method", "config"], sort=False):
            rows.append({"dataset": ds, "architecture": arch, "method": meth, "precision": CFG[cfg], "test_acc": ms(g.test_acc)})
save(pd.DataFrame(rows), "table9_architecture.csv", "Table 9. Plain CNN vs paper architecture (test %)")

# ---------------------------------------------------------------- Table 3 (report): accuracy vs macro-F1, 5 seeds
if have("results_bit_sweep.csv"):
    d = pd.read_csv(f"{R}/results_bit_sweep.csv")
    d = d[(d.loss == "plain") & d.scale.isin(["none", "per-tensor"]) & d.bits.isin([32, 8, 4])]
    t = d.groupby("bits").agg(seeds=("seed", "nunique"), acc=("acc", ms), macro_f1=("macro_f1", ms),
                              macro_f1_range=("macro_f1", lambda s: f"{s.min()*100:.1f}-{s.max()*100:.1f}"),
                              macro_recall=("macro_recall", ms)).reset_index().sort_values("bits", ascending=False)
    save(t, "table3_acc_vs_macro_f1.csv", "Report Table 3. NSL-KDD accuracy vs macro-F1, plain loss, per-tensor, 5 seeds (%)")
    w = d.pivot(index="seed", columns="bits", values="acc") * 100; f = d.pivot(index="seed", columns="bits", values="macro_f1") * 100
    print("paired 4-bit minus 32-bit: accuracy", f"{(w[4]-w[32]).mean():+.1f} ± {(w[4]-w[32]).std(ddof=1):.1f}",
          "| macro-F1", f"{(f[4]-f[32]).mean():+.1f} ± {(f[4]-f[32]).std(ddof=1):.1f}")
