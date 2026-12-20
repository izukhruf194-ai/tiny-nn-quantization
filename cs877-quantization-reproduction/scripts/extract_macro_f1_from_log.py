"""Rebuild results/results_macro_f1_plain_5seeds_from_log.csv from logs/01b_nsl_macro_f1_rerun.log.

Usage: python scripts/extract_macro_f1_from_log.py
"""
import re
import pandas as pd

pat = re.compile(r"(32-bit|8-bit \(w8,a8\)|4-bit w \+ 8-bit act) (\d) \{'acc': ([\d.]+), 'macro_f1': ([\d.]+), 'macro_recall': ([\d.]+)\}")
rows = [dict(config=m[1], seed=int(m[2]), acc=float(m[3]), macro_f1=float(m[4]), macro_recall=float(m[5]))
        for line in open("logs/01b_nsl_macro_f1_rerun.log") if (m := pat.match(line))]
d = pd.DataFrame(rows).drop_duplicates(["config", "seed"])
d.to_csv("results/results_macro_f1_plain_5seeds_from_log.csv", index=False)
print(d.to_string(index=False))
