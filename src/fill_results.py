"""
Reads results/all_runs.csv (written by pilot.py) and:
  1. replaces the Results table in README.md with the real numbers
  2. writes results/sentences.txt with ready lines for the Statement, email and report

Usage:  python src/fill_results.py
"""
import os
import re

import pandas as pd

RESULTS = "results"
README = "README.md"


def main():
    res = pd.read_csv(os.path.join(RESULTS, "all_runs.csv"))
    g = res.groupby(["model", "split"])["f1"].agg(["mean", "std"])
    models = sorted(res["model"].unique())

    rows = ["| Model | Random split F1 | Time-ordered split F1 |", "|---|---|---|"]
    for m in models:
        r, t = g.loc[(m, "random")], g.loc[(m, "time-ordered")]
        rows.append(f"| {m} | {r['mean']:.3f} ± {r['std']:.3f} | {t['mean']:.3f} ± {t['std']:.3f} |")
    table = "\n".join(rows)

    text = open(README, encoding="utf-8").read()
    text = re.sub(r"\| Model \| Random split F1 \| Time-ordered split F1 \|\n\|---\|---\|---\|\n(?:\|.*\|\n?)+",
                  table + "\n", text, count=1)
    text = text.replace("<!-- Fill in from results/summary.csv after running. Do not edit numbers by hand. -->\n", "")
    open(README, "w", encoding="utf-8").write(text)

    n_seeds = res["seed"].nunique()
    parts = [f"{g.loc[(m, 'random'), 'mean']:.3f} to {g.loc[(m, 'time-ordered'), 'mean']:.3f} for {m}" for m in models]
    drops = {m: g.loc[(m, 'random'), 'mean'] - g.loc[(m, 'time-ordered'), 'mean'] for m in models}
    both_drop = all(d > 0.02 for d in drops.values())

    lines = []
    lines.append("STATEMENT (Pilot evidence), check it reads naturally:")
    if both_drop:
        lines.append(f"In a pilot on improved CIC-IDS2017 (github.com/Vishwanathanirv/nids-temporal-pilot), "
                     f"attack-detection F1 fell from {' and from '.join(parts)} when training on Monday–Wednesday "
                     f"and testing on Thursday–Friday instead of using a random split, over {n_seeds} seeds.")
    else:
        lines.append("WARNING: F1 did not clearly drop for every model. Send the numbers to Claude before "
                     "writing anything; the Statement sentence must change.")
    lines.append("")
    lines.append("Per-model change (random -> time-ordered):")
    for m in models:
        lines.append(f"  {m}: {g.loc[(m, 'random'), 'mean']:.3f} -> {g.loc[(m, 'time-ordered'), 'mean']:.3f} "
                     f"(drop {drops[m]:.3f})")

    rec_path = os.path.join(RESULTS, "per_attack_recall.csv")
    if os.path.exists(rec_path):
        rec = pd.read_csv(rec_path)
        t = rec[rec["split"] == "time-ordered"]
        if not t.empty:
            lines.append("")
            lines.append("Time-ordered recall by attack (mean over seeds):")
            for _, r in t.sort_values(["model", "recall_mean"]).iterrows():
                seen = "seen in training" if r["seen_in_training"] else "NOT seen in training"
                lines.append(f"  {r['model']:<8} {r['attack']:<32} recall {r['recall_mean']:.3f}  ({seen}, n={int(r['n_test'])})")

    out = os.path.join(RESULTS, "sentences.txt")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nREADME table updated. Saved {out}. Send this output to Claude.")


if __name__ == "__main__":
    main()
