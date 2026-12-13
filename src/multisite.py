"""
Exploratory multi-site test: can detectors at several network sites share model
updates safely when some sites are faulty, and does it matter that sites see
different traffic?

Setting
  - Flows from improved CIC-IDS2017 are split into K sites.
      iid      : flows assigned to sites at random (every site sees similar traffic)
      non-iid  : flows assigned by destination host, so each site protects
                 different servers and sees different attacks (closer to a real network)
  - Train on the first 70% of each day, test on the last 30% (within-day split).
  - Each site trains a logistic-regression detector locally. In every round, all
    sites share their model weights with every other site (fully connected,
    decentralized), and each honest site combines what it receives.
  - f sites are Byzantine: they send flipped, scaled weights (-3 x their honest weights).

Aggregation rules compared (each honest site applies it to the K received models)
  mean          : plain average (FedAvg-style)                       McMahan et al. 2017
  median        : coordinate-wise median                             Yin et al. 2018
  trimmed-mean  : drop the f_max largest and smallest per coordinate Yin et al. 2018
  loss-based    : evaluate every received model on the site's own
                  training data and average the K - f_max lowest-loss
                  models (in the spirit of Masuda & Shudo, ICCE 2025)

Settings fixed before running: K=5 sites, f in {0,1,2}, f_max=2, 20 rounds,
1 local epoch per round, 3 seeds. Features are standardised with statistics from
the training part of the data (a simplification: real sites would standardise locally).

Usage:  python src/multisite.py --frac 1.0 --out results_full
Output: multisite_summary.csv, multisite.png, multisite_sentences.txt
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from pilot import DAYS, load  # noqa: E402

K, F_MAX, ROUNDS = 5, 2, 20
RULES = ["mean", "median", "trimmed-mean", "loss-based"]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def logloss(w, X, y):
    p = np.clip(sigmoid(X @ w), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def local_train(w, X, y, rng, lr=0.1, batch=512, l2=1e-4):
    w = w.copy()
    order = rng.permutation(len(y))
    for s in range(0, len(y), batch):
        b = order[s:s + batch]
        g = X[b].T @ (sigmoid(X[b] @ w) - y[b]) / len(b) + l2 * w
        w -= lr * g
    return w


def aggregate(rule, received, X_own, y_own):
    W = np.vstack(received)
    if rule == "mean":
        return W.mean(axis=0)
    if rule == "median":
        return np.median(W, axis=0)
    if rule == "trimmed-mean":
        S = np.sort(W, axis=0)
        return S[F_MAX:len(W) - F_MAX].mean(axis=0)
    if rule == "loss-based":
        losses = [logloss(w, X_own, y_own) for w in W]
        keep = np.argsort(losses)[:len(W) - F_MAX]
        return W[keep].mean(axis=0)
    raise ValueError(rule)


def f1(y, pred):
    tp = np.sum((pred == 1) & (y == 1)); fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def assign_sites(data, mode, rng):
    if mode == "iid":
        return rng.integers(0, K, size=len(data))
    # non-iid: rank destination hosts by flow count, deal them out round-robin
    counts = data["dst"].value_counts()
    site_of = {h: i % K for i, h in enumerate(counts.index)}
    return data["dst"].map(site_of).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()

    data = load(a.data, a.frac, seed=0, keep_dst=True)
    feats = [c for c in data.columns if c not in ("label", "day", "order", "dst")]
    is_tr = np.zeros(len(data), dtype=bool)
    for d in DAYS:
        di = np.where(data["day"].values == d)[0]
        is_tr[di[:int(len(di) * 0.7)]] = True

    X = data[feats].values.astype(np.float64)
    mu, sd = X[is_tr].mean(axis=0), X[is_tr].std(axis=0) + 1e-9
    X = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])  # bias column
    X = np.clip(X, -10, 10)
    y = (data["label"] != "BENIGN").astype(int).values
    X_te, y_te = X[~is_tr], y[~is_tr]

    rows = []
    for seed in a.seeds:
        for mode in ["iid", "non-iid"]:
            rng = np.random.default_rng(seed)
            site = assign_sites(data, mode, rng)
            local = [(X[is_tr & (site == k)], y[is_tr & (site == k)]) for k in range(K)]
            attack_share = [float(yk.mean()) if len(yk) else 0.0 for _, yk in local]
            for f in [0, 1, 2]:
                byz = set(range(K - f, K))  # last f sites are Byzantine
                for rule in RULES:
                    r2 = np.random.default_rng(seed * 100 + f)
                    models = [np.zeros(X.shape[1]) for _ in range(K)]
                    for _ in range(ROUNDS):
                        trained = [local_train(models[k], *local[k], r2) if len(local[k][1]) else models[k]
                                   for k in range(K)]
                        sent = [(-3.0 * trained[k]) if k in byz else trained[k] for k in range(K)]
                        models = [aggregate(rule, sent, *local[k]) if k not in byz else trained[k]
                                  for k in range(K)]
                    honest = [k for k in range(K) if k not in byz]
                    scores = [f1(y_te, (sigmoid(X_te @ models[k]) > 0.5).astype(int)) for k in honest]
                    rows.append(dict(seed=seed, sites=mode, byzantine=f, rule=rule,
                                     f1=float(np.mean(scores))))
                    print(f"seed {seed} {mode:<8} f={f} {rule:<13} F1 {rows[-1]['f1']:.3f}")
            print(f"  attack share per site ({mode}): " + ", ".join(f"{s:.2f}" for s in attack_share))

    os.makedirs(a.out, exist_ok=True)
    res = pd.DataFrame(rows)
    summ = (res.groupby(["sites", "byzantine", "rule"])["f1"].agg(["mean", "std"])
            .round(4).reset_index())
    summ.to_csv(os.path.join(a.out, "multisite_summary.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, mode in zip(axes, ["iid", "non-iid"]):
        for rule in RULES:
            t = summ[(summ.sites == mode) & (summ.rule == rule)]
            ax.errorbar(t["byzantine"], t["mean"], yerr=t["std"], marker="o", capsize=3, label=rule)
        ax.set_title(f"{mode} sites (K={K})")
        ax.set_xlabel("Byzantine sites")
        ax.set_xticks([0, 1, 2])
    axes[0].set_ylabel("Attack-detection F1 (honest sites)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "multisite.png"), dpi=200)

    lines = ["EXPLORATORY multi-site results, mean F1 of honest sites over seeds:",
             summ.to_string(index=False), "",
             "Exploratory: small models, a synthetic site split and one simple attack."]
    open(os.path.join(a.out, "multisite_sentences.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
