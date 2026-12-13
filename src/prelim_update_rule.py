"""
Preliminary, exploratory test of the proposed coupled drift-and-imbalance update rule.

Setting
  - Train a small MLP on Monday-Wednesday (as in pilot.py).
  - Freeze it and use its hidden layers as a fixed feature extractor.
  - Replace its output layer with a logistic "final layer" that can be updated cheaply.
  - Stream Thursday-Friday flows in time order, in windows of W flows.
  - True labels of a window become available only D windows later (label delay).

Strategies compared (same frozen features, same final layer, same update step):
  static         : never update
  always-update  : update on every newly labelled window (no trigger, no reweighting)
  decoupled      : error-rate drift trigger (ADWIN-style) + random oversampling of the minority class
  coupled (ours) : KL divergence between class frequencies of the latest labelled window and the
                   window N steps earlier triggers the update, and the SAME frequencies set the
                   class weights alpha_c ~ p_c^(-beta)
  coupled-est    : same rule, but the class mix of the CURRENT window is estimated from unlabelled
                   traffic with black-box shift estimation (Lipton et al., ICML 2018):
                   p_hat = (q - FPR) / (TPR - FPR), where q is the share of flows the detector flags
                   and TPR/FPR come from the most recent labelled windows. The trigger compares p_hat
                   with the mix at the last update, so it does not wait for labels; the update itself
                   uses the newest labelled window, weighted by p_hat.
                   Settings fixed BEFORE running: tau=0.05, beta=0.5, TPR/FPR from the last 3
                   labelled windows (training data before any are available), 3 epochs.

Simplifications vs. the full research plan (state these when reporting):
  - class-weighted log loss instead of focal loss
  - random oversampling as a stand-in for SMOTE
  - a simple two-window error test instead of full ADWIN
  - binary attack/benign, one dataset, thresholds fixed in advance (not tuned on the test stream)

Usage:  python src/prelim_update_rule.py            (after pilot.py has downloaded the data)
Output: results/prelim_summary.csv, results/prelim_curves.png, results/prelim_sentences.txt
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from pilot import TEST_DAYS, TRAIN_DAYS, load  # noqa: E402


def hidden_features(mlp_pipe, X):
    scaler = mlp_pipe.named_steps["standardscaler"]
    mlp = mlp_pipe.named_steps["mlpclassifier"]
    h = scaler.transform(X)
    for W, b in zip(mlp.coefs_[:-1], mlp.intercepts_[:-1]):
        h = np.maximum(h @ W + b, 0)
    return h


def kl(p, q, eps=1e-3):
    p = (p + eps) / (p + eps).sum()
    q = (q + eps) / (q + eps).sum()
    return float(np.sum(p * np.log(p / q)))


def f1(y, pred):
    tp = np.sum((pred == 1) & (y == 1))
    fp = np.sum((pred == 1) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def run_stream(H_tr, y_tr, H_te, y_te, strategy, window, delay, seed,
               tau=0.05, beta=0.5, n_back=1, epochs=3):
    from sklearn.linear_model import SGDClassifier

    rng = np.random.default_rng(seed)
    head = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=seed)
    head.partial_fit(H_tr, y_tr, classes=np.array([0, 1]))

    n_win = len(y_te) // window
    wins = [slice(i * window, (i + 1) * window) for i in range(n_win)]
    labelled, freqs, err_hist = [], [], []
    scores, updates = [], 0
    preds_at_time = {}
    p_last_update = np.array([np.mean(y_tr == 0), np.mean(y_tr == 1)])

    def rates(H, y):
        pr = head.predict(H)
        tpr = np.mean(pr[y == 1] == 1) if (y == 1).any() else np.nan
        fpr = np.mean(pr[y == 0] == 1) if (y == 0).any() else np.nan
        return tpr, fpr

    tpr0, fpr0 = rates(H_tr, y_tr)

    for i, w in enumerate(wins):
        pred = head.predict(H_te[w])
        preds_at_time[i] = pred
        scores.append(f1(y_te[w], pred))
        err_hist.append(float(np.mean(pred != y_te[w])))

        if strategy == "coupled-est":
            # Estimate the current window's class mix WITHOUT its labels.
            recent = labelled[-3:]
            if recent:
                Hr = np.vstack([H_te[wins[k]] for k in recent])
                yr = np.concatenate([y_te[wins[k]] for k in recent])
                tpr, fpr = rates(Hr, yr)
                tpr = tpr0 if np.isnan(tpr) else tpr
                fpr = fpr0 if np.isnan(fpr) else fpr
            else:
                tpr, fpr = tpr0, fpr0
            q = float(np.mean(pred == 1))
            p1 = (q - fpr) / (tpr - fpr) if (tpr - fpr) > 0.1 else q
            p1 = float(np.clip(p1, 1e-3, 1 - 1e-3))
            p_hat = np.array([1 - p1, p1])
            j = i - delay
            if j >= 0:
                labelled.append(j)
            if kl(p_hat, p_last_update) > tau:
                # Update on the newest window whose labels have arrived.
                if labelled:
                    Hj, yj = H_te[wins[labelled[-1]]], y_te[wins[labelled[-1]]]
                    a = np.power(np.clip(p_hat, 1e-3, None), -beta)
                    a = a / a.sum() * 2
                    for _ in range(epochs):
                        head.partial_fit(Hj, yj, sample_weight=a[yj])
                    updates += 1
                    p_last_update = p_hat
            continue

        j = i - delay
        if j < 0:
            continue
        Hj, yj = H_te[wins[j]], y_te[wins[j]]
        labelled.append(j)
        p = np.array([np.mean(yj == 0), np.mean(yj == 1)])
        freqs.append(p)

        do_update, weights = False, None
        if strategy == "always-update":
            do_update = True
        elif strategy == "decoupled":
            if len(labelled) >= 4:
                recent = np.mean([err_hist[k] for k in labelled[-2:]])
                older = np.mean([err_hist[k] for k in labelled[-4:-2]])
                do_update = recent - older > 0.02
        elif strategy == "coupled":
            if len(freqs) > n_back:
                do_update = kl(freqs[-1], freqs[-1 - n_back]) > tau
                a = np.power(np.clip(p, 1e-3, None), -beta)
                a = a / a.sum() * 2
                weights = a[yj]

        if do_update:
            updates += 1
            X_up, y_up, w_up = Hj, yj, weights
            if strategy == "decoupled" and 0 < yj.sum() < len(yj):
                minority = 1 if yj.sum() < len(yj) / 2 else 0
                idx_min = np.where(yj == minority)[0]
                extra = rng.choice(idx_min, size=(len(yj) - 2 * len(idx_min)), replace=True)
                X_up = np.vstack([Hj, Hj[extra]])
                y_up = np.concatenate([yj, yj[extra]])
            for _ in range(epochs):
                head.partial_fit(X_up, y_up, sample_weight=w_up)

    return np.array(scores), updates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--frac", type=float, default=0.25)
    ap.add_argument("--window", type=int, default=5000)
    ap.add_argument("--delays", type=int, nargs="+", default=[0, 1, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()

    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    data = load(a.data, a.frac, seed=0)
    feats = [c for c in data.columns if c not in ("label", "day", "order")]
    tr = data[data["day"].isin(TRAIN_DAYS)]
    te = data[data["day"].isin(TEST_DAYS)]
    X_tr, y_tr = tr[feats].values, (tr["label"] != "BENIGN").astype(int).values
    X_te, y_te = te[feats].values, (te["label"] != "BENIGN").astype(int).values

    rows, curves = [], {}
    strategies = ["static", "always-update", "decoupled", "coupled", "coupled-est"]
    for seed in a.seeds:
        base = make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                           max_iter=60, random_state=seed))
        base.fit(X_tr, y_tr)
        H_tr, H_te = hidden_features(base, X_tr), hidden_features(base, X_te)
        for d in a.delays:
            for s in strategies:
                sc, ups = run_stream(H_tr, y_tr, H_te, y_te, s, a.window, d, seed)
                rows.append(dict(seed=seed, delay=d, strategy=s, mean_window_f1=float(sc.mean()),
                                 updates=ups))
                curves.setdefault((d, s), []).append(sc)
                print(f"seed {seed} delay {d} {s:<14} mean window F1 {sc.mean():.3f} updates {ups}")

    os.makedirs(a.out, exist_ok=True)
    res = pd.DataFrame(rows)
    summ = (res.groupby(["delay", "strategy"])
            .agg(f1_mean=("mean_window_f1", "mean"), f1_std=("mean_window_f1", "std"),
                 updates=("updates", "mean")).round(4).reset_index())
    summ.to_csv(os.path.join(a.out, "prelim_summary.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(a.delays), figsize=(5 * len(a.delays), 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, a.delays):
        for s in strategies:
            m = np.mean(np.vstack(curves[(d, s)]), axis=0)
            ax.plot(m, label=s)
        ax.set_title(f"Label delay = {d} window(s)")
        ax.set_xlabel(f"Window ({a.window} flows each), Thu-Fri")
    axes[0].set_ylabel("Attack F1 per window")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "prelim_curves.png"), dpi=200)

    lines = ["PRELIMINARY (exploratory) results, mean window F1 over seeds:", summ.to_string(index=False), ""]
    for d in a.delays:
        t = summ[summ.delay == d].set_index("strategy")
        c, ce, dc, st, al = (t.loc[k, "f1_mean"] for k in
                             ["coupled", "coupled-est", "decoupled", "static", "always-update"])
        lines.append(f"delay {d}: static {st:.3f} | always-update {al:.3f} | decoupled {dc:.3f} | "
                     f"coupled {c:.3f} | coupled-est {ce:.3f} (coupled-est - decoupled = {ce - dc:+.3f}; "
                     f"updates: coupled-est {t.loc['coupled-est', 'updates']:.1f}, "
                     f"decoupled {t.loc['decoupled', 'updates']:.1f}, always {t.loc['always-update', 'updates']:.1f})")
    lines.append("")
    lines.append("Exploratory result: compare the coupled rule with both the decoupled baseline and always-update.")
    open(os.path.join(a.out, "prelim_sentences.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
