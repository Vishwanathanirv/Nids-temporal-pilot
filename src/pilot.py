"""
Pilot study: does a network intrusion detector that looks strong on a random
split stay strong when tested on LATER traffic?

Data : improved CIC-IDS2017 (Liu, Engelen et al., IEEE CNS 2022, KU Leuven DistriNet)
Test : random 70/30 split  vs  time-ordered split (train Mon-Wed, test Thu-Fri)
       vs  within-day time-ordered split (first 70% of each day trains, last 30% tests)
       F1 is also reported on test flows whose attack type was seen in training
       ("f1_seen"), to separate new attack types from change over time.
Models: small MLP and XGBoost, 5 seeds each
Output: results/summary.csv, results/per_attack_recall.csv, results/f1_random_vs_temporal.png

Run in Google Colab:
    !pip -q install xgboost
    !python src/pilot.py --download
"""
import argparse
import glob
import io
import os
import re
import urllib.request
import zipfile

import numpy as np
import pandas as pd

DATA_URL = "https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip"
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
TRAIN_DAYS = ["monday", "tuesday", "wednesday"]
TEST_DAYS = ["thursday", "friday"]

# Columns that identify a flow rather than describe its behaviour.
# Keeping them would let the model "cheat" (memorise hosts or times).
ID_COLUMNS = {
    "id", "flow id", "src ip", "source ip", "dst ip", "destination ip",
    "src port", "source port", "timestamp", "attempted category",
}


def download(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    if glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True):
        print("Data already present, skipping download.")
        return
    print("Downloading improved CIC-IDS2017 (~340 MB)...")
    raw = urllib.request.urlopen(DATA_URL).read()
    zipfile.ZipFile(io.BytesIO(raw)).extractall(data_dir)
    print("Done.")


def day_of(path):
    name = os.path.basename(path).lower()
    for d in DAYS:
        if d in name:
            return d
    return None


def load(data_dir, frac, seed, keep_dst=False):
    frames = []
    offset = 0
    for path in sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)):
        day = day_of(path)
        if day is None:
            continue
        df = pd.read_csv(path, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        label_col = next(c for c in df.columns if c.lower() == "label")
        labels = df[label_col].astype(str).str.strip()
        # Dataset authors' instruction: "X - Attempted" flows carry no malicious
        # payload, so they are treated as benign.
        labels = labels.where(~labels.str.contains("Attempted", case=False), "BENIGN")
        dst_col = next((c for c in df.columns if c.lower() in ("dst ip", "destination ip")), None)
        dst = df[dst_col].astype(str).values if (keep_dst and dst_col) else None
        df = df.drop(columns=[c for c in df.columns if c.lower() in ID_COLUMNS or c == label_col])
        df = df.apply(pd.to_numeric, errors="coerce").astype("float32")
        df["label"] = labels.values
        if keep_dst:
            df["dst"] = dst if dst is not None else "unknown"
        df["day"] = day
        df["order"] = np.arange(offset, offset + len(df))
        offset += len(df)
        # Sample to keep runs fast, but keep every row of rare attack classes.
        if frac < 1.0:
            parts = []
            for lab, g in df.groupby("label"):
                n = len(g) if len(g) < 2000 else max(2000, int(len(g) * frac))
                parts.append(g.sample(n=min(n, len(g)), random_state=seed))
            df = pd.concat(parts)
        frames.append(df)
        print(f"{day:<10} {path}: {len(df):>9,} rows")
    if not frames:
        raise SystemExit("No CSV files found. Run with --download or put the CSVs in --data.")
    data = pd.concat(frames, ignore_index=True)
    day_rank = {d: i for i, d in enumerate(DAYS)}
    data = (data.assign(_d=data["day"].map(day_rank))
                .sort_values(["_d", "order"]).drop(columns="_d").reset_index(drop=True))
    feats = [c for c in data.columns if c not in ("label", "day", "order", "dst")]
    data[feats] = data[feats].replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=feats)
    # Drop features that never change: they carry no information.
    const = [c for c in feats if data[c].nunique() <= 1]
    data = data.drop(columns=const)
    return data


def make_models(seed):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    return {
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                          max_iter=60, random_state=seed),
        ),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                 tree_method="hist", n_jobs=-1, random_state=seed,
                                 eval_metric="logloss"),
    }


def run(data, seeds, splits=("random", "time-ordered", "within-day")):
    from sklearn.metrics import f1_score, precision_score, recall_score
    from sklearn.model_selection import train_test_split

    feats = [c for c in data.columns if c not in ("label", "day", "order")]
    X = data[feats].values
    y = (data["label"] != "BENIGN").astype(int).values
    lab = data["label"].values
    day = data["day"].values

    rows, recall_rows = [], []
    for seed in seeds:
        idx = np.arange(len(data))
        r_tr, r_te = train_test_split(idx, test_size=0.3, stratify=y, random_state=seed)
        t_tr = idx[np.isin(day, TRAIN_DAYS)]
        t_te = idx[np.isin(day, TEST_DAYS)]
        # Within-day split: data is sorted by day and original row order,
        # so the first 70% of each day's rows come first in time.
        w_tr, w_te = [], []
        for d in DAYS:
            di = idx[day == d]
            cut = int(len(di) * 0.7)
            w_tr.append(di[:cut]); w_te.append(di[cut:])
        w_tr, w_te = np.concatenate(w_tr), np.concatenate(w_te)
        all_splits = {"random": (r_tr, r_te), "time-ordered": (t_tr, t_te),
                      "within-day": (w_tr, w_te)}
        for split in splits:
            tr, te = all_splits[split]
            seen = set(lab[tr])
            keep = np.isin(lab[te], list(seen))  # benign + attack types seen in training
            for name, model in make_models(seed).items():
                model.fit(X[tr], y[tr])
                pred = model.predict(X[te])
                f1_seen = (f1_score(y[te][keep], pred[keep])
                           if y[te][keep].sum() > 0 else float("nan"))
                rows.append(dict(seed=seed, split=split, model=name,
                                 f1=f1_score(y[te], pred),
                                 precision=precision_score(y[te], pred, zero_division=0),
                                 recall=recall_score(y[te], pred),
                                 f1_seen=f1_seen,
                                 n_train=len(tr), n_test=len(te)))
                for attack in sorted(set(lab[te]) - {"BENIGN"}):
                    m = lab[te] == attack
                    recall_rows.append(dict(seed=seed, split=split, model=name, attack=attack,
                                            seen_in_training=attack in set(lab[tr]),
                                            n_test=int(m.sum()),
                                            recall=float(pred[m].mean())))
                print(f"seed {seed} | {split:<12} | {name:<7} | F1 {rows[-1]['f1']:.4f}"
                      f" | F1 on seen attack types {rows[-1]['f1_seen']:.4f}")
    return pd.DataFrame(rows), pd.DataFrame(recall_rows)


def report(res, rec, out):
    os.makedirs(out, exist_ok=True)
    res.to_csv(os.path.join(out, "all_runs.csv"), index=False)
    summary = (res.groupby(["model", "split"])[["f1", "precision", "recall", "f1_seen"]]
               .agg(["mean", "std"]).round(4))
    summary.to_csv(os.path.join(out, "summary.csv"))
    per = (rec.groupby(["model", "split", "attack", "seen_in_training"])
           .agg(n_test=("n_test", "first"), recall_mean=("recall", "mean"),
                recall_std=("recall", "std")).round(4).reset_index())
    per.to_csv(os.path.join(out, "per_attack_recall.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = res.groupby(["model", "split"])["f1"].agg(["mean", "std"]).reset_index()
    models = list(g["model"].unique())
    fig, ax = plt.subplots(figsize=(6, 4))
    splits = [sp for sp in ["random", "time-ordered", "within-day"] if sp in set(g["split"])]
    w = 0.8 / len(splits)
    for i, split in enumerate(splits):
        s = g[g["split"] == split].set_index("model").loc[models]
        ax.bar(np.arange(len(models)) + (i - (len(splits) - 1) / 2) * w, s["mean"], w,
               yerr=s["std"], capsize=4, label=split)
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(models)
    ax.set_ylabel(f"Attack-detection F1 (mean of {res['seed'].nunique()} seeds)")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Test split")
    ax.set_title("Improved CIC-IDS2017: random vs time-ordered testing")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "f1_random_vs_temporal.png"), dpi=200)

    print("\n=== Summary (mean, std over seeds) ===")
    print(summary)
    print("\n=== Headline ===")
    for m in models:
        parts = []
        for sp in splits:
            q = res[(res.model == m) & (res.split == sp)]
            parts.append(f"{sp} F1 {q['f1'].mean():.3f} (seen types {q['f1_seen'].mean():.3f})")
        print(f"{m}: " + " | ".join(parts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--frac", type=float, default=0.25,
                    help="fraction of each large class to keep (1.0 = all data)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--splits", nargs="+", default=["random", "time-ordered", "within-day"])
    a = ap.parse_args()
    if a.download:
        download(a.data)
    data = load(a.data, a.frac, seed=0)
    print(f"\nTotal rows: {len(data):,}")
    print(data.groupby(["day", "label"]).size().to_string())
    res, rec = run(data, a.seeds, a.splits)
    report(res, rec, a.out)
