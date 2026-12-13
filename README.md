# Does a network intrusion detector stay accurate on later traffic?

A small pilot on the improved CIC-IDS2017 dataset. Detectors are usually tested on a random split, so the test flows look like the training flows. A deployed one is trained on the past and has to handle what comes next. This measures the gap.

## Setup

| | |
|---|---|
| Data | Improved CIC-IDS2017 (Liu, Engelen, Lynar, Essam, Joosen, IEEE CNS 2022), which corrects documented labelling and flow-construction errors in the original release |
| Random split | All five days shuffled, 70% train / 30% test, stratified |
| Time-ordered split | Train on Monday–Wednesday, test on Thursday–Friday |
| Within-day split | The first 70% of each day trains, the last 30% tests |
| Models | Small MLP (64-32 hidden units, standardised inputs) and XGBoost (200 trees) |
| Task | Binary: attack vs benign. "Attempted" flows are treated as benign, following the dataset authors |
| Features | Flow statistics only. Flow IDs, IP addresses, source ports and timestamps are removed so the model cannot memorise hosts or times |
| Repeats | 5 seeds; mean and standard deviation reported |
| Data size | Full data (`--frac 1.0`). A first run on a 25% sample is kept in `results/` |

## Results

| Model | Random split F1 | Time-ordered split F1 | Within-day split F1 |
|---|---|---|---|
| MLP | 0.9997 ± 0.0000 | 0.462 ± 0.010 | 0.9994 ± 0.0001 |
| XGBoost | 0.9999 ± 0.0000 | 0.0008 ± 0.0000 | 0.9998 ± 0.0000 |

![F1 by split](results_full/f1_random_vs_temporal.png)

Within a day, known attack types stay detected. The time-ordered collapse comes from attack types that never appear in training (botnet, port scan, web attacks, infiltration). Per-attack recall, and whether each type appeared in training, is in `results_full/per_attack_recall.csv`. The 25% sample gave the same picture (MLP 0.999 → 0.468, XGBoost 1.000 → 0.000).

## A first test of an update rule

`src/prelim_update_rule.py` freezes an MLP trained on Monday to Wednesday and updates only its last layer as Thursday and Friday stream in. The coupled rule uses one class-mix estimate both to trigger an update and to weight the classes. The estimated-mix version guesses the attack share from the detector's own alerts instead of waiting for labels. Settings were fixed before running. Mean window F1 over seeds, with the number of updates in brackets:

| Label delay | No update | Every window | Decoupled baseline | Coupled rule | Coupled, estimated mix |
|---|---|---|---|---|---|
| 0 windows | 0.235 | 0.769 (181) | 0.762 (12.6) | 0.700 (10) | 0.436 (7.4) |
| 1 window | 0.235 | 0.751 (180) | 0.755 (16.6) | 0.690 (10) | 0.466 (7.4) |
| 3 windows | 0.235 | 0.722 (178) | 0.729 (21.8) | 0.669 (10) | 0.457 (8.2) |

The coupled rule did not beat the decoupled baseline. The estimated-mix version did much worse, because new attack types are not flagged, so the estimate misses them. That blind spot is the open problem.

## Several sites sharing updates (exploratory)

`src/multisite.py` splits flows across five sites, either at random (similar traffic) or by destination host (different traffic). Each site trains a logistic-regression detector, and sites share weights every round. Faulty sites send flipped, scaled weights. Mean F1 of the honest sites over three seeds:

| Site traffic | Faulty sites | Mean | Median | Trimmed mean | Loss-based |
|---|---|---|---|---|---|
| Similar | 0 | 0.948 | 0.948 | 0.948 | 0.948 |
| Similar | 1 | 0.239 | 0.948 | 0.948 | 0.948 |
| Similar | 2 | 0.102 | 0.948 | 0.948 | 0.948 |
| Different | 0 | 0.944 | 0.937 | 0.937 | 0.895 |
| Different | 1 | 0.326 | 0.928 | 0.928 | 0.832 |
| Different | 2 | 0.210 | 0.858 | 0.858 | 0.925 |

Plain averaging collapses with one faulty site. When sites see different traffic, the robust rules lose some accuracy and the best one depends on how many sites are faulty. The loss-based rule is a simple filter in the spirit of Masuda and Shudo (ICCE 2025), not their exact method.

## Limits

- One dataset, one week of lab traffic. Real networks drift over months, so this cannot show gradual drift.
- Every Thursday–Friday attack type is new to the time-ordered model, so that drop is mostly about unseen attacks.
- The update rules are simplified, label delays are simulated, and the multi-site test uses small models, a synthetic site split and one simple attack.

## Run

Open `run_round2.ipynb` in Colab and run the cells in order. Or:

```
pip install xgboost
python src/pilot.py --download --frac 1.0 --out results_full
python src/prelim_update_rule.py --frac 1.0 --out results_full
python src/multisite.py --frac 0.25 --out results_full
```

If the download fails, get `CICIDS2017_improved.zip` from the [DistriNet page](https://intrusion-detection.distrinet-research.be/CNS2022/), unzip it into `data/` and run the same commands without `--download`.

## References

- Liu, Engelen, Lynar, Essam, Joosen. Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018. IEEE CNS, 2022.
- Engelen, Rimmer, Joosen. Troubleshooting an Intrusion Detection Dataset: The CICIDS2017 Case Study. IEEE S&P Workshops, 2021.
- Sharafaldin, Habibi Lashkari, Ghorbani. Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. ICISSP, 2018.
- Masuda, Shudo. Loss Based Byzantine Resilience for Decentralized Learning. IEEE ICCE, 2025.

MIT.
