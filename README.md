# Does a network intrusion detector stay accurate on later traffic?

A small pilot on the improved CIC-IDS2017 dataset. Detectors are usually tested on a random split, so the test flows look like the training flows. A deployed one is trained on the past and has to handle what comes next. This measures the gap.

## Setup

| | |
|---|---|
| Data | Improved CIC-IDS2017 (Liu, Engelen, Lynar, Essam, Joosen, IEEE CNS 2022), which corrects documented labelling and flow-construction errors in the original release |
| Random split | All five days shuffled, 70% train / 30% test, stratified |
| Time-ordered split | Train on Monday–Wednesday, test on Thursday–Friday |
| Models | Small MLP (64-32 hidden units, standardised inputs) and XGBoost (200 trees) |
| Task | Binary: attack vs benign. "Attempted" flows are treated as benign, following the dataset authors |
| Features | Flow statistics only. Flow IDs, IP addresses, source ports and timestamps are removed so the model cannot memorise hosts or times |
| Repeats | 5 seeds; mean and standard deviation reported |
| Sampling | 25% of each large class per day, all rows of classes under 2,000 flows (set `--frac 1.0` for the full data) |

## Results

| Model | Random split F1 | Time-ordered split F1 |
|---|---|---|
| MLP | 0.999 ± 0.000 | 0.468 ± 0.009 |
| XGBoost | 1.000 ± 0.000 | 0.000 ± 0.000 |

![F1 random vs time-ordered](results/f1_random_vs_temporal.png)

Per-attack recall, and whether each attack type appeared in training, is in `results/per_attack_recall.csv`.

## A first test of an update rule

`src/prelim_update_rule.py` freezes an MLP trained on Monday to Wednesday and updates only its last layer as Thursday and Friday stream in. Mean window F1 over seeds, with the number of updates in brackets:

| Label delay | No update | Every window | Decoupled baseline | Coupled rule |
|---|---|---|---|---|
| 0 windows | 0.247 | 0.737 (45) | 0.751 (8.6) | 0.672 (7) |
| 1 window | 0.247 | 0.683 (44) | 0.684 (10.6) | 0.633 (7) |
| 3 windows | 0.247 | 0.606 (42) | 0.593 (11.4) | 0.574 (7) |

In this simplified form the coupled rule did not beat the decoupled baseline. It trailed by 0.078 F1 with immediate labels, and the gap shrank to 0.019 with labels three windows late, using the fewest updates.

## Limits

- Two effects are mixed. Thursday and Friday hold attack types that never appear Monday to Wednesday, so the drop combines new attack types with drift.
- One dataset, one week of lab traffic. Real networks drift over months.
- Default runs sample 25% of large classes. Confirm with `--frac 1.0`.
- On the time-ordered split XGBoost flags almost nothing (recall 0.0002), because every attack type in the test days is new to it.

## Run

Open `run_in_colab.ipynb` in Colab and choose Runtime, Run all. Or:

```
pip install xgboost
python src/pilot.py --download
```

If the download fails, get `CICIDS2017_improved.zip` from the [DistriNet page](https://intrusion-detection.distrinet-research.be/CNS2022/), unzip it into `data/` and run `python src/pilot.py`. Outputs land in `results/`.

## References

- Liu, Engelen, Lynar, Essam, Joosen. Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018. IEEE CNS, 2022.
- Engelen, Rimmer, Joosen. Troubleshooting an Intrusion Detection Dataset: The CICIDS2017 Case Study. IEEE S&P Workshops, 2021.
- Sharafaldin, Habibi Lashkari, Ghorbani. Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. ICISSP, 2018.

MIT.
