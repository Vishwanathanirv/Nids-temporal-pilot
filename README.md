# Does a Network Intrusion Detector Stay Accurate on Later Traffic?

A pilot study on the improved CIC-IDS2017 dataset.

## Question

Machine-learning intrusion detectors are usually tested on a **random split**: flows from all days are shuffled, so the test set looks like the training set. A deployed detector never gets that luxury. It is trained on past traffic and must work on future traffic, where new attacks appear and the mix of traffic changes.

This pilot measures the gap: **how much does attack-detection performance fall when the test data comes from later days instead of a random shuffle?**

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

Per-attack recall, including whether each attack type appeared in training, is in `results/per_attack_recall.csv`.

## Preliminary test of the proposed update rule (exploratory)

`src/prelim_update_rule.py` runs a first, simplified test of the rule from my research plan. A small MLP is trained on Monday–Wednesday and frozen; only a cheap final layer is updated while Thursday–Friday flows stream in windows, with true labels arriving 0, 1 or 3 windows late. Four strategies share the same features and update step: no update, update on every window, an error-triggered update with oversampling (decoupled baseline), and the coupled rule, where one class-frequency estimate both triggers the update and sets the class weights.

Simplifications: class-weighted log loss instead of focal loss, random oversampling instead of SMOTE, a two-window error test instead of full ADWIN. Thresholds are fixed in advance, not tuned on the test stream. Results are in `results/prelim_summary.csv` and `results/prelim_curves.png`, and are reported whether or not the coupled rule wins.

Mean window F1 over seeds (number of updates in brackets):

| Label delay | No update | Every window | Decoupled baseline | Coupled rule |
|---|---|---|---|---|
| 0 windows | 0.247 | 0.737 (45) | 0.751 (8.6) | 0.672 (7) |
| 1 window | 0.247 | 0.683 (44) | 0.684 (10.6) | 0.633 (7) |
| 3 windows | 0.247 | 0.606 (42) | 0.593 (11.4) | 0.574 (7) |

**Result:** in this simplified form, the coupled rule did **not** beat the decoupled baseline. It trailed by 0.078 F1 with immediate labels, but the gap shrank to 0.019 with labels three windows late, and it used the fewest updates. The full method adds class-mix estimation from unlabelled traffic, which this test does not have.

## Limits

- **Two effects are mixed.** Thursday and Friday contain attack types that never appear Monday–Wednesday (web attacks, infiltration, botnet, port scan, DDoS). The time-ordered drop therefore combines **new attack types** with **changes in traffic over time**. `per_attack_recall.csv` separates attacks seen and unseen in training.
- **One dataset, one week.** CIC-IDS2017 is lab-generated traffic over five days. Real networks drift over months.
- **Sampling.** Default runs use 25% of large classes for speed. Results should be confirmed with `--frac 1.0`.
- **XGBoost near zero.** On the time-ordered split XGBoost flags almost no Thursday–Friday flows as attacks (recall 0.0002), so its F1 is about 0.0003. Every attack type in the test days is absent from training.

## Next step

My Master's research plan proposes a single update rule that uses one shared class-frequency statistic both to decide **when** to update a detector and **how** to reweight classes, under realistic label delays. This pilot provides the baseline degradation that such a rule must recover.

## How to run (Google Colab)

Easiest: open `run_in_colab.ipynb` in Colab and choose Runtime > Run all. It runs the pilot, writes the real numbers into this README with `src/fill_results.py`, and downloads the results.

Or run the commands yourself:

```
!git clone https://github.com/Vishwanathanirv/nids-temporal-pilot.git
%cd nids-temporal-pilot
!pip -q install xgboost
!python src/pilot.py --download
```

If the download is slow or fails, download `CICIDS2017_improved.zip` manually from the [DistriNet dataset page](https://intrusion-detection.distrinet-research.be/CNS2022/), unzip it into `data/`, and run `!python src/pilot.py`.

Outputs appear in `results/`.

## References

- L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen, "Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018," IEEE CNS, 2022.
- G. Engelen, V. Rimmer, W. Joosen, "Troubleshooting an Intrusion Detection Dataset: The CICIDS2017 Case Study," IEEE Security and Privacy Workshops, 2021.
- I. Sharafaldin, A. Habibi Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," ICISSP, 2018.

## License

MIT
