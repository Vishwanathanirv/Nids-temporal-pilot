# Random Splits Overstate Intrusion Detection Performance: A Pilot Study on Improved CIC-IDS2017

Vishwanathan R, Independent Researcher (ORCID 0009-0005-6436-9098)

Pilot report, December 2026.

## Abstract
Machine-learning network intrusion detection systems (NIDS) are commonly evaluated on random train/test splits, where test flows come from the same period as training flows. Deployed detectors instead face later traffic. Using the improved CIC-IDS2017 dataset, I compare a random 70/30 split with a time-ordered split (train Monday–Wednesday, test Thursday–Friday) for an MLP and XGBoost over five seeds. Attack-detection F1 falls from 0.999 to 0.468 for the MLP and from 1.000 to 0.000 for XGBoost. Per-attack recall shows that most of the loss comes from attack types absent from training. The result motivates adaptation methods that update a detector as traffic changes, under realistic label delays.

## 1. Introduction
Benchmarks such as CIC-IDS2017 have made near-perfect detection scores common. Most of these scores come from random splits, which mix flows from every day into both training and test sets. This hides two problems a deployed detector faces: new attack types appear, and the mix of traffic shifts over time.

This pilot asks one question: on a corrected benchmark, how much does performance fall when the detector is trained on earlier days and tested on later ones?

## 2. Data
I use the improved CIC-IDS2017 released by Liu, Engelen, Lynar, Essam and Joosen (IEEE CNS 2022), which regenerates flows from the original packet captures and corrects documented labelling and flow-construction errors in the original release (Engelen et al., 2021).

| Day | Attacks present |
|---|---|
| Monday | none (benign only) |
| Tuesday | FTP and SSH brute force |
| Wednesday | DoS variants, Heartbleed |
| Thursday | Web attacks, infiltration |
| Friday | Botnet, port scan, DDoS |

Flows labelled "X - Attempted" contain no malicious payload; following the dataset authors, they are treated as benign. Flow IDs, IP addresses, source ports and timestamps are removed so that a model cannot memorise hosts or times. Constant features are dropped. For speed, 25% of each large class per day is sampled; classes under 2,000 flows are kept in full. Total flows after cleaning: 530,370.

Check the attack list per day against the per-class counts the script prints before publishing.

## 3. Method
- **Random split:** all flows shuffled, 70% train, 30% test, stratified by class.
- **Time-ordered split:** Monday–Wednesday train, Thursday–Friday test.
- **Models:** an MLP (two hidden layers of 64 and 32 units, standardised inputs, early stopping) and XGBoost (200 trees, depth 6).
- **Task:** binary, attack vs benign.
- **Metrics:** F1, precision and recall for the attack class; recall per attack type, marked as seen or unseen in training.
- **Repeats:** five seeds; mean and standard deviation reported.

## 4. Results

| Model | Split | F1 | Precision | Recall |
|---|---|---|---|---|
| MLP | Random | 0.999 ± 0.000 | 1.000 ± 0.000 | 0.999 ± 0.000 |
| MLP | Time-ordered | 0.468 ± 0.009 | 1.000 ± 0.000 | 0.305 ± 0.008 |
| XGBoost | Random | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| XGBoost | Time-ordered | 0.000 ± 0.000 | 0.824 ± 0.000 | 0.000 ± 0.000 |

Figure 1: results/f1_random_vs_temporal.png

Under random splits, both models reach near-perfect F1 (0.999 and 1.000), consistent with published results. Under time-ordered testing, F1 falls to 0.468 for the MLP and to about 0.000 for XGBoost (0.0003). The drop comes from recall, not precision: every Thursday–Friday attack type is absent from Monday–Wednesday training. The MLP still detects DDoS (recall 0.997), which resembles the DoS attacks it saw on Wednesday, but misses port scans (0.033), botnet (0.000) and web attacks (0.000–0.061). XGBoost labels almost every test flow as benign (recall 0.0002). Precision stays high (1.000 and 0.824), so the failure is missed attacks, not false alarms.

## 5. Limitations
- **Two effects are mixed.** Thursday and Friday contain attack types absent from training, so the drop combines new attacks with changes in traffic over time. A sliding-window design over attacks present in both periods would separate them.
- **One lab-generated week.** Real networks drift over months; CSE-CIC-IDS2018 would be a second test.
- **Sampling.** Results use 25% of large classes; a full-data run should confirm them.
- **Adaptation tested only in simplified form.** A first test of the proposed update rule is in the README; it did not beat the decoupled baseline (F1 0.672 vs 0.751 with immediate labels), though the gap narrowed to 0.019 with labels three windows late.

## 6. Next Step
My proposed Master's research tests a coupled drift-and-imbalance update rule: one class-frequency statistic, computed over recently confirmed flows, both triggers an update and sets class weights, with only the final layer retrained. Because confirmed labels arrive late in practice, the rule is evaluated across label delays. This pilot supplies the baseline degradation that such a rule must recover.

## References
1. L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen, "Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018," IEEE CNS, 2022.
2. G. Engelen, V. Rimmer, W. Joosen, "Troubleshooting an Intrusion Detection Dataset: The CICIDS2017 Case Study," IEEE Security and Privacy Workshops, 2021.
3. I. Sharafaldin, A. Habibi Lashkari, A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," ICISSP, 2018.
4. A. Bifet, R. Gavaldà, "Learning from Time-Changing Data with Adaptive Windowing," SIAM SDM, 2007.
