# Data sources and attribution

The code is covered by the [MIT License](LICENSE). The dataset files have their own terms. The UCI records below were checked on 11 November 2026.

| Input | Attribution and source | Public score input |
|---|---|---|
| Room | Singh, A. and Chaudhari, S. (2018). [Room Occupancy Estimation](https://doi.org/10.24432/C5P605). UCI Machine Learning Repository. | `data/scores/room_scores.npz` |
| Occupancy | Candanedo, L. (2016). [Occupancy Detection](https://doi.org/10.24432/C5X01N). UCI Machine Learning Repository. | `data/scores/occupancy_scores.npz` |
| HAR | Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L. and Parra, X. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository. | Record-level materials excluded. |
| Banknote | Lohweg, V. (2012). [Banknote Authentication](https://doi.org/10.24432/C55P57). UCI Machine Learning Repository. | `data/scores/banknote_scores.npz` |
| Gas | Vergara, A. (2012). [Gas Sensor Array Drift Dataset](https://doi.org/10.24432/C5RP6W). UCI Machine Learning Repository. | Record-level materials excluded. |

The three included score inputs (Room, Occupancy and Banknote) are adaptations distributed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Retain this attribution and license link when sharing them. The original dataset creators do not endorse this software or the derived experiments.

## What was transformed

Each file contains protected-view and uncertain-view integer utilities. A standardized logistic regression is fitted to the fixed training split for each view. For class probability `p` and `K` classes, the utility is `round(2000 * (p - 1/K))`, using NumPy's rounding to the nearest even integer at a tie. The files also contain the test labels, continuity or subject identifiers, and full-feature logistic-regression and random-forest predictions used for diagnostics.

The six arrays are `protected`, `uncertain`, `y`, `segment`, `full_lr`, and `full_rf`. The first two have shape `(test_records, classes)`. The remaining arrays have one entry per test record. No test label is used to fit the predictors. Optimizing these utilities is a specified decision problem. A certificate covers utility under the specified failures.

| Input | Training / validation / test records | Fixed split and uncertain view |
|---|---|---|
| Room | 1,462 / 2,779 / 997 | Dates 2017-12-22 / 2017-12-23 / 2018-01-10. S1 temperature, light and sound. Other dates are excluded. |
| Occupancy | 8,143 / 2,665 / 9,752 | `datatraining.txt` / `datatest.txt` / `datatest2.txt`. Light. |
| HAR | 5,930 / 1,422 / 2,947 | Official test subjects. Training subjects whose ID is divisible by five form validation. Gyroscope features. |
| Banknote | 823 / 274 / 275 | Stratified 60/20/20 split, seed 20261105. Kurtosis and entropy. |
| Gas | 3,633 / 2,300 / 7,977 | Batches 1–5 / batch 6 / batches 7–10. First eight features. |

For Room and Occupancy, a time gap above 90 seconds starts a segment. HAR segments are subject IDs. Gas segments are batch IDs. Banknote has one segment and carries no temporal interpretation. Group boundaries and local policy constraints are subsequent optimization-model choices.

The [score manifest](data/score_manifest.json) records the source URLs, checksums, array storage orders, feature views, split rules and predictor diagnostics. The Banknote split indices are in `data/splits/`. [Preprocessing validation](data/preprocessing_validation.json) records the comparison between refitted and frozen inputs. Its checksums identify the files used in that run. See [distribution scope](data/distribution_scope.json) for the included models.

## Public and local distribution

The public package contains 221 frozen configurations from Room, Occupancy,
Banknote and synthetic models. Its aggregate results still describe the complete
329-configuration study. Source links, model-construction parameters, reference
objectives and hashes for the complete study remain in
`experiments/protocol_full.json`. That file contains no record-level coefficients.

The [HAR UCI record](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
lists CC BY 4.0. The official archive's `UCI HAR Dataset.names` and the nested
`UCI HAR Dataset/README.txt` both state "Any commercial use is prohibited."
The public package therefore excludes HAR raw data, per-record scores, split
indices, all 72 HAR-derived frozen models and original-variable decisions.
It retains attribution, hashes, reconstruction code and aggregate results.
This distribution choice does not decide which upstream statement prevails.

The original HAR archive requests acknowledgment of the following publication.

D. Anguita, A. Ghio, L. Oneto, X. Parra and J. L. Reyes-Ortiz,
"A Public Domain Dataset for Human Activity Recognition Using Smartphones,"
European Symposium on Artificial Neural Networks, Computational Intelligence
and Machine Learning (ESANN), 2013. The raw archive fingerprint is retained in
`data/score_manifest.json` so the source of these terms can be checked.

## Gas distribution and reconstruction

The [Gas UCI record](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) has a CC BY 4.0 license field. Its dataset description also restricts use to research and excludes commercial use. The public PCES package therefore omits record-level Gas raw data, score files, frozen optimization models and returned decisions. It retains source attribution, fingerprints, preparation code and aggregate results. This packaging choice does not resolve the conflicting upstream statements or grant additional data rights.

The Gas score hashes use a Windows refit. Its six expected array hashes and the accompanying predictor diagnostics are recorded in [the shared manifest](data/score_manifest.json). Local training recovers the matching scores on the tested Windows setup.

The [rebuild procedure](REPRODUCING.md#rebuild-score-inputs-from-uci) checks all six array hashes before accepting a refit. Floating-point fitting can vary across platforms. Keep HAR and Gas records, scores and decisions local.

## External software

Native comparisons use separately installed [PySCIPOpt / SCIP](https://github.com/scipopt/PySCIPOpt), [HiGHS](https://github.com/ERGO-Code/HiGHS), and [OR-Tools CP-SAT](https://github.com/google/or-tools). Their own licenses apply. The score pipeline uses NumPy, SciPy, pandas and scikit-learn. These packages are not bundled as part of the PCES implementation.
