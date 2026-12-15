# DM-08: Email Spam Detection

## 1. Project objective
This project classifies email messages as spam or non-spam and investigates how missing and unreliable feature values affect classification performance.

## 2. Dataset overview
- Dataset: UCI Spambase.
- Number of records: **4601**.
- Number of input features: **57**.
- Number of columns including target: **58**.
- Original missing cells detected: **0**.
- Non-spam records: **2788**.
- Spam records: **1813**.
- Duplicate records after first occurrences: **391**.
- Target: `spam` (0 = non-spam, 1 = spam).

## 3. Methodology
The dataset was split into training and test sets using an 80/20 stratified split and random state 42. Logistic Regression uses median imputation and feature standardization. Random Forest uses median imputation and 250 trees. Imputation is fitted within each training pipeline.

The missing-value and unreliable-value experiments modify randomly selected feature cells in the test set only. Missing cells are handled by the fitted median imputer. Unreliable values are perturbed using Gaussian noise with mean zero and feature-specific standard deviations estimated from the training data. The percentages indicate the share of feature cells affected, not the magnitude of the noise.

## 4. Baseline results
| model | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.9294 | 0.9209 | 0.8981 | 0.9093 | 0.9702 |
| Random Forest | 0.9446 | 0.9309 | 0.9284 | 0.9297 | 0.9838 |

Best baseline by F1 in this run: **Random Forest** (F1 = **0.9297**).

## 5. Experimental results
| model | experiment | level | accuracy | precision | recall | f1 | roc_auc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | Baseline | 0% | 0.9294 | 0.9209 | 0.8981 | 0.9093 | 0.9702 |
| Random Forest | Baseline | 0% | 0.9446 | 0.9309 | 0.9284 | 0.9297 | 0.9838 |
| Logistic Regression | Random missing values | 10% | 0.9197 | 0.9263 | 0.8650 | 0.8946 | 0.9638 |
| Random Forest | Random missing values | 10% | 0.9435 | 0.9356 | 0.9201 | 0.9278 | 0.9830 |
| Logistic Regression | Random missing values | 30% | 0.8838 | 0.9076 | 0.7851 | 0.8419 | 0.9506 |
| Random Forest | Random missing values | 30% | 0.9229 | 0.9345 | 0.8650 | 0.8984 | 0.9657 |
| Logistic Regression | Random missing values | 50% | 0.8339 | 0.8860 | 0.6639 | 0.7591 | 0.9273 |
| Random Forest | Random missing values | 50% | 0.8762 | 0.9082 | 0.7631 | 0.8293 | 0.9357 |
| Logistic Regression | Noisy/unreliable values | 10% | 0.8708 | 0.8408 | 0.8292 | 0.8350 | 0.9331 |
| Random Forest | Noisy/unreliable values | 10% | 0.9262 | 0.9226 | 0.8871 | 0.9045 | 0.9755 |
| Logistic Regression | Noisy/unreliable values | 30% | 0.7904 | 0.7249 | 0.7548 | 0.7395 | 0.8813 |
| Random Forest | Noisy/unreliable values | 30% | 0.8686 | 0.8689 | 0.7851 | 0.8249 | 0.9375 |
| Logistic Regression | Noisy/unreliable values | 50% | 0.7633 | 0.6854 | 0.7383 | 0.7109 | 0.8297 |
| Random Forest | Noisy/unreliable values | 50% | 0.8013 | 0.8571 | 0.5950 | 0.7024 | 0.8912 |

## 6. Interpretation and limitations
Performance generally decreases as the proportion of missing or unreliable feature cells increases. The two models do not behave identically across all metrics and corruption levels; therefore, model comparisons should consider more than accuracy alone.

The experiments use one stratified hold-out split and synthetic cell-level corruption. The dataset contains duplicate records, which were retained. Because a random split can place duplicate records in both partitions, the reported hold-out performance may be optimistic. Repeated or group-aware evaluation would be useful future work.

## 7. Generated outputs
- `results/tables/model_experiment_results.csv`
- `results/predictions/experiment_predictions.csv`
- `results/tables/data_split_indices.csv`
- `results/tables/duplicate_record_analysis.csv`
- `results/config/experiment_config.json`
- `results/config/environment.json`
- `results/logs/run_log.txt`
- `results/figures/`

## 8. Dataset attribution
Spambase, UCI Machine Learning Repository. Hopkins, M., Reeber, E., Forman, G., and others (1999). DOI: 10.24432/C53G6X. Dataset source: https://archive.ics.uci.edu/dataset/94
