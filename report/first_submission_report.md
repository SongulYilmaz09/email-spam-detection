# DM-08: Email Spam Detection

## 1. Project objective
The project classifies email messages as spam or non-spam and examines how missing or unreliable feature values affect classification performance.

## 2. Dataset overview
- Source file: `dataset/spambase.data` (UCI Spambase).
- Number of records: **4601**.
- Number of input features: **57**.
- Number of columns including target: **58**.
- Original missing cells detected: **0**.
- Non-spam records: **2788**.
- Spam records: **1813**.
- Target: `spam` (0 = non-spam, 1 = spam).

## 3. Preprocessing
The target column was separated from the input features. The data was split into training and test sets using an 80/20 split, a fixed random seed (42), and stratification. Median imputation is included in each model pipeline so missing feature values can be handled without calculating imputation values from the test set. Logistic Regression also uses feature standardization.

## 4. Baseline models and initial results
Two baseline classifiers were trained: Logistic Regression and Random Forest. The table below contains results calculated from the held-out test set.

              model  accuracy  precision  recall     f1  roc_auc
Logistic Regression    0.9294     0.9209  0.8981 0.9093   0.9702
      Random Forest    0.9446     0.9309  0.9284 0.9297   0.9838

Best baseline by F1 in this run: **Random Forest** (F1 = **0.9297**).

## 5. Missing and unreliable feature experiments
For the initial robustness experiments, models were trained on the original training data. Randomly selected cells in the held-out test set were then masked at 10%, 30%, and 50%, or perturbed with Gaussian noise at the same levels. The missing-value pipelines use median imputation learned from training data. These are controlled simulations of feature degradation, not claims about naturally occurring missingness.

              model              experiment level  accuracy  precision  recall     f1  roc_auc
Logistic Regression                Baseline    0%    0.9294     0.9209  0.8981 0.9093   0.9702
      Random Forest                Baseline    0%    0.9446     0.9309  0.9284 0.9297   0.9838
Logistic Regression   Random missing values   10%    0.9197     0.9263  0.8650 0.8946   0.9638
      Random Forest   Random missing values   10%    0.9435     0.9356  0.9201 0.9278   0.9830
Logistic Regression   Random missing values   30%    0.8838     0.9076  0.7851 0.8419   0.9506
      Random Forest   Random missing values   30%    0.9229     0.9345  0.8650 0.8984   0.9657
Logistic Regression   Random missing values   50%    0.8339     0.8860  0.6639 0.7591   0.9273
      Random Forest   Random missing values   50%    0.8762     0.9082  0.7631 0.8293   0.9357
Logistic Regression Noisy/unreliable values   10%    0.8708     0.8408  0.8292 0.8350   0.9331
      Random Forest Noisy/unreliable values   10%    0.9262     0.9226  0.8871 0.9045   0.9755
Logistic Regression Noisy/unreliable values   30%    0.7904     0.7249  0.7548 0.7395   0.8813
      Random Forest Noisy/unreliable values   30%    0.8686     0.8689  0.7851 0.8249   0.9375
Logistic Regression Noisy/unreliable values   50%    0.7633     0.6854  0.7383 0.7109   0.8297
      Random Forest Noisy/unreliable values   50%    0.8013     0.8571  0.5950 0.7024   0.8911

## 6. Figures and output files
- `results/figures/class_distribution.png`
- `results/figures/missing_values.png`
- `results/figures/logistic_regression_confusion_matrix.png`
- `results/figures/random_forest_confusion_matrix.png`
- `results/figures/top_feature_importance.png`
- `results/tables/dataset_feature_summary.csv`
- `results/tables/class_distribution.csv`
- `results/tables/model_experiment_results.csv`
- `results/tables/random_forest_feature_importance.csv`

## 7. Limitations and next steps
These are initial results from one stratified hold-out split. The feature degradation experiments affect the test set only and use random cell-level corruption. Further work should compare repeated or cross-validated splits, examine selected features individually, and evaluate additional models and corruption strategies.

## 8. Dataset attribution
Dataset: Spambase, UCI Machine Learning Repository. Hopkins, M., Reeber, E., Forman, G., and others (1999). DOI: 10.24432/C53G6X. Dataset license: CC BY 4.0. https://archive.ics.uci.edu/dataset/94
