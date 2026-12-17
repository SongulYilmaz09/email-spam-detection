# DM-08: Email Spam Detection

## 1. Project Objective

The objective of this project is to develop machine learning models that classify email messages as spam or non-spam. In addition, the project investigates how missing and unreliable feature values affect classification performance.

## 2. Dataset Overview

The project uses the Spambase dataset from the UCI Machine Learning Repository.

| Dataset property         | Value |
| ------------------------ | ----: |
| Number of records        | 4,601 |
| Number of input features |    57 |
| Total number of columns  |    58 |
| Original missing cells   |     0 |
| Non-spam records         | 2,788 |
| Spam records             | 1,813 |

The target variable is `spam`, where 0 represents non-spam emails and 1 represents spam emails.

The dataset contains word-frequency features, character-frequency features, and capital-letter run-length statistics.

## 3. Data Preprocessing

The target variable was separated from the input features before model training.

The dataset was divided into training and test sets using an 80/20 split. Stratified sampling was applied to preserve the original class distribution. A fixed random seed of 42 was used to support reproducibility.

Median imputation was included in the model pipelines to handle missing feature values. Imputation values were learned from the training data to prevent information leakage from the test set.

Logistic Regression also uses feature standardization, while Random Forest uses a separate preprocessing pipeline.

## 4. Baseline Models and Initial Results

Two baseline classification algorithms were implemented:

- Logistic Regression
- Random Forest

Both models were evaluated using the held-out test set.

| Model               | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| ------------------- | -------: | --------: | -----: | -------: | ------: |
| Logistic Regression |   0.9294 |    0.9209 | 0.8981 |   0.9093 |  0.9702 |
| Random Forest       |   0.9446 |    0.9309 | 0.9284 |   0.9297 |  0.9838 |

Random Forest achieved the best baseline performance, with an accuracy of 94.46% and an F1-score of 0.9297.

These results indicate that both models can distinguish spam and non-spam emails effectively, with Random Forest performing better in this initial experiment.

## 5. Missing and Unreliable Feature Experiments

Additional experiments were conducted to investigate model robustness when input feature values are degraded.

The models were trained using the original training data. Data corruption was applied only to the held-out test set.

### 5.1 Missing Feature Values

Randomly selected cells in the test set were replaced with missing values at three levels: 10%, 30%, and 50%.

The median imputation strategy learned from the training data was used to handle these missing values during prediction.

### 5.2 Unreliable Feature Values

To simulate unreliable feature measurements, Gaussian noise was added to randomly selected test-set cells.

The affected cell proportions were 10%, 30%, and 50%. Noise was generated using a mean of zero and a feature-specific standard deviation calculated from the training data.

These experiments represent controlled simulations of feature degradation rather than naturally occurring missing or unreliable data.

### 5.3 Experimental Results

The following table presents the performance of both models under baseline, missing-value, and noisy-feature conditions.

| Model               | Experiment              | Level | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| ------------------- | ----------------------- | ----: | -------: | --------: | -----: | -------: | ------: |
| Logistic Regression | Baseline                |    0% |   0.9294 |    0.9209 | 0.8981 |   0.9093 |  0.9702 |
| Random Forest       | Baseline                |    0% |   0.9446 |    0.9309 | 0.9284 |   0.9297 |  0.9838 |
| Logistic Regression | Random missing values   |   10% |   0.9197 |    0.9263 | 0.8650 |   0.8946 |  0.9638 |
| Random Forest       | Random missing values   |   10% |   0.9435 |    0.9356 | 0.9201 |   0.9278 |  0.9830 |
| Logistic Regression | Random missing values   |   30% |   0.8838 |    0.9076 | 0.7851 |   0.8419 |  0.9506 |
| Random Forest       | Random missing values   |   30% |   0.9229 |    0.9345 | 0.8650 |   0.8984 |  0.9657 |
| Logistic Regression | Random missing values   |   50% |   0.8339 |    0.8860 | 0.6639 |   0.7591 |  0.9273 |
| Random Forest       | Random missing values   |   50% |   0.8762 |    0.9082 | 0.7631 |   0.8293 |  0.9357 |
| Logistic Regression | Noisy/unreliable values |   10% |   0.8708 |    0.8408 | 0.8292 |   0.8350 |  0.9331 |
| Random Forest       | Noisy/unreliable values |   10% |   0.9262 |    0.9226 | 0.8871 |   0.9045 |  0.9755 |
| Logistic Regression | Noisy/unreliable values |   30% |   0.7904 |    0.7249 | 0.7548 |   0.7395 |  0.8813 |
| Random Forest       | Noisy/unreliable values |   30% |   0.8686 |    0.8689 | 0.7851 |   0.8249 |  0.9375 |
| Logistic Regression | Noisy/unreliable values |   50% |   0.7633 |    0.6854 | 0.7383 |   0.7109 |  0.8297 |
| Random Forest       | Noisy/unreliable values |   50% |   0.8013 |    0.8571 | 0.5950 |   0.7024 |  0.8911 |

### 5.4 Discussion of Results

The experimental results show that both models experience performance degradation as the proportion of missing or noisy feature values increases.

Random Forest consistently achieves better F1-scores than Logistic Regression across the tested conditions.

Missing values reduce model performance, particularly at the 50% corruption level. For example, Random Forest's F1-score decreases from 0.9297 in the baseline experiment to 0.8293 when 50% of test-set cells are missing.

The effect of unreliable feature values is also significant. At the 50% noise level, Random Forest's F1-score decreases to 0.7024, while Logistic Regression's F1-score decreases to 0.7109.

These findings suggest that unreliable feature values can substantially affect classification performance. The results also demonstrate that the impact of data quality problems depends on the classification algorithm and the type of feature degradation.

## 6. Figures and Output Files

The project generates visualizations and CSV files to support the experimental analysis.

### Figures

- Class distribution: `results/figures/class_distribution.png`
- Missing values: `results/figures/missing_values.png`
- Logistic Regression confusion matrix: `results/figures/logistic_regression_confusion_matrix.png`
- Random Forest confusion matrix: `results/figures/random_forest_confusion_matrix.png`
- Top feature importance: `results/figures/top_feature_importance.png`

### Experimental Tables

- `results/tables/dataset_feature_summary.csv`
- `results/tables/class_distribution.csv`
- `results/tables/model_experiment_results.csv`
- `results/tables/random_forest_feature_importance.csv`

## 7. Limitations and Future Work

The current results are based on a single stratified train-test split. Missing and unreliable values were introduced through controlled random cell-level corruption in the test set only.

The current experiments do not represent every possible real-world data quality problem. In addition, the Gaussian noise experiment may produce feature values outside the original feature ranges.

Future work will include:

- Repeating experiments with different random seeds or cross-validation.
- Investigating the effects of individual feature degradation.
- Evaluating additional classification algorithms.
- Comparing alternative imputation and noise-handling strategies.
- Conducting more detailed model performance analysis.

## 8. Dataset Attribution

Dataset: Spambase, UCI Machine Learning Repository.

Hopkins, M., Reeber, E., Forman, G., and others (1999).

DOI: 10.24432/C53G6X.

License: CC BY 4.0.

Dataset URL: https://archive.ics.uci.edu/dataset/94
