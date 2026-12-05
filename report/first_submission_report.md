# DM-08: Email Spam Detection

## 1. Project Objective

The objective of this project is to classify email messages as spam or non-spam using machine learning algorithms. In addition, the project investigates how missing and unreliable feature values affect classification performance.

## 2. Dataset Overview

The Spambase dataset was obtained from the UCI Machine Learning Repository.

- Number of instances: 4,601
- Number of input features: 57
- Total number of columns: 58
- Missing cells in the original dataset: 0
- Non-spam emails: 2,788 (60.6%)
- Spam emails: 1,813 (39.4%)
- Target variable: spam (0 = non-spam, 1 = spam)

The dataset contains word-frequency, character-frequency, and capital-letter-related features.

## 3. Data Preprocessing

The target variable was separated from the input features. The dataset was divided into training and testing sets using an 80/20 stratified split with random_state=42.

Median imputation was included in the machine learning pipelines to handle missing values. This approach calculates imputation values from the training data and avoids using information from the test set.

Feature standardization was applied to Logistic Regression. Random Forest was trained without feature standardization.

## 4. Baseline Models and Results

Two baseline classification algorithms were implemented:

- Logistic Regression
- Random Forest

The models were evaluated using the held-out test set.

| Model               | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| ------------------- | -------: | --------: | -----: | -------: | ------: |
| Logistic Regression |   0.9294 |    0.9209 | 0.8981 |   0.9093 |  0.9702 |
| Random Forest       |   0.9446 |    0.9309 | 0.9284 |   0.9297 |  0.9838 |

Random Forest achieved the best baseline performance, with an accuracy of 94.46% and an F1-score of 0.9297.

## 5. Missing and Unreliable Feature Experiments

Additional experiments were conducted to investigate the effect of feature degradation on classification performance.

Two experimental scenarios were implemented:

1. Random missing values: randomly selected feature values in the test set were replaced with missing values.
2. Noisy/unreliable values: randomly selected feature values in the test set were perturbed using Gaussian noise.

Both scenarios were evaluated at 10%, 30%, and 50% degradation levels.

The models were trained on the original training data. The degradation was applied only to the held-out test data. Median imputation was used to handle missing values.

The results showed that classification performance generally decreased as the degradation level increased. Random Forest maintained better performance than Logistic Regression in these experiments.

These experiments represent controlled simulations and do not indicate naturally occurring missing values in the original dataset.

### Experimental Results

The following table presents the performance of both models under different feature degradation levels.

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

### Discussion

The experimental results indicate that Random Forest achieved better performance than Logistic Regression across the tested conditions. Both models experienced performance degradation as the percentage of missing or noisy feature values increased. Random Forest maintained a higher F1-score in all reported experiments, although its performance also decreased under severe feature degradation.

These findings suggest that Random Forest was more robust than Logistic Regression in the controlled experiments conducted in this project.

## 6. Evaluation Metrics

The following metrics were used:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Confusion matrices and feature importance analysis were also generated.

## 7. Generated Outputs

The project generated the following outputs:

**Figures**

- Class distribution
- Missing values overview
- Logistic Regression confusion matrix
- Random Forest confusion matrix
- Top feature importance

**Tables**

- Dataset feature summary
- Class distribution
- Model experiment results
- Random Forest feature importance

The outputs are available in the `results/figures/` and `results/tables/` directories.

## 8. Limitations and Future Work

The current results are based on one stratified train-test split. The experiments apply random cell-level corruption to the test set only.

Future work may include repeated experiments, cross-validation, additional machine learning algorithms, and more detailed analysis of individual feature reliability.

## 9. Dataset Attribution

Hopkins, M., Reeber, E., Forman, G., and Suermondt, J. (1999). Spambase. UCI Machine Learning Repository.

https://doi.org/10.24432/C53G6X

Dataset license: CC BY 4.0.
