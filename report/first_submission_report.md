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
