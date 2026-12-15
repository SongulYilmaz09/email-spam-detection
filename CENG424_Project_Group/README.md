# CENG 424 - DM-08 Email Spam Detection

**Project:** Email Spam Detection and Data Quality Analysis  
**Dataset:** UCI Spambase  
**Python Version:** 3.14.11

## 1. Project Overview

This project develops machine learning models to classify emails as spam or non-spam using the UCI Spambase dataset.

It investigates how missing and unreliable feature values affect classification performance.

## 2. Dataset Description

The dataset is obtained from the UCI Machine Learning Repository.

| Property | Value |
|---|---:|
| Total instances | 4,601 |
| Input features | 57 |
| Total columns | 58 |
| Spam emails | 1,813 |
| Non-spam emails | 2,788 |
| Original missing values | 0 |

Target variable:
- 0: Non-spam
- 1: Spam

Dataset source: https://archive.ics.uci.edu/dataset/94

## 3. Technologies and Dependencies

- Python 3.14.11
- NumPy 2.5.5
- Pandas 3.1.2
- Matplotlib 3.11.2
- Seaborn 0.13.2
- Scikit-learn 1.9.1

See requirements.txt for pinned dependencies.

## 4. Machine Learning Models

Two classification models are implemented:
1. Logistic Regression
2. Random Forest

Evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## 5. Experimental Design

### 5.1 Missing Feature Values

Randomly selected feature cells in the test set are replaced with missing values at 10%, 30%, and 50% rates. Median imputation is used.

### 5.2 Unreliable Feature Values

Gaussian noise is added to randomly selected test-set feature cells at 10%, 30%, and 50% rates.

These percentages represent the proportion of affected feature cells, not the proportion of emails.

### 5.3 Reproducibility

- Random state: 42
- Test set size: 20%
- Data splitting: Stratified train-test split
- Corruption is applied to the test set.
- Models are trained using the original training data.

## 6. Baseline Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 92.94% | 92.09% | 89.81% | 90.93% | 97.02% |
| Random Forest | 94.46% | 93.09% | 92.84% | 92.97% | 98.38% |

Random Forest achieved stronger baseline performance across the reported metrics.

## 7. Installation and Execution

Create a virtual environment:

    python -m venv .venv

Activate it on macOS/Linux:

    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

Run the environment check:

    python 02_Code/test_environment.py

Run the experiments from the project root:

    python 02_Code/run_project.py

The script reads the dataset from 03_Datasets and generates results in 04_Results and figures in 05_Figures.

## 8. Results

Generated outputs are stored in 04_Results and 05_Figures:
- figures/
- tables/
- predictions/
- config/
- logs/

01_Report contains the final PDF report. 06_Project_History preserves the first-submission report and the project changelog.

## 9. Team Members

See GROUP_MEMBERS.txt.

## 10. References

- UCI Machine Learning Repository: Spambase Dataset
- DOI: 10.24432/C53G6X


## 11. Submission Structure

- 01_Report/: Final PDF report
- 02_Code/: Python source files
- 03_Datasets/: Original dataset and source information
- 04_Results/: Metrics, tables, predictions, configurations, and logs
- 05_Figures/: Generated figures
- 06_Project_History/: Initial report and development history

Run all commands from the CENG424_Project_Group directory.
