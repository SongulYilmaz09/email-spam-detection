# Email Spam Detection

**Course Project:** DM-08  
**Dataset:** Spambase  
**Objective:** Email Spam Classification and Data Quality Analysis

## 1. Project Overview

This project focuses on developing machine learning models to classify emails as spam or non-spam using the Spambase dataset.

In addition to baseline classification, the project investigates how missing and unreliable feature values affect model performance.

## 2. Dataset Description

The Spambase dataset is obtained from the UCI Machine Learning Repository.

| Property                | Value |
| ----------------------- | ----- |
| Total instances         | 4,601 |
| Input features          | 57    |
| Total columns           | 58    |
| Spam emails             | 1,813 |
| Non-spam emails         | 2,788 |
| Original missing values | 0     |

The target variable is defined as:

- `0`: Non-spam
- `1`: Spam

Dataset source: https://archive.ics.uci.edu/dataset/94

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## 4. Machine Learning Models

The following baseline models are implemented:

1. **Logistic Regression**
2. **Random Forest**

Model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## 5. Data Quality Experiments

Two experimental scenarios are investigated.

### 5.1 Missing Feature Values

Randomly selected feature values in the test set are replaced with missing values at 10%, 30%, and 50% rates. Median imputation is used to handle missing values.

### 5.2 Unreliable Feature Values

Gaussian noise is added to randomly selected test-set feature values at 10%, 30%, and 50% rates to simulate unreliable data.

## 6. Baseline Results

| Model               | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| ------------------- | -------: | --------: | -----: | -------: | ------: |
| Logistic Regression |   92.94% |    92.09% | 89.81% |   90.93% |  97.02% |
| Random Forest       |   94.46% |    93.09% | 92.84% |   92.97% |  98.38% |

Random Forest achieved the best baseline performance, with an accuracy of 94.46% and an F1-score of 92.97%.

## 7. Project Structure

```text
email-spam-detection/
├── dataset/
├── src/
│   ├── run_project.py
│   └── test_environment.py
├── results/
│   ├── figures/
│   └── tables/
├── report/
│   └── first_submission_report.md
├── requirements.txt
└── README.md
```

## 8. Installation and Execution

Clone the repository:

```bash
git clone https://github.com/SongulYilmaz09/email-spam-detection.git
cd email-spam-detection
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python src/run_project.py
```

The script generates model evaluation results, experimental tables, classification reports, and visualizations.

## 9. Results and Reports

Generated outputs are stored in the `results/` directory.

The technical report is available at:

`report/first_submission_report.md`

## 10. Team Members

- Songül Yılmaz
- Muhammet Emir Yıldız
- Mehmet Ali Külek
- Team Member 4

## 11. References

- UCI Machine Learning Repository: Spambase Dataset
- Dataset DOI: 10.24432/C53G6X
