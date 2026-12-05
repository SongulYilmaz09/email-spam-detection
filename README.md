# DM-08: Email Spam Detection

## Project Overview

This project aims to classify emails as spam or non-spam using machine learning. It also investigates how missing and unreliable features affect classification performance.

## Dataset

- Source: UCI Machine Learning Repository
- Dataset: Spambase (ID: 94)
- Instances: 4,601
- Input features: 57
- Target: 1 = Spam, 0 = Non-spam
- Total columns: 58

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Models

- Logistic Regression
- Random Forest

## Experiments

- Baseline model evaluation
- Random missing values: 10%, 30%, 50%
- Noisy/unreliable values: 10%, 30%, 50%

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

## Project Structure

```text
email-spam-detection/
├── dataset/
├── src/
│   └── run_project.py
├── results/
│   ├── figures/
│   └── tables/
├── report/
├── requirements.txt
└── README.md
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python src/run_project.py
```

## Results

- Tables are stored in `results/tables/`.
- Figures are stored in `results/figures/`.
- The first submission report is stored in `report/`.

## Dataset Reference

Hopkins, M., Reeber, E., Forman, G., & Suermondt, J. (1999). Spambase. UCI Machine Learning Repository.

https://doi.org/10.24432/C53G6X

Dataset license: CC BY 4.0.

## Team Members

- Team Member 1:Songül Yılmaz
- Team Member 2:Muhammet Emir Yıldız
- Team Member 3:Mehmet Ali Külek
