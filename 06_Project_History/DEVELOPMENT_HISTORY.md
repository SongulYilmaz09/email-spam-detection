# CENG 424 Data Mining — Development History and Changes

**Project:** DM-08 Email Spam Detection (UCI Spambase Dataset)  
**Repository:** https://github.com/SongulYilmaz09/email-spam-detection

## 1. Submission 1 (Initial Work)

- **Dataset & Task:** Binary spam classification on the UCI Spambase dataset (`4,601` instances, `57` numerical features, `80:20` stratified train/test split with `random_state = 42`)[cite: 12, 13, 14].
- **Baseline Models & Metrics:** Implemented Logistic Regression and Random Forest pipelines and evaluated performance using accuracy, precision, recall, F1-score, and ROC-AUC[cite: 11, 14, 15].
- **Initial Artifacts:** Included the initial submission report (`first_submission_report.md`) and baseline classification reports (`logistic_regression_classification_report.txt`, `random_forest_classification_report.txt`), archived under `06_Project_History/`[cite: 10, 21, 24].

## 2. Final Implementation and Improvements

- **Controlled Robustness Experiments:** Evaluated both pipelines across baseline (`0%`) as well as `10%`, `30%`, and `50%` test-set feature-cell missingness and Gaussian noise conditions (`14` model-experiment combinations and `12,894` prediction records)[cite: 15, 16, 21].
- **Outputs & Reporting:** Generated experiment result tables, figures, classification reports, and the final technical report (`01_Report/Final_Report.pdf`)[cite: 16, 17, 18, 21, 24].
- **Submission Structure & Documentation:** Organized files into the required numbered structure (`01_Report` through `06_Project_History`) along with `README.md`, `requirements.txt`, and `GROUP_MEMBERS.txt`[cite: 16, 21, 24].

## 3. Key Problems Encountered and Resolutions

- **Git Branch & Push / Unsaved File Issues:** Resolved pushing a new feature branch (`feat/enhance-env-check`) to `origin` instead of pushing only `main`, and saved pending edits in open files before committing[cite: 1, 2, 3].
- **Virtual Environment & Dependency Setup:** Installed required packages into the `.venv` virtual environment (`pip install -r requirements.txt`) to resolve missing library errors (such as `seaborn`) and verified environment/dataset checks[cite: 2, 3, 21].
- **Directory Reorganization & Path Alignment:** Moved project files into the `01_Report`–`06_Project_History` layout and updated script file paths so execution from the project root matches the final submission structure[cite: 21, 23, 24].
