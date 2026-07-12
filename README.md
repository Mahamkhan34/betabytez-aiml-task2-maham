# BetaBytez AI/ML Internship — Task 2
## Model Training on Two Datasets with Comparison

### Datasets Used

1. **Heart Disease (Medical)** — 303 patients, 15 features. Predicts presence
   of heart disease (`AHD`: Yes/No) from clinical measurements such as age,
   cholesterol, resting blood pressure, chest pain type, and more.

2. **Loan Approval (Financial)** — 614 applicants, 13 features. Predicts loan
   approval status (`Loan_Status`: Y/N) from applicant demographic and
   financial details such as income, credit history, education, and
   dependents.

### Models Trained (per dataset)

- Logistic Regression
- Random Forest Classifier

**Improvement techniques applied to the weaker model (Random Forest):**
- Heart Disease → GridSearchCV (hyperparameter tuning)
- Loan Approval → SMOTE (class imbalance handling)

### Results Summary

| Dataset | Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|---|
| Heart Disease | Logistic Regression | 0.902 | 0.867 | 0.929 | 0.897 |
| Heart Disease | Random Forest | 0.836 | 0.765 | 0.929 | 0.839 |
| Heart Disease | Random Forest (tuned) | 0.836 | 0.800 | 0.857 | 0.828 |
| Loan Approval | Logistic Regression | 0.862 | 0.840 | 0.988 | 0.908 |
| Loan Approval | Random Forest | 0.829 | 0.840 | 0.929 | 0.883 |
| Loan Approval | Random Forest + SMOTE | 0.813 | 0.852 | 0.882 | 0.867 |

### Key Finding

Logistic Regression outperformed Random Forest on **both** datasets, despite
Random Forest being the more complex model. The Loan Approval dataset was
harder to model overall due to more missing data (7 affected columns vs. 2)
and real class imbalance (69% approved vs. 31% rejected), compared to the
more balanced and cleaner Heart Disease dataset. Notably, our improvement
techniques (GridSearchCV and SMOTE) slightly *decreased* Random Forest's
F1-score in both cases — a reminder that these techniques aren't guaranteed
fixes and must be matched thoughtfully to the actual problem.

### Project Structure

```
betabytez-aiml-task2-maham/
├── data/
│   ├── heart.csv
│   └── loan.csv
├── images/
│   ├── heart_age_distribution.png
│   ├── heart_correlation_heatmap.png
│   ├── heart_class_balance.png
│   ├── heart_Random_Forest_(Heart)_cm.png
│   ├── heart_Logistic_Regression_(Heart)_cm.png
│   ├── heart_Random_Forest_Tuned_(Heart)_cm.png
│   ├── loan_income_distribution.png
│   ├── loan_correlation_heatmap.png
│   ├── loan_class_balance.png
│   └── ... (confusion matrix images)
├── betabytez_aiml_task2_maham.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

### How to Run

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook betabytez_aiml_task2_maham.ipynb
```
