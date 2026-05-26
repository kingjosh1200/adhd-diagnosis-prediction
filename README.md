# ADHD Diagnosis Prediction — WiDS Datathon 2025

A machine learning project that predicts ADHD diagnosis in children and adolescents using behavioural assessments, socio-demographic data, and fMRI brain connectivity features.

---

## Project Overview

Attention Deficit Hyperactivity Disorder (ADHD) affects approximately 5–7% of children globally, yet timely diagnosis remains a clinical challenge. This project applies supervised machine learning to the WiDS Datathon 2025 Health Outcomes dataset to build a predictive model for ADHD diagnosis, and uses SHAP (SHapley Additive exPlanations) to provide clinically interpretable insights for healthcare professionals.

---

## Dataset

**Source:** [WiDS Datathon 2025 — Kaggle](https://www.kaggle.com/competitions/widsdatathon2025/data)

The dataset contains multi-modal records for 1,213 children and adolescents:

| File | Description |
|------|-------------|
| Categorical metadata | Socio-demographic info — race, location, parents' education/occupation |
| Quantitative metadata | Standardised clinical scores — SDQ, APQ-P, EHQ, age at MRI scan |
| fMRI connectome matrices | 19,901 Pearson correlation coefficients from resting-state brain scans |
| Training solutions | Binary ADHD outcome label (1 = ADHD, 0 = no diagnosis) |

- **Target variable:** `ADHD_Outcome` (binary classification)
- **Class distribution:** 68.5% ADHD positive, 31.5% negative
- **Working subset used:** 500 participants, 77 features

---

## Tech Stack

- **Language:** Python 3
- **Libraries:** pandas, numpy, scikit-learn, matplotlib, seaborn, SHAP
- **Environment:** Jupyter Notebook

---

## Project Structure

```
adhd-diagnosis-prediction/
│
├── COM7011_ADHD_FINAL.ipynb    # Full analysis notebook
├── COM7011_Report_Final.docx   # Written report with findings and recommendations
└── README.md
```

---

## Methodology

### 1. Data Preprocessing
- Merged four source files on `participant_id` using inner joins
- Applied **median imputation** for numerical columns (robust to outliers)
- Applied **most-frequent imputation** for categorical columns
- Standardised all features using `StandardScaler`
- Used stratified 80/20 train/test split to preserve class balance

### 2. Exploratory Data Analysis
- ADHD diagnosis distribution (bar chart)
- ADHD rates by sex (grouped bar chart)
- Age at brain scan distribution (histogram)
- Feature correlation heatmap (9 key clinical variables)
- Hyperactivity score by diagnosis group (boxplot)

### 3. Models Trained

| Model | Description |
|-------|-------------|
| Logistic Regression | Interpretable baseline model |
| Random Forest | Ensemble of 100 decision trees |
| Gradient Boosting | Sequential error-correcting ensemble |

### 4. Evaluation Metrics
Accuracy, Precision, Recall, F1-Score, and ROC-AUC were used. **Recall** was prioritised as the most clinically important metric — missing a genuine ADHD case (false negative) carries greater consequences than a false positive.

### 5. Model Interpretation — SHAP
SHAP TreeExplainer was applied to the best-performing model to identify which features drove predictions and in which direction.

---

## Key Results

- **Gradient Boosting** achieved the highest overall scores across most metrics
- **Random Forest** was selected for SHAP analysis due to strong performance and tree-based explainability
- All three models achieved ROC-AUC well above 0.5, confirming meaningful discriminatory ability

### Top Predictive Features (SHAP)
1. `SDQ_SDQ_Hyperactivity` — strongest single predictor
2. `SDQ_SDQ_Externalizing`
3. `SDQ_SDQ_Difficulties_Total`
4. `SDQ_SDQ_Generating_Impact`
5. fMRI brain connectivity features — contributed meaningful signal beyond behavioural scores alone

---

## Clinical Recommendations

Based on model findings and the research literature:

- **Embed the SDQ routinely** in all paediatric assessments as a first-line screening tool
- **Use a multi-informant approach** — combine parent reports, child self-report, and teacher observations
- **Address the diagnostic sex gap** — girls more often present with the inattentive subtype and are frequently missed
- **Explore fMRI as a complementary diagnostic tool** for complex or ambiguous presentations
- **Use ML as decision support**, not a replacement for clinical judgement

---

## Limitations

- Analysis used a 500-participant subset of the full 1,213-participant dataset
- Only 50 of 19,901 available fMRI connectome features were used
- Future work should explore PCA for dimensionality reduction, SMOTE for class imbalance, and external validation on independent clinical datasets

---

## References

- Cortese et al. (2021) — resting-state fMRI studies of ADHD, *JAACAP*
- Lundberg & Lee (2017) — SHAP unified model interpretation, *NeurIPS*
- Polanczyk et al. (2007) — worldwide prevalence of ADHD, *American Journal of Psychiatry*
- Quinn & Madhoo (2014) — ADHD in women and girls, *PCC for CNS Disorders*
- Wolraich et al. (2019) — clinical practice guideline for ADHD, *Pediatrics*

---

## Author
Joshua Ademola
MSc Data Science Student | COM7011 Data Science Module | Academic Year 2025–2026
