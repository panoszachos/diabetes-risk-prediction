# 🩺 Project3 – AI-Based Lifestyle Screening Tool for Early Diabetes Risk

This project develops an AI-based screening tool that estimates diabetes risk using only lifestyle and routine health questionnaire data. The goal is to support early detection and guide clinicians on when laboratory testing should be recommended.

---

## 1. Clinical Problem

Diabetes often remains undiagnosed for years, leading to preventable complications. Early detection is clinically valuable, but universal laboratory screening is costly and impractical.

Lifestyle and self‑reported health data are widely available and inexpensive.  
This project explores whether such data can:

- Estimate individual diabetes risk probability  
- Stratify individuals into **Low / Moderate / High** risk  
- Recommend who should receive laboratory testing  

The tool is intended as **clinical decision support**, not a diagnostic system.

---

## 2. Dataset Overview

The prototype is built on a large, realistic screening dataset:

- **228,000 individuals**  
- **22 health & lifestyle variables**  
- **Binary outcome:** Diabetes (0/1)  
- **Prevalence:** ~**14%** positive  

Variables include demographics, general health, physical/mental health days, BMI, blood pressure, cholesterol, activity, smoking, alcohol consumption, education, and income.

---

## 3. Exploratory Data Analysis (EDA)

The EDA focused on understanding population characteristics, identifying key risk factors, and assessing correlations among lifestyle and health variables.

### 3.1 Class imbalance

The dataset shows a **14% diabetes-positive prevalence**, confirming a realistic screening imbalance where negative cases dominate.  
This supports the need for **sensitivity‑oriented modeling**.

### 3.2 Univariate distributions

From the barplots:

- **Age**: Diabetic individuals cluster in higher age categories.  
- **BMI**: Clear shift toward higher BMI among diabetic individuals.  
- **General Health (GenHlth)**: Worse self‑reported health strongly associated with diabetes.  
- **Physical Health (PhysHlth)** & **Mental Health (MentHlth)**: Right‑skewed distributions with heavier tails in the diabetic group.  
- **Education & Income**: Lower levels are over‑represented among diabetic individuals.

### 3.3 Correlation heatmap insights

The correlation matrix reveals:

- **Strongest positive correlations with diabetes**:
  - HighBP  
  - HighChol  
  - BMI  
  - GenHlth  
  - Age  
  - DiffWalk  

- **Inverse correlations**:
  - Education  
  - Income  

- **Moderate multicollinearity** among:
  - GenHlth ↔ PhysHlth  
  - HighBP ↔ HighChol  
  - Age ↔ DiffWalk  

This justifies the use of **regularized models** (Elastic Net) to stabilize coefficients.

### 3.4 Data quality observations

- No extreme outliers requiring removal  
- Several variables show **right-skew** (MentHlth, PhysHlth)  
- Binary variables are clean and consistently encoded  
- No missing values requiring imputation  

### 3.5 Key EDA conclusions

- Diabetes risk is **strongly associated** with age, BMI, blood pressure, cholesterol, and general health  
- Socioeconomic variables (education, income) show **protective effects**  
- The dataset is suitable for **interpretable linear modeling**  
- The correlation structure supports **Elastic Net regularization**  
- Class imbalance requires **threshold tuning** to maintain high sensitivity  

---

## 4. Modeling Approach

The modeling strategy focuses on building an interpretable, clinically aligned classifier that prioritizes **sensitivity**, ensuring that high‑risk individuals are not missed during screening.

Two models were trained and compared:

1. **Regularized Logistic Regression (Elastic Net)**  
2. **Random Forest Classifier** (benchmark)

The logistic regression model is the primary model due to its interpretability and stable performance.

---

## 4.1 Data Preparation

- BMI values capped to reduce extreme influence  
- Train/test split: **80/20**, stratified  
- All features numeric → **StandardScaler** applied  
- Pipeline ensures reproducibility  

---

## 4.2 Logistic Regression Model

A scikit‑learn pipeline:

- Preprocessing: StandardScaler  
- Model: Logistic Regression with Elastic Net regularization  

---

## 4.3 Model Performance (Logistic Regression)

| Metric | Value |
|--------|--------|
| **ROC‑AUC** | **0.8199** |
| **PR‑AUC** | **0.3967** |
| **Precision** | **0.3107** |
| **Recall (Sensitivity)** | **0.7611** |
| **F1‑score** | **0.4413** |

### Confusion Matrix

[[31732 11935]
[ 1689  5380]]


### Interpretation

- **High recall (0.76)** → captures most diabetes‑positive individuals  
- **Lower precision (0.31)** → expected in screening with class imbalance  
- **ROC‑AUC 0.82** → strong discrimination  
- **PR‑AUC 0.40** → solid given 14% prevalence  

This threshold is appropriate for preventive screening where missing cases is costly.

---

## 5. Model Interpretability

Interpretability is essential for clinical acceptance.  
This project uses:

1. **Random Forest feature importance**  
2. **SHAP values** for local & global explanations  

The notebook explicitly computes feature importances and SHAP summaries .

---

## 5.1 Global Feature Importance (Random Forest)

Top 10 predictors (from the notebook):

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | **GenHlth** | 0.204 |
| 2 | **HighBP** | 0.169 |
| 3 | **BMI** | 0.147 |
| 4 | **Age** | 0.108 |
| 5 | **HighChol** | 0.081 |
| 6 | **Income** | 0.046 |
| 7 | **DiffWalk** | 0.044 |
| 8 | **PhysHlth** | 0.041 |
| 9 | **MentHlth** | 0.024 |
| 10 | **HeartDiseaseorAttack** | 0.024 |

(Values taken directly from the feature importance table in the notebook .)

### Interpretation

- **General Health** is the strongest predictor  
- **Blood pressure, cholesterol, BMI, age** form the core metabolic‑risk cluster  
- **Income** shows protective effect  
- **DiffWalk** captures functional impairment  
- **PhysHlth/MentHlth** add chronic‑burden context  

---

## 5.2 SHAP Explanations

SHAP values provide **local interpretability**, explaining individual predictions.

The notebook computes SHAP values using `TreeExplainer` and displays summary plots .

### SHAP insights

- High **BMI**, poor **GenHlth**, high **Age**, **HighBP**, **HighChol** → push risk **up**  
- Higher **Income** and **Education** → push risk **down**  
- **PhysHlth** and **MentHlth** matter when extreme  

---

## 5.3 Clinical Interpretation of Top Predictors

| Feature | Clinical Meaning |
|--------|------------------|
| **GenHlth** | Proxy for overall disease burden |
| **HighBP / HighChol** | Classic cardiometabolic risk factors |
| **BMI** | Strongly linked to insulin resistance |
| **Age** | Major non‑modifiable risk factor |
| **Income** | Socioeconomic determinant of health |
| **DiffWalk** | Functional limitation associated with chronic disease |
| **PhysHlth / MentHlth** | Indicators of chronic stress or disability |

---

## 6. Repository Structure

```text
data/          # Data documentation or synthetic/sample data
notebooks/     # EDA, modeling, interpretability notebooks
src/           # Reusable training and inference code
reports/       # Slides and exported reports (PDF/PPTX)
```

## 7. Future Work
Probability calibration

External validation

EHR integration

UI prototype for patient/clinician use

Deployment as API

## 8. Disclaimer
This project is a prototype for educational and exploratory purposes and does not constitute medical advice.
Any real-world deployment requires clinical validation and regulatory review.