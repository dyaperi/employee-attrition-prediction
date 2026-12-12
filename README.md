# Predictive Analysis of Employee Attrition

## Overview
This individual academic data science project investigates factors associated with employee attrition using the IBM HR Analytics dataset. It combines descriptive statistics, exploratory data analysis, machine learning classification and weighted logistic regression to explore employee retention patterns.

## Objectives
- Explore employee characteristics and attrition patterns.
- Examine associations involving monthly income, overtime and job role.
- Compare four supervised classification algorithms.
- Interpret attrition-related factors using a weighted binomial generalized linear model (GLM).

## Dataset
- Source: [IBM HR Analytics Employee Attrition & Performance (Kaggle)](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- Records: 1,470
- Target: Attrition (Yes/No)
- Approximate class distribution: 84% stayed, 16% left.
- The notebook downloads the dataset using KaggleHub.

## Technologies
Python, Jupyter Notebook, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Statsmodels and KaggleHub.

## Methodology
1. Load the dataset from Kaggle.
2. Remove StandardHours, Over18, EmployeeCount and EmployeeNumber; encode attrition and overtime.
3. Calculate descriptive statistics for age, monthly income, years at company and total working years.
4. Visualize income distributions by attrition, overtime-related attrition percentages and attrition rates by job role.
5. Calculate the correlation between overtime and attrition.
6. One-hot encode categorical variables, split data into 80% training and 20% testing (random_state=42), and standardize features using training-set statistics.
7. Train and evaluate Logistic Regression, Support Vector Machine (SVM), K-Nearest Neighbors (KNN) and Random Forest.
8. Fit a separate weighted binomial GLM with monthly income, overtime and job role, assigning weights of 6.25 to attrition cases and 1 to non-attrition cases.

## Model Performance

| Model | Accuracy | Attrition precision | Attrition recall | Attrition F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 88.10% | 0.56 | 0.46 | 0.51 |
| SVM | 89.80% | 0.91 | 0.26 | 0.40 |
| KNN | 88.10% | 0.67 | 0.21 | 0.31 |
| Random Forest | 87.76% | 0.71 | 0.13 | 0.22 |

The test set contains 294 employees, including 39 attrition cases. SVM achieved the highest accuracy, while Logistic Regression achieved the highest attrition recall and F1-score. A majority-class baseline would achieve 86.73% accuracy, highlighting the importance of minority-class metrics.

## Key Findings
- Overtime had a positive correlation with attrition (r = 0.246).
- The weighted GLM estimated positive coefficients for overtime (1.4175), Sales Representative (2.2247), Laboratory Technician (1.4717) and Human Resources (1.4703).
- Monthly income was not statistically significant in the fitted GLM (p = 0.676).
- The GLM reported a Cox–Snell pseudo R² of 0.3217. This is not equivalent to the proportion of variance explained in ordinary linear regression.
- These findings describe associations, not causal relationships.

## Visualizations
The notebook includes an income-by-attrition boxplot, a stacked bar chart of attrition percentages by overtime status, and a bar chart of attrition rates by job role.

## Getting Started
Clone or download the repository and install the dependencies:

```bash
pip install jupyter kagglehub pandas numpy matplotlib seaborn scikit-learn statsmodels
```

Launch Jupyter:

```bash
jupyter notebook
```

Open `python_data science_assignment_individual  (2).ipynb` and run all cells in order. Internet access is required for the KaggleHub download. Alternatively, upload the notebook to Google Colab.

## Limitations and Future Improvements
- The dataset is imbalanced, and all classifiers have limited recall for attrition cases.
- Results come from a single, non-stratified train/test split; stratified cross-validation would provide a more robust evaluation.
- The weighted GLM was fitted on the full dataset for exploratory interpretation, not independently validated for prediction. Its frequency-weighted standard errors and significance tests should be interpreted cautiously.
- Future work could explore class weighting, threshold tuning, precision-recall curves, probability calibration and external validation.
- The project is educational and should not be used to make automated employment decisions. Any real-world use requires appropriate fairness, privacy and validity assessments.

## Project Type
Individual academic assignment — Data Science, HR Analytics and Machine Learning.
