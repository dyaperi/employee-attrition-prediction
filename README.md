# UMK Student Sleep Quality Analysis and Prediction

## Project Overview

This group academic project investigates factors associated with self-reported sleep quality among Universiti Malaysia Kelantan (UMK) students. It uses survey data, exploratory data analysis (EDA), feature engineering and regression models to examine relationships between lifestyle, academic workload, environmental conditions and sleep quality.

## Objectives

- Clean and transform student survey responses into an analytical dataset.
- Explore sleep duration, screen time and other factors associated with sleep quality.
- Compare Linear Regression, Ridge Regression and Lasso Regression.
- Evaluate prediction errors and interpret model coefficients.
- Export cleaned data, visualizations and evaluation results.

## Dataset

The notebook uses 34 responses from the UMK Student Sleep Survey, exported from Google Forms. Sleep quality (a self-reported score on a 0–10 scale as labelled in the notebook) is the prediction target.

Input features include age, faculty, accommodation, weekday/weekend, sleep duration, screen time before bed, napping, study hours, heavy meals before bed, caffeine consumption, exercise, exercise intensity, room noise and stress.

The original CSV is required to rerun the notebook. Do not publish individual survey responses without appropriate consent and authorization.

## Technologies

- Python and Jupyter Notebook
- Pandas and NumPy
- Matplotlib
- scikit-learn (recorded version: 1.8.0)
- python-dateutil and IPython

## Methodology

1. Load the Google Forms CSV export and convert numeric fields.
2. Encode yes/no responses and standardize weekday/weekend categories.
3. Calculate sleep duration across midnight and apply heuristic AM/PM corrections. Two records were automatically corrected; no records were removed by the 2–16 hour sleep-duration filter.
4. Generate exploratory plots for distributions, relationships, group comparisons and correlations.
5. Split the modelling data into 75% training and 25% testing sets with random state 42.
6. Use a scikit-learn pipeline with median imputation and standardization for numerical features and one-hot encoding for categorical features.
7. Compare Linear Regression, five Ridge alpha settings (0.1, 1, 10, 50, 100) and five Lasso alpha settings (0.001, 0.01, 0.05, 0.1, 0.5).
8. Rank configurations by test RMSE, examine coefficients, residuals and the five largest prediction errors, and export results.

## Model Performance

The following values are from the saved notebook execution. The best observed configuration for each algorithm is shown.

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Ridge (alpha=50) | 2.384 | 7.621 | 2.761 | 0.0473 |
| Lasso (alpha=0.5) | 2.570 | 9.254 | 3.042 | -0.1568 |
| Linear Regression | 5.389 | 42.543 | 6.522 | -4.3178 |

Ridge Regression with alpha=50 achieved the lowest observed RMSE. Its R² score is close to zero, indicating limited predictive performance on the held-out data. These are exploratory results, not independently validated performance estimates.

## Key Findings

The selected Ridge model assigned the largest absolute coefficients to room noise (-0.325), study hours (-0.287), exercise (+0.262), stress (-0.231), caffeine consumption (-0.221), heavy meals (-0.220), screen time (-0.191) and exercise intensity (+0.164). These coefficients describe fitted associations after preprocessing, not causal effects.

## Visualizations and Outputs

The notebook generates ten plots: sleep quality, sleep duration and screen time distributions; sleep quality versus sleep duration and screen time scatter plots; weekday/weekend and accommodation box plots; a correlation heatmap; predicted versus actual values; and residuals versus predictions.

Generated files in `outputs/` include:

- `umk_sleep_cleaned.csv`
- `model_metrics.csv`
- `best_model_coefficients.csv`
- `top5_errors_best_model.csv`
- `plot1_*.png` through `plot10_*.png` (ten numbered plot files)
- `eda_and_results_plots.zip`

## Getting Started

Install dependencies in your Python environment:

```bash
pip install pandas numpy matplotlib scikit-learn==1.8.0 python-dateutil ipython notebook
```

Place the authorized survey CSV alongside the notebook. The original filename expected by `CSV_PATH` is:

```text
UMK Student Sleep Survey (Responses) - Form responses 1 (1).csv
```

Alternatively, update `CSV_PATH` to point to your local dataset. Start Jupyter Notebook using `jupyter notebook`, open the notebook and run all cells in order. The `outputs/` directory is created automatically.

## Limitations and Future Improvements

- The sample contains only 34 survey responses, limiting generalizability.
- Survey responses are self-reported and may contain measurement or recall errors.
- AM/PM corrections favor durations close to eight hours and may introduce bias.
- Hyperparameters are compared using the same test set, so the selected model's metrics are not an independent final assessment. Use cross-validation for selection and a separate test set in future work.
- Collect more diverse responses and compare against a simple mean-prediction baseline.
- The model is intended for academic exploration, not clinical assessment or diagnosis.

## Project Type

Academic group assignment | Data Analytics | Machine Learning | Regression Analysis
