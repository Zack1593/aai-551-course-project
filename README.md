# Framingham Heart Study: 10-Year CHD Risk Analysis

## 1. Project Overview

This project analyzes the Framingham Heart Study dataset and builds
statistical models to study and predict the risk of developing coronary
heart disease (CHD) within 10 years.

The dataset contains participant information such as age, smoking
status, blood pressure, cholesterol, body mass index, glucose, and other
health-related variables. The target variable is `TenYearCHD`:

-   `0` = No CHD event within 10 years
-   `1` = CHD event within 10 years

The uploaded CSV contains **4,240 rows and 16 columns**: 15 input
variables and the target variable. The target is imbalanced: 3,596
records are class 0 and 644 records are class 1.

This is an educational data-analysis and prediction project. Its outputs
are not a medical diagnosis or a substitute for professional medical
advice.

## 2. Project Files

Use the following folder structure. Keep the Python files in the project
root and place the CSV in the `dataset` folder.

``` text
cardiorisk-project/
│
├── dataset/
│   └── fhs.csv
│
├── output/
│   ├── figures/
│   ├── framingham_clean.csv
│   └── model_evaluation.csv
│
├── data_loader.py
├── eda.py
├── models.py
├── evaluation.py
├── .gitignore
└── README.md
```

`output/` and its contents are generated when the relevant scripts are
run. They do not need to exist before running the project.

### File descriptions

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `dataset/fhs.csv`                   Input Framingham dataset.

  `data_loader.py`                    Loads, validates, cleans, and
                                      optionally saves the dataset.

  `eda.py`                            Produces descriptive statistics,
                                      group summaries, and
                                      exploratory/diagnostic plots.

  `models.py`                         Defines a regression-model base
                                      class and an OLS linear regression
                                      implementation using Statsmodels.

  `evaluation.py`                     Evaluates a scikit-learn Logistic
                                      Regression classifier using a
                                      held-out test set and
                                      classification metrics.

  `.gitignore`                        Excludes virtual environments, IDE
                                      files, caches, and the `solutions`
                                      folder from Git.

  `output/`                           Stores cleaned data, evaluation
                                      results, and generated figures.

  `README.md`                         Project documentation and
                                      instructions.
  -----------------------------------------------------------------------

**Dataset filename:** `data_loader.py` expects the CSV at
`./dataset/fhs.csv`. If your downloaded file is currently named
`fhs(1).csv`, rename it to `fhs.csv` and move it into the `dataset`
folder.

## 3. Dataset and Variables

The project expects these 16 columns:

-   `male`
-   `age`
-   `education`
-   `currentSmoker`
-   `cigsPerDay`
-   `BPMeds`
-   `prevalentStroke`
-   `prevalentHyp`
-   `diabetes`
-   `totChol`
-   `sysBP`
-   `diaBP`
-   `BMI`
-   `heartRate`
-   `glucose`
-   `TenYearCHD` (target)

The 15 predictors are all required columns except `TenYearCHD`.

## 4. Data Loading and Cleaning: `data_loader.py`

The data-loading module defines the dataset path, output path, target
name, predictor columns, binary columns, continuous columns, and
plausible value ranges.

The main functions are:

-   `load_data(path=DATASET_PATH)`: reads the CSV and checks that
    required columns are present and that the dataset is not empty.
-   `validate_columns(df)`: raises a data-validation error if required
    columns are missing or the DataFrame is empty.
-   `missing_value_report(df)`: reports missing-value counts and
    percentages.
-   `find_invalid_rows(df)`: identifies records with values outside
    configured ranges and records where diastolic blood pressure is
    greater than or equal to systolic blood pressure.
-   `clean_data(df)`: returns a cleaned copy of the data.
-   `save_clean_data(df, path=...)`: saves the cleaned DataFrame as a
    CSV file.

The cleaning process: 1. Removes exact duplicate rows. 2. Removes rows
with implausible values. 3. Handles missing `cigsPerDay` values
separately: missing values for non-smokers are set to zero, while
missing values for smokers are filled using the smoker-group median. 4.
Fills remaining missing numeric values with their column medians. 5.
Converts binary and education fields back to integer types. 6. Resets
the DataFrame index and attaches a cleaning report to
`df.attrs["cleaning_report"]`.

## 5. Exploratory Data Analysis: `eda.py`

The EDA module provides functions that return Matplotlib figures and,
where an output directory is supplied, save them as image files.

Main functions:

-   `descriptive_stats(df)`: calculates descriptive statistics,
    missing-value counts, and skewness for numeric columns.
-   `group_summary(df)`: summarizes continuous variables by the target
    outcome and calculates Welch's two-sample t-test p-values when there
    are two outcome groups.
-   `plot_histograms(df, out_dir)`: plots distributions of continuous
    variables.
-   `plot_boxplots(df, out_dir)`: compares continuous variables by CHD
    outcome.
-   `plot_bar_charts(df, out_dir)`: plots CHD rates across binary
    risk-factor groups.
-   `plot_correlation_heatmap(df, out_dir)`: displays Pearson
    correlations.
-   `plot_residual_diagnostics(model, out_dir)`: creates residual
    diagnostic plots for a fitted linear regression model.
-   `plot_roc_curves(curves, out_dir)`: plots ROC curves when
    false-positive rates, true-positive rates, and AUC values are
    supplied.
-   `plot_odds_ratios(table, out_dir)`: creates a forest plot from an
    odds-ratio table containing estimate and confidence-interval
    columns.

When run directly, `eda.py` loads and cleans the dataset, prints
descriptive and group summaries, and saves the histogram, boxplot,
bar-chart, and correlation-heatmap figures under `output/figures/`.

## 6. Statistical Models: `models.py`

The supplied `models.py` defines:

-   `RegressionModel`: a base class that stores feature names and model
    results, fits a Statsmodels model through a subclass implementation,
    and provides coefficient summaries, standardized coefficients, AIC,
    and prediction-related interface methods.
-   `LinearRegressionModel`: an ordinary least squares (OLS)
    implementation using `statsmodels.api.OLS`.

The linear regression implementation stores fitted values, residuals,
R-squared, adjusted R-squared, the F-statistic and its p-value,
estimated error variance, leverage, studentized residuals, and Cook's
distance. These values support model summaries and regression
diagnostics.

The supplied `models.py` file contains the OLS linear regression
implementation. It does **not** define a Logistic Regression class in
the uploaded version. The separate `evaluation.py` described below uses
scikit-learn Logistic Regression for binary classification.

## 7. Classification Model Evaluation: `evaluation.py`

The separate evaluation script uses scikit-learn's `LogisticRegression`
classifier to predict `TenYearCHD`.

Its workflow is:

1.  Load and clean the dataset using `load_data()` and `clean_data()`.
2.  Separate the 15 predictor columns from the `TenYearCHD` target.
3.  Split the observations into training and testing sets using an 80/20
    split, `random_state=42`, and stratification by the target.
4.  Standardize predictor values and fit Logistic Regression in a
    scikit-learn pipeline.
5.  Use `class_weight="balanced"` to account for the unequal class
    frequencies during classifier training.
6.  Generate class predictions and predicted probabilities for the test
    set.
7.  Calculate accuracy, precision, recall, F1-score, and ROC-AUC.
8.  Print a confusion matrix and classification report.
9.  Save a confusion-matrix plot, an ROC curve, and a CSV containing the
    metric scores.

The evaluation script writes:

-   `output/model_evaluation.csv`
-   `output/figures/confusion_matrix.png`
-   `output/figures/roc_curve_evaluation.png`

The 0.5 probability threshold is the default threshold used by
scikit-learn's `predict()` method. For an imbalanced medical-risk
dataset, precision and recall should be considered alongside accuracy.
The threshold should be selected with care based on the project's goals
and validation data.

**Important methodological note:** In the supplied `data_loader.py`,
median imputation occurs in `clean_data()`. Since `evaluation.py` calls
`clean_data()` before the train/test split, the imputation medians are
calculated using the full dataset. This can cause data leakage. For a
stricter evaluation, split the raw data first and fit imputation and
scaling only on the training data, for example by using a scikit-learn
preprocessing pipeline. Do not interpret the test metrics as a fully
leakage-free estimate until this is addressed.

## 8. Installation

Use Python 3.10 or a compatible Python version supported by the
installed package versions.

It is recommended to create and activate a virtual environment.

### Windows PowerShell

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

``` bash
python -m pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn
```

If your project has a `requirements.txt` file, you can install
dependencies with:

``` bash
python -m pip install -r requirements.txt
```

The uploaded project files do not include a `requirements.txt`; the
package installation command above lists the libraries used by the
supplied Python modules and the evaluation script.

## 9. How to Run the Project

Run commands from the project root directory (the folder containing
`data_loader.py`).

### Step 1: Check and clean the dataset

``` bash
python data_loader.py
```

This prints the missing-value report and cleaning report, checks the
remaining missing values, and saves the cleaned dataset to
`output/framingham_clean.csv`.

### Step 2: Run exploratory data analysis

``` bash
python eda.py
```

This prints descriptive statistics and group summaries and generates EDA
plots in `output/figures/`.

### Step 3: Run model evaluation

After creating `evaluation.py` in the project root and placing the
dataset at `dataset/fhs.csv`, run:

``` bash
python evaluation.py
```

This trains and evaluates the Logistic Regression classifier and saves
the evaluation metrics and figures.

`models.py` defines model classes and is imported by other project code;
it does not need to be run as a separate step for the evaluation script
above.

## 10. Understanding the Evaluation Metrics

  -----------------------------------------------------------------------
  Metric                              Meaning
  ----------------------------------- -----------------------------------
  Accuracy                            Fraction of test observations
                                      classified correctly.

  Precision                           Of observations predicted as CHD,
                                      the fraction that actually belong
                                      to the CHD class.

  Recall (sensitivity)                Of actual CHD observations, the
                                      fraction detected by the
                                      classifier.

  F1-score                            Harmonic mean of precision and
                                      recall.

  ROC-AUC                             Measures how well predicted
                                      probabilities rank positive cases
                                      above negative cases across
                                      classification thresholds.

  Confusion matrix                    Shows true negatives, false
                                      positives, false negatives, and
                                      true positives.
  -----------------------------------------------------------------------

For this dataset, the positive class is `TenYearCHD = 1`. A high
accuracy score alone can be misleading because the dataset contains
substantially more non-CHD observations than CHD observations.

## 11. Output Summary

After running the scripts, the generated output may look like this:

``` text
output/
├── framingham_clean.csv
├── model_evaluation.csv
└── figures/
    ├── histograms.png
    ├── boxplots_by_chd.png
    ├── chd_rate_by_factor.png
    ├── correlation_heatmap.png
    ├── confusion_matrix.png
    └── roc_curve_evaluation.png
```

The residual-diagnostic and odds-ratio plotting functions are available
in `eda.py`, but those figures are only generated when the corresponding
functions are called with an appropriate fitted model or odds-ratio
table.

## 12. Limitations

-   This project is intended for academic analysis and demonstration,
    not clinical use.
-   The target classes are imbalanced.
-   The current evaluation workflow should be improved to prevent
    preprocessing leakage before reporting final test performance.
-   The supplied `models.py` implements OLS linear regression; the
    classification evaluation is a separate scikit-learn Logistic
    Regression workflow.
-   Model performance depends on the data split, preprocessing,
    features, and classification threshold.

## 13. Author and Project Information

-   Project: Framingham Heart Study -- 10-Year CHD Risk Analysis
-   Group: Group 15 (as identified in the supplied Python source files)
-   Dataset: Framingham Heart Study CSV supplied with the project
