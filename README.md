# Cardiovascular Disease Risk Analysis Using Regression in Python

AAI 551 course project, Group 15: Vedhesh Kamaraj, Likith Kanumuri, Zack Gao

---

## 1. Project Description

### Overview

Cardiovascular disease is the leading cause of death in the U.S.
Clinicians and researchers need transparent and efficient models that quantify how patients' features like age, blood pressure, cholesterol, smoking and diabetes change a patient's risk. 


We applied a workflow to real data from the Framingham Heart Study. The workflow answers two questions:

1. **Linear regression:** which clinical factors explain a participant's systolic blood
   pressure (`sysBP`)?
2. **Logistic regression:** which factors predict coronary heart disease within 10 years
   (`TenYearCHD`), and how well can we predict it?

### Dataset

- **Source:** Framingham heart study dataset on Kaggle:
  https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset,
  saved in this repository as `dataset/fhs.csv`.
- **Size:** 4,240 participants, 16 columns, made up of 15 predictors and 1 target.
- **Target:** `TenYearCHD` (0 = no CHD in 10 years, 1 = CHD). The classes are
  imbalanced: 3,596 participants are 0 and 644 are 1.
- **Predictors:** `male`, `age`, `education`, `currentSmoker`, `cigsPerDay`, `BPMeds`,
  `prevalentStroke`, `prevalentHyp`, `diabetes`, `totChol`, `sysBP`, `diaBP`, `BMI`,
  `heartRate`, `glucose`.
- **Missing values:** seven columns have gaps (`glucose`, `education`, `BPMeds`,
  `totChol`, `cigsPerDay`, `BMI`, `heartRate`). The cleaning step fills them with the
  column median.

### Functionality

| # | Feature | Where |
|---|---|---|
| 1 | Load the CSV, check the column schema, report missing values, remove duplicates, fill missing values with medians, save the cleaned CSV | `data_loader.py` |
| 2 | Exploratory Data Analysis: descriptive statistics, group means with Welch t-tests, histograms, box plots, CHD-rate bar charts, correlation heatmap | `eda.py` |
| 3 | Simple and multiple linear regression of `sysBP` (statsmodels OLS): coefficient table, R-sqaured, adjusted R-sqaured, F-test, AIC | `models.py` |
| 4 | Logistic regression of `TenYearCHD`: coefficients, z-tests, p-values, deviance, McFadden R-sqaured | `models.py` |
| 5 | Multicollinearity check (VIF) and recursive backward elimination by AIC | `models.py` |
| 6 | 10-fold cross-validation: RMSE and R-squared for linear models; accuracy, sensitivity, precision and log loss for logistic models; compares classification thresholds (0.5 and 0.15) | `evaluation.py` |
| 7 | Ranking of models: `sorted(models)` puts the model with the lowest cross-validation error first | `models.py` (`__lt__`) |
| 8 | End-to-end analysis with results and figures | `main.ipynb` |

---

## 2. Project File Structure

```text
aai-551-course-project/     # Group 15
├── main.ipynb              # Main notebook
├── data_loader.py          # Loading, schema checks, cleaning, saving the clean CSV
├── eda.py                  # Exploratory Data Analysis
├── models.py               # RegressionModel class and its two subclasses, VIF, feature selection
├── evaluation.py           # k-fold generator, metrics, cross-validation, results table
├── tests/
│   └── test_pytest.py      # Pytest
├── dataset/
│   └── fhs.csv             # Input dataset
├── output/                 #### DO NOT REMOVE! ####
│   ├── framingham_clean.csv
│   ├── model_demo_results.pdf
│   ├── model_results.csv
│   └── figures/            #### DO NOT REMOVE! ####
│       ├── histograms.png
│       ├── boxplots_by_chd.png
│       ├── chd_rate_by_factor.png
│       ├── correlation_heatmap.png
│       └── simple_regression_sysBP_age.png
├── requirements.txt        # Python packages to install
└── README.md
```

### Modules

| Module | Main contents |
|---|---|
| `data_loader.py` | Column constants; `DataValidationError`; `load_data`, `validate_columns`, `missing_value_report`, `clean_data`, `numeric_columns`, |
| `eda.py` | `descriptive_stats`, `group_summary`, `plot_histograms`, `plot_boxplots`, `plot_bar_charts`, `plot_correlation_heatmap`, `plot_simple_regression` (scatter plot with fitted line and 95% confidence band) |
| `models.py` | `RegressionModel` (parent class), `LinearRegressionModel`, `LogisticRegressionModel`; `significance_stars`, `compute_vif`, `stepwise_selection`, `backward_eliminate`, `save_text_to_pdf` |
| `evaluation.py` | `kfold_indices` (generator), `regression_metrics`, `confusion_matrix`, `classification_metrics`, `k_fold_cross_validate`, `cv_table` |
| `main.ipynb` | 1. Load and clean. 2. EDA. 3. Linear regression of `sysBP` (simple, multiple, VIF, cross-validation). 4. Logistic regression of `TenYearCHD` and feature selection. 5. Cross-validation, Pytest |

---

## 3. Dependencies and Environment

| Item | Version used |
|---|---|
| Python | 3.11 (tested with 3.11.16; 3.11 or newer recommended) |
| numpy | 2.4 |
| pandas | 3.1 |
| matplotlib | 3.11 |
| seaborn | 0.13 |
| scipy | 1.17 |
| statsmodels | 0.15 |
| pytest | 9.2 |
| ipykernel | 7.4 |


**Jupyter kernel:** `main.ipynb` uses the **Python 3 (ipykernel)** kernel (kernel
name `python3`, Python 3.11). Run it with the kernel from the project's `.venv`
virtual environment, so the notebook uses the packages installed below.

### Installation on Windows (PowerShell 7 Recommended)

1. Install Python 3.11 or newer (optional if already installed)
2. Open PowerShell and go to the project folder:
   ```powershell
   cd path/to/aai-551-course-project
   ```
3. Create and activate a virtual environment (Optional):
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   or
   ```powershell
   .venv\Scripts\activate
   ```
   If PowerShell blocks the activation script, run this once, then activate again:
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
4. Install the dependencies:
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
5. Register the environment as a Jupyter kernel:
   ```powershell
   python -m ipykernel install --user --name cardio-analysis --display-name "cardio-analysis"
   ```
6. Install Jupyter (optional if already installed)
   ```powershell
   python -m pip install notebook
   ```

### Installation on macOS

1. Install Python 3.11 or newer (optional if already installed)
2. Go to the project folder:
   ```bash
   cd path/to/aai-551-course-project
   ```
3. Create and activate a virtual environment (optional):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
4. Install the dependencies:
   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
5. Register the environment as a Jupyter kernel (optional if without venv):
   ```bash
   python -m ipykernel install --user --name cardio-analysis --display-name "cardio-analysis"
   ```
6. Install Jupyter (optional if already installed)
   `python -m pip install notebook`.

---

## 4. How to Run the Program

**Run everything from the project root folder** (the folder containing `data_loader.py`). 

The data and output paths (`./dataset/fhs.csv`, `./output`) are 
relative to that folder. 

Activate the virtual environment first (optional if without venv)

Windows
`.venv\Scripts\Activate.ps1`

Mac
`source .venv/bin/activate`.

### Run the main notebook

**In PyCharm**
1. Open the project folder.
2. Settings -> Python -> Interpreter: choose the `.venv` interpreter.
3. Open `main.ipynb` and click **Run All**.

**In the browser (Jupyter Notebook)**
1. From the project root, with the environment active, run:
   ```bash
   jupyter notebook main.ipynb
   ```
2. Kernel -> Change Kernel -> **cardio-analysis**.
3. Run -> Run All Cells.

The main notebook does the following:
1. Loads `dataset/fhs.csv`, prints the missing-value report, cleans the data and saves
   `output/framingham_clean.csv`.
2. Shows descriptive statistics and saves four EDA figures to `output/figures/`.
3. Fits the simple (`sysBP ~ age`) regression and plots it, fits the multiple linear regression, checks VIF,
   cross-validates both models and picks the better one.
4. Fits the full logistic regression for `TenYearCHD` and runs backward elimination by AIC.
5. Cross-validates the logistic model at thresholds 0.5 and 0.15.
6. Runs the pytest from the last cell.
---

## 5. How the Project Requirements Are Met

### Part 1 (all 10 components required)

| # | Requirement | How our project meets it |
|---|---|---|
| 1 | Two related classes with constructors, attributes, methods and instances | `models.py`: the parent class `RegressionModel` has a constructor (`__init__`), attributes (`features`, `target`, `coef`, `p_values`, ...) and methods (`fit`, `summary`, `aic`, `clone`, ...). `LinearRegressionModel` and `LogisticRegressionModel` inherit from it and override `fit_statsmodels`, `predict`, .... The notebook creates and uses instances of both subclasses. |
| 2 | Two meaningful functions | In `data_loader.py`: `load_data`, `clean_data`, `missing_value_report`; In `models.py`: `compute_vif`, `stepwise_selection`, `backward_eliminate`; In `evaluation.py`: `k_fold_cross_validate`, `classification_metrics`, `regression_metrics`; In `eda.py`: plot functions. |
| 3 | Two advanced libraries | **pandas** for CSV IO, cleaning and result tables. **NumPy** for arrays. **statsmodels** fits the  models and computes VIF. **matplotlib/seaborn** draw figures and the PDF report. |
| 4 | Two exception-handling scenarios and two pytest tests | **Exceptions:**  1. `load_data` catches pandas' `EmptyDataError` and raises a `DataValidationError`. `validate_columns` raises `DataValidationError` when columns are missing or there are no rows. A missing file raises `FileNotFoundError`. 2. `confusion_matrix` catches `ValueError`/`TypeError` from non-numeric labels and raises a `TypeError`. Other checks: `NotFittedError` when a model is used before `fit()`; **Pytest** (`tests/test_pytest.py`): `test_load_data_has_expected_shape` and `test_eq_and_lt_operators`. |
| 5 | Meaningful data I/O | Reads `dataset/fhs.csv`. Writes `output/framingham_clean.csv`, four PNG figures in `output/figures/` and `output/model_demo_results.pdf`. |
| 6 | Two loops and two if statements | **1. for:** fold loop in `kfold_indices` and `k_fold_cross_validate`, imputation loop in `clean_data`, plot loops in `eda.py`, candidate-feature loops in feature selection. **2. while:** in `stepwise_selection`. **1. if:** `if`/`elif` chain in `significance_stars`, the base cases of `backward_eliminate`, the checks in `validate_columns`, 2. the choice between linear and logistic metrics in `k_fold_cross_validate`. |
| 7 | Two mutable and two immutable types | **Mutable:** lists (`self.features`, `folds`, `history`), dicts (`coefficients`, `cleaning_report`), sets (feature sets in `stepwise_selection` and `backward_eliminate`). **Immutable:** tuples (`REQUIRED_COLUMNS`, `PREDICTORS`, `BINARY_COLUMNS`), strings (`TARGET`, model names), ints and floats (`n_obs`, AIC, metrics). |
| 8 | `__str__()` and one more operator overload | `RegressionModel.__str__` prints an R-style coefficient table with significance stars and fit statistics. `__eq__` treats two models as equal if they have the same feature set and coefficients. `__lt__` ranks models by cross-validation error (falling back to AIC), so `sorted(models)[0]` is the best model. |
| 9 | Docstrings, header information and comments | Every module starts with a docstring header. Each class and function has a docstring directly below its definition, and inline comments explain the statistical steps. |
| 10 | `__name__` | `data_loader.py`, `eda.py`, `models.py` and `evaluation.py` each end with `if __name__ == "__main__":` and a short test. Each file works both as an import and as a script. |

### Part 2 (at least 4 required; 6 implemented)

| # | Component | Where we applied it |
|---|---|---|
| 1 | Comprehension | Generator expression building `PREDICTORS` and list comprehensions in `validate_columns` and `numeric_columns` (`data_loader.py`); dict comprehension in `cv_table` (`evaluation.py`). |
| 2 | Built-in modules | `math` (`math.isclose` in `__eq__`, `math.sqrt` for RMSE). |
| 3 | Generator function | `kfold_indices` in `evaluation.py` yields `(train, test)` index pair per fold. |
| 4 | Special function | `zip` pairs coefficient names with estimates (`RegressionModel.coefficients`) and pairs axes with columns in every plot function. |
| 5 | Set operations | `stepwise_selection` and `backward_eliminate` use set difference (`features - {feature}`), union (`current \| {feature}`). |
| 6 | Recursion | `backward_eliminate` removes the feature which has lowers AIC, calls itself on the smaller set until AIC stops improving. |

---

## 6. Results Summary

These results come from the saved run of `main.ipynb`:

- **Linear regression (`sysBP`):** the full multiple-regression model has a lower 10-fold
  cross-validated RMSE than the simple `sysBP ~ age` model, so `sorted()` selects it as
  the best linear model.
- **Logistic regression (`TenYearCHD`):** backward elimination by AIC keeps `male`,
  `age`, `cigsPerDay`, `prevalentStroke`, `prevalentHyp`, `totChol`, `sysBP` and
  `glucose`.
- **Threshold choice:** because only about 15% of participants develop CHD, a 0.5
  threshold can not predict CHD well. With a 0.15 threshold, 10-fold cross-validation gives
  about 67% accuracy, 68% sensitivity and 27% precision. That trade-off fits screening,
  since missing a true case (false negative) is much worse than a false positive alert.

---

## 7. Authors and Contributions

Likith Kanumuri (lkanumur@stevens.edu, 20039418): 
Evaluations and documentation.

Vedhesh Kamaraj (vanandha@stevens.edu, 20032947):
Regression models, presentation preparation, recording and editing.

Zack Gao (zgao33@stevens.edu, 20041581):
Data loading, EDA, Regression models, evaluation. 

## 8. Project Video - YouTube Unlisted Link
https://youtu.be/jmqU3VMu3Eg?si=sqs3fUZSRFGyPrSv

