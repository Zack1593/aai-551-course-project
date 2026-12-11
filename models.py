"""
models.py - linear and logistic regression models.

Author: Group 15
Date: 2026-11
Description:
    2 Models: linear and logistic regression
    statsmodels fits the models and computes the statistics
    summary(): standard errors, test statistics, p-values and AIC.
    Two models have the same interface.
    VIF and two AIC feature selection functions
    (stepwise and recursive backward elimination).
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.backends.backend_pdf import PdfPages
from statsmodels.stats.outliers_influence import variance_inflation_factor

from data_loader import OUTPUT_PATH


# ================================ Helpers
def sigmoid(z):
    """Logistic function 1 / (1 + e^-z), keep between 0 and 1."""
    z = np.clip(np.asarray(z, dtype=float), -500, 500)  # avoid overflow in exp
    p = 1.0 / (1.0 + np.exp(-z))
    return np.clip(p, 1e-15, 1 - 1e-15)


def significance_stars(p):
    """Return the significance code for a p-value."""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    elif p < 0.1:
        return "."
    else:
        return ""


class NotFittedError(RuntimeError):
    """Raised when a model is used before calling fit()"""


# ================================ Base class
class RegressionModel:
    """Base class will be inherited by linear and logistic models.

    Parameters:
        features (list of str): Names of the predictor columns
        target (str): Name of the outcome column
        name (str, optional): Display name. Default: "target ~ feature1 + feature2 + ...".
    """

    stat_name = "stat"  # "t" for linear, "z" for logistic

    def __init__(self, features, target="y", name=None):
        self.features = list(features)
        if len(self.features) == 0:
            raise ValueError("A model needs at least one feature.")
        self.target = target
        if name is None:
            name = f"{target} ~ {' + '.join((self.features))}"
        self.name = name

        # Filled in by fit()
        self.results = None  # The fitted statsmodels results object
        self.coef = None  # [intercept, slope1, slope2, ...]
        self.std_err = None
        self.stat = None
        self.p_values = None
        self.log_likelihood = None
        self.n_obs = 0
        self.cv_error = None  # set by evaluation.k_fold_cross_validate

    def clone(self):
        """Return a new, unfitted model with the same features."""
        return type(self)(self.features, self.target, self.name)

    @property
    def param_names(self):
        """Names of the coefficients: Intercept: features."""
        return ["Intercept"] + self.features

    def check_fitted(self):
        """Raise error if fit() has not been called"""
        if self.coef is None:
            raise NotFittedError(type(self).__name__ + " is not fitted yet")

    def get_X(self, X):
        """Return the feature columns of X as a 2D array"""
        if isinstance(X, pd.DataFrame):
            X = X[self.features]
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if np.isnan(X).any():
            raise ValueError("X contains missing values.")
        return X

    def add_intercept(self, X):
        """Add a column of 1s in front of X."""
        ones = np.ones((len(X), 1))
        return np.hstack([ones, X])

    def fit(self, X, y):
        """Fit the model to features X and outcome y."""
        X = self.get_X(X)
        y = np.asarray(y, dtype=float)
        design = self.add_intercept(X)

        self.n_obs = len(y)
        self.x_mean = X.mean(axis=0)  # For risk calculator
        self.x_std = X.std(axis=0, ddof=1)  # For standardized coefficients
        self.y_std = np.std(y, ddof=1)

        # Each subclass picks the model
        self.results = self.fit_statsmodels(design, y)

        # statsmodels computed the coefficient table
        self.coef = np.asarray(self.results.params)
        self.std_err = np.asarray(self.results.bse)
        self.stat = np.asarray(self.results.tvalues)  # t (OLS) or z (logit)
        self.p_values = np.asarray(self.results.pvalues)
        self.log_likelihood = self.results.llf
        self.save_extra_results(y)
        return self

    # Functions will be implemented in subclasses
    def fit_statsmodels(self, design, y):
        """Fit and return a statsmodels result object"""
        raise NotImplementedError

    def save_extra_results(self, y):
        """Store model-specific statistics"""

    def predict(self, X):
        """Return predictions"""
        raise NotImplementedError

    @property
    def coefficients(self):
        """Dictionary of coefficient name: estimate"""
        self.check_fitted()
        return dict(zip(self.param_names, self.coef))

    def n_aic_params(self):
        """Number of parameters counted by AIC"""
        return len(self.param_names)

    @property
    def aic(self):
        """Akaike information criterion: -2 * log-likelihood + 2 * (number of parameters)"""
        self.check_fitted()
        return -2 * self.log_likelihood + 2 * self.n_aic_params()

    def standardized_coefficients(self):
        """Slope for a one-standard-deviation change in each feature"""
        self.check_fitted()
        result = {}
        for i in range(len(self.features)):
            result[self.features[i]] = self.coef[i + 1] * self.x_std[i]
        return result

    def summary(self):
        """Return the coefficient table as a DataFrame."""
        self.check_fitted()
        table = pd.DataFrame({
            "estimate": self.coef,
            "std_error": self.std_err,
            f"{self.stat_name}_value": self.stat,
            "p_value": self.p_values,
        }, index=self.param_names)
        table.index.name = "term"
        return table

    def fit_statistics(self):
        """Numbers printed under the table"""
        return ["n = " + str(self.n_obs), f"AIC = {self.aic:.2f}"]

    def __str__(self):
        """Print the model"""
        if self.coef is None:
            return f"{type(self).__name__} ({self.name}) not fitted"
        header = f"{'term':<16}{'estimate':>12}{'std.err':>12}{self.stat_name + ' value':>10}{'p-value':>12}"
        line = "-" * (len(header) + 4)
        lines = [type(self).__name__ + ": " + self.name, header, line]
        for i in range(len(self.coef)):
            stars = significance_stars(self.p_values[i])
            lines.append(f"{self.param_names[i]:<16}{self.coef[i]:>12.5f}{self.std_err[i]:>12.5f}"
                         f"{self.stat[i]:>10.3f}{self.p_values[i]:>12.4g} {stars}")
        lines.append(line)
        lines.append(" | ".join(self.fit_statistics()))
        lines.append("Significant codes: *** <0.001  ** <0.01  * <0.05  . <0.1")
        return "\n".join(lines)

    def __eq__(self, other):
        """Models are equal if they have the same features and coefficients."""
        if type(self) != type(other):
            return False
        if set(self.features) != set(other.features):
            return False
        if self.coef is None or other.coef is None:
            return self.coef is None and other.coef is None
        a = self.coefficients
        b = other.coefficients
        for name in a:
            if not math.isclose(a[name], b[name], rel_tol=1e-6, abs_tol=1e-9):
                return False
        return True

    def __lt__(self, other):
        """A model is less than another if its cross-validated error is lower
        """
        # If cross-validation has not been run, AIC is compared
        if self.cv_error is not None and other.cv_error is not None:
            return self.cv_error < other.cv_error
        return self.aic < other.aic


# ================================ Linear regression
class LinearRegressionModel(RegressionModel):
    """Ordinary least squares regression. Uses statsmodels OLS"""

    stat_name = "t"

    def fit_statsmodels(self, design, y):
        """Fit ordinary least squares."""
        return sm.OLS(y, design).fit()

    def save_extra_results(self, y):
        """Store R-squared, the F test, residuals and diagnostics."""
        res = self.results
        self.fitted_values = np.asarray(res.fittedvalues)
        self.residuals = np.asarray(res.resid)
        self.sigma2 = res.scale  # estimated error variance
        self.r_squared = res.rsquared
        self.adj_r_squared = res.rsquared_adj
        self.f_stat = res.fvalue
        self.f_p_value = res.f_pvalue

        # Diagnostics: hat values, standardized residuals, Cook's distance
        influence = res.get_influence()
        self.leverage = influence.hat_matrix_diag
        self.std_residuals = influence.resid_studentized_internal
        self.cooks_distance = influence.cooks_distance[0]

    def predict(self, X):
        """Return the predicted value for each row of X."""
        self.check_fitted()
        return self.results.predict(self.add_intercept(self.get_X(X)))

    def standardized_coefficients(self):
        """Beta weights: SD change in y for a one SD change in each feature."""
        result = super().standardized_coefficients()
        for name in result:
            result[name] = result[name] / self.y_std
        return result

    def n_aic_params(self):
        """Count the error variance as a parameter."""
        return len(self.param_names) + 1

    def fit_statistics(self):
        """Numbers printed under the coefficient table."""
        return ["n = " + str(self.n_obs),
                f"R-squared = {self.r_squared:.4f}",
                f"adj. R-squared = {self.adj_r_squared:.4f}",
                f"sigma = {math.sqrt(self.sigma2):.3f}",
                f"F = {self.f_stat:.2f} (p = {self.f_p_value:.3g})",
                f"AIC = {self.aic:.2f}"]


# ================================ Logistic regression
class LogisticRegressionModel(RegressionModel):
    """
    Logistic regression for a 0/1 outcome.
    Uses statsmodels Logit, fitted by maximum likelihood
    """

    stat_name = "z"
    max_iter = 100

    def fit_statsmodels(self, design, y):
        """Fit logistic regression."""
        if not set(np.unique(y)) <= {0.0, 1.0}:
            raise ValueError("Logistic regression needs a 0/1 outcome.")
        return sm.Logit(y, design).fit(method="newton", maxiter=self.max_iter, disp=False)

    def save_extra_results(self, y):
        """Store deviance, pseudo R-squared and convergence information."""
        res = self.results
        self.converged = res.mle_retvals["converged"]
        self.n_iter = res.mle_retvals["iterations"]
        self.deviance = -2 * res.llf
        self.null_deviance = -2 * res.llnull
        self.pseudo_r2 = res.prsquared  # McFadden R²
        self.fitted_values = np.asarray(res.predict())

    def predict_proba(self, X):
        """Return the probability that the outcome is 1 for each row of X."""
        self.check_fitted()
        prob = self.results.predict(self.add_intercept(self.get_X(X)))
        return np.clip(prob, 1e-15, 1 - 1e-15)

    def predict(self, X, threshold=0.5):
        """Return 0/1 predictions: 1 when the probability is at least threshold."""
        if threshold <= 0 or threshold >= 1:
            raise ValueError("threshold must be between 0 and 1.")
        return (self.predict_proba(X) >= threshold).astype(int)

    def odds_ratios(self):
        """Dictionary of feature: odds ratio, exp(coefficient)."""
        self.check_fitted()
        return {name: math.exp(b) for name, b in self.coefficients.items() if name != "Intercept"}

    def fit_statistics(self):
        """Numbers printed under the coefficient table."""
        return ["n = " + str(self.n_obs),
                f"null deviance = {self.null_deviance:.2f}",
                f"residual deviance = {self.deviance:.2f}",
                f"McFadden R-squared = {self.pseudo_r2:.4f}",
                f"AIC = {self.aic:.2f}",
                f"iterations = {self.n_iter}"]


# ================================ Multicollinearity & feature selection
def compute_vif(df, cols):
    """Variance inflation factor (VIF) for each column.
    VIF = 1 / (1 - R-squared)
    A VIF above 5 suggests that column is strongly collinear
    """
    cols = list(cols)
    if len(cols) < 2:
        raise ValueError("VIF needs at least two columns.")
    # Intercept column is required
    design = sm.add_constant(df[cols].to_numpy(dtype=float), has_constant="add")
    vifs = {}
    for i in range(len(cols)):
        vifs[cols[i]] = variance_inflation_factor(design, i + 1)
    return pd.Series(vifs, name="VIF").sort_values(ascending=False)


def in_column_order(features, X):
    """Return the list of features. In the same order as X."""
    return [col for col in X.columns if col in features]


def fit_aic(model_class, features, X, y, target):
    """Fit a model on the given features. Return AIC."""
    model = model_class(in_column_order(features, X), target)
    model.fit(X, y)
    return model.aic


def backward_eliminate(features, X, y, model_class=LinearRegressionModel, target="y",
                       current_aic=None, history=None):
    """Recursive backward elimination by AIC.

    Try removing each feature.
    If the best removal lowers AIC, remove that feature and call the function again on the smaller set.
    Stop when no removal improves AIC.

    Returns
        selected_features,
        final_aic,
        history: list of (removed_feature, aic_after_removal)
    """
    features = set(features)
    if history is None:
        history = []
    if current_aic is None:
        current_aic = fit_aic(model_class, features, X, y, target)
    if len(features) == 1:  # base case: only one feature left
        return in_column_order(features, X), current_aic, history

    # Find the feature with removal gives the lowest AIC
    best_feature = None
    best_aic = math.inf
    for feature in features:
        aic = fit_aic(model_class, features - {feature}, X, y, target)  # set difference
        if aic < best_aic:
            best_feature = feature
            best_aic = aic

    if best_aic >= current_aic:  # base case: no improvement
        return in_column_order(features, X), current_aic, history

    history.append((best_feature, best_aic))
    return backward_eliminate(features - {best_feature}, X, y, model_class, target, best_aic, history)


def stepwise_selection(X, y, candidates, model_class=LinearRegressionModel, target="y", start=None):
    """Stepwise AIC selection in both directions

    Each round try adding every unused feature and dropping every current feature,
    then makes the single change that lowers AIC the most.
    While loop stops when no change lowers AIC.

    Returns:
        selected_features
        final_aic
        history: list of (action, feature, aic)
    """
    all_features = set(candidates)
    if start is None:
        current = set(all_features)
    else:
        current = set(start)
    current_aic = fit_aic(model_class, current, X, y, target)
    history = []

    improved = True
    while improved:
        best_action = None
        best_feature = None
        best_aic = current_aic

        # Try add each feature not in the model
        for feature in all_features - current:
            aic = fit_aic(model_class, current | {feature}, X, y, target)  # set union
            if aic < best_aic:
                best_action, best_feature, best_aic = "add", feature, aic

        # Try drop each feature in the model
        if len(current) > 1:
            for feature in current:
                aic = fit_aic(model_class, current - {feature}, X, y, target)
                if aic < best_aic:
                    best_action, best_feature, best_aic = "drop", feature, aic

        if best_action is None:
            improved = False
        else:
            if best_action == "add":
                current.add(best_feature)
            else:
                current.remove(best_feature)
            current_aic = best_aic
            history.append((best_action, best_feature, best_aic))

    return in_column_order(current, X), current_aic, history


def save_text_to_pdf(text, path, lines_per_page=45):
    """Write plain text to a PDF file"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = text.splitlines()
    with PdfPages(path) as pdf:
        for start in range(0, len(lines), lines_per_page):
            page_text = "\n".join(lines[start:start + lines_per_page])
            fig = plt.figure(figsize=(11, 8.5))  # US letter landscape
            fig.text(0.05, 0.95, page_text, family="monospace", fontsize=8, va="top")
            pdf.savefig(fig)
            plt.close(fig)
    return path


if __name__ == "__main__":
    # Small demo on test data (known true coefficients).
    rng = np.random.default_rng(0)
    n = 1000
    demo = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n),
                         "noise": rng.normal(size=n)})
    demo["y"] = 2.0 + 1.5 * demo["x1"] - 0.7 * demo["x2"] + rng.normal(scale=0.5, size=n)
    demo["event"] = rng.binomial(1, sigmoid(-0.5 + 1.2 * demo["x1"]))

    ols = LinearRegressionModel(["x1", "x2", "noise"], "y").fit(demo, demo["y"])
    logit = LogisticRegressionModel(["x1", "x2"], "event").fit(demo, demo["event"])
    kept = backward_eliminate(["x1", "x2", "noise"], demo, demo["y"])[0]

    # Build the report, print and save to PDF
    parts = [
        str(ols),
        "",
        str(logit),
        "",
        f"Odds ratios: {logit.odds_ratios()}",
        "VIF:",
        str(compute_vif(demo, ["x1", "x2", "noise"])),
        f"Backward elimination keeps: {kept}",
    ]
    report = "\n".join(parts)
    print(report)
    save_text_to_pdf(report, f"{OUTPUT_PATH}/model_demo_results.pdf")
    print("\nPdf saved to ./output")
