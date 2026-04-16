"""statsmodels Logit — coefficients, p-values, odds ratios, pseudo-R²."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import statsmodels.api as sm


def fit_statsmodels(
    X_train: np.ndarray, y_train: np.ndarray, feature_names: List[str]
):
    """Fit a statsmodels Logit with a constant term.

    Returns the fitted results object so the caller can introspect further.
    """
    X_with_const = sm.add_constant(X_train, has_constant="add")
    model = sm.Logit(y_train.astype(float), X_with_const)
    # method='bfgs' is more robust on standardized features than 'newton'.
    results = model.fit(disp=False, method="bfgs", maxiter=200)
    results._feature_names = ["const"] + list(feature_names)
    return results


def summary_to_dataframe(results) -> pd.DataFrame:
    """Tidy coefficient table: name, coef, std_err, z, p_value, odds_ratio,
    CI lower / upper."""
    names = getattr(results, "_feature_names", None)
    if names is None:
        names = [f"x{i}" for i in range(len(results.params))]
    conf = results.conf_int()
    df = pd.DataFrame(
        {
            "feature": names,
            "coef": np.asarray(results.params),
            "std_err": np.asarray(results.bse),
            "z": np.asarray(results.tvalues),
            "p_value": np.asarray(results.pvalues),
            "odds_ratio": np.exp(np.asarray(results.params)),
            "ci_low": np.asarray(conf)[:, 0],
            "ci_high": np.asarray(conf)[:, 1],
        }
    )
    return df


def write_stats_report(results, path: str) -> None:
    """Write a human-readable report combining the statsmodels summary
    and the tidy coefficient table."""
    table = summary_to_dataframe(results)
    pseudo_r2 = float(results.prsquared)  # McFadden pseudo R²
    llf = float(results.llf)
    llnull = float(results.llnull)
    with open(path, "w") as f:
        f.write("=" * 78 + "\n")
        f.write("Logistic Regression — statsmodels inference report\n")
        f.write("=" * 78 + "\n\n")
        f.write(str(results.summary()))
        f.write("\n\n")
        f.write(f"McFadden pseudo-R² : {pseudo_r2:.4f}\n")
        f.write(f"Log-likelihood     : {llf:.4f}\n")
        f.write(f"Null log-likelihood: {llnull:.4f}\n\n")
        f.write("Tidy coefficient table (with odds ratios)\n")
        f.write("-" * 78 + "\n")
        f.write(table.to_string(index=False, float_format=lambda v: f"{v:9.4f}"))
        f.write("\n")
