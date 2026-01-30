import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis


def feature_diagnostics(X):
    stats = pd.DataFrame(index=X.columns)
    stats["skew"] = X.apply(skew, nan_policy="omit")
    stats["kurtosis"] = X.apply(kurtosis, nan_policy="omit")
    stats["sparse_count"] = (X == 0).sum()
    stats["sparse_ratio"] = (X == 0).mean()
    stats["min"] = X.min()
    stats["max"] = X.max()
    stats["iqr"] = X.quantile(0.75) - X.quantile(0.25)
    stats["outlier_ratio"] = (
        (X < (X.quantile(0.25) - 1.5 * stats["iqr"]))
        | (X > (X.quantile(0.75) + 1.5 * stats["iqr"]))
    ).mean()
    return stats


def missing_count_and_ratio(df: pd.DataFrame):
    missings = pd.DataFrame(
        df.isna().sum().sort_values(ascending=False),
        columns=["Count"],
    )
    missings["ratio"] = np.round(missings / len(df), decimals=3)
    return missings
