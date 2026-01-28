import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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


def count_and_percent_for_missing_features(df: pd.DataFrame, dtypes):
    features = df.select_dtypes(dtypes).columns
    missings = pd.DataFrame(
        df[features].isna().sum().sort_values(ascending=False),
        columns=["Count"],
    )
    missings["%"] = np.round(missings * 100 / len(df), decimals=2)
    return missings
