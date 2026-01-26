import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def count_and_percent_for_missing_features(df: pd.DataFrame, dtypes=[]):
    features = df.select_dtypes(dtypes).columns
    missings = pd.DataFrame(
        df[features].isna().sum().sort_values(ascending=False),
        columns=["Count"],
    )
    missings["%"] = np.round(missings * 100 / len(df), decimals=2)
    return missings


def sparse_numeric_features(df: pd.DataFrame):
    # Sort features with more than 0 rows that contain 0
    sparsity = pd.DataFrame(
        (df.select_dtypes("number") == 0)
        .sum()
        .loc[lambda s: s > 0]
        .sort_values(ascending=False),
        columns=["Count"],
    )
    sparsity["%"] = np.round(sparsity * 100 / len(df), decimals=2)
    return sparsity


def missing_heatmap(df: pd.DataFrame):
    heatmap(df.isnull(), "Missing Values Heatmap")


def sparse_heatmap(df: pd.DataFrame):
    heatmap(df == 0, "Sparse Values Heatmap")


def heatmap(df: pd.DataFrame, title="Heatmap", figsize=(12, 6)):
    plt.figure(figsize=figsize)
    ax = sns.heatmap(df, cbar=False, cmap="viridis")
    plt.title(title)
    # Force all x-ticks to show
    ax.set_xticks(
        [i + 0.5 for i in range(len(df.columns))]
    )  # The 0.5 moves x-ticks into center of column
    ax.set_xticklabels(df.columns, rotation=45, ha="right", fontsize=8)

    # Control y-tick size too
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)

    plt.tight_layout()
    plt.show()
