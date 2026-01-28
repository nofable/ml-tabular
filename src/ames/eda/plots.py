import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_regression


def plot_scatters(X, y, ylabel, figsize=(10, 10)):
    dim = int(np.ceil(np.sqrt(len(X.columns))))  # calculate dimensions of plot
    fig, axs = plt.subplots(dim, dim, sharey=True)
    plt.rcParams.update({"font.size": 8})
    fig.set_figwidth(figsize[0])
    fig.set_figheight(figsize[1])
    fig.set_constrained_layout(constrained=True)
    axs = axs.flatten()
    for col, ax in zip(X.columns, axs):
        ax.scatter(X[col], y, s=0.05)
        ax.set_xlabel(col)
    axs[0].set_ylabel(ylabel)


def make_mi_scores(X, y):
    mi_scores = mutual_info_regression(X, y)
    mi_scores = pd.Series(mi_scores, name="MI Scores", index=X.columns)
    mi_scores = mi_scores.sort_values(ascending=False)
    return mi_scores


def plot_mi_scores(scores):
    scores = scores.sort_values(ascending=True)
    width = np.arange(len(scores))
    ticks = list(scores.index)
    plt.barh(width, scores)
    plt.yticks(width, ticks)
    plt.title("MI Scores for features")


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
