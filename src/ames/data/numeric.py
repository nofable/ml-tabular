import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression, SelectKBest, f_regression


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


def make_mi_scores(X, y, discrete_features):
    mi_scores = mutual_info_regression(X, y, discrete_features=discrete_features)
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
