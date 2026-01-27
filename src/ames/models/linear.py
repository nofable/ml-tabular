from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from ames.data.selection import run_cross_val


def cross_val_ols(X, y, pipe_key, n_splits):
    model = LinearRegression()
    return run_cross_val(model, X, y, pipe_key, n_splits)


def cross_val_lasso(X, y, pipe_key, alpha, n_splits):
    model = Lasso(alpha=alpha)
    return run_cross_val(model, X, y, pipe_key, n_splits)


def cross_val_ridge(X, y, pipe_key, alpha, n_splits):
    model = Ridge(alpha=alpha)
    return run_cross_val(model, X, y, pipe_key, n_splits)


def cross_val_elastic_net(X, y, pipe_key, alpha, l1_ratio, n_splits):
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
    return run_cross_val(model, X, y, pipe_key, n_splits)
