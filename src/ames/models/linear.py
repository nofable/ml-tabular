from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from ames.data.selection import run_cross_val


def cross_val_ols(X, y, preprocessor, n_splits):
    model = LinearRegression()
    return run_cross_val(model, X, y, preprocessor, n_splits)


def cross_val_lasso(X, y, preprocessor, alpha, n_splits):
    model = Lasso(alpha=alpha)
    return run_cross_val(model, X, y, preprocessor, n_splits)


def cross_val_ridge(X, y, preprocessor, alpha, n_splits):
    model = Ridge(alpha=alpha)
    return run_cross_val(model, X, y, preprocessor, n_splits)


def cross_val_elastic_net(X, y, preprocessor, alpha, l1_ratio, n_splits):
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
    return run_cross_val(model, X, y, preprocessor, n_splits)
