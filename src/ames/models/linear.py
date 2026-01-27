from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from ames.data.preprocessing import gen_pipeline
from ames.data.selection import run_cross_val


def cross_val_ols(X, y, n_splits):
    model = LinearRegression()
    pipe = gen_pipeline(model)
    return run_cross_val(X, y, pipe, n_splits)


def cross_val_lasso(X, y, alpha, n_splits):
    model = Lasso(alpha=alpha)
    pipe = gen_pipeline(model)
    return run_cross_val(X, y, pipe, n_splits)


def cross_val_ridge(X, y, alpha, n_splits):
    model = Ridge(alpha=alpha)
    pipe = gen_pipeline(model)
    return run_cross_val(X, y, pipe, n_splits)


def cross_val_elastic_net(X, y, alpha, l1_ratio, n_splits):
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
    pipe = gen_pipeline(model)
    return run_cross_val(X, y, pipe, n_splits)
