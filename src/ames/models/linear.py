from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from ames.data.selection import run_cross_val, grid_search


def cross_val_ols(X, y, preprocessor, cv_params):
    model = LinearRegression()
    return run_cross_val(model, X, y, preprocessor, cv_params)


def cross_val_lasso(X, y, preprocessor, params, cv_params):
    model = Lasso(**params)
    return run_cross_val(model, X, y, preprocessor, cv_params)


def grid_search_lasso(X, y, preprocessor, param_grid, cv_params):
    model = Lasso()
    return grid_search(model, X, y, preprocessor, param_grid, cv_params)


def cross_val_ridge(X, y, preprocessor, params, cv_params):
    model = Ridge(**params)
    return run_cross_val(model, X, y, preprocessor, cv_params)


def grid_search_ridge(X, y, preprocessor, param_grid, cv_params):
    model = Ridge()
    return grid_search(model, X, y, preprocessor, param_grid, cv_params)


def cross_val_elastic_net(X, y, preprocessor, params, cv_params):
    model = ElasticNet(**params)
    return run_cross_val(model, X, y, preprocessor, cv_params)


def grid_search_elastic_net(X, y, preprocessor, param_grid, cv_params):
    model = ElasticNet()
    return grid_search(model, X, y, preprocessor, param_grid, cv_params)
