from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
)
from sklearn.tree import DecisionTreeRegressor
from ames.data.selection import run_cross_val, grid_search


def cross_val_randomforest(X, y, preprocessor, params, cv_params):
    model = RandomForestRegressor(**params)
    return run_cross_val(model, X, y, preprocessor, cv_params)


def grid_search_randomforest(X, y, preprocessor, param_grid, cv_params):
    model = RandomForestRegressor()
    return grid_search(model, X, y, preprocessor, param_grid, cv_params)


def cross_val_gradientboost(X, y, preprocessor, params, cv_params):
    model = GradientBoostingRegressor(**params)
    return run_cross_val(model, X, y, preprocessor, cv_params)


def grid_search_gradientboost(X, y, preprocessor, param_grid, cv_params):
    model = GradientBoostingRegressor()
    return grid_search(model, X, y, preprocessor, param_grid, cv_params)


def cross_val_adaboost(X, y, preprocessor, params, cv_params):
    model = AdaBoostRegressor(
        **params,
        loss="square",
        estimator=DecisionTreeRegressor(max_depth=3),
    )
    return run_cross_val(model, X, y, preprocessor, cv_params)


def grid_search_adaboost(X, y, preprocessor, param_grid, cv_params):
    model = AdaBoostRegressor(
        loss="square", estimator=DecisionTreeRegressor(max_depth=3)
    )
    return grid_search(model, X, y, preprocessor, param_grid, cv_params)
