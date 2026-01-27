from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
)
from sklearn.tree import DecisionTreeRegressor
from ames.data.selection import run_cross_val, grid_search


def cross_val_randomforest(X, y, preprocessor, n_splits, n_estimators, max_depth):
    model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth)
    return run_cross_val(model, X, y, preprocessor, n_splits)


def grid_search_randomforest(X, y, preprocessor, param_grid, n_splits):
    model = RandomForestRegressor()
    return grid_search(model, X, y, preprocessor, param_grid, n_splits)


def cross_val_gradientboost(
    X, y, preprocessor, n_splits, n_estimators, learning_rate, max_depth
):
    model = GradientBoostingRegressor(
        n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth
    )
    return run_cross_val(model, X, y, preprocessor, n_splits)


def grid_search_gradientboost(X, y, preprocessor, param_grid, n_splits):
    model = GradientBoostingRegressor()
    return grid_search(model, X, y, preprocessor, param_grid, n_splits)


def cross_val_adaboost(X, y, preprocessor, n_splits, n_estimators, learning_rate):
    model = AdaBoostRegressor(
        loss="square",
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        estimator=DecisionTreeRegressor(max_depth=3),
    )
    return run_cross_val(model, X, y, preprocessor, n_splits)


def grid_search_adaboost(X, y, preprocessor, param_grid, n_splits):
    model = AdaBoostRegressor(
        loss="square", estimator=DecisionTreeRegressor(max_depth=3)
    )
    return grid_search(model, X, y, preprocessor, param_grid, n_splits)
