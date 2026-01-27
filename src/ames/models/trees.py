from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from ames.data.selection import run_cross_val, grid_search


def cross_val_randomforest(X, y, pipe_key, n_splits, n_estimators):
    model = RandomForestRegressor(n_estimators=n_estimators)
    return run_cross_val(model, X, y, pipe_key, n_splits)


def cross_val_gradientboost(X, y, pipe_key, n_splits, n_estimators, learning_rate):
    model = GradientBoostingRegressor(
        n_estimators=n_estimators, learning_rate=learning_rate
    )
    return run_cross_val(model, X, y, pipe_key, n_splits)


def grid_search_randomforest(X, y, pipe_key, param_grid, n_splits):
    model = RandomForestRegressor()
    return grid_search(model, X, y, pipe_key, param_grid, n_splits)


def grid_search_gradientboost(X, y, pipe_key, param_grid, n_splits):
    model = GradientBoostingRegressor()
    return grid_search(model, X, y, pipe_key, param_grid, n_splits)
