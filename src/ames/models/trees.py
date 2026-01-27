from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from ames.data.preprocessing import gen_pipeline
from ames.data.selection import run_cross_val, grid_search


def cross_val_randomforest(X, y, n_splits, n_estimators):
    model = RandomForestRegressor(n_estimators=n_estimators)
    pipe = gen_pipeline(model)
    return run_cross_val(X, y, pipe, n_splits)


def cross_val_gradientboost(X, y, n_splits, n_estimators, learning_rate):
    model = GradientBoostingRegressor(
        n_estimators=n_estimators, learning_rate=learning_rate
    )
    pipe = gen_pipeline(model)
    return run_cross_val(X, y, pipe, n_splits)


def grid_search_randomforest(X, y, param_grid, n_splits):
    model = RandomForestRegressor()
    return grid_search(model, X, y, param_grid, n_splits)


def grid_search_gradientboost(X, y, param_grid, n_splits):
    model = GradientBoostingRegressor()
    return grid_search(model, X, y, param_grid, n_splits)
