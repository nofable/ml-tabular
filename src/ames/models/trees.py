from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, KFold
from ames.data.preprocessing import gen_pipeline, run_cross_val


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


def grid_search_gradientboost(X, y, param_grid, n_splits):
    # Create base model
    model = GradientBoostingRegressor()

    # Create pipeline
    pipe = gen_pipeline(model)

    # Set up cross-validation
    cv = KFold(n_splits=n_splits, shuffle=False, random_state=None)

    # Create GridSearchCV
    grid_search = GridSearchCV(
        pipe,
        param_grid,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,  # Use all CPU cores
        verbose=1,  # Show progress
    )

    # Fit the grid search
    grid_search.fit(X, y)

    return (
        grid_search.best_estimator_,
        grid_search.best_params_,
        -grid_search.best_score_,
    )
