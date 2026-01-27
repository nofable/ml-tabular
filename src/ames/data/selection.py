from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from ames.data.preprocess.selector import select_pipe


def run_cross_val(model, X, y, pipe_key, n_splits):
    pipe = select_pipe(pipe_key)(model)
    cv = KFold(n_splits=n_splits, shuffle=False, random_state=None)
    cv_scores = cross_val_score(
        pipe,
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error",
    )

    return -cv_scores.mean()


def grid_search(model, X, y, pipe_key, param_grid, n_splits):
    pipe = select_pipe(pipe_key)(model)

    cv = KFold(n_splits=n_splits, shuffle=False, random_state=None)

    search = GridSearchCV(
        pipe,
        param_grid,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,  # Use all CPU cores
        verbose=1,  # Show progress
    )

    search.fit(X, y)

    return (
        search.best_estimator_,
        search.best_params_,
        -search.best_score_,
    )
