from sklearn.model_selection import cross_val_score, KFold, GridSearchCV
from ames.data.preprocessing import gen_pipeline


def run_cross_val(X, y, pipe, n_splits):
    cv = KFold(n_splits=n_splits, shuffle=False, random_state=None)
    cv_scores = cross_val_score(
        pipe,
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error",
    )

    return -cv_scores.mean()


def grid_search(model, X, y, param_grid, n_splits):
    pipe = gen_pipeline(model)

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
