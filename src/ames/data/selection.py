from sklearn.model_selection import cross_val_score, KFold, GridSearchCV


def run_cross_val(model, X, y, preprocessor, cv_params):
    pipe = preprocessor.gen_pipe(model)
    cv = KFold(**cv_params, shuffle=False, random_state=None)
    cv_scores = cross_val_score(
        pipe,
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error",
    )

    return -cv_scores.mean()


def grid_search(
    model,
    X,
    y,
    preprocessor,
    param_grid,
    cv_params,
):
    pipe = preprocessor.gen_pipe(model)
    cv = KFold(**cv_params, shuffle=False, random_state=None)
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
