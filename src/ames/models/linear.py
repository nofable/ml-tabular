import numpy as np
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.model_selection import cross_val_score, KFold
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from ames.data.encode_preprocessor import encode_preprocessor
from ames.data.impute_preprocessor import impute_preprocessor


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


def gen_pipeline(model):
    return Pipeline(
        steps=[
            ("impute", impute_preprocessor),
            ("encode", encode_preprocessor),
            (
                "model",
                TransformedTargetRegressor(
                    regressor=model,
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
            ),
        ],
    ).set_output(
        transform="pandas",
    )  # key to make the output of each step a pandas DataFrame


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
