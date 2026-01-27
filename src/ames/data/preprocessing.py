import numpy as np
from sklearn.model_selection import cross_val_score, KFold
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from ames.data.encode_preprocessor import encode_preprocessor
from ames.data.impute_preprocessor import impute_preprocessor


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
