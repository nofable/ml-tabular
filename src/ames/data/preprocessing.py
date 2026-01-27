import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from ames.data.encode import encode_preprocessor
from ames.data.impute import impute_preprocessor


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
