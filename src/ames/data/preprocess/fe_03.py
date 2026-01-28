import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    RobustScaler,
    FunctionTransformer,
)
from ames.data.features import gen_features_df, ORDINAL_MAPPINGS
from ames.data.preprocess.preprocessor import Preprocessor

DROP = ["Id", "MiscVal", "MoSold", "YrSold"]
LOG_SCALE = ["1stFlrSF", "GrLivArea", "LotArea", "LotFrontage"]
STD_SCALE = [
    "BedroomAbvGr",
    "BsmtFullBath",
    "BsmtHalfBath",
    "Fireplaces",
    "FullBath",
    "GarageCars",
    "GarageYrBlt",
    "HalfBath",
    "KitchenAbvGr",
    "OverallCond",
    "OverallQual",
    "TotRmsAbvGrd",
    "YearBuilt",
    "YearRemodAdd",
]
ROBUST_SCALE = ["BsmtUnfSF"]
BINARY = ["3SsnPorch", "BsmtFinSF2", "LowQualFinSF", "PoolArea"]
SPLIT = [
    "2ndFlrSF",
    "BsmtFinSF1",
    "EnclosedPorch",
    "GarageArea",
    "MasVnrArea",
    "OpenPorchSF",
    "ScreenPorch",
    "TotalBsmtSF",
    "WoodDeckSF",
]
MAKE_CAT = ["MSSubClass"]


class Fe03Preprocessor(Preprocessor):
    def __init__(self):
        self.features_df = gen_features_df()

    def modify(self, data: pd.DataFrame):
        for feature in DROP:
            self.features_df.loc[feature, "encode"] = "drop"
        for feature in LOG_SCALE:
            self.features_df.loc[feature, "encode"] = "log_scale"
        for feature in STD_SCALE:
            self.features_df.loc[feature, "encode"] = "std_scale"
        for feature in ROBUST_SCALE:
            self.features_df.loc[feature, "encode"] = "robust_scale"
        for feature in BINARY:
            has_key = f"has_{feature}"
            self.features_df = pd.concat(
                [
                    self.features_df,
                    pd.DataFrame(
                        [
                            [True, "num", "structural", False, False, "passthrough"],
                        ],
                        index=[has_key],
                        columns=self.features_df.columns,
                    ),
                ],
            )
            data[feature].fillna(0, inplace=True)
            data[has_key] = (data[feature] != 0).astype(int)
            data.drop(feature, axis=1, inplace=True)
            self.features_df.drop(feature, inplace=True)

        for feature in SPLIT:
            has_key = f"has_{feature}"
            split_key = f"split_{feature}"
            self.features_df = pd.concat(
                [
                    self.features_df,
                    pd.DataFrame(
                        [
                            [True, "num", "structural", False, False, "default"],
                            [True, "num", "structural", False, False, "std_scale"],
                        ],
                        index=[has_key, split_key],
                        columns=self.features_df.columns,
                    ),
                ],
            )
            data[feature].fillna(0, inplace=True)
            data[has_key] = (data[feature] != 0).astype(int)
            data[split_key] = data[feature]
            data.drop(feature, axis=1, inplace=True)
            self.features_df.drop(feature, inplace=True)
            print(feature)

        for feature in MAKE_CAT:
            self.features_df.loc[feature, "base_type"] = "cat"
            self.features_df.loc[feature, "ordinal"] = False
        return data

    def gen_imputer(self):
        features_df = self.features_df
        num_structural = features_df.query(
            'base_type == "num" and sub_type == "structural"'
        ).index
        num_substantive = features_df.query(
            'base_type == "num" and sub_type == "substantive"'
        ).index
        cat_structural = features_df.query(
            'base_type == "cat" and sub_type == "structural" and ordinal == False'
        ).index
        cat_substantive = features_df.query(
            'base_type == "cat" and sub_type == "substantive" and ordinal == False'
        ).index
        cat_structural_ordinal = features_df.query(
            'base_type == "cat" and sub_type == "structural" and ordinal == True'
        ).index
        cat_substantive_ordinal = features_df.query(
            'base_type == "cat" and sub_type == "substantive" and ordinal == True'
        ).index

        # Impute missing with 0
        num_structural_pipe = Pipeline(
            [("imputer", SimpleImputer(strategy="constant", fill_value=0))]
        )

        # Impute with median and add indicator feature.
        num_substantive_pipe = Pipeline(
            [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
        )

        # Impute with "NA"
        cat_structural_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="NA")),
            ]
        )

        # Impute with "Unknown"
        cat_substantive_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ]
        )

        # Impute with "NA"
        cat_structural_ordinal_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="NA")),
            ]
        )

        # Impute with Most Frequent value
        cat_substantive_ordinal_pipe = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent", add_indicator=True),
                ),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("num_structural", num_structural_pipe, num_structural),
                ("num_substantive", num_substantive_pipe, num_substantive),
                ("cat_structural", cat_structural_pipe, cat_structural),
                ("cat_substantive", cat_substantive_pipe, cat_substantive),
                (
                    "cat_structural_ordinal",
                    cat_structural_ordinal_pipe,
                    cat_structural_ordinal,
                ),
                (
                    "cat_substantive_ordinal",
                    cat_substantive_ordinal_pipe,
                    cat_substantive_ordinal,
                ),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )

    def gen_encoder(self):
        features_df = self.features_df
        drop = features_df.query('encode == "drop"').index
        passthrough = features_df.query('encode == "passthrough"').index
        std_scaler = features_df.query('encode == "std_scale"').index
        log_scaler = features_df.query('encode == "log_scale"').index
        robust_scaler = features_df.query('encode == "robust_scale"').index

        cat_nominal = features_df.query('base_type == "cat" and ordinal == False').index
        cat_ordinal = features_df.query('base_type == "cat" and ordinal == True').index

        log_transformer = FunctionTransformer(np.log1p, validate=True)

        std_scaler_pipe = Pipeline([("std_scaler", StandardScaler())])
        log_scaler_pipe = Pipeline([("log_scaler", log_transformer)])
        robust_scaler_pipe = Pipeline([("robust_scaler", RobustScaler())])

        # encode cat nominals with one-hot encoding
        cat_nominal_pipe = Pipeline(
            [
                (
                    "cat_nominal",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                )
            ]
        )

        categories = [ORDINAL_MAPPINGS[f] for f in cat_ordinal]
        cat_ordinal_pipe = Pipeline(
            [("cat_ordinal", OrdinalEncoder(categories=categories))]
        )

        return ColumnTransformer(
            transformers=[
                ("drop", "drop", drop),
                ("passthrough", "passthrough", passthrough),
                ("std_scaler", std_scaler_pipe, std_scaler),
                ("log_scaler", log_scaler_pipe, log_scaler),
                ("robust_scaler", robust_scaler_pipe, robust_scaler),
                ("cat_nominal", cat_nominal_pipe, cat_nominal),
                ("cat_ordinal", cat_ordinal_pipe, cat_ordinal),
            ],
            remainder="drop",
        )

    def gen_pipe(self, model):
        return Pipeline(
            steps=[
                ("impute", self.gen_imputer()),
                ("encode", self.gen_encoder()),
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
