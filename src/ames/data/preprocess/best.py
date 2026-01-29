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
    FunctionTransformer,
)
from ames.data.features import gen_features_df, ORDINAL_MAPPINGS
from ames.data.preprocess.preprocessor import Preprocessor

BINARY = ["3SsnPorch", "BsmtFinSF2", "LowQualFinSF", "PoolArea"]
LOG_SCALE = ["1stFlrSF", "GrLivArea", "LotArea", "LotFrontage"]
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


# Custom Transformer to add in new features
def add_features(df: pd.DataFrame):
    data = df.copy()
    data["TotalSF"] = data["1stFlrSF"] + data["2ndFlrSF"] + data["TotalBsmtSF"]
    data["SqftPerRmAbvGr"] = data["TotalSF"] / (data["TotRmsAbvGrd"] + data["FullBath"])

    for feature in BINARY:
        has_key = f"has_{feature}"
        data[feature].fillna(0, inplace=True)
        data[has_key] = (data[feature] != 0).astype(int)
        data.drop(feature, axis=1, inplace=True)

    for feature in SPLIT:
        has_key = f"has_{feature}"
        split_key = f"split_{feature}"
        data[feature].fillna(0, inplace=True)
        data[has_key] = (data[feature] != 0).astype(int)
        data[split_key] = data[feature]
        data.drop(feature, axis=1, inplace=True)
    return data


class BestPreprocessor(Preprocessor):
    def __init__(self):
        self.features_df = gen_features_df()
        # Columns are:  "base_type", "sub_type", "ordinal", "has_missing", "encode"
        self.features_df = pd.concat(
            [
                self.features_df,
                pd.DataFrame(
                    [
                        ["num", "substantive", False, False, "std_scale"],
                        ["num", "substantive", False, False, "std_scale"],
                    ],
                    index=["TotalSF", "SqftPerRmAbvGr"],
                    columns=self.features_df.columns,
                ),
            ],
        )

        for feature in BINARY:
            has_key = f"has_{feature}"
            self.features_df = pd.concat(
                [
                    self.features_df,
                    pd.DataFrame(
                        [
                            ["num", "structural", False, False, "passthrough"],
                        ],
                        index=[has_key],
                        columns=self.features_df.columns,
                    ),
                ],
            )
            self.features_df.drop(feature, inplace=True)

        for feature in SPLIT:
            has_key = f"has_{feature}"
            split_key = f"split_{feature}"
            self.features_df = pd.concat(
                [
                    self.features_df,
                    pd.DataFrame(
                        [
                            ["num", "structural", False, False, "passthrough"],
                            ["num", "structural", False, False, "std_scale"],
                        ],
                        index=[has_key, split_key],
                        columns=self.features_df.columns,
                    ),
                ],
            )
            self.features_df.drop(feature, inplace=True)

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

        imp_num_const = SimpleImputer(strategy="constant", fill_value=0)
        imp_num_median = SimpleImputer(strategy="median", add_indicator=True)
        imp_cat_na = SimpleImputer(strategy="constant", fill_value="NA")
        imp_cat_unknown = SimpleImputer(strategy="constant", fill_value="Unknown")
        imp_cat_ord_na = SimpleImputer(strategy="constant", fill_value="NA")
        imp_cat_ord_most_frequent = SimpleImputer(
            strategy="most_frequent", add_indicator=True
        )

        return ColumnTransformer(
            transformers=[
                ("num_structural", imp_num_const, num_structural),
                ("num_substantive", imp_num_median, num_substantive),
                ("cat_structural", imp_cat_na, cat_structural),
                ("cat_substantive", imp_cat_unknown, cat_substantive),
                (
                    "cat_structural_ordinal",
                    imp_cat_ord_na,
                    cat_structural_ordinal,
                ),
                (
                    "cat_substantive_ordinal",
                    imp_cat_ord_most_frequent,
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
        standard_scale = features_df.query(
            'base_type == "num" and encode == "std_scale"'
        ).index
        cat_nominal = features_df.query('base_type == "cat" and ordinal == False').index
        cat_ordinal = features_df.query('base_type == "cat" and ordinal == True').index

        std_scale = StandardScaler()
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        categories = [ORDINAL_MAPPINGS[f] for f in cat_ordinal]
        cat_ord = OrdinalEncoder(categories=categories)

        return ColumnTransformer(
            transformers=[
                ("drop", "drop", drop),
                ("passthrough", "passthrough", passthrough),
                ("num_std", std_scale, standard_scale),
                ("cat_nominal", one_hot, cat_nominal),
                ("cat_ordinal", cat_ord, cat_ordinal),
            ],
            remainder="drop",
        )

    def gen_pipe(self, model):
        return Pipeline(
            steps=[
                ("add", FunctionTransformer(add_features, validate=False)),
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
