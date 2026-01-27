import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from ames.data.features import gen_features_df, ORDINAL_MAPPINGS

features_df = gen_features_df()
features_df.drop("GarageArea", inplace=True)
drop = features_df.query('encode == "drop"').index
passthrough = features_df.query('encode == "passthrough"').index
num = features_df.query('base_type == "num"').index
cat_nominal = features_df.query('base_type == "cat" and ordinal == False').index
cat_ordinal = features_df.query('base_type == "cat" and ordinal == True').index

# encode cat nominals with one-hot encoding
cat_nominal_pipe = Pipeline(
    [("cat_nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
)

# standard scale all numeric features that are not in drop or passthrough
num_pipe = Pipeline([("num", StandardScaler())])

categories = [ORDINAL_MAPPINGS[f] for f in cat_ordinal]
cat_ordinal_pipe = Pipeline([("cat_ordinal", OrdinalEncoder(categories=categories))])

encoder = ColumnTransformer(
    transformers=[
        ("drop", "drop", drop),
        ("passthrough", "passthrough", passthrough),
        ("num", num_pipe, num),
        ("cat_nominal", cat_nominal_pipe, cat_nominal),
        ("cat_ordinal", cat_ordinal_pipe, cat_ordinal),
    ],
    remainder="drop",
)

###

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
        ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
    ]
)

imputer = ColumnTransformer(
    transformers=[
        ("num_structural", num_structural_pipe, num_structural),
        ("num_substantive", num_substantive_pipe, num_substantive),
        ("cat_structural", cat_structural_pipe, cat_structural),
        ("cat_substantive", cat_substantive_pipe, cat_substantive),
        ("cat_structural_ordinal", cat_structural_ordinal_pipe, cat_structural_ordinal),
        (
            "cat_substantive_ordinal",
            cat_substantive_ordinal_pipe,
            cat_substantive_ordinal,
        ),
    ],
    remainder="drop",
    verbose_feature_names_out=False,
)


def preprocess(X):
    X = X.drop("GarageArea", axis=1)
    return X


def gen_pipe(model):
    return Pipeline(
        steps=[
            ("impute", imputer),
            ("encode", encoder),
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
