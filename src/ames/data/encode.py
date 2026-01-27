from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from ames.data.features import features_df, ORDINAL_MAPPINGS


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

encode_preprocessor = ColumnTransformer(
    transformers=[
        ("drop", "drop", drop),
        ("passthrough", "passthrough", passthrough),
        ("num", num_pipe, num),
        ("cat_nominal", cat_nominal_pipe, cat_nominal),
        ("cat_ordinal", cat_ordinal_pipe, cat_ordinal),
    ],
    remainder="drop",
)
