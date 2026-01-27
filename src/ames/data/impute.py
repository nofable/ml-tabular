from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from ames.data.features import features_df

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

impute_preprocessor = ColumnTransformer(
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
