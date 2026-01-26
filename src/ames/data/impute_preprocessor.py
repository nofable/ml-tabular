from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Numeric structural (missing = lack of feature)
NUM_STRUCTURAL = [
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "GarageArea",
    "GarageCars",
    "MasVnrArea",
    "TotalBsmtSF",
]

# Impute missing with 0
num_structural_pipe = Pipeline(
    [("imputer", SimpleImputer(strategy="constant", fill_value=0))]
)

# Numeric substantive (ie. missing = unknown value)
NUM_SUBSTANTIVE = ["BsmtFullBath", "BsmtHalfBath", "GarageYrBlt", "LotFrontage"]

# Impute with median and add indicator feature.
num_substantive_pipe = Pipeline(
    [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
)

# Categorical structural (missing = lack of feature)
CAT_STRUCTURAL = [
    "Alley",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "BsmtQual",
    "Fence",
    "FireplaceQu",
    "GarageFinish",
    "GarageType",
    "MasVnrType",
    "MiscFeature",
    "PoolQC",
]

# Impute with "None"
cat_structural_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
    ]
)

# Categorical nominal (ie. missing = unknown value)
CAT_NOMINAL = [
    "Electrical",
    "Exterior1st",
    "Exterior2nd",
    "Heating",
    "MSZoning",
    "PavedDrive",
    "SaleType",
    "Utilities",
]

# Impute with "Unknown"
cat_nominal_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ]
)

# Categorical ordinal structural (missing = lack of feature)
CAT_ORDINAL_STRUCTURAL = ["GarageCond", "GarageQual"]

# Impute with "None"
cat_ordinal_structural_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
    ]
)

# Categorical ordinal substantive (missing = lack of feature)
CAT_ORDINAL_SUBSTANTIVE = ["KitchenQual"]

# Impute with Most Frequent value
cat_ordinal_substantive_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
    ]
)

CUSTOM_NEIGHBORHOOD = ["Neighborhood"]

CUSTOM_FUNCTIONAL = ["Functional"]
# Impute with "Typ" for the `Functional` feature
functional_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Typ")),
    ]
)

impute_preprocessor = ColumnTransformer(
    transformers=[
        ("num_structural", num_structural_pipe, NUM_STRUCTURAL),
        ("num_substantive", num_substantive_pipe, NUM_SUBSTANTIVE),
        ("cat_structural", cat_structural_pipe, CAT_STRUCTURAL),
        ("cat_nominal", cat_nominal_pipe, CAT_NOMINAL),
        ("cat_ordinal_structural", cat_ordinal_structural_pipe, CAT_ORDINAL_STRUCTURAL),
        (
            "cat_ordinal_substantive",
            cat_ordinal_substantive_pipe,
            CAT_ORDINAL_SUBSTANTIVE,
        ),
        ("functional", functional_pipe, CUSTOM_FUNCTIONAL),
    ],
    remainder="drop",
    verbose_feature_names_out=False,
)
