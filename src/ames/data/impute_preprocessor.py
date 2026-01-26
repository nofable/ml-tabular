from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


NUM_NO_MISSING = [
    "Id",
    "MSSubClass",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
    "MoSold",
    "YrSold",
]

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

CAT_NO_MISSING = list(
    [
        "Street",
        "LotShape",
        "LandContour",
        "LotConfig",
        "LandSlope",
        "Neighborhood",
        "Condition1",
        "Condition2",
        "BldgType",
        "HouseStyle",
        "RoofStyle",
        "RoofMatl",
        "ExterQual",
        "ExterCond",
        "Foundation",
        "HeatingQC",
        "CentralAir",
        "SaleCondition",
    ]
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

# Impute with "NA"
cat_structural_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value="NA")),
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

# Impute with "NA"
cat_ordinal_structural_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value="NA")),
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
        ("num_no_missing", "passthrough", NUM_NO_MISSING),
        ("num_structural", num_structural_pipe, NUM_STRUCTURAL),
        ("num_substantive", num_substantive_pipe, NUM_SUBSTANTIVE),
        ("cat_no_missing", "passthrough", CAT_NO_MISSING),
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
