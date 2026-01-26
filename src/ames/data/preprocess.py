from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.ensemble import RandomForestRegressor

# NUMERIC FEATURES
NUM_STRUCTURAL = [
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "GarageArea",
    "GarageCars",
    "MasVnrArea",
    "TotalBsmtSF",
]

NUM_UNKNOWN = ["BsmtFullBath", "BsmtHalfBath", "GarageYrBlt", "LotFrontage"]

# CATEGORICAL FEATURES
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


CAT_UNKNOWN = [
    "Electrical",
    "Exterior1st",
    "Exterior2nd",
    "Heating",
    "MSZoning",
    "PavedDrive",
    "SaleType",
    "Utilities",
]

CAT_ORDINAL_STRUCTURAL = ["GarageCondGarageQual"]

CAT_ORDINAL_UNKNOWN = ["KitchenQual"]

# SPECIAL
SPECIAL_NEIGHBORHOOD = ["Neighborhood"]
SPECIAL_FUNCTIONAL = ["Functional"]


num_structural_pipe = Pipeline(
    [("imputer", SimpleImputer(strategy="constant", fill_value=0))]
)
num_unknown_pipe = Pipeline(
    [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
)
cat_structural_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)
cat_unknown_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

kitchen_qual_categories = [["Po", "Fa", "TA", "Gd", "Ex"]]

cat_ordinal_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(categories=kitchen_qual_categories)),
    ]
)
functional_pipe = Pipeline(
    [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Typ")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)
neighborhood_pipe = Pipeline(
    [
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)
preprocessor = ColumnTransformer(
    transformers=[
        ("num_structural", num_structural_pipe, NUM_STRUCTURAL),
        ("num_unknown", num_unknown_pipe, NUM_UNKNOWN),
        ("cat_structural", cat_structural_pipe, CAT_STRUCTURAL),
        ("cat_unknown", cat_unknown_pipe, CAT_UNKNOWN),
        ("cat_ordinal", cat_ordinal_pipe, CAT_ORDINAL_UNKNOWN),
        ("functional", functional_pipe, SPECIAL_FUNCTIONAL),
        ("neighborhood", neighborhood_pipe, SPECIAL_NEIGHBORHOOD),
    ],
    remainder="drop",
)


model = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        ),
    ]
)
