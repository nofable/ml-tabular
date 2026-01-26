from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ALL_CAT = list(
    [
        "MSZoning",
        "Street",
        "Alley",
        "LotShape",
        "LandContour",
        "Utilities",
        "LotConfig",
        "LandSlope",
        "Neighborhood",
        "Condition1",
        "Condition2",
        "BldgType",
        "HouseStyle",
        "RoofStyle",
        "RoofMatl",
        "Exterior1st",
        "Exterior2nd",
        "MasVnrType",
        "ExterQual",
        "ExterCond",
        "Foundation",
        "BsmtQual",
        "BsmtCond",
        "BsmtExposure",
        "BsmtFinType1",
        "BsmtFinType2",
        "Heating",
        "HeatingQC",
        "CentralAir",
        "Electrical",
        "KitchenQual",
        "Functional",
        "FireplaceQu",
        "GarageType",
        "GarageFinish",
        "GarageQual",
        "GarageCond",
        "PavedDrive",
        "PoolQC",
        "Fence",
        "MiscFeature",
        "SaleType",
        "SaleCondition",
    ]
)

DROP = ["Id"]
PASSTHROUGH = [
    "missingindicator_GarageYrBlt",
    "missingindicator_LotFrontage",
]

NUM = [
    "MSSubClass",
    "LotFrontage",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageYrBlt",
    "GarageCars",
    "GarageArea",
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

# Repeated ordinal orderings
FIVE_PART_RATING = ["Po", "Fa", "TA", "Gd", "Ex"]
SIX_PART_RATING = ["NA", "Po", "Fa", "TA", "Gd", "Ex"]
BSMT_FIN_RATING = ["NA", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]

CAT_ORDINAL_MAPPINGS = {
    "BsmtCond": SIX_PART_RATING,
    "BsmtExposure": ["NA", "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": BSMT_FIN_RATING,
    "BsmtFinType2": BSMT_FIN_RATING,
    "BsmtQual": SIX_PART_RATING,
    "ExterCond": FIVE_PART_RATING,
    "ExterQual": FIVE_PART_RATING,
    "FireplaceQu": SIX_PART_RATING,
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "GarageCond": SIX_PART_RATING,
    "GarageFinish": ["NA", "Unf", "RFn", "Fin"],
    "GarageQual": SIX_PART_RATING,
    "HeatingQC": FIVE_PART_RATING,
    "KitchenQual": FIVE_PART_RATING,
    "LandSlope": ["Sev", "Mod", "Gtl"],
    "PavedDrive": ["N", "P", "Y"],
    "PoolQC": ["NA", "Fa", "TA", "Gd", "Ex"],
    "Utilities": ["ELO", "NoSeWa", "NoSewr", "AllPub"],
}

CAT_ORDINAL = list(CAT_ORDINAL_MAPPINGS.keys())
CAT_ORDINAL_VALUES = list(CAT_ORDINAL_MAPPINGS.values())

CAT_NOMINAL = list(
    [
        "BldgType",
        "Electrical",
        "CentralAir",
        "Condition1",
        "GarageType",
        "HouseStyle",
        "LotShape",
        "MasVnrType",
        "RoofStyle",
        "Fence",
        "SaleCondition",
        "Foundation",
        "Heating",
        "LotConfig",
        "Alley",
        "RoofMatl",
        "MiscFeature",
        "Neighborhood",
        "Exterior2nd",
        "Exterior1st",
        "LandContour",
        "Condition2",
        "SaleType",
        "Street",
        "MSZoning",
    ]
)

num_pipe = Pipeline([("num", StandardScaler())])

cat_nominal_pipe = Pipeline(
    [("cat_nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
)
cat_ordinal_pipe = Pipeline(
    [("cat_ordinal", OrdinalEncoder(categories=CAT_ORDINAL_VALUES))]
)

encode_preprocessor = ColumnTransformer(
    transformers=[
        ("drop", "drop", DROP),
        ("passthrough", "passthrough", PASSTHROUGH),
        ("num", num_pipe, NUM),
        ("cat_nominal", cat_nominal_pipe, CAT_NOMINAL),
        ("cat_ordinal", cat_ordinal_pipe, CAT_ORDINAL),
    ],
    remainder="drop",
)
