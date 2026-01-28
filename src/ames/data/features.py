import pandas as pd

# nb. Doesn't include SalePrice
ORIG_FEATURES = [
    "1stFlrSF",
    "2ndFlrSF",
    "3SsnPorch",
    "Alley",
    "BedroomAbvGr",
    "BldgType",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtFinType1",
    "BsmtFinType2",
    "BsmtFullBath",
    "BsmtHalfBath",
    "BsmtQual",
    "BsmtUnfSF",
    "CentralAir",
    "Condition1",
    "Condition2",
    "Electrical",
    "EnclosedPorch",
    "ExterCond",
    "Exterior1st",
    "Exterior2nd",
    "ExterQual",
    "Fence",
    "FireplaceQu",
    "Fireplaces",
    "Foundation",
    "FullBath",
    "Functional",
    "GarageArea",
    "GarageCars",
    "GarageCond",
    "GarageFinish",
    "GarageQual",
    "GarageType",
    "GarageYrBlt",
    "GrLivArea",
    "HalfBath",
    "Heating",
    "HeatingQC",
    "HouseStyle",
    "Id",
    "KitchenAbvGr",
    "KitchenQual",
    "LandContour",
    "LandSlope",
    "LotArea",
    "LotConfig",
    "LotFrontage",
    "LotShape",
    "LowQualFinSF",
    "MasVnrArea",
    "MasVnrType",
    "MiscFeature",
    "MiscVal",
    "MoSold",
    "MSSubClass",
    "MSZoning",
    "Neighborhood",
    "OpenPorchSF",
    "OverallCond",
    "OverallQual",
    "PavedDrive",
    "PoolArea",
    "PoolQC",
    "RoofMatl",
    "RoofStyle",
    "SaleCondition",
    "SaleType",
    "ScreenPorch",
    "Street",
    "TotalBsmtSF",
    "TotRmsAbvGrd",
    "Utilities",
    "WoodDeckSF",
    "YearBuilt",
    "YearRemodAdd",
    "YrSold",
]

# numeric
ORIG_ALL_NUM = [
    "1stFlrSF",
    "2ndFlrSF",
    "3SsnPorch",
    "BedroomAbvGr",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtFullBath",
    "BsmtHalfBath",
    "BsmtUnfSF",
    "EnclosedPorch",
    "Fireplaces",
    "FullBath",
    "GarageArea",
    "GarageCars",
    "GarageYrBlt",
    "GrLivArea",
    "HalfBath",
    "Id",
    "KitchenAbvGr",
    "LotArea",
    "LotFrontage",
    "LowQualFinSF",
    "MasVnrArea",
    "MiscVal",
    "MoSold",
    "MSSubClass",
    "OpenPorchSF",
    "OverallCond",
    "OverallQual",
    "PoolArea",
    "ScreenPorch",
    "TotalBsmtSF",
    "TotRmsAbvGrd",
    "WoodDeckSF",
    "YearBuilt",
    "YearRemodAdd",
    "YrSold",
]

# categorical
ORIG_ALL_CAT = [
    "Alley",
    "BldgType",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "BsmtQual",
    "CentralAir",
    "Condition1",
    "Condition2",
    "Electrical",
    "ExterCond",
    "Exterior1st",
    "Exterior2nd",
    "ExterQual",
    "Fence",
    "FireplaceQu",
    "Foundation",
    "Functional",
    "GarageCond",
    "GarageFinish",
    "GarageQual",
    "GarageType",
    "Heating",
    "HeatingQC",
    "HouseStyle",
    "KitchenQual",
    "LandContour",
    "LandSlope",
    "LotConfig",
    "LotShape",
    "MasVnrType",
    "MiscFeature",
    "MSZoning",
    "Neighborhood",
    "PavedDrive",
    "PoolQC",
    "RoofMatl",
    "RoofStyle",
    "SaleCondition",
    "SaleType",
    "Street",
    "Utilities",
]

# structural (ie. missing = not present)
STRUCTURAL = [
    "2ndFlrSF",
    "3SsnPorch",
    "Alley",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtFinType1",
    "BsmtFinType2",
    "BsmtQual",
    "BsmtUnfSF",
    "Condition1",
    "Condition2",
    "EnclosedPorch",
    "Fence",
    "FireplaceQu",
    "Fireplaces",
    "GarageArea",
    "GarageCars",
    "GarageCond",
    "GarageFinish",
    "GarageQual",
    "GarageType",
    "MasVnrArea",
    "MasVnrType",
    "MiscFeature",
    "MiscVal",
    "OpenPorchSF",
    "PoolArea",
    "PoolQC",
    "ScreenPorch",
    "TotalBsmtSF",
    "WoodDeckSF",
    "YearRemodAdd",
]

# substantive (ie. missing = unknown value)
SUBSTANTIVE = [
    "1stFlrSF",
    "BedroomAbvGr",
    "BldgType",
    "BsmtFullBath",
    "BsmtHalfBath",
    "CentralAir",
    "Electrical",
    "ExterCond",
    "Exterior1st",
    "Exterior2nd",
    "ExterQual",
    "Foundation",
    "FullBath",
    "Functional",
    "GarageYrBlt",
    "GrLivArea",
    "HalfBath",
    "Heating",
    "HeatingQC",
    "HouseStyle",
    "Id",
    "KitchenAbvGr",
    "KitchenQual",
    "LandContour",
    "LandSlope",
    "LotArea",
    "LotConfig",
    "LotFrontage",
    "LotShape",
    "LowQualFinSF",
    "MoSold",
    "MSSubClass",
    "MSZoning",
    "Neighborhood",
    "OverallCond",
    "OverallQual",
    "PavedDrive",
    "RoofMatl",
    "RoofStyle",
    "SaleCondition",
    "SaleType",
    "Street",
    "TotRmsAbvGrd",
    "Utilities",
    "YearBuilt",
    "YrSold",
]

# No missing values across training and test data
NO_MISSING = [
    "1stFlrSF",
    "2ndFlrSF",
    "3SsnPorch",
    "BedroomAbvGr",
    "BldgType",
    "CentralAir",
    "Condition1",
    "Condition2",
    "EnclosedPorch",
    "ExterCond",
    "ExterQual",
    "Fireplaces",
    "Foundation",
    "FullBath",
    "GrLivArea",
    "HalfBath",
    "HeatingQC",
    "HouseStyle",
    "Id",
    "KitchenAbvGr",
    "LandContour",
    "LandSlope",
    "LotArea",
    "LotConfig",
    "LotShape",
    "LowQualFinSF",
    "MiscVal",
    "MoSold",
    "MSSubClass",
    "Neighborhood",
    "OpenPorchSF",
    "OverallCond",
    "OverallQual",
    "PoolArea",
    "RoofMatl",
    "RoofStyle",
    "SaleCondition",
    "ScreenPorch",
    "Street",
    "TotRmsAbvGrd",
    "WoodDeckSF",
    "YearBuilt",
    "YearRemodAdd",
    "YrSold",
]

ORDINAL = [
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "BsmtQual",
    "ExterCond",
    "ExterQual",
    "FireplaceQu",
    "Functional",
    "GarageCond",
    "GarageFinish",
    "GarageQual",
    "HeatingQC",
    "KitchenQual",
    "LandSlope",
    "PavedDrive",
    "PoolQC",
    "Utilities",
]

# Added by the impute
MISSING_INDICATORS = [
    "missingindicator_GarageYrBlt",
    "missingindicator_LotFrontage",
]

# Encode directives
DROP = ["Id"]

PASSTHROUGH = [
    "missingindicator_GarageYrBlt",
    "missingindicator_LotFrontage",
]

# Repeated ordinal orderings
FIVE_PART_RATING = ["Po", "Fa", "TA", "Gd", "Ex"]
SIX_PART_RATING = ["NA", "Po", "Fa", "TA", "Gd", "Ex"]
BSMT_FIN_RATING = ["NA", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]

ORDINAL_MAPPINGS = {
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

ORDINAL_VALUES = list(ORDINAL_MAPPINGS.values())

assert set(ORIG_FEATURES) == set(ORIG_ALL_CAT).union(set(ORIG_ALL_NUM))
assert set(ORIG_ALL_CAT).intersection(set(ORIG_ALL_NUM)) == set()
print(set(ORIG_FEATURES).difference(set(STRUCTURAL).union(set(SUBSTANTIVE))))
assert set(ORIG_FEATURES) == set(STRUCTURAL).union(set(SUBSTANTIVE))
assert set(STRUCTURAL).intersection(set(SUBSTANTIVE)) == set()
assert set(ORDINAL) == set(ORDINAL_MAPPINGS.keys())


# Create a Features Database which can be queried for usage in Column Transformers and elsewhere
# ---
# computed: True or False (when not part of the ORIG_FEATURES. eg one hot columns or missing indicators)
# base_type: "num" or "cat"
# sub_type:  "structural" or "substantive"
# ordinal: True or False (for base_type "cat" only)
# has_missing: True or False
# encode: "default", "drop", "passthrough", "custom", "log_scale", "std_scale", "robust_scale", "split", "binary"
def gen_features_df():
    features_df = pd.DataFrame(
        [],
        columns=[
            "computed",
            "base_type",
            "sub_type",
            "ordinal",
            "has_missing",
            "encode",
        ],
        index=ORIG_FEATURES,
    )
    for feature in ORIG_FEATURES:
        features_df.loc[feature, "computed"] = False
    for feature in MISSING_INDICATORS:
        features_df.loc[feature, "computed"] = True

    for feature in ORIG_ALL_CAT:
        features_df.loc[feature, "base_type"] = "cat"
    for feature in ORIG_ALL_NUM:
        features_df.loc[feature, "base_type"] = "num"

    for feature in STRUCTURAL:
        features_df.loc[feature, "sub_type"] = "structural"
    for feature in SUBSTANTIVE:
        features_df.loc[feature, "sub_type"] = "substantive"

    for feature in NO_MISSING:
        features_df.loc[feature, "has_missing"] = False
    for feature in set(ORIG_FEATURES).difference(set(NO_MISSING)):
        features_df.loc[feature, "has_missing"] = True

    for feature in ORDINAL:
        features_df.loc[feature, "ordinal"] = True
    for feature in set(ORIG_FEATURES).difference(set(ORDINAL)):
        features_df.loc[feature, "ordinal"] = False

    for feature in ORIG_FEATURES:
        features_df.loc[feature, "encode"] = "default"
    for feature in DROP:
        features_df.loc[feature, "encode"] = "drop"
    for feature in PASSTHROUGH:
        features_df.loc[feature, "encode"] = "passthrough"
    return features_df
