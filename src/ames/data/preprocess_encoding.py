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
