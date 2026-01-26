# Missing Value Categorisation

**These are the features with missing values, analysed in both the training and test data**.
```
Alley, BsmtCond, BsmtExposure, BsmtFinSF1, BsmtFinSF2, BsmtFinType1, BsmtFinType2, BsmtFullBath, BsmtHalfBath, BsmtQual, BsmtUnfSF, Electrical, Exterior1st, Exterior2nd, Fence, FireplaceQu, Functional, GarageArea, GarageCars, GarageCond, GarageFinish, GarageQual, GarageType, GarageYrBlt, KitchenQual, LotFrontage, MasVnrArea, MasVnrType, MiscFeature, MSZoning, PoolQC, SaleType, TotalBsmtSF, Utilities
```

Since this is a closed ML study, we just need to consider missing value strategies for these features:

## Numeric
#### Numeric - Structural (absence = 0)
*Think: There just might not be a garage.*
**Impute with `0`.**
BsmtFinSF1
BsmtFinSF2
BsmtUnfSF
GarageArea
GarageCars
MasVnrArea
TotalBsmtSF

#### Numeric - True Measurement (missing = unknown)
*Think: Even if missing, could just be 0, so missing means something.*
**Impute with Median. Add missing indicator.**
BsmtFullBath
BsmtHalfBath
GarageYrBlt
LotFrontage

## Categorical 
#### Categorical - Structural (Absence = "None")
*Think: There just might not be a alley.*
**Impute with "None".**
Alley
BsmtCond
BsmtExposure
BsmtFinType1
BsmtFinType2
BsmtQual
Fence
FireplaceQu
GarageFinish
GarageType
MasVnrType
MiscFeature
PoolQC

#### Categorical - Nominal (missing = unknown)
*Think: There is no good reason this isn't filled...*
**Impute with "Unknown". Add missing indicator.**
Electrical		
Exterior1st
Exterior2nd
Heating	
MSZoning
PavedDrive		
SaleType
Utilities

#### Categorical, Ordinal - Structural (Absence = "None")
*Think: There is an implicit order of categories.*
*Think: There might just not be an alley.*
**Impute with "None"**
GarageCond
GarageQual

#### Categorical, Ordinal - Nominal (missing = unknown)
*Think: There is an implicit order of categories.*
*Think: There really should be a value here...*
**Impute with mode. add missing indicator**	
KitchenQual

#### Other
Neighborhood: one-hot encode due to importance. add missing indicator.
Functional: Fill with string "Typ" (desc suggests to default to Typ).
	
