# EDA Numeric Features

#### High feature-feature correlation
Looking at the correlation between features in the training data, we can see a few features that might contain almost duplicate predictive information.
<img src="../media/eda_03_feature_corr.png" />

- `GarageArea` with `GarageCars` scores `0.88`. Not altogether surprising.
- `1stFlrSF` with `TotalBsmtSF` scores `0.82`. Given buildings tend to go up vertically-ish, again this is not surprising.
- `TotalRmsAbvGrd` with `GrLivArea` scores `0.83`. Self-explanatory.
- `GarageYrBlt` with `YearBuilt` scores `0.83`. Self explanatory.

This data might inform possible feature engineering strategies, for example:
- combining all surface areas into a total surface area.
- Dropping `GarageCars` or `GarageArea` due to high correlation.

No decisions made yet, just ideas for now... 

#### Categoricals in disguise
Just looking at the scatters between numeric features and the target SalePrice,
it is evident that:
- `MSSubClass` is really a categorical in disguise.
- `MoSold` and `YrSold` are also categorical in disguise.

<img src="../media/eda_03_categorics_in_disguise.png" />

For `MSSubClass`, this makes sense. The data encodes meaning with numbers, but upon inspection, there is no ordinality between numbers.

For `MoSold` and `YrSold`, intuitively we can quickly grasp that the month in which a property was sold should have no real correlation with the sale price.

There is an argument that the `YrSold` could be more informative, perhaps people live for longer in nicer properties, but the training data suggests no correlation.

| Feature      | Possible Encoding                |
| ------------ | -------------------------------- |
| `MoSold`     | One-hot / cyclic encoding        |
| `YrSold`     | Ordinal - 2006 / target encoding |
| `MSSubClass` | One-hot                          |

#### MI and f_regression
Running MI and f_regression over the training set indicates which features might be strong predictors of SalePrice.
The intersection of the two modes of analysis is:
- `1stFlrSF`
- `2ndFlrSF`
- `Fireplaces`
- `FullBath`
- `GrLivArea`
- `OverallQual`
- `TotRmsAbvGrd`
- `WoodDeckSF`
- `YearBuilt`
- `YearRemodAdd`

#### Scaling
These are the top right-skewed features: 
| Feature                      |      skew | high sparsity |
| ---------------------------- | --------: | ------------- |
| MiscVal                      | 24.451640 | 96.44         |
| PoolArea                     | 14.813135 | 99.52         |
| LotArea                      | 12.195142 |               |
| 3SsnPorch                    | 10.293752 | 98.36         |
| LowQualFinSF                 |  9.002080 | 98.22         |
| KitchenAbvGr                 |  4.483784 |               |
| BsmtFinSF2                   |  4.250888 | 88.56         |
| ScreenPorch                  |  4.117977 | 92.05         |
| BsmtHalfBath                 |  4.099186 | 94.38         |
| missingindicator_GarageYrBlt |  3.883739 |               |
| EnclosedPorch                |  3.086696 | 85.75         |
| MasVnrArea                   |  2.674865 | 58.97         |
| LotFrontage                  |  2.406671 |               |
| OpenPorchSF                  |  2.361912 | 44.93         |
| missingindicator_LotFrontage |  1.688999 |               |
| BsmtFinSF1                   |  1.683771 | 31.99         |
| WoodDeckSF                   |  1.539792 | 52.12         |
| TotalBsmtSF                  |  1.522688 |               |
| MSSubClass                   |  1.406210 |               |
| 1stFlrSF                     |  1.375342 |               |
| GrLivArea                    |  1.365156 |               |


Let's go through each numerical feature and set out our initial scaling strategy.
| Feature       | key stats                               | Strategy                                                | Reason                                                           |
| ------------- | --------------------------------------- | ------------------------------------------------------- | ---------------------------------------------------------------- |
| 1stFlrSF      | skew=1.37, sparse=0.0, outlier=0.013    | Log Scale                                               | right skew, meaningful high outliers                             |
| 2ndFlrSF      | skew=0.81, sparse=0.56, outlier=0.001   | Split in "has2ndFlr" and "SecondFlrSF". Then Standard.  | high sparsity. once split has limited skew                       |
| 3SsnPorch     | skew=10.29, sparsen=0.98 outlier=0.016  | Make binary: "has3SsnPorch"                             | very high sparsity. poor predictor of saleprice                  |
| BedroomAbvGr  | skew=0.21, sparsen=0.00 outlier=0.023   | Standard Scale                                          | Discrete distribution                                            |
| BsmtFinSF1    | skew=1.68, sparsen=0.31 outlier=0.004   | Split in "hasBsmt1" and "BsmtSF1". Then Standard        | high sparsity. once split has limited skew                       |
| BsmtFinSF2    | skew=4.25, sparsen=0.88 outlier=0.114   | Make binary: "hasBsmt2"                                 | very high sparsity. poor predictor of saleprice                  |
| BsmtFullBath  | skew=0.59, sparsen=0.58 outlier=0.00    | Standard Scale                                          | Discrete distribution with low max                               |
| BsmtHalfBath  | skew=4.0, sparse=0.94 outlier=0.05      | Standard Scale                                          | very high sparsity, discrete distribution                        |
| BsmtUnfSF     | skew=0.91, sparse=0.08, outlier=0.019   | Robust Scale                                            | poisson-style dist.                                              |
| EnclosedPorch | skew=3.08, sparse=0.85, outlier=0.142   | Split in "hasEnclosedPorch" and "EnclosedPorchSF".      | high sparsity. once split has limited skew                       |
| Fireplaces    | skew=0.648, sparse=0.47, outlier=0.003  | Standard Scale                                          | Discrete distribution with low max                               |
| FullBath      | skew=0.036, sparse=0.00, outlier=0.000  | Standard Scale                                          | Discrete distribution with low max                               |
| GarageArea    | skew=0.179, sparse=0.05, outlier=0.014  | Split in "hasGarage" and "GarageSF". Then Standard      | Sparsity takes away from distribution                            |
| GarageCars    | skew=-0.342, sparse=0.05, outlier=0.003 | Standard Scale                                          | Discrete distribution with low max                               |
| GarageYrBlt   | skew=-0.677, sparse=0.00, outlier=0.000 | Standard Scale                                          | preserve increase in years                                       |
| GrLivArea     | skew=1.365, sparse=0.00, outlier=0.021  | Log Scale                                               | right skew, meaningful high outliers                             |
| HalfBath      | skew=0.675, sparse=0.62, outlier=0.000  | Standard Scale                                          | Discrete distribution with low max                               |
| Id            | skew=0.000, sparse=0.00, outlier=0.000  | Drop                                                    | Id not required                                                  |
| KitchenAbvGr  | skew=4.483, sparse=0.00, outlier=0.046  | Standard Scale                                          | Discrete distribution with low max                               |
| LotArea       | skew=12.195, sparse=0.00, outlier=0.047 | Log Scale                                               | right skew, meaningful high outliers                             |
| LotFrontage   | skew=2.406, sparse=0.00, outlier=0.072  | Log Scale                                               | right skew, meaningful high outliers                             |
| LowQualFinSF  | skew=9.002, sparse=0.98, outlier=0.017  | Make binary: "hasLowQualSF"                             | very high sparsity. poor predictor of saleprice                  |
| MasVnrArea    | skew=2.674, sparse=0.59, outlier=0.067  | Split in "HasMasVnrArea" and "MasVnrSF". Then Standard  | high sparsity. once split has limited skew                       |
| MiscVal       | skew=24.451, sparse=0.96, outlier=0.035 | Drop                                                    | Even when split, i can't see a linear correlation with saleprice |
| MoSold        | skew=0.211, sparse=0.00, outlier=0.000  | Drop                                                    | No relationship to sale price                                    |
| MSSubClass    | skew=1.406, sparse=0.00, outlier=0.070  | Turn to categorical. one-hot encode.                    | Not a numeric feature                                            |
| OpenPorchSF   | skew=2.361, sparse=0.44, outlier=0.052  | Split in "hasOpenPorch" and "OpenPorchSF".              | high sparsity. once split has limited skew                       |
| OverallCond   | skew=0.692, sparse=0.00, outlier=0.085  | Standard Scale                                          | Discrete distribution with low max                               |
| OverallQual   | skew=0.216, sparse=0.00, outlier=0.001  | Standard Scale                                          | Discrete distribution with low max                               |
| PoolArea      | skew=14.813, sparse=0.99, outlier=0.004 | Make binary: "hasPool"                                  | very high sparsity. poor predictor of saleprice                  |
| ScreenPorch   | skew=4.117, sparse=0.92, outlier=0.079  | Split in "hasScreenPorch" and "ScreenPorchSF"           | high sparsity. once split has limited skew                       |
| TotalBsmtSF   | skew=1.522, sparse=0.02, outlier=0.041  | Split in "hasBsmt" and "BsmtSF". Then Standard.         | exclude zeros to reveal distribution                             |
| TotRmsAbvGrd  | skew=0.675, sparse=0.00, outlier=0.020  | Standard Scale                                          | Discrete distribution with low max                               |
| WoodDeckSF    | skew=1.539, sparse=0.52, outlier=0.021  | Split in "hasWoodDeck" and "WoodDeckSF". Then Standard. | high sparsity. once split has limited skew                       |
| YearBuilt     | skew=-0.612, sparse=0.00, outlier=0.004 | Standard Scale                                          | preserve year to year scale                                      |
| YearRemodAdd  | skew=-0.503, sparse=0.00, outlier=0.000 | Standard Scale                                          | preserve year to year scale                                      |
| YrSold        | skew=0.096, sparse=0.00, outlier=0.000  | Drop                                                    | No relationship to sale price                                    |

If we now group these into categories we get:

- Drop: 
  - Id, MiscVal, MoSold, YrSold
- LogScaler:
  - 1stFlrSF, GrLivArea, LotArea, LotFrontage
- StandardScaler:
  - BedroomAbvGr, BsmtFullBath, BsmtHalfBath, Fireplaces, FullBath, GarageCars, GarageYrBlt, HalfBath, KitchenAbvGr, OverallCond, OverallQual, TotRmsAbvGrd, YearBuilt,YearRemodAdd
- RobustScaler
  - BsmtUnfSF
- Make Binary. "HasFeature"
  - 3SsnPorch, BsmtFinSF2, LowQualFinSF, PoolArea
- Split into "HasFeature" flag and "FeatureSF". Then StandardScaler.
  - 2ndFlrSF, BsmtFinSF1, EnclosedPorch, GarageArea, MasVnrArea, OpenPorchSF, ScreenPorch, TotalBsmtSF, WoodDeckSF
- Turn to categorical. one-hot encode.
  - MSSubClass 

With these heuristics:
- Sparse & low correlation -> binary
- Sparse & high correlation -> zero flag + distribution
- Right-skewed & continuous -> log
- Discrete small counts -> standard
- Poisson-like, mild outliers -> robust
- Irrelevant -> drop
- Categorical in disguise -> one-hot
