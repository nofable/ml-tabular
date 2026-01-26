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

OverallQual, 

