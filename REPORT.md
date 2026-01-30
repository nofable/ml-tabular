# Project Report

I chose the [Kaggle Ames House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) project in order to learn about sklearn and "classic ML" on tabular datasets. My personal goal was to carry out a full ML analysis project and learn how to train linear and tree based models.

## Evaluation

**Goal**: Predict the sales price for houses. For each Id in the test set, predict the value of SalePrice. 

**Metric**: Submissions are evaluated on Root-Mean-Squared-Error (RMSE) between the logarithm of the predicted value and the logarithm of the observed sales price.

## Result
1 entry. Scored 0.13339. 1964 on Leaderboard.

## Analysis

### EDA
I started with an Exploratory Data Analysis (EDA) checklist:
- I did hygiene checks on the training and test datasets
- I investigated missing values in both datasets
- I investigated sparse features in both datasets
- I analysed the numeric features in both datasets
- I analysed the categorical features in both datasets
- I analysed the target feature SalePrice
- I analysed feature<>feature correlation in both datasets
- I analysed feature<>target correlation in training dataset

Here are some interesting findings from EDA.

#### Hygiene checks
The datasets are in good condition. Their columns match (apart from the target `SalePrice`), and there is a good description in the documentation for almost all of the features. 

#### Missing values and feature categorisation
Quick missing and sparse checks on the combined training and test data.
We can see that there are missing values for several features.
<img src="./media/missing_values_heatmap.png" />
<img src="./media/sparse_values_heatmap.png" />

This led me to starting an imputation strategy for all features, categorising all features into:
1. `numeric` or `categorical`
2. `structural` (missing=non-existent. eg. `PoolArea`) or `substantive` (missing=unknown. eg. `LotArea`)
3. `ordinal` or `nominal` for `categorical` features.

#### Imputation strategy
At this point, I created a feature descriptor database in `src/ames/data/features.py` to capture the different classes of feature outlined above. Here is a view of it in a table:

|               | base_type | sub_type    | ordinal | has_missing |
| :------------ | :-------- | :---------- | :------ | :---------- |
| 1stFlrSF      | num       | substantive | False   | False       |
| 2ndFlrSF      | num       | structural  | False   | False       |
| 3SsnPorch     | num       | structural  | False   | False       |
| Alley         | cat       | structural  | False   | True        |
| BedroomAbvGr  | num       | substantive | False   | False       |
| BldgType      | cat       | substantive | False   | False       |
| BsmtCond      | cat       | structural  | True    | True        |
| BsmtExposure  | cat       | structural  | True    | True        |
| BsmtFinSF1    | num       | structural  | False   | True        |
| BsmtFinSF2    | num       | structural  | False   | True        |
| BsmtFinType1  | cat       | structural  | True    | True        |
| BsmtFinType2  | cat       | structural  | True    | True        |
| BsmtFullBath  | num       | substantive | False   | True        |
| BsmtHalfBath  | num       | substantive | False   | True        |
| BsmtQual      | cat       | structural  | True    | True        |
| BsmtUnfSF     | num       | structural  | False   | True        |
| CentralAir    | cat       | substantive | False   | False       |
| Condition1    | cat       | structural  | False   | False       |
| Condition2    | cat       | structural  | False   | False       |
| Electrical    | cat       | substantive | False   | True        |
| EnclosedPorch | num       | structural  | False   | False       |
| ExterCond     | cat       | substantive | True    | False       |
| Exterior1st   | cat       | substantive | False   | True        |
| Exterior2nd   | cat       | substantive | False   | True        |
| ExterQual     | cat       | substantive | True    | False       |
| Fence         | cat       | structural  | False   | True        |
| FireplaceQu   | cat       | structural  | True    | True        |
| Fireplaces    | num       | structural  | False   | False       |
| Foundation    | cat       | substantive | False   | False       |
| FullBath      | num       | substantive | False   | False       |
| Functional    | cat       | substantive | True    | True        |
| GarageArea    | num       | structural  | False   | True        |
| GarageCars    | num       | structural  | False   | True        |
| GarageCond    | cat       | structural  | True    | True        |
| GarageFinish  | cat       | structural  | True    | True        |
| GarageQual    | cat       | structural  | True    | True        |
| GarageType    | cat       | structural  | False   | True        |
| GarageYrBlt   | num       | substantive | False   | True        |
| GrLivArea     | num       | substantive | False   | False       |
| HalfBath      | num       | substantive | False   | False       |
| Heating       | cat       | substantive | False   | True        |
| HeatingQC     | cat       | substantive | True    | False       |
| HouseStyle    | cat       | substantive | False   | False       |
| Id            | num       | substantive | False   | False       |
| KitchenAbvGr  | num       | substantive | False   | False       |
| KitchenQual   | cat       | substantive | True    | True        |
| LandContour   | cat       | substantive | False   | False       |
| LandSlope     | cat       | substantive | True    | False       |
| LotArea       | num       | substantive | False   | False       |
| LotConfig     | cat       | substantive | False   | False       |
| LotFrontage   | num       | substantive | False   | True        |
| LotShape      | cat       | substantive | False   | False       |
| LowQualFinSF  | num       | substantive | False   | False       |
| MasVnrArea    | num       | structural  | False   | True        |
| MasVnrType    | cat       | structural  | False   | True        |
| MiscFeature   | cat       | structural  | False   | True        |
| MiscVal       | num       | structural  | False   | False       |
| MoSold        | num       | substantive | False   | False       |
| MSSubClass    | cat       | substantive | False   | False       |
| MSZoning      | cat       | substantive | False   | True        |
| Neighborhood  | cat       | substantive | False   | False       |
| OpenPorchSF   | num       | structural  | False   | False       |
| OverallCond   | num       | substantive | False   | False       |
| OverallQual   | num       | substantive | False   | False       |
| PavedDrive    | cat       | substantive | True    | True        |
| PoolArea      | num       | structural  | False   | False       |
| PoolQC        | cat       | structural  | True    | True        |
| RoofMatl      | cat       | substantive | False   | False       |
| RoofStyle     | cat       | substantive | False   | False       |
| SaleCondition | cat       | substantive | False   | False       |
| SaleType      | cat       | substantive | False   | True        |
| ScreenPorch   | num       | structural  | False   | False       |
| Street        | cat       | substantive | False   | False       |
| TotalBsmtSF   | num       | structural  | False   | True        |
| TotRmsAbvGrd  | num       | substantive | False   | False       |
| Utilities     | cat       | substantive | True    | True        |
| WoodDeckSF    | num       | structural  | False   | False       |
| YearBuilt     | num       | substantive | False   | False       |
| YearRemodAdd  | num       | structural  | False   | False       |
| YrSold        | num       | substantive | False   | False       |

#### Numeric feature correlation
The next step was to explore numeric feature<->feature correlation and feature<->target correlation.

This image shows to top correlating numeric features across both training and test datasets. If we look at the red squares above 0.8, we can health check it. For example the top scoring correlation is `0.89` between `GarageArea` and `GarageCars`. It is self-explanatory why these two features would correlate very highly.

Seeing this heatmap started ideas about feature ablation tests in the Feature Engineering phase.

<img src="./media/top_20_feature2feature_corr.png" />

This next image shows the features that correlate most with the target `SalePrice`. Looking at the first column, we can see that `OverallQual` and `GrLivArea` correlate most highly. These are likely to be strong predictors of `SalePrice` in the modelling phase.
<img src="./media/top_20_feature2target_corr.png" />

This next image shows a visual-check overview of how each feature scatterplots with `SalePrice`. I found this very useful to see which features have high sparsity, which are discrete, and which show strong linear correlation. Looking at this chart, it became clear to me that:
- `MSSubClass` was a categorical in disguise.
- `MoSold` and `YrSold` should be dropped since they exhibit no variation on `SalePrice`.
  
<img src="./media/feature_to_target_scatters.png" />

The following image shows the top Mutual Information scores for numerics features against `SalePrice`. Again we can see some familiar features topping the list. Mutual information is really interesting since it can find non-linear information by using density and projection.
<img src="./media/num2target_top_20_mi.png" />

#### Categorical feature correlation
The following image shows the top Mutual Information scores for categorical features against `SalePrice`. Here we can see for the first time how strong `Neighborhood` is as a predictor of `SalePrice`.

This checks out. Anyone who has thought about house prices for more than a few seconds knows instinctively that *location* really matters when it comes to house prices.
<img src="./media/cat2target_top_20_mi.png" />

#### Target encoding
This was pretty straight-forward since Kaggle specified it in the competition brief. They want to predict the logarithm of the target. I did some analysis to see why this makes sense.

When we look at the distribution for `SalePrice` we observe that it is never negative, it is right skewed, and it has some high outliers. We don't want to ignore the outliers since big houses prices matter to this dataset. But we want to find a way to make the distribution more balanced and suitable for linear modelling.

The right hand side of this image is the log distribution. We can see that the distribution has become more balanced, and the effect of the outliers has been reduced.

<img src="./media/target_log_encoding.png" />

#### Categorical encoding
Categorical features can be split into `ordinal` and `nominal` features.

For the `ordinal` features, the decision was straightforward. I would use `OrdinalEncoder`.

For the `nominal` features, the options are either to:
- one hot encode
- drop
- make binary

I investigated the top cardinality of the categorical nominal features across training and test datasets:

| Feature      | Cardinality |
| ------------ | ----------- |
| Neighborhood | 25          |
| Exterior2nd  | 15          |
| Exterior1st  | 13          |
| SaleType     | 9           |
| Condition1   | 9           |

We observe that there isn't high cardinality in these datasets. `Neighborhood` has the highest, but we know this is a strong predictor of `SalePrice` so we don't want to lose any information here.

My thinking at this point was to one-hot encode all categorical nominal features.

One experiment might be to ignore feature categories with low frequency using the `min_frequency` parameter of `OneHotEncoder`.

#### Numeric scaling
In this project I wanted to explore both linear and tree-based models. Linear models requires appropriate scaling of all numeric features. So I went through all the numeric features and analysed what scaling might be appropriate. This is what I came up with:

| Feature       | key stats                               | Strategy                                                | Reason                                                           |
| ------------- | --------------------------------------- | ------------------------------------------------------- | ---------------------------------------------------------------- |
| 1stFlrSF      | skew=1.37, sparse=0.0, outlier=0.013    | Log Scale                                               | Right skew, meaningful high outliers                             |
| 2ndFlrSF      | skew=0.81, sparse=0.56, outlier=0.001   | Split in "has2ndFlr" and "SecondFlrSF". Then Standard.  | High sparsity. once split has limited skew                       |
| 3SsnPorch     | skew=10.29, sparsen=0.98 outlier=0.016  | Make binary: "has3SsnPorch"                             | Very high sparsity. poor predictor of saleprice                  |
| BedroomAbvGr  | skew=0.21, sparsen=0.00 outlier=0.023   | Standard Scale                                          | Discrete. distribution                                           |
| BsmtFinSF1    | skew=1.68, sparsen=0.31 outlier=0.004   | Split in "hasBsmt1" and "BsmtSF1". Then Standard        | High sparsity. once split has limited skew                       |
| BsmtFinSF2    | skew=4.25, sparsen=0.88 outlier=0.114   | Make binary: "hasBsmt2"                                 | Very high sparsity. poor predictor of saleprice                  |
| BsmtFullBath  | skew=0.59, sparsen=0.58 outlier=0.00    | Standard Scale                                          | Discrete distribution with low max                               |
| BsmtHalfBath  | skew=4.0, sparse=0.94 outlier=0.05      | Standard Scale                                          | Very high sparsity, discrete distribution                        |
| BsmtUnfSF     | skew=0.91, sparse=0.08, outlier=0.019   | Robust Scale                                            | Poisson-style dist.                                              |
| EnclosedPorch | skew=3.08, sparse=0.85, outlier=0.142   | Split in "hasEnclosedPorch" and "EnclosedPorchSF".      | High sparsity. once split has limited skew                       |
| Fireplaces    | skew=0.648, sparse=0.47, outlier=0.003  | Standard Scale                                          | Discrete distribution with low max                               |
| FullBath      | skew=0.036, sparse=0.00, outlier=0.000  | Standard Scale                                          | Discrete distribution with low max                               |
| GarageArea    | skew=0.179, sparse=0.05, outlier=0.014  | Split in "hasGarage" and "GarageSF". Then Standard      | Sparsity takes away from distribution                            |
| GarageCars    | skew=-0.342, sparse=0.05, outlier=0.003 | Standard Scale                                          | Discrete distribution with low max                               |
| GarageYrBlt   | skew=-0.677, sparse=0.00, outlier=0.000 | Standard Scale                                          | Preserve increase in years                                       |
| GrLivArea     | skew=1.365, sparse=0.00, outlier=0.021  | Log Scale                                               | Right skew, meaningful high outliers                             |
| HalfBath      | skew=0.675, sparse=0.62, outlier=0.000  | Standard Scale                                          | Discrete distribution with low max                               |
| Id            | skew=0.000, sparse=0.00, outlier=0.000  | Drop                                                    | Id not required                                                  |
| KitchenAbvGr  | skew=4.483, sparse=0.00, outlier=0.046  | Standard Scale                                          | Discrete distribution with low max                               |
| LotArea       | skew=12.195, sparse=0.00, outlier=0.047 | Log Scale                                               | Right skew, meaningful high outliers                             |
| LotFrontage   | skew=2.406, sparse=0.00, outlier=0.072  | Log Scale                                               | Right skew, meaningful high outliers                             |
| LowQualFinSF  | skew=9.002, sparse=0.98, outlier=0.017  | Make binary: "hasLowQualSF"                             | Very high sparsity. poor predictor of saleprice                  |
| MasVnrArea    | skew=2.674, sparse=0.59, outlier=0.067  | Split in "HasMasVnrArea" and "MasVnrSF". Then Standard  | High sparsity. once split has limited skew                       |
| MiscVal       | skew=24.451, sparse=0.96, outlier=0.035 | Drop                                                    | Even when split, i can't see a linear correlation with saleprice |
| MoSold        | skew=0.211, sparse=0.00, outlier=0.000  | Drop                                                    | No relationship to sale price                                    |
| MSSubClass    | skew=1.406, sparse=0.00, outlier=0.070  | Turn to categorical. one-hot encode.                    | Not a numeric feature                                            |
| OpenPorchSF   | skew=2.361, sparse=0.44, outlier=0.052  | Split in "hasOpenPorch" and "OpenPorchSF".              | High sparsity. once split has limited skew                       |
| OverallCond   | skew=0.692, sparse=0.00, outlier=0.085  | Standard Scale                                          | Discrete distribution with low max                               |
| OverallQual   | skew=0.216, sparse=0.00, outlier=0.001  | Standard Scale                                          | Discrete distribution with low max                               |
| PoolArea      | skew=14.813, sparse=0.99, outlier=0.004 | Make binary: "hasPool"                                  | Very high sparsity. poor predictor of saleprice                  |
| ScreenPorch   | skew=4.117, sparse=0.92, outlier=0.079  | Split in "hasScreenPorch" and "ScreenPorchSF"           | High sparsity. once split has limited skew                       |
| TotalBsmtSF   | skew=1.522, sparse=0.02, outlier=0.041  | Split in "hasBsmt" and "BsmtSF". Then Standard.         | Exclude zeros to reveal distribution                             |
| TotRmsAbvGrd  | skew=0.675, sparse=0.00, outlier=0.020  | Standard Scale                                          | Discrete distribution with low max                               |
| WoodDeckSF    | skew=1.539, sparse=0.52, outlier=0.021  | Split in "hasWoodDeck" and "WoodDeckSF". Then Standard. | High sparsity. once split has limited skew                       |
| YearBuilt     | skew=-0.612, sparse=0.00, outlier=0.004 | Standard Scale                                          | Preserve year to year scale                                      |
| YearRemodAdd  | skew=-0.503, sparse=0.00, outlier=0.000 | Standard Scale                                          | Preserve year to year scale                                      |
| YrSold        | skew=0.096, sparse=0.00, outlier=0.000  | Drop                                                    | No relationship to sale price                                    |

**When grouped into categories we get:**
- Drop: 
  - Id, MiscVal, MoSold, YrSold
- LogScaler:
  - 1stFlrSF, GrLivArea, LotArea, LotFrontage
- StandardScaler:
  - BedroomAbvGr, BsmtFullBath, BsmtHalfBath, Fireplaces, FullBath, GarageCars, GarageYrBlt, HalfBath, KitchenAbvGr, OverallCond, OverallQual, TotRmsAbvGrd, YearBuilt,YearRemodAdd
- RobustScaler
  - BsmtUnfSF
- Make Binary
  - 3SsnPorch, BsmtFinSF2, LowQualFinSF, PoolArea
- Split into "Has_Feature" flag and "Feature_SF". Then StandardScaler.
  - 2ndFlrSF, BsmtFinSF1, EnclosedPorch, GarageArea, MasVnrArea, OpenPorchSF, ScreenPorch, TotalBsmtSF, WoodDeckSF
- Turn to categorical. one-hot encode.
  - MSSubClass 

**These are the overarching heuristics:**
- Sparse & low correlation -> binary
- Sparse & high correlation -> zero flag + distribution
- Right-skewed & continuous -> log
- Discrete small counts -> standard
- Poisson-like, mild outliers -> robust
- Irrelevant -> drop
- Categorical in disguise -> one-hot

## Modelling
### Establishing a baseline

### Feature Engineering
#### Computed features
#### Ablation


