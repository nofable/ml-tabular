# Linear Analysis

#### Initial Hyperparameter tuning on baseline impute/encode
From initial exploration, we identify that:
- increasing n_splits for kfolds cross val on OLS improves performances but increases latency. Let's stick with 10 to strike a balance.
- Lasso performs best with alpha of 0.0012
- Ridge performs best with alpha of 7

<img src="../media/mdl_01_ols_kfolds.png" style="width:33%;min-width:100px;max-width:400px;">
<img src="../media/mdl_01_lasso_alpha.png" style="width:33%;min-width:100px;max-width:400px;">
<img src="../media/mdl_01_ridge_alpha.png" style="width:33%;min-width:100px;max-width:400px;">


| Model      | Commit  | Parameters                              | RMSE              | Notes                   |
| ---------- | ------- | --------------------------------------- | ----------------- | ----------------------- |
| OLS        | a561258 | kfolds=10                               | 41433.90742030695 | Basic Impute and Encode |
| Lasso      | a561258 | kfolds=10, alpha=0.0012                 | 38069.25551883755 | Basic Impute and Encode |
| Ridge      | a561258 | kfolds=10, alpha=7                      | 37284.46354037516 | Basic Impute and Encode |
| ElasticNet | d462f25 | alpha=0.72, l1_ratio=1e-11, n_splits=10 | 37538.80352585205 | Basic Impute and Encode |

On this first round of linear model analysis, we see that Ridge performs best.