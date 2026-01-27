# Linear Analysis

#### Initial Hyperparameter tuning on baseline preprocessing
From initial exploration, we identify that:
- increasing n_splits for kfolds cross val on OLS improves performances but increases latency. Let's stick with 10 to strike a balance.
- Lasso performs best with alpha of 0.0012
- Ridge performs best with alpha of 7

<img src="../media/mdl_01_ols_kfolds.png" style="width:33%;min-width:100px;max-width:400px;">
<img src="../media/mdl_01_lasso_alpha.png" style="width:33%;min-width:100px;max-width:400px;">
<img src="../media/mdl_01_ridge_alpha.png" style="width:33%;min-width:100px;max-width:400px;">


| Model      | Commit  | Parameters                              | RMSE               | Preprocessing |
| ---------- | ------- | --------------------------------------- | ------------------ | ------------- |
| OLS        | eb4774a | kfolds=10                               | 41163.10903553459  | Baseline      |
| Lasso      | eb4774a | kfolds=10, alpha=0.0012                 | 37830.977006362395 | Baseline      |
| Ridge      | eb4774a | kfolds=10, alpha=7                      | 37012.93860590971  | Baseline      |
| ElasticNet | eb4774a | alpha=0.72, l1_ratio=1e-11, n_splits=10 | 37417.38550486023  | Baseline      |

On this first round of linear model analysis, we see that Ridge performs best.

Results for the Tree based models:

| Model         | Commit  | Parameters                                              | RMSE              | Preprocessing |
| ------------- | ------- | ------------------------------------------------------- | ----------------- | ------------- |
| RandomForest  | eb4774a | kfolds=10,max_depth=11,n_estimators=650                 | 29007.59056822583 | Baseline      |
| GradientBoost | eb4774a | kfolds=10,earning_rate=0.2,max_depth=2,n_estimators=400 | 24713.91727928402 | Baseline      |
| AdaBoost      | eb4774a | kfolds=10,n_estimators=800,learning_rate=1              | 33986.09533256574 | Baseline      |
