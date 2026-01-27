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
| OLS        | cad86b2 | kfolds=10                               | 41163.10903553459  | Baseline      |
| Lasso      | cad86b2 | kfolds=10, alpha=0.0012                 | 37830.977006362395 | Baseline      |
| Ridge      | cad86b2 | kfolds=10, alpha=7                      | 37012.93860590971  | Baseline      |
| ElasticNet | cad86b2 | alpha=0.72, l1_ratio=1e-11, n_splits=10 | 37417.38550486023  | Baseline      |

On this first round of linear model analysis, we see that Ridge performs best.

Results for the Tree based models:

| Model         | Commit  | Parameters                                              | RMSE              | Preprocessing |
| ------------- | ------- | ------------------------------------------------------- | ----------------- | ------------- |
| GradientBoost | cad86b2 | kfolds=10,earning_rate=0.2,max_depth=2,n_estimators=500 | 25678.4208011572  | Baseline      |
| RandomForest  | cad86b2 | kfolds=10,max_depth=11,n_estimators=550                 | 29037.5902418907  | Baseline      |
| AdaBoost      | cad86b2 | kfolds=10,max_depth=11,n_estimators=550                 | 36936.02394292747 | Baseline      |

On the baseline, we are seeing much better performance from the tree based models, even when there is scaling in the preprocessing.
