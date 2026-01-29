import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from ames.data.preprocess.best import BestPreprocessor
from ames.utils import get_project_root

# best hyperparameters
LEARNING_RATE = 0.06
MAX_DEPTH = 3
N_ESTIMATORS = 850

PROJECT_ROOT = get_project_root()


def best():
    # import raw data
    raw_train_data = pd.read_csv(PROJECT_ROOT / "data/raw/train.csv")
    raw_test_data = pd.read_csv(PROJECT_ROOT / "data/raw/test.csv")

    # prepare log target
    X = raw_train_data.copy()
    y = X.pop("SalePrice")
    logy = np.log1p(y)

    # configure pipeline
    preprocessor = BestPreprocessor()
    model = GradientBoostingRegressor(
        learning_rate=LEARNING_RATE, max_depth=MAX_DEPTH, n_estimators=N_ESTIMATORS
    )
    pipe = preprocessor.gen_pipe(model)

    # fit pipe on X and logy
    pipe.fit(X, logy)

    # make predictions on test data
    test_preds = pipe.predict(raw_test_data.copy())

    # create DataFrame for submission data
    preds = pd.Series(test_preds)
    results = pd.DataFrame([], columns=["Id", "SalePrice"])
    results["Id"] = raw_test_data["Id"]
    results["SalePrice"] = np.expm1(preds)

    # write submission.csv to the project folder
    output_file = PROJECT_ROOT / "submission.csv"
    results.to_csv(output_file, index=False)


def main():
    best()


if __name__ == "__main__":
    main()
