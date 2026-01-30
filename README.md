# Kaggle Ames Housing ML Project

Project to compete in [Kaggle Ames House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).
1 entry. Scored 0.13339. 1964 on Leaderboard.

[Final Report](./REPORT.md)

## Setup

**Create and activate the Conda environment:**
```bash
conda env create -f environment.yml
conda activate ames
```

**Install the project (with dev dependencies):**

```bash
pip install -e ".[dev]"
```

**Register the Jupyter kernel:**
```bash
python -m ipykernel install \
  --user \
  --name ames \
  --display-name "Python (ames)"
```

## Create CSV for submission
```bash
# Create submission.csv in folder
conda activate ames
python ./src/ames/models/best.py
```

## Experiment Versioning

**Version of code used in Analysis**

I used `git rev-parse --short HEAD` to get the commit hash for versioning test runs