conda env create -f environment.yml
conda activate ames

pip install -e ".[dev]"

python -m ipykernel install \
  --user \
  --name ames \
  --display-name "Python (ames)"

Use `git rev-parse --short HEAD` to get commit hash for versioning test runs