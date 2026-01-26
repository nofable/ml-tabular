conda env create -f environment.yml
conda activate ames

pip install -e ".[dev]"

python -m ipykernel install \
  --user \
  --name ames \
  --display-name "Python (ames)"