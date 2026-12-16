# Machine Learning Task 1

English · [Türkçe](README.tr.md)

Classification, regression and clustering on a student outcomes dataset.

## Repository layout

- `src/`: data loading, preprocessing and models.
- `datasets/`: train, validation and test splits and manifests.
- `notebooks/`: Jupyter notebooks for the three analyses.
- `results/`: metrics, model outputs and experiment plots.
- `images/`: formatted tables and charts.
- `tests/`: data and preprocessing checks.

## Set up and run

Use Python 3.14. From the repository root, create a virtual environment:

```sh
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux.

```sh
python -m pip install -r requirements.txt
python -m src.run_experiments
```

[requirements.txt](requirements.txt) lists the pinned dependencies. `run_experiments` verifies the saved data splits and outputs; it does not train models. To regenerate the experiment outputs:

```sh
python -m src.classification
python -m src.regression
python -m src.clustering
```

Use `python prepare_datasets.py` to regenerate the splits, or `python -m unittest discover -s tests` to run the tests. Open the notebooks in Jupyter from the repository root.

## Dataset

[Predict Students’ Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), Realinho, V., Vieira Martins, M., Machado, J., and Baptista, L. (2021), UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C5MC89) · Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
