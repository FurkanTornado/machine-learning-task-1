# Student Outcomes: Classification, Regression and Clustering

One dataset, three analyses: classify student outcomes, predict first-semester grades, and explore student profiles with K-Means. Model selection uses training-set cross-validation for the supervised tasks. Preprocessing is fitted within each training fold; clustering is fitted only on its training split.

## Dataset

Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021). [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success), UCI Machine Learning Repository, [DOI 10.24432/C5MC89](https://doi.org/10.24432/C5MC89). Dataset license: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset license does not apply to the project code.

The source CSV and the fixed train, validation and test files are included. Run `python prepare_datasets.py` only if you want to regenerate the splits and manifests from the source.

## Run locally

From the repository root, use Python 3.14 and an active virtual environment:

```sh
python -m pip install -r requirements.txt
python -m src.run_experiments
```

The last command checks the saved splits and results; it does not train models. To rerun the experiments and regenerate the files in `results/`:

```sh
python -m src.classification
python -m src.regression
python -m src.clustering
```

The [notebooks](notebooks/) show the analyses. Open Jupyter from the repository root in the same environment. The classification notebook reruns its experiment; the other two read saved results.

- [Classification metrics](results/classification/metrics.csv)
- [Regression metrics](results/regression/metrics.csv) and [actual vs. predicted grades](results/regression/actual_vs_predicted.png)
- [Clustering scores](results/clustering/k_selection.csv) and [cluster profiles](results/clustering/cluster_profiles.csv)
