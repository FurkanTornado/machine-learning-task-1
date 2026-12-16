"""Validate the saved experiment artifacts without running experiments.

The task modules and notebooks contain the analysis workflows.
This default entry point checks the existing data partitions and their saved
outputs; it does not fit a model, select a model, score predictions, or write
to the canonical result folders.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.data_loader import (
    ACADEMIC_COLUMNS,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    TARGET_COLUMNS,
    validate_dataset_integrity,
)


EXPECTED_SELECTIONS = {
    "classification": ("mlp_64_32", "cv_summary.csv", "macro_f1_mean", 0.456373),
    "regression": ("Ridge", "cv_rmse_summary.csv", "mean_cv_rmse", 4.244946),
    "clustering": ("k=2", "k_selection.csv", "silhouette", 0.154628),
}

REQUIRED_ARTIFACTS = {
    "classification": (
        "class_distribution.csv",
        "confusion_matrix_dummy_most_frequent_test.png",
        "confusion_matrix_mlp_32_test.png",
        "confusion_matrix_mlp_64_32_test.png",
        "confusion_matrix_random_forest_test.png",
        "cv_fold_metrics.csv",
        "cv_summary.csv",
        "metrics.csv",
        "model_selection.csv",
        "technical_notes.md",
    ),
    "regression": (
        "actual_vs_predicted.png",
        "cv_rmse_folds.csv",
        "cv_rmse_summary.csv",
        "metrics.csv",
        "model_settings.csv",
        "technical_notes.md",
        "test_predictions.csv",
    ),
    "clustering": (
        "categorical_distributions.csv",
        "cluster_profiles.csv",
        "cluster_sizes.csv",
        "k_selection.csv",
        "k_selection.png",
        "numeric_summaries.csv",
        "technical_notes.md",
        "train_cluster_assignments.csv",
    ),
}

NOTEBOOK_REFERENCES = {
    "notebooks/01_classification.ipynb": (
        "src.classification",
        "metrics.csv",
        "confusion_matrix_",
    ),
    "notebooks/02_regression.ipynb": (
        "cv_rmse_summary.csv",
        "metrics.csv",
        "actual_vs_predicted.png",
    ),
    "notebooks/03_clustering.ipynb": (
        "k_selection.csv",
        "cluster_sizes.csv",
        "k_selection.png",
    ),
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _near(actual: str, expected: float, *, tolerance: float = 0.000001) -> bool:
    try:
        return abs(float(actual) - expected) <= tolerance
    except (TypeError, ValueError):
        return False


def _validate_feature_contract() -> None:
    forbidden = set(TARGET_COLUMNS) | set(ACADEMIC_COLUMNS)
    _require(len(FEATURE_COLUMNS) == 18, "FEATURE_COLUMNS sayısı 18 değil")
    _require(not forbidden.intersection(FEATURE_COLUMNS), "Hedef veya akademik sütun X içinde")


def _validate_source_contract() -> None:
    classification = (PROJECT_ROOT / "src" / "classification.py").read_text(encoding="utf-8")
    regression = (PROJECT_ROOT / "src" / "regression.py").read_text(encoding="utf-8")
    clustering = (PROJECT_ROOT / "src" / "clustering.py").read_text(encoding="utf-8")
    preprocessing = (PROJECT_ROOT / "src" / "preprocessing.py").read_text(encoding="utf-8")

    checks = (
        ("StratifiedKFold", classification, "Classification train CV tanımı bulunamadı"),
        ("splitter.split(X_train, y_train)", classification, "Classification CV train dışı veri kullanıyor"),
        ("macro_f1_mean", classification, "Classification CV Macro F1 seçimi bulunamadı"),
        ("KFold", regression, "Regression KFold CV tanımı bulunamadı"),
        ("cross_validate(", regression, "Regression CV çağrısı bulunamadı"),
        ("X_train", regression, "Regression train split kullanımı bulunamadı"),
        ("make_preprocessor(task=\"clustering\")", clustering, "Clustering ortak ön işleme bulunamadı"),
        ("fit_transform(X_train)", clustering, "Clustering fit'i train ile sınırlandırılmamış"),
        ("SELECTED_K = 2", clustering, "Kanonik k=2 seçimi bulunamadı"),
        ('("preprocess", make_preprocessor(task))', preprocessing, "Ön işleme pipeline içinde değil"),
    )
    for needle, source, message in checks:
        _require(needle in source, message)


def _validate_notebooks() -> None:
    for relative_path, references in NOTEBOOK_REFERENCES.items():
        path = PROJECT_ROOT / relative_path
        _require(path.is_file(), f"Notebook bulunamadı: {relative_path}")
        notebook: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        _require(notebook.get("nbformat") == 4, f"Notebook biçimi desteklenmiyor: {relative_path}")
        cell_text = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook.get("cells", [])
        )
        for reference in references:
            _require(reference in cell_text, f"{relative_path} bağlantısı eksik: {reference}")


def _validate_result_artifacts() -> dict[str, str]:
    chosen: dict[str, str] = {}
    for task, required_names in REQUIRED_ARTIFACTS.items():
        output_dir = PROJECT_ROOT / "results" / task
        for name in required_names:
            path = output_dir / name
            _require(path.is_file(), f"Kanonik çıktı eksik: results/{task}/{name}")
            if path.suffix == ".png":
                _require(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"Geçersiz PNG: {path}")

        model, summary_name, metric_name, expected_value = EXPECTED_SELECTIONS[task]
        rows = _read_csv(output_dir / summary_name)
        if task == "clustering":
            selected_rows = [row for row in rows if row.get("selected", "").lower() == "true"]
            _require(len(selected_rows) == 1 and selected_rows[0].get("k") == "2", "Kümeleme seçimi k=2 değil")
            selected_value = selected_rows[0][metric_name]
            chosen[task] = "K-Means k=2"
        else:
            selected_rows = [row for row in rows if row.get("model") == model]
            _require(len(selected_rows) == 1, f"Kanonik CV satırı yok: {task}/{model}")
            selected_value = selected_rows[0][metric_name]
            if task == "classification":
                selection_rows = _read_csv(output_dir / "model_selection.csv")
                marked = [row for row in selection_rows if row.get("selected", "").lower() == "true"]
                _require(len(marked) == 1 and marked[0].get("model") == model, "Classification model_selection.csv uyuşmuyor")
                _require(_near(marked[0]["macro_f1_mean"], expected_value), "Classification seçili CV Macro-F1 uyuşmuyor")
                chosen[task] = "MLP (64, 32)"
            else:
                chosen[task] = "Ridge"
        _require(_near(selected_value, expected_value), f"Kaynak CV değeri beklenen kanonik değerle uyuşmuyor: {task}")

    classification_folds = _read_csv(PROJECT_ROOT / "results/classification/cv_fold_metrics.csv")
    regression_folds = _read_csv(PROJECT_ROOT / "results/regression/cv_rmse_folds.csv")
    clustering_folds = _read_csv(PROJECT_ROOT / "results/clustering/train_cluster_assignments.csv")
    _require(len(classification_folds) == 20, "Classification CV fold tablosu 20 satır değil")
    _require(len(regression_folds) == 15, "Regression CV fold tablosu 15 satır değil")
    _require(len(clustering_folds) == 2654, "Clustering train atamaları satır sayısı uyuşmuyor")
    return chosen


def validate_existing_artifacts() -> dict[str, Any]:
    """Check saved files and split integrity; do not fit or score models."""
    _validate_feature_contract()
    _validate_source_contract()
    _validate_notebooks()
    selected = _validate_result_artifacts()
    split_counts = validate_dataset_integrity()
    return {"selected": selected, "split_counts": split_counts}


def main() -> None:
    report = validate_existing_artifacts()
    print("Deney çıktıları ve veri bölmeleri doğrulandı.")
    print("Model eğitimi, model seçimi, tahmin veya final test puanlaması çalıştırılmadı.")
    for task, name in report["selected"].items():
        print(f"{task}: {name}")
    for task, counts in report["split_counts"].items():
        print(
            f"{task}: train={counts['train']}, "
            f"validation={counts['validation']}, test={counts['test']}"
        )


if __name__ == "__main__":
    main()
