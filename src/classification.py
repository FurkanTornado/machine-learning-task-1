"""Leakage-safe classification workflow for the student outcome dataset."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning

from src.data_loader import (
    ACADEMIC_COLUMNS,
    CLASSIFICATION_TARGET,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    RANDOM_SEED,
    TARGET_COLUMNS,
    load_split,
)
from src.preprocessing import make_model_pipeline


CLASS_ORDER = ("Dropout", "Enrolled", "Graduate")
N_SPLITS = 5
BASELINE = "dummy_most_frequent"
MODEL_ORDER = (BASELINE, "random_forest", "mlp_32", "mlp_64_32")
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")


def build_candidates() -> dict[str, Any]:
    """Return the fixed candidate estimators used in CV model selection."""
    common_mlp_settings = {
        "activation": "relu",
        "solver": "adam",
        "alpha": 0.0001,
        "batch_size": "auto",
        "learning_rate_init": 0.001,
        "max_iter": 1000,
        "early_stopping": True,
        "validation_fraction": 0.1,
        "n_iter_no_change": 20,
        "random_state": RANDOM_SEED,
    }
    return {
        BASELINE: DummyClassifier(strategy="most_frequent"),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        "mlp_32": MLPClassifier(hidden_layer_sizes=(32,), **common_mlp_settings),
        "mlp_64_32": MLPClassifier(hidden_layer_sizes=(64, 32), **common_mlp_settings),
    }


def _score(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=CLASS_ORDER, average="macro", zero_division=0)
        ),
    }


def _convergence_record(pipeline: Any, caught: list[warnings.WarningMessage]) -> tuple[Any, Any, str]:
    estimator = pipeline.named_steps["model"]
    if not isinstance(estimator, MLPClassifier):
        return np.nan, np.nan, "not_applicable"
    n_iter = int(estimator.n_iter_)
    warned = any(issubclass(item.category, ConvergenceWarning) for item in caught)
    converged = not warned and n_iter < estimator.max_iter
    return n_iter, bool(converged), "converged" if converged else "max_iter_or_warning"


def _class_distribution(y: pd.Series, split: str) -> list[dict[str, Any]]:
    counts = y.value_counts().reindex(CLASS_ORDER, fill_value=0)
    total = int(len(y))
    return [
        {"split": split, "class": label, "count": int(counts[label]), "proportion": counts[label] / total}
        for label in CLASS_ORDER
    ]


def _plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    *,
    title: str,
    path: Path,
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    figure, axis = plt.subplots(figsize=(6.2, 5.2))
    ConfusionMatrixDisplay(matrix, display_labels=CLASS_ORDER).plot(
        ax=axis,
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )
    axis.set_title(title)
    axis.set_xlabel("Tahmin edilen sınıf")
    axis.set_ylabel("Gerçek sınıf")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _write_technical_notes(
    path: Path,
    *,
    cv_summary: pd.DataFrame,
    model_metrics: pd.DataFrame,
    selected_name: str,
    distribution: pd.DataFrame,
) -> None:
    cv = cv_summary.set_index("model")
    metrics = model_metrics.set_index("model")
    train_distribution = distribution.loc[distribution["split"] == "train"].set_index("class")
    train_dropout = train_distribution.loc["Dropout"]
    train_enrolled = train_distribution.loc["Enrolled"]
    train_graduate = train_distribution.loc["Graduate"]
    selected = metrics.loc[selected_name]
    baseline_cv = cv.loc[BASELINE, "macro_f1_mean"]
    selected_cv = cv.loc[selected_name, "macro_f1_mean"]
    selected_test = selected["test_macro_f1"]
    baseline_test = metrics.loc[BASELINE, "test_macro_f1"]
    ann_difference = cv.loc["mlp_64_32", "macro_f1_mean"] - cv.loc["mlp_32", "macro_f1_mean"]
    ann_winner = "(64, 32)" if ann_difference > 0 else "(32,)"
    ann_difference = abs(ann_difference)

    if pd.notna(selected["cv_converged_folds"]):
        convergence_text = (
            f"Seçilen ANN, 5 fold'un {int(selected['cv_converged_folds'])}'inde yakınsama koşulunu sağladı; "
            f"tam train fit durumu: {selected['train_convergence_status']} "
            f"({selected['train_n_iter']} iterasyon)."
        )
    else:
        convergence_text = "Seçilen model ANN olmadığı için ANN yakınsaması seçim ölçütü değildir; katman karşılaştırmasının fold durumları metrics.csv içindedir."

    model_gaps = {
        name: metrics.loc[name, "train_macro_f1"] - cv.loc[name, "macro_f1_mean"]
        for name in MODEL_ORDER
    }
    fit_text = (
        f"Random Forest train Macro F1 {metrics.loc['random_forest', 'train_macro_f1']:.3f}, "
        f"CV {cv.loc['random_forest', 'macro_f1_mean']:.3f} (fark {model_gaps['random_forest']:.3f}); "
        "bu güçlü aşırı uyum göstergesi. "
        f"MLP (32,) train-CV farkı {model_gaps['mlp_32']:.3f}, MLP (64, 32) farkı "
        f"{model_gaps['mlp_64_32']:.3f}. ANN train skorları düşük kalmadığından belirgin eksik uyum "
        "bulgusu yok; CV başarımı yine de orta düzeyde."
    )

    notes = [
        "# Sınıflandırma: teknik bulgular",
        "",
        "## Bulgular",
        "",
        (
            f"- Train dağılımı: Dropout {int(train_dropout['count'])} (%{100 * train_dropout['proportion']:.1f}), "
            f"Enrolled {int(train_enrolled['count'])} (%{100 * train_enrolled['proportion']:.1f}), "
            f"Graduate {int(train_graduate['count'])} (%{100 * train_graduate['proportion']:.1f}). "
            "Sınıflar dengesiz; ağırlıklandırma veya yeniden örnekleme uygulanmadı."
        ),
        (
            f"- CV Macro F1: çoğunluk baseline {baseline_cv:.3f} (std {cv.loc[BASELINE, 'macro_f1_std']:.3f}), "
            f"seçilen {selected_name} {selected_cv:.3f} (std {cv.loc[selected_name, 'macro_f1_std']:.3f}); "
            f"fark {selected_cv - baseline_cv:+.3f}. Test Macro F1: baseline {baseline_test:.3f}, "
            f"seçilen model {selected_test:.3f} (fark {selected_test - baseline_test:+.3f})."
        ),
        (
            f"- ANN mimarileri: (32,) CV Macro F1 {cv.loc['mlp_32', 'macro_f1_mean']:.3f} "
            f"(std {cv.loc['mlp_32', 'macro_f1_std']:.3f}); (64, 32) "
            f"{cv.loc['mlp_64_32', 'macro_f1_mean']:.3f} (std {cv.loc['mlp_64_32', 'macro_f1_std']:.3f}). "
            f"CV'de {ann_winner} mimarisi {ann_difference:.3f} Macro F1 farkıyla önde; test Macro F1 ise "
            f"(32,) için {metrics.loc['mlp_32', 'test_macro_f1']:.3f}, (64, 32) için "
            f"{metrics.loc['mlp_64_32', 'test_macro_f1']:.3f}."
        ),
        f"- Yakınsama: {convergence_text}",
        f"- Uyum: {fit_text}",
        (
            "- Test Macro F1 (tek nihai değerlendirme): "
            + ", ".join(f"{name} {metrics.loc[name, 'test_macro_f1']:.3f}" for name in MODEL_ORDER)
            + "."
        ),
        (
            f"- ANN Macro F1 mimari farkı {ann_difference:.3f}; bu, fold std değerleriyle kıyaslandığında sınırlı. "
            f"Validation yalnız CV ile seçilen {selected_name} için ara kontrol oldu "
            f"(Macro F1 {selected['validation_macro_f1']:.3f}); seçimi etkilemedi. Tüm sabit adaylar testte "
            "bir kez puanlandı; nihai model CV seçimiyle belirlendi."
        ),
        "",
        "## Dosyalar",
        "",
        "- `metrics.csv`: CV ortalama/std, train, validation ve nihai test metrikleri.",
        "- `cv_fold_metrics.csv`: fold bazında metrik ve ANN yakınsama durumu.",
        "- `model_selection.csv` ve `class_distribution.csv`: seçim ve split dağılımları.",
        "- `confusion_matrix_*_test.png`: tüm sabit adaylar için test confusion matrix grafikleri.",
    ]
    path.write_text("\n".join(notes) + "\n", encoding="utf-8")


def run_classification(output_dir: str | Path | None = None) -> dict[str, Any]:
    """Run train-only CV selection, an intermediate validation check, and final test scoring."""
    destination = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "results" / "classification"
    destination.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_split("classification", "train")
    X_validation, y_validation = load_split("classification", "validation")
    X_test, y_test = load_split("classification", "test")
    if tuple(X_train.columns) != FEATURE_COLUMNS:
        raise ValueError("Train özellik şeması ortak FEATURE_COLUMNS ile uyuşmuyor")
    forbidden = set(TARGET_COLUMNS) | set(ACADEMIC_COLUMNS)
    leaked = forbidden.intersection(X_train.columns)
    if leaked:
        raise ValueError(f"Hedef veya akademik türev özellikleri X içinde: {sorted(leaked)}")
    if set(y_train.unique()) != set(CLASS_ORDER):
        raise ValueError(f"Beklenmeyen train hedef sınıfları: {sorted(y_train.unique())}")
    if CLASSIFICATION_TARGET in X_validation.columns or CLASSIFICATION_TARGET in X_test.columns:
        raise ValueError("Hedef sütunu X içinde bulundu")

    candidates = build_candidates()
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    fold_rows: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        for fold_number, (fit_indices, score_indices) in enumerate(splitter.split(X_train, y_train), start=1):
            pipeline = make_model_pipeline(clone(candidates[model_name]), task="classification")
            X_fold_train = X_train.iloc[fit_indices]
            y_fold_train = y_train.iloc[fit_indices]
            X_fold_score = X_train.iloc[score_indices]
            y_fold_score = y_train.iloc[score_indices]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                pipeline.fit(X_fold_train, y_fold_train)
            fold_prediction = pipeline.predict(X_fold_score)
            n_iter, converged, convergence_status = _convergence_record(pipeline, caught)
            fold_rows.append(
                {
                    "model": model_name,
                    "fold": fold_number,
                    "n_train": len(fit_indices),
                    "n_validation": len(score_indices),
                    **_score(y_fold_score, fold_prediction),
                    "n_iter": n_iter,
                    "converged": converged,
                    "convergence_status": convergence_status,
                    "convergence_warning_count": sum(
                        issubclass(item.category, ConvergenceWarning) for item in caught
                    ),
                }
            )

    fold_metrics = pd.DataFrame(fold_rows)
    cv_rows: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        rows = fold_metrics.loc[fold_metrics["model"] == model_name]
        row: dict[str, Any] = {"model": model_name, "n_folds": N_SPLITS}
        for metric in METRICS:
            row[f"{metric}_mean"] = rows[metric].mean()
            row[f"{metric}_std"] = rows[metric].std(ddof=1)
        eligible = model_name != BASELINE
        row["selection_eligible"] = eligible
        cv_rows.append(row)
    cv_summary = pd.DataFrame(cv_rows)
    eligible_names = [name for name in MODEL_ORDER if name != BASELINE]
    selected_name = max(eligible_names, key=lambda name: cv_summary.loc[cv_summary["model"] == name, "macro_f1_mean"].iloc[0])
    cv_summary["cv_macro_f1_rank"] = np.nan
    eligible_mask = cv_summary["selection_eligible"]
    cv_summary.loc[eligible_mask, "cv_macro_f1_rank"] = (
        cv_summary.loc[eligible_mask, "macro_f1_mean"].rank(method="min", ascending=False)
    )
    cv_summary["selected"] = cv_summary["model"] == selected_name

    # Fit each fixed candidate on the complete train split for training metrics.
    fitted: dict[str, Any] = {}
    training_scores: dict[str, dict[str, float]] = {}
    train_fit_info: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_ORDER:
        pipeline = make_model_pipeline(clone(candidates[model_name]), task="classification")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            pipeline.fit(X_train, y_train)
        fitted[model_name] = pipeline
        training_scores[model_name] = _score(y_train, pipeline.predict(X_train))
        n_iter, converged, convergence_status = _convergence_record(pipeline, caught)
        train_fit_info[model_name] = {
            "train_n_iter": n_iter,
            "train_converged": converged,
            "train_convergence_status": convergence_status,
            "train_convergence_warning_count": sum(
                issubclass(item.category, ConvergenceWarning) for item in caught
            ),
        }

    # Validation is an interim check only: it does not alter the CV-selected model.
    selected_validation_prediction = fitted[selected_name].predict(X_validation)
    validation_scores = _score(y_validation, selected_validation_prediction)

    # One final holdout pass after fixing all candidates and the CV-selected model.
    test_predictions = {
        name: fitted[name].predict(X_test)
        for name in MODEL_ORDER
    }
    test_scores = {name: _score(y_test, prediction) for name, prediction in test_predictions.items()}

    distribution_rows = (
        _class_distribution(y_train, "train")
        + _class_distribution(y_validation, "validation")
        + _class_distribution(y_test, "test")
    )
    distribution = pd.DataFrame(distribution_rows)

    metric_rows: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        cv_row = cv_summary.loc[cv_summary["model"] == model_name].iloc[0]
        row: dict[str, Any] = {
            "model": model_name,
            "selection_eligible": bool(cv_row["selection_eligible"]),
            "selected": model_name == selected_name,
        }
        for metric in METRICS:
            row[f"cv_{metric}_mean"] = cv_row[f"{metric}_mean"]
            row[f"cv_{metric}_std"] = cv_row[f"{metric}_std"]
            row[f"train_{metric}"] = training_scores[model_name][metric]
            row[f"validation_{metric}"] = validation_scores[metric] if model_name == selected_name else np.nan
            row[f"test_{metric}"] = test_scores[model_name][metric] if model_name in test_scores else np.nan
        row.update(train_fit_info[model_name])
        row["cv_converged_folds"] = (
            int(fold_metrics.loc[fold_metrics["model"] == model_name, "converged"].sum())
            if isinstance(candidates[model_name], MLPClassifier)
            else np.nan
        )
        row["cv_folds"] = N_SPLITS
        metric_rows.append(row)
    model_metrics = pd.DataFrame(metric_rows)

    # Produce confusion matrices from the one final test pass.
    for model_name, prediction in test_predictions.items():
        _plot_confusion_matrix(
            y_test,
            prediction,
            title=f"{model_name}: test confusion matrix",
            path=destination / f"confusion_matrix_{model_name}_test.png",
        )

    fold_metrics.to_csv(destination / "cv_fold_metrics.csv", index=False)
    cv_summary.to_csv(destination / "cv_summary.csv", index=False)
    model_metrics.to_csv(destination / "metrics.csv", index=False)
    distribution.to_csv(destination / "class_distribution.csv", index=False)
    cv_summary.loc[:, ["model", "selection_eligible", "cv_macro_f1_rank", "macro_f1_mean", "macro_f1_std", "selected"]].to_csv(
        destination / "model_selection.csv", index=False
    )
    _write_technical_notes(
        destination / "technical_notes.md",
        cv_summary=cv_summary,
        model_metrics=model_metrics,
        selected_name=selected_name,
        distribution=distribution,
    )
    return {
        "selected_model": selected_name,
        "metrics": model_metrics,
        "cv_summary": cv_summary,
        "cv_fold_metrics": fold_metrics,
        "class_distribution": distribution,
        "test_predictions": test_predictions,
        "output_dir": destination,
    }


if __name__ == "__main__":
    results = run_classification()
    print(f"CV Macro F1 ile seçilen model: {results['selected_model']}")
    print(results["metrics"].to_string(index=False))
