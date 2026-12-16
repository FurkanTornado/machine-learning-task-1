"""Train and evaluate the first-semester grade regressors."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate

from src.data_loader import RANDOM_SEED, REGRESSION_TARGET, load_split
from src.preprocessing import make_model_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "regression"
CV_SPLITS = 5


def model_specs() -> dict[str, object]:
    """Return the fixed, predeclared estimator settings for this comparison."""
    return {
        "Dummy mean": DummyRegressor(strategy="mean"),
        "Ridge": Ridge(alpha=1.0),
        "Random forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
    }


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Calculate the requested regression measures without MAPE."""
    mse = float(mean_squared_error(actual, predicted))
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(actual, predicted)),
    }


def save_actual_vs_predicted_plot(
    actual: np.ndarray,
    dummy_prediction: np.ndarray,
    selected_prediction: np.ndarray,
    selected_model: str,
    destination: Path,
) -> None:
    """Save the final test parity plot using saved predictions or in-run values."""
    fig, ax = plt.subplots(figsize=(8.2, 6.2), constrained_layout=True)
    ax.scatter(actual, dummy_prediction, s=20, alpha=0.32, color="#858b98", label="Dummy mean")
    ax.scatter(actual, selected_prediction, s=25, alpha=0.65, color="#1261a0", label=selected_model)
    ideal_max = float(max(actual.max(), dummy_prediction.max(), selected_prediction.max()))
    prediction_min = float(min(0.0, dummy_prediction.min(), selected_prediction.min()))
    ax.plot([0.0, ideal_max], [0.0, ideal_max], linestyle="--", linewidth=1.5,
            color="#d15b42", label="Ideal: y = x")
    ax.set(xlabel="Gerçek not", ylabel="Tahmin edilen not",
           title=f"Test kümesi: gerçek ve tahmin edilen notlar (seçilen model: {selected_model})",
           xlim=(0.0, float(actual.max()) + 0.5),
           ylim=(prediction_min - 0.3, ideal_max + 0.5))
    ax.legend(frameon=False)
    ax.grid(alpha=0.18)
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def _save_notes(
    *,
    cv_summary: pd.DataFrame,
    metrics: pd.DataFrame,
    selected_model: str,
    train_zeros: int,
    n_train: int,
    n_validation: int,
    n_test: int,
) -> None:
    selected_cv = float(
        cv_summary.loc[cv_summary["model"] == selected_model, "mean_cv_rmse"].iloc[0]
    )
    train_rmse = float(
        metrics.query("model == @selected_model and split == 'train'")["RMSE"].iloc[0]
    )
    validation_rmse = float(
        metrics.query("model == @selected_model and split == 'validation'")["RMSE"].iloc[0]
    )
    test_rmse = float(
        metrics.query("model == @selected_model and split == 'test'")["RMSE"].iloc[0]
    )
    baseline_test_rmse = float(
        metrics.query("model == 'Dummy mean' and split == 'test'")["RMSE"].iloc[0]
    )
    baseline_test_mae = float(
        metrics.query("model == 'Dummy mean' and split == 'test'")["MAE"].iloc[0]
    )
    selected_test_mae = float(
        metrics.query("model == @selected_model and split == 'test'")["MAE"].iloc[0]
    )
    baseline_test_r2 = float(
        metrics.query("model == 'Dummy mean' and split == 'test'")["R2"].iloc[0]
    )
    selected_test_r2 = float(
        metrics.query("model == @selected_model and split == 'test'")["R2"].iloc[0]
    )
    forest_train_rmse = float(
        metrics.query("model == 'Random forest' and split == 'train'")["RMSE"].iloc[0]
    )
    forest_cv_rmse = float(
        cv_summary.loc[cv_summary["model"] == "Random forest", "mean_cv_rmse"].iloc[0]
    )
    validation_ranking = metrics.query("split == 'validation'").sort_values("RMSE")
    validation_best_model = str(validation_ranking.iloc[0]["model"])
    validation_best_rmse = float(validation_ranking.iloc[0]["RMSE"])

    if selected_cv > train_rmse * 1.15:
        fit_note = (
            f"Eğitim RMSE'si ({train_rmse:.3f}) 5-fold CV RMSE'sinden "
            f"({selected_cv:.3f}) belirgin biçimde düşük; bu aşırı uyum göstergesidir."
        )
    elif selected_cv < train_rmse * 0.90:
        fit_note = (
            f"5-fold CV RMSE ({selected_cv:.3f}) tam train RMSE'sinden "
            f"({train_rmse:.3f}) düşük; train-CV aşırı uyum farkı görünmüyor."
        )
    else:
        fit_note = (
            f"Eğitim RMSE'si ({train_rmse:.3f}) ile 5-fold CV RMSE "
            f"({selected_cv:.3f}) yakın; belirgin bir aşırı uyum sinyali yok."
        )
    if selected_model != "Dummy mean" and test_rmse >= baseline_test_rmse * 0.98:
        fit_note += (
            " Test RMSE'si ortalama baseline'a yakın olduğundan kazanım sınırlı; "
            "bu durum mevcut sinyale göre eksik uyumla tutarlıdır."
        )
    elif selected_model != "Dummy mean" and test_rmse < baseline_test_rmse:
        fit_note += " Test kümesinde ortalama baseline'dan daha iyi sonuç verdi."
    forest_gap_pct = 100.0 * (forest_cv_rmse / forest_train_rmse - 1.0)
    if forest_gap_pct > 15.0:
        fit_note += (
            f" Random Forest train RMSE'si {forest_train_rmse:.3f}, CV RMSE'si "
            f"{forest_cv_rmse:.3f} ({forest_gap_pct:.1f}% daha yüksek); bu belirgin aşırı uyum sinyalidir."
        )
    if selected_test_r2 < 0.30:
        fit_note += (
            f" Seçilen modelin test R²'si {selected_test_r2:.3f} ile açıklayıcılık sınırlı; "
            "grafikteki ortalamaya çekilme, sıfır notlarda fazla ve üst notlarda eksik tahmin eğilimi "
            "kalan eksik uyum sinyalini gösteriyor."
        )

    rmse_change = 100.0 * (test_rmse / baseline_test_rmse - 1.0)
    mae_change = 100.0 * (selected_test_mae / baseline_test_mae - 1.0)
    r2_change = selected_test_r2 - baseline_test_r2
    notes = f"""# Regresyon: teknik bulgular

- Hedef: `{REGRESSION_TARGET}`. Mevcut split'ler kullanıldı: train {n_train}, validation {n_validation}, test {n_test}.
- Train hedefindeki {train_zeros} yapısal sıfır aynen korundu. Hedef ve diğer akademik dönem alanları ortak veri yükleyicisi tarafından X dışında tutuldu.
- Train üzerinde `{CV_SPLITS}`-fold shuffled KFold (seed={RANDOM_SEED}) ile yalnızca CV RMSE hesaplandı. `make_model_pipeline` ön işlemeyi fold'un train kısmında fit etti.
- Sabit ayarlar: DummyRegressor(strategy='mean'); Ridge(alpha=1.0); RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state={RANDOM_SEED}, n_jobs=-1). Hiperparametre araması yapılmadı.
- CV RMSE ile seçilen model: **{selected_model}** ({selected_cv:.3f}). Validation ara kontrolünde en düşük RMSE {validation_best_model} için {validation_best_rmse:.3f}; CV seçimi değiştirilmedi. Seçilen modelin validation RMSE'si {validation_rmse:.3f}. Ayarlar ve seçim test sonuçlarına bakılmadan sabitlendi.
- Test baseline karşılaştırması: seçilen model RMSE {test_rmse:.3f} ({rmse_change:+.1f}% vs baseline), MAE {selected_test_mae:.3f} ({mae_change:+.1f}%), R² {selected_test_r2:.3f} (baseline farkı {r2_change:+.3f}).
- Uyum yorumu: {fit_note}
- **MAPE hesaplanmadı:** hedefte yapısal 0 notları bulunuyor; MAPE bu gözlemlerde tanımsızdır ve küçük/sıfır paydalar sonucu anlamsızlaştırır. Sıfırları silmek veya hedefe epsilon eklemek yerine MAE, MSE, RMSE ve R² raporlandı.
- Test bölümü, seçim ve ayarlar sabitlendikten sonra her model için tek nihai metrik/prediction geçişinde kullanıldı.

"""
    (OUTPUT_DIR / "technical_notes.md").write_text(notes, encoding="utf-8")


def run_regression() -> dict[str, object]:
    """Run train-only CV, a validation check, then one final test evaluation."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = load_split("regression", "train")
    X_validation, y_validation = load_split("regression", "validation")
    # Do not read or score test data until CV and validation checks are complete.

    specs = model_specs()
    cv = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    fold_rows: list[dict[str, object]] = []
    cv_summary_rows: list[dict[str, object]] = []
    fitted: dict[str, object] = {}
    metric_rows: list[dict[str, object]] = []

    for name, estimator in specs.items():
        pipeline = make_model_pipeline(estimator, task="regression")
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            return_train_score=False,
            n_jobs=1,
        )["test_score"]
        fold_rmse = -scores
        for fold, value in enumerate(fold_rmse, start=1):
            fold_rows.append({"model": name, "fold": fold, "cv_rmse": float(value)})
        cv_summary_rows.append(
            {
                "model": name,
                "mean_cv_rmse": float(fold_rmse.mean()),
                "std_cv_rmse": float(fold_rmse.std(ddof=1)),
            }
        )

    cv_summary = pd.DataFrame(cv_summary_rows).sort_values("mean_cv_rmse")
    selected_model = str(cv_summary.iloc[0]["model"])
    pd.DataFrame(fold_rows).to_csv(OUTPUT_DIR / "cv_rmse_folds.csv", index=False)
    cv_summary.to_csv(OUTPUT_DIR / "cv_rmse_summary.csv", index=False)

    settings = []
    for name, estimator in specs.items():
        settings.append(
            {
                "model": name,
                "estimator": estimator.__class__.__name__,
                "parameters": json.dumps(estimator.get_params(deep=False), sort_keys=True),
            }
        )
    pd.DataFrame(settings).to_csv(OUTPUT_DIR / "model_settings.csv", index=False)

    # The fixed full-train fits support train and validation diagnostics.
    for name, estimator in specs.items():
        pipeline = make_model_pipeline(estimator, task="regression")
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        for split, X_split, y_split in (
            ("train", X_train, y_train),
            ("validation", X_validation, y_validation),
        ):
            predictions = pipeline.predict(X_split)
            metric_rows.append(
                {"split": split, "model": name, **regression_metrics(y_split, predictions)}
            )

    # One final held-out test evaluation after model and settings are frozen.
    X_test, y_test = load_split("regression", "test")
    test_predictions: dict[str, np.ndarray] = {}
    for name, pipeline in fitted.items():
        predictions = pipeline.predict(X_test)
        test_predictions[name] = predictions
        metric_rows.append(
            {"split": "test", "model": name, **regression_metrics(y_test, predictions)}
        )

    metrics = pd.DataFrame(metric_rows)
    metrics["split"] = pd.Categorical(
        metrics["split"], categories=["train", "validation", "test"], ordered=True
    )
    metrics = metrics.sort_values(["split", "model"]).reset_index(drop=True)
    metrics["split"] = metrics["split"].astype(str)
    metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    prediction_frame = pd.DataFrame(
        {
            "actual_grade": y_test.to_numpy(),
            "dummy_mean_prediction": test_predictions["Dummy mean"],
            "selected_model": selected_model,
            "selected_prediction": test_predictions[selected_model],
        }
    )
    prediction_frame.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    save_actual_vs_predicted_plot(
        y_test.to_numpy(),
        test_predictions["Dummy mean"],
        test_predictions[selected_model],
        selected_model,
        OUTPUT_DIR / "actual_vs_predicted.png",
    )

    _save_notes(
        cv_summary=cv_summary,
        metrics=metrics,
        selected_model=selected_model,
        train_zeros=int((y_train == 0).sum()),
        n_train=len(y_train),
        n_validation=len(y_validation),
        n_test=len(y_test),
    )
    return {
        "selected_model": selected_model,
        "cv_summary": cv_summary,
        "metrics": metrics,
    }


if __name__ == "__main__":
    results = run_regression()
    print(f"CV RMSE ile seçilen model: {results['selected_model']}")
    print(results["cv_summary"].to_string(index=False))
    print(results["metrics"].to_string(index=False))
