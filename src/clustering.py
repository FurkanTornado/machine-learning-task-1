"""Fit and profile train-only K-Means clusters from student data."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.data_loader import NOMINAL_FEATURES, NUMERIC_FEATURES, RANDOM_SEED, load_split
from src.preprocessing import make_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "clustering"
K_VALUES = tuple(range(2, 9))
SELECTED_K = 2  # Highest train-only silhouette; elbow k=4 is documented as a trade-off.


def _write_cluster_profiles(
    X_train: pd.DataFrame,
    labels: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    profiled = X_train.copy()
    profiled["cluster"] = labels
    sizes = (
        profiled.groupby("cluster", sort=True)
        .size()
        .rename("students")
        .reset_index()
    )
    sizes["share_pct"] = sizes["students"] / len(profiled) * 100.0

    numeric_rows: list[dict[str, object]] = []
    for cluster, frame in profiled.groupby("cluster", sort=True):
        for feature in NUMERIC_FEATURES:
            series = frame[feature]
            numeric_rows.append(
                {
                    "cluster": int(cluster),
                    "feature": feature,
                    "students": int(series.notna().sum()),
                    "mean": float(series.mean()),
                    "std": float(series.std(ddof=1)),
                    "median": float(series.median()),
                }
            )
    numeric_summary = pd.DataFrame(numeric_rows)

    categorical_rows: list[dict[str, object]] = []
    for feature in NOMINAL_FEATURES:
        counts = (
            profiled.groupby(["cluster", feature], dropna=False, sort=True)
            .size()
            .rename("students")
            .reset_index()
        )
        counts = counts.rename(columns={feature: "category"})
        cluster_size = counts.groupby("cluster")["students"].transform("sum")
        counts["share_within_cluster_pct"] = counts["students"] / cluster_size * 100.0
        counts["feature"] = feature
        counts["category"] = counts["category"].map(
            lambda value: "(empty string)" if value == "" else str(value)
        )
        categorical_rows.extend(counts.to_dict("records"))
    categorical_distribution = pd.DataFrame(categorical_rows)[
        ["cluster", "feature", "category", "students", "share_within_cluster_pct"]
    ]

    profile_rows = []
    for cluster, size in sizes.set_index("cluster").iterrows():
        row: dict[str, object] = {
            "cluster": int(cluster),
            "students": int(size["students"]),
            "share_pct": float(size["share_pct"]),
        }
        numeric_cluster = numeric_summary[numeric_summary["cluster"] == cluster]
        for _, summary in numeric_cluster.iterrows():
            row[f"{summary['feature']} mean"] = float(summary["mean"])
        category_cluster = categorical_distribution[
            categorical_distribution["cluster"] == cluster
        ]
        for feature in NOMINAL_FEATURES:
            top = category_cluster[category_cluster["feature"] == feature].sort_values(
                ["students", "category"], ascending=[False, True]
            ).iloc[0]
            row[f"{feature} mode"] = str(top["category"])
            row[f"{feature} mode pct"] = float(top["share_within_cluster_pct"])
        profile_rows.append(row)
    profile_summary = pd.DataFrame(profile_rows)
    return sizes, numeric_summary, categorical_distribution, profile_summary


def _elbow_k(k_values: tuple[int, ...], inertias: list[float]) -> int:
    """Return the largest normalized perpendicular distance from the end chord."""
    x = np.linspace(0.0, 1.0, len(k_values))
    inertia = np.asarray(inertias, dtype=float)
    y = (inertia - inertia.min()) / (inertia.max() - inertia.min())
    chord = 1.0 - x
    distances = np.abs(y - chord) / np.sqrt(2.0)
    return int(k_values[int(np.argmax(distances))])


def _save_notes(
    *,
    selected_k: int,
    elbow_k: int,
    k_summary: pd.DataFrame,
    sizes: pd.DataFrame,
    profiles: pd.DataFrame,
) -> None:
    selected_silhouette = float(
        k_summary.loc[k_summary["k"] == selected_k, "silhouette"].iloc[0]
    )
    best_silhouette_k = int(k_summary.loc[k_summary["silhouette"].idxmax(), "k"])
    elbow_silhouette = float(
        k_summary.loc[k_summary["k"] == elbow_k, "silhouette"].iloc[0]
    )
    profile_lines = []
    for _, row in profiles.iterrows():
        numeric = "; ".join(
            f"{feature} ort. {row[f'{feature} mean']:.1f}"
            for feature in NUMERIC_FEATURES
        )
        categories = "; ".join(
            f"{feature}: {row[f'{feature} mode']} ({row[f'{feature} mode pct']:.1f}%)"
            for feature in (
                "Application mode",
                "Course",
                "Displaced",
                "Marital status",
            )
        )
        profile_lines.append(
            f"- Küme {int(row['cluster'])}: {int(row['students'])} öğrenci "
            f"(%{row['share_pct']:.1f}); {numeric}. Öne çıkan mod kategoriler: {categories}."
        )
    notes = f"""# Kümeleme: teknik bulgular

- Girdi: mevcut clustering train bölmesinin ortak altyapıdan gelen 18 özelliği. İki hedef ve akademik dönem alanları `X` dışında; gözetimli metrik veya baseline kullanılmadı.
- 14 nominal sütun one-hot kodlandı; 4 sayısal/sıralı sütun StandardScaler ile ölçeklendi. Encoder, scaler ve K-Means merkezleri yalnızca train üzerinde fit edildi. Validation/test bölmelerinde yeniden fit veya seçim yapılmadı.
- Train üzerinde k=2–8 karşılaştırıldı. Seçilen **k={selected_k}**: silhouette={selected_silhouette:.4f}, en yüksek silhouette k={best_silhouette_k}; inertia dirsek tahmini k={elbow_k} (o k'de silhouette={elbow_silhouette:.4f}). k=2 seçimi en iyi ayrışma ölçüsünü ve daha yalın profilleri korur; k=4 dirseği daha fazla inertia azaltımı sağlar, fakat silhouette düşüktür. Bu iki görünüm arasındaki ödünleşim seçim gerekçesidir.
- K-Means ayarları: `n_init=20`, `random_state={RANDOM_SEED}`, Lloyd algoritması.
- Kategori profilleri sayımları mevcut train gözlemlerinden hesaplandı. `(empty string)` varsa kaynak CSV'deki boş metin kategorisini belirtir; eksik veri üretimi/doldurma yapılmadı.

## Öğrenci profilleri

{chr(10).join(profile_lines)}

"""
    (OUTPUT_DIR / "technical_notes.md").write_text(notes, encoding="utf-8")


def run_clustering() -> dict[str, object]:
    """Fit train-only preprocessing and K-Means, then save selection/profiles."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, _ = load_split("clustering", "train")
    preprocessor = make_preprocessor(task="clustering")
    encoded_train = preprocessor.fit_transform(X_train)

    candidate_models: dict[int, KMeans] = {}
    rows: list[dict[str, float | int]] = []
    for k in K_VALUES:
        model = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_SEED)
        labels = model.fit_predict(encoded_train)
        candidate_models[k] = model
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(encoded_train, labels)),
            }
        )
    k_summary = pd.DataFrame(rows)
    elbow_k = _elbow_k(K_VALUES, k_summary["inertia"].tolist())
    if SELECTED_K not in candidate_models:
        raise ValueError(f"SELECTED_K={SELECTED_K} k=2–8 aralığında olmalı")
    k_summary["elbow_estimate"] = k_summary["k"] == elbow_k
    k_summary["selected"] = k_summary["k"] == SELECTED_K
    k_summary.to_csv(OUTPUT_DIR / "k_selection.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    axes[0].plot(k_summary["k"], k_summary["silhouette"], marker="o", color="#1261a0")
    axes[0].axvline(SELECTED_K, linestyle="--", color="#d15b42", label=f"seçilen k={SELECTED_K}")
    axes[0].set(title="Silhouette (train)", xlabel="k", ylabel="Silhouette")
    axes[0].legend(frameon=False)
    axes[1].plot(k_summary["k"], k_summary["inertia"], marker="o", color="#45855d")
    axes[1].axvline(elbow_k, linestyle=":", color="#8a5ab5", label=f"dirsek tahmini k={elbow_k}")
    axes[1].axvline(SELECTED_K, linestyle="--", color="#d15b42", label=f"seçilen k={SELECTED_K}")
    axes[1].set(title="Elbow / inertia (train)", xlabel="k", ylabel="Inertia")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.set_xticks(list(K_VALUES))
        ax.grid(alpha=0.18)
    fig.savefig(OUTPUT_DIR / "k_selection.png", dpi=180)
    plt.close(fig)

    labels = candidate_models[SELECTED_K].labels_
    sizes, numeric_summary, categorical_distribution, profile_summary = _write_cluster_profiles(
        X_train, labels
    )
    sizes.to_csv(OUTPUT_DIR / "cluster_sizes.csv", index=False)
    numeric_summary.to_csv(OUTPUT_DIR / "numeric_summaries.csv", index=False)
    categorical_distribution.to_csv(OUTPUT_DIR / "categorical_distributions.csv", index=False)
    profile_summary.to_csv(OUTPUT_DIR / "cluster_profiles.csv", index=False)
    pd.DataFrame({"train_row": np.arange(len(labels)), "cluster": labels}).to_csv(
        OUTPUT_DIR / "train_cluster_assignments.csv", index=False
    )
    _save_notes(
        selected_k=SELECTED_K,
        elbow_k=elbow_k,
        k_summary=k_summary,
        sizes=sizes,
        profiles=profile_summary,
    )
    return {"k_summary": k_summary, "cluster_sizes": sizes, "profiles": profile_summary}


if __name__ == "__main__":
    results = run_clustering()
    print(results["k_summary"].to_string(index=False))
    print(results["cluster_sizes"].to_string(index=False))
    print(results["profiles"].to_string(index=False))
