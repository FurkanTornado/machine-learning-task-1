"""Load the existing dataset splits without regenerating or reshuffling them."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANDOM_SEED = 42
EXPECTED_SOURCE_ROWS = 4_424

Task = Literal["classification", "regression", "clustering"]
Split = Literal["train", "validation", "test"]

CLASSIFICATION_TARGET = "Target"
REGRESSION_TARGET = "Curricular units 1st sem (grade)"
TARGET_COLUMNS = (CLASSIFICATION_TARGET, REGRESSION_TARGET)

ACADEMIC_COLUMNS = (
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    REGRESSION_TARGET,
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
)

# Source-schema features available in the prepared CSVs before the conservative
# time-availability filter. Their existing order is retained in FEATURE_COLUMNS.
PREPARED_FEATURE_COLUMNS = (
    "Marital status",
    "Application mode",
    "Application order",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Previous qualification (grade)",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Admission grade",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "Age at enrollment",
    "International",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)

EXCLUDED_TEMPORAL_FEATURES = (
    "Debtor",
    "Tuition fees up to date",
    "Scholarship holder",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
)

FEATURE_COLUMNS = tuple(
    column for column in PREPARED_FEATURE_COLUMNS
    if column not in EXCLUDED_TEMPORAL_FEATURES
)

NOMINAL_FEATURES = (
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Gender",
    "International",
)

# Application order is ordinal. Scaling preserves its order without treating
# its codes as unrelated nominal categories.
NUMERIC_FEATURES = (
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
)

TASK_TARGETS: dict[str, str | None] = {
    "classification": CLASSIFICATION_TARGET,
    "regression": REGRESSION_TARGET,
    "clustering": None,
}

SPLITS = ("train", "validation", "test")


def _task_name(task: str) -> str:
    if task not in TASK_TARGETS:
        raise ValueError(f"Görev classification, regression veya clustering olmalı: {task!r}")
    return task


def expected_dataset_columns(task: Task | str) -> tuple[str, ...]:
    """Return the exact existing on-disk schema for a prepared task CSV."""
    task_name = _task_name(task)
    target = TASK_TARGETS[task_name]
    return PREPARED_FEATURE_COLUMNS + ((target,) if target is not None else ())


def load_split(
    task: Task | str,
    split: Split | str,
    *,
    root: str | Path = PROJECT_ROOT,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Load one existing split, returning only the 18 approved features and y.

    Categorical values are kept as strings and empty strings remain empty
    strings. In particular, coded ``Unknown``/``(blank)`` values and any true
    blank cells are never converted into one another or into missing values.
    The function does not create splits or fit any transformer.
    """
    task_name = _task_name(task)
    if split not in SPLITS:
        raise ValueError(f"Bölme train, validation veya test olmalı: {split!r}")

    root_path = Path(root)
    csv_path = root_path / "datasets" / task_name / f"{split}.csv"
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    expected = expected_dataset_columns(task_name)
    actual = tuple(frame.columns)
    if actual != expected:
        raise ValueError(
            f"{csv_path}: sütun şeması uyuşmuyor. Beklenen {expected!r}, bulunan {actual!r}"
        )

    features = frame.loc[:, FEATURE_COLUMNS].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="raise")

    target_column = TASK_TARGETS[task_name]
    if target_column is None:
        return features, None

    target = frame[target_column].copy()
    target.name = target_column
    if task_name == "regression":
        target = pd.to_numeric(target, errors="raise")
        target.name = target_column
    return features, target


def validate_dataset_integrity(*, root: str | Path = PROJECT_ROOT) -> dict[str, dict[str, int]]:
    """Check prepared schemas, manifest partitions, and file row-count matches.

    Test CSV values are read only to check their schema and exact correspondence
    to the source rows named by the manifest. No target or feature statistics
    are calculated.
    """
    root_path = Path(root)
    source_path = root_path / "data.csv"
    raw_copy_path = root_path / "datasets" / "raw" / "data.csv"
    if source_path.read_bytes() != raw_copy_path.read_bytes():
        raise ValueError("data.csv ile datasets/raw/data.csv bayt düzeyinde aynı değil")

    with source_path.open("r", encoding="utf-8-sig", newline="") as source_file:
        source_reader = csv.reader(source_file, delimiter=";")
        source_header = tuple(value.strip() for value in next(source_reader, ()))
        if not source_header or len(set(source_header)) != len(source_header):
            raise ValueError("data.csv başlığı boş veya yinelenen sütun içeriyor")
        source_rows = []
        for row_number, values in enumerate(source_reader, start=2):
            if len(values) != len(source_header):
                raise ValueError(f"data.csv:{row_number}: kaynak sütun sayısı uyuşmuyor")
            source_rows.append(dict(zip(source_header, values)))
    if len(source_rows) != EXPECTED_SOURCE_ROWS:
        raise ValueError(
            f"data.csv: {len(source_rows)} satır, beklenen {EXPECTED_SOURCE_ROWS}"
        )

    result: dict[str, dict[str, int]] = {}
    for task in TASK_TARGETS:
        task_dir = root_path / "datasets" / task
        expected_header = expected_dataset_columns(task)
        manifest_path = task_dir / "manifest.csv"
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as manifest_file:
            reader = csv.DictReader(manifest_file)
            if tuple(reader.fieldnames or ()) != ("source_row_id", "split"):
                raise ValueError(f"{manifest_path}: beklenmeyen manifest başlığı")
            manifest_rows = list(reader)

        ids_by_split: dict[str, list[int]] = {split_name: [] for split_name in SPLITS}
        all_ids: list[int] = []
        for row_number, row in enumerate(manifest_rows, start=2):
            split_name = row["split"]
            if split_name not in ids_by_split:
                raise ValueError(f"{manifest_path}:{row_number}: geçersiz bölme {split_name!r}")
            try:
                source_row_id = int(row["source_row_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{manifest_path}:{row_number}: geçersiz source_row_id") from exc
            if not 1 <= source_row_id <= EXPECTED_SOURCE_ROWS:
                raise ValueError(f"{manifest_path}:{row_number}: source_row_id aralık dışında")
            ids_by_split[split_name].append(source_row_id)
            all_ids.append(source_row_id)

        if len(all_ids) != EXPECTED_SOURCE_ROWS or len(set(all_ids)) != EXPECTED_SOURCE_ROWS:
            raise ValueError(f"{manifest_path}: kaynak kimlikleri yineleniyor veya eksik")
        if set(all_ids) != set(range(1, EXPECTED_SOURCE_ROWS + 1)):
            raise ValueError(f"{manifest_path}: kaynak kimlikleri 1–{EXPECTED_SOURCE_ROWS} aralığını kapsamıyor")

        task_counts: dict[str, int] = {}
        for split_name in SPLITS:
            csv_path = task_dir / f"{split_name}.csv"
            with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
                reader = csv.reader(csv_file)
                header = tuple(next(reader, ()))
                if header != expected_header:
                    raise ValueError(
                        f"{csv_path}: sütun şeması uyuşmuyor. "
                        f"Beklenen {expected_header!r}, bulunan {header!r}"
                    )
                row_count = 0
                for row_number, values in enumerate(reader, start=2):
                    if len(values) != len(expected_header):
                        raise ValueError(
                            f"{csv_path}:{row_number}: {len(values)} alan, "
                            f"beklenen {len(expected_header)}"
                        )
                    source_row_id = ids_by_split[split_name][row_count]
                    expected_values = tuple(
                        source_rows[source_row_id - 1][column] for column in expected_header
                    )
                    if tuple(values) != expected_values:
                        raise ValueError(
                            f"{csv_path}:{row_number}: içerik manifestteki kaynak satır "
                            f"{source_row_id} ile eşleşmiyor"
                        )
                    row_count += 1
            if row_count != len(ids_by_split[split_name]):
                raise ValueError(
                    f"{csv_path}: {row_count} satır, manifestte {len(ids_by_split[split_name])} kimlik"
                )
            task_counts[split_name] = row_count
        result[task] = task_counts
    return result
