"""Leakage-safe sklearn preprocessing for the existing dataset tasks."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import NOMINAL_FEATURES, NUMERIC_FEATURES, Task


def make_preprocessor(task: Task = "classification") -> ColumnTransformer:
    """Create an unfitted transformer for the approved 18-feature schema.

    Fit this object only on the corresponding training partition. For cross
    validation, place it inside ``make_model_pipeline`` so sklearn refits it on
    each fold's training rows.
    """
    if task not in ("classification", "regression", "clustering"):
        raise ValueError(f"Görev classification, regression veya clustering olmalı: {task!r}")
    return ColumnTransformer(
        transformers=[
            (
                "nominal",
                Pipeline(
                    steps=[
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(NOMINAL_FEATURES),
            ),
            (
                "numeric",
                Pipeline(steps=[("scale", StandardScaler())]),
                list(NUMERIC_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_model_pipeline(estimator: Any, *, task: Task = "classification") -> Pipeline:
    """Combine preprocessing and an estimator into one leakage-safe pipeline.

    Passing this pipeline to ``cross_validate``/``GridSearchCV`` makes sklearn
    clone and fit the preprocessing independently inside each training fold.
    This helper builds the pipeline but does not fit it or train a model.
    """
    return Pipeline(
        steps=[
            ("preprocess", make_preprocessor(task)),
            ("model", estimator),
        ]
    )
