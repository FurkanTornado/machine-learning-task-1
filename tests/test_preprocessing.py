"""Short checks for data integrity and the shared preprocessing contract."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    ACADEMIC_COLUMNS,
    CLASSIFICATION_TARGET,
    EXCLUDED_TEMPORAL_FEATURES,
    FEATURE_COLUMNS,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    RANDOM_SEED,
    REGRESSION_TARGET,
    TARGET_COLUMNS,
    load_split,
    validate_dataset_integrity,
)
from src.preprocessing import make_model_pipeline, make_preprocessor


class DataLoadingTests(unittest.TestCase):
    def test_existing_split_manifests_and_schemas_are_intact(self) -> None:
        self.assertEqual(RANDOM_SEED, 42)
        counts = validate_dataset_integrity(root=PROJECT_ROOT)
        self.assertEqual(
            counts,
            {
                "classification": {"train": 3097, "validation": 664, "test": 663},
                "regression": {"train": 3539, "validation": 443, "test": 442},
                "clustering": {"train": 2654, "validation": 885, "test": 885},
            },
        )

    def test_supervised_loaders_exclude_targets_and_unavailable_features_from_x(self) -> None:
        for task, target_name in (
            ("classification", CLASSIFICATION_TARGET),
            ("regression", REGRESSION_TARGET),
        ):
            with self.subTest(task=task):
                features, target = load_split(task, "train", root=PROJECT_ROOT)
                self.assertEqual(tuple(features.columns), FEATURE_COLUMNS)
                self.assertIsNotNone(target)
                self.assertEqual(target.name, target_name)
                self.assertTrue(set(TARGET_COLUMNS).isdisjoint(features.columns))
                self.assertTrue(set(ACADEMIC_COLUMNS).isdisjoint(features.columns))
                self.assertTrue(set(EXCLUDED_TEMPORAL_FEATURES).isdisjoint(features.columns))

    def test_clustering_loader_projects_same_18_features(self) -> None:
        features, target = load_split("clustering", "train", root=PROJECT_ROOT)
        self.assertEqual(tuple(features.columns), FEATURE_COLUMNS)
        self.assertIsNone(target)


class PreprocessingTests(unittest.TestCase):
    def _training_rows(self) -> pd.DataFrame:
        rows = []
        category_values = {column: "0" for column in NOMINAL_FEATURES}
        for index in range(2):
            row = dict(category_values)
            row.update({column: float(index * 2) for column in NUMERIC_FEATURES})
            rows.append(row)
        rows[0]["Mother's qualification"] = "34"  # UCI Unknown code
        rows[1]["Mother's qualification"] = ""  # blank remains a distinct category
        rows[0]["Mother's occupation"] = "99"  # UCI (blank) code
        rows[1]["Mother's occupation"] = "90"  # valid Other Situation code
        return pd.DataFrame(rows, columns=FEATURE_COLUMNS)

    def test_encoder_preserves_special_categories_and_ignores_unknowns(self) -> None:
        training = self._training_rows()
        preprocessor = make_preprocessor()
        transformed_train = preprocessor.fit_transform(training)

        nominal_pipeline = preprocessor.named_transformers_["nominal"]
        encoder = nominal_pipeline.named_steps["onehot"]
        categories = dict(zip(NOMINAL_FEATURES, encoder.categories_))
        self.assertIn("34", categories["Mother's qualification"])
        self.assertIn("", categories["Mother's qualification"])
        self.assertIn("99", categories["Mother's occupation"])
        self.assertIn("90", categories["Mother's occupation"])
        self.assertGreaterEqual(transformed_train.shape[1], len(NOMINAL_FEATURES) + len(NUMERIC_FEATURES))

        numeric_scaler = preprocessor.named_transformers_["numeric"].named_steps["scale"]
        np.testing.assert_allclose(numeric_scaler.mean_, np.ones(len(NUMERIC_FEATURES)))

        unseen = training.iloc[[0]].copy()
        unseen.loc[:, "Marital status"] = "unseen-code"
        transformed_unseen = preprocessor.transform(unseen)
        self.assertEqual(transformed_unseen.shape[1], transformed_train.shape[1])

    def test_pipeline_contains_unfitted_preprocessing_before_estimator(self) -> None:
        estimator = LogisticRegression(random_state=42)
        pipeline = make_model_pipeline(estimator, task="classification")
        self.assertIsInstance(pipeline, Pipeline)
        self.assertIsInstance(pipeline.named_steps["preprocess"], type(make_preprocessor()))
        self.assertIs(pipeline.named_steps["model"], estimator)
        self.assertFalse(hasattr(pipeline.named_steps["preprocess"], "transformers_"))

        preprocessor = make_preprocessor()
        self.assertEqual(preprocessor.remainder, "drop")
        self.assertEqual(preprocessor.transformers[0][1].named_steps["onehot"].handle_unknown, "ignore")
        self.assertIsInstance(
            preprocessor.transformers[1][1].named_steps["scale"], StandardScaler
        )
        self.assertIsInstance(
            preprocessor.transformers[0][1].named_steps["onehot"], OneHotEncoder
        )


if __name__ == "__main__":
    unittest.main()
