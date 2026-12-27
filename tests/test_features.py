"""FreshRetailNet-LT 特征构建的单元测试。"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    build_feature_frame,
    fit_category_values,
    to_feature_matrix,
)


def make_raw_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "city_id": 1,
                "store_id": 10,
                "management_group_id": 2,
                "first_category_id": 3,
                "second_category_id": 4,
                "third_category_id": 5,
                "product_id": 100,
                "dt": "2024-01-06",
                "discount": 1.0,
                "holiday_flag": 0,
                "activity_flag": 0,
                "precpt": 0.0,
                "avg_temperature": 8.5,
                "avg_humidity": 60.0,
                "avg_wind_level": 2.0,
            },
            {
                "city_id": 1,
                "store_id": 10,
                "management_group_id": 2,
                "first_category_id": 3,
                "second_category_id": 4,
                "third_category_id": 5,
                "product_id": 101,
                "dt": "2024-01-07",
                "discount": 0.8,
                "holiday_flag": 1,
                "activity_flag": 1,
                "precpt": 1.2,
                "avg_temperature": 5.0,
                "avg_humidity": 70.0,
                "avg_wind_level": 3.0,
            },
        ]
    )


class FeatureBuilderTest(unittest.TestCase):
    def test_build_feature_frame(self) -> None:
        frame = build_feature_frame(make_raw_frame())

        self.assertTrue(pd.api.types.is_datetime64_any_dtype(frame["date"]))
        self.assertIn("log_discount", frame.columns)
        self.assertAlmostEqual(frame.loc[1, "log_discount"], float(np.log(0.8)))
        self.assertEqual(int(frame.loc[0, "day_of_week"]), 5)  # 2024-01-06 是周六
        self.assertEqual(int(frame.loc[0, "is_weekend"]), 1)
        self.assertEqual(int(frame.loc[1, "is_weekend"]), 1)
        self.assertEqual(int(frame.loc[0, "week_of_year"]), 1)

    def test_feature_matrix_uses_saved_categories(self) -> None:
        frame = build_feature_frame(make_raw_frame())
        categories = fit_category_values(frame)

        train_matrix = to_feature_matrix(frame, fit_categories=True)
        self.assertEqual(list(train_matrix.columns), list(FEATURE_COLUMNS))
        for column in CATEGORICAL_FEATURES:
            self.assertTrue(isinstance(train_matrix[column].dtype, pd.CategoricalDtype))

        predict_matrix = to_feature_matrix(frame, categories)
        self.assertEqual(predict_matrix.shape, train_matrix.shape)
        self.assertTrue(isinstance(predict_matrix["store_id"].dtype, pd.CategoricalDtype))

        with self.assertRaises(ValueError):
            to_feature_matrix(frame)

        with self.assertRaises(ValueError):
            to_feature_matrix(frame, categories, fit_categories=True)

    def test_unseen_category_becomes_missing(self) -> None:
        frame = build_feature_frame(make_raw_frame())
        categories = fit_category_values(frame)
        changed = frame.copy()
        changed.loc[0, "store_id"] = "9999"

        matrix = to_feature_matrix(changed, categories)

        self.assertTrue(pd.isna(matrix.loc[0, "store_id"]))

    def test_build_feature_frame_accepts_existing_date_column(self) -> None:
        raw = make_raw_frame().drop(columns=["dt"])
        raw["date"] = pd.to_datetime(["2024-01-06", "2024-01-07"])
        frame = build_feature_frame(raw)
        self.assertEqual(len(frame), 2)


if __name__ == "__main__":
    unittest.main()
