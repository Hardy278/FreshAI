"""配置覆盖与消费端模型包装的单元测试。"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features import CATEGORICAL_FEATURES, fit_category_values
from src.models.demand import FreshRetailDemandModel
from src.utils import apply_overrides


class OverrideTest(unittest.TestCase):
    def test_nested_override_and_types(self) -> None:
        base = {
            "inputs": {"shelf_life_days": 5, "cost_ratio": 0.7},
            "series_limit": None,
            "output_dir": "",
        }
        result = apply_overrides(
            base,
            [
                "inputs.shelf_life_days=3",
                "inputs.cost_ratio=0.55",
                "series_limit=10",
                "output_dir=artifacts/tmp",
            ],
        )
        self.assertEqual(result["inputs"]["shelf_life_days"], 3)
        self.assertAlmostEqual(result["inputs"]["cost_ratio"], 0.55)
        self.assertEqual(result["series_limit"], 10)
        self.assertEqual(result["output_dir"], "artifacts/tmp")
        # 原配置不能被修改
        self.assertEqual(base["inputs"]["shelf_life_days"], 5)
        self.assertIsNone(base["series_limit"])

    def test_unknown_path_or_bad_format_raises(self) -> None:
        base = {"inputs": {"shelf_life_days": 5}}
        with self.assertRaises(KeyError):
            apply_overrides(base, ["inputs.unknown=1"])
        with self.assertRaises(KeyError):
            apply_overrides(base, ["unknown=1"])
        with self.assertRaises(ValueError):
            apply_overrides(base, ["inputs.shelf_life_days"])


def _context() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": "2024-01-01",
                "city_id": 1,
                "store_id": 1,
                "management_group_id": 2,
                "first_category_id": 3,
                "second_category_id": 4,
                "third_category_id": 5,
                "product_id": 100,
                "holiday_flag": 0,
                "activity_flag": 0,
                "precpt": 0.0,
                "avg_temperature": 8.0,
                "avg_humidity": 60.0,
                "avg_wind_level": 2.0,
            },
            {
                "date": "2024-01-02",
                "city_id": 1,
                "store_id": 2,
                "management_group_id": 2,
                "first_category_id": 3,
                "second_category_id": 4,
                "third_category_id": 5,
                "product_id": 101,
                "holiday_flag": 0,
                "activity_flag": 0,
                "precpt": 0.0,
                "avg_temperature": 8.0,
                "avg_humidity": 60.0,
                "avg_wind_level": 2.0,
            },
        ]
    )


class FakeBooster:
    """按输入顺序返回固定值，用来检查预测顺序与价格覆盖。"""

    def __init__(self) -> None:
        self.seen_discounts: list[float] = []

    def predict(self, matrix: pd.DataFrame) -> np.ndarray:
        self.seen_discounts.extend(matrix["discount"].astype(float).tolist())
        return np.array([0.0, np.log1p(2.0)][: len(matrix)]).astype(float)


class DemandModelWrapperTest(unittest.TestCase):
    def test_predict_keeps_input_order_and_overrides_discount(self) -> None:
        frame = _context()
        # 用 build_feature_frame 生成类别取值（无需真实训练数据）
        from src.features import build_feature_frame

        categories = fit_category_values(build_feature_frame(frame.assign(discount=1.0)))
        booster = FakeBooster()
        model = FreshRetailDemandModel(booster, categories, target_transform="log1p")

        predictions = model.predict(frame, discount=[0.8, 0.9])

        self.assertTrue(np.allclose(predictions, [0.0, 2.0]))
        self.assertEqual(booster.seen_discounts, [0.8, 0.9])
        self.assertFalse(hasattr(FreshRetailDemandModel, "fit"))
        self.assertFalse(hasattr(FreshRetailDemandModel, "train"))

    def test_predict_rejects_invalid_discount(self) -> None:
        frame = _context()
        from src.features import build_feature_frame

        categories = fit_category_values(build_feature_frame(frame.assign(discount=1.0)))
        model = FreshRetailDemandModel(FakeBooster(), categories)
        with self.assertRaises(ValueError):
            model.predict(frame, discount=0.0)
        with self.assertRaises(ValueError):
            model.predict(frame, discount=[0.8])


if __name__ == "__main__":
    unittest.main()
