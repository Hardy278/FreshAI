"""定价仿真闭环的单元测试（假需求模型 + 合成上下文）。"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.pricing.config import PriceRules, PricingConfig, PricingInputs
from src.pricing.simulation import (
    STRATEGY_DYNAMIC,
    STRATEGY_FIXED,
    PricingSimulator,
)


class NoFitDemandModel:
    """简单的确定性需求模型；如果被要求训练就立刻报错。"""

    def __init__(self, base: float = 10.0, elasticity: float = 1.5) -> None:
        self.base = base
        self.elasticity = elasticity
        self.predict_calls = 0

    def predict(self, context: pd.DataFrame, discount=1.0) -> np.ndarray:
        self.predict_calls += 1
        values = np.asarray(discount, dtype=float)
        if values.ndim == 0:
            values = np.full(len(context), float(values))
        return self.base * values ** (-self.elasticity)

    def fit(self, *args, **kwargs):  # pragma: no cover - 被调用即失败
        raise AssertionError("消费端仿真不应调用 fit")


def make_context(days: int, store_id: int = 1, product_id: int = 100) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "city_id": 1,
            "store_id": store_id,
            "management_group_id": 2,
            "first_category_id": 3,
            "second_category_id": 4,
            "third_category_id": 5,
            "product_id": product_id,
            "holiday_flag": 0,
            "activity_flag": 0,
            "precpt": 0.0,
            "avg_temperature": 8.0,
            "avg_humidity": 60.0,
            "avg_wind_level": 2.0,
        }
    )


class PricingSimulatorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.pricing_config = PricingConfig(
            min_gross_margin_rate=0.05,
            price_rules=PriceRules(0.5, 1.0, 0.1),
            planning_horizon_days=2,
        )
        self.inputs = PricingInputs(
            regular_price=1.0,
            cost_ratio=0.6,
            shelf_life_days=2,
            initial_inventory_days=2,
            lead_time_days=1,
            review_period_days=1,
            safety_stock_days=0.5,
        )
        self.simulation_days = 5
        self.required_days = self.simulation_days + max(
            self.pricing_config.planning_horizon_days, self.inputs.coverage_days
        ) - 1

    def make_simulator(self) -> PricingSimulator:
        return PricingSimulator(
            demand_model=NoFitDemandModel(),
            pricing_config=self.pricing_config,
            inputs=self.inputs,
            simulation_days=self.simulation_days,
        )

    def test_end_to_end_results_and_invariants(self) -> None:
        simulator = self.make_simulator()
        context = make_context(self.required_days)

        result = simulator.run(context)

        self.assertEqual(set(result.daily["strategy"].unique()), {STRATEGY_FIXED, STRATEGY_DYNAMIC})
        self.assertEqual(len(result.daily), self.simulation_days * 2)
        self.assertEqual(len(result.by_strategy), 2)
        self.assertEqual(result.by_strategy.set_index("strategy").index.tolist()[0], STRATEGY_FIXED)

        fixed = result.daily[result.daily["strategy"] == STRATEGY_FIXED]
        self.assertTrue((fixed["multiplier"] == 1.0).all())

        dynamic = result.daily[result.daily["strategy"] == STRATEGY_DYNAMIC]
        floor_price = self.inputs.unit_cost / (1 - self.pricing_config.min_gross_margin_rate)
        self.assertTrue((dynamic["price"] >= floor_price - 1e-9).all())
        self.assertTrue((dynamic["multiplier"] >= 0.5 - 1e-9).all())

        # 库存守恒：期初 + 到货 = 售出 + 过期 + 期末在库
        for (strategy,), group in result.daily.groupby(["strategy"]):
            summary = result.summary[result.summary["strategy"] == strategy].iloc[0]
            lhs = summary["initial_inventory"] + summary["units_received"]
            rhs = group["sold"].sum() + group["expired"].sum() + summary["ending_on_hand"]
            self.assertAlmostEqual(lhs, rhs, places=6)

        # 汇总结果与明细一致
        dynamic_summary = result.by_strategy.set_index("strategy").loc[STRATEGY_DYNAMIC]
        self.assertAlmostEqual(dynamic_summary["units_sold"], dynamic["sold"].sum())
        self.assertAlmostEqual(dynamic_summary["revenue"], dynamic["revenue"].sum())

    def test_deterministic_runs_are_identical(self) -> None:
        context = make_context(self.required_days)
        first = self.make_simulator().run(context)
        second = self.make_simulator().run(context)

        pd.testing.assert_frame_equal(first.daily, second.daily)
        pd.testing.assert_frame_equal(first.summary, second.summary)
        pd.testing.assert_frame_equal(first.by_strategy, second.by_strategy)

    def test_multiple_series(self) -> None:
        context = pd.concat(
            [
                make_context(self.required_days, store_id=1, product_id=100),
                make_context(self.required_days, store_id=2, product_id=101),
            ],
            ignore_index=True,
        )
        result = self.make_simulator().run(context)

        self.assertEqual(result.summary["store_id"].nunique(), 2)
        self.assertEqual(result.by_strategy.iloc[0]["series_count"], 2)

    def test_missing_or_short_context_is_rejected(self) -> None:
        simulator = self.make_simulator()
        with self.assertRaises(ValueError):
            simulator.run(make_context(self.required_days - 1))

        too_short_one_series = pd.concat(
            [
                make_context(self.required_days, store_id=1, product_id=100),
                make_context(self.required_days - 1, store_id=2, product_id=101),
            ],
            ignore_index=True,
        )
        with self.assertRaises(ValueError):
            simulator.run(too_short_one_series)

    def test_non_contiguous_dates_rejected(self) -> None:
        context = make_context(self.required_days)
        context = context.drop(index=2).reset_index(drop=True)
        with self.assertRaises(ValueError):
            self.make_simulator().run(context)

    def test_consumer_never_trains(self) -> None:
        model = NoFitDemandModel()
        simulator = PricingSimulator(
            demand_model=model,
            pricing_config=self.pricing_config,
            inputs=self.inputs,
            simulation_days=self.simulation_days,
        )
        simulator.run(make_context(self.required_days))
        self.assertGreater(model.predict_calls, 0)


if __name__ == "__main__":
    unittest.main()
