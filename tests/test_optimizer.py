"""定价决策器的单元测试（使用假需求模型，不依赖真实数据或训练产物）。"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.pricing.config import PriceRules, PricingConfig
from src.pricing.inventory import InventoryState
from src.pricing.optimizer import PriceOptimizer


class ElasticDemandModel:
    """按固定弹性变动需求：D(p) = base * (p / base_price)^(-elasticity)。"""

    def __init__(self, base: float = 2.0, elasticity: float = 2.0) -> None:
        self.base = base
        self.elasticity = elasticity

    def predict(self, context: pd.DataFrame, discount=1.0) -> np.ndarray:
        values = np.asarray(discount, dtype=float)
        if values.ndim == 0:
            values = np.full(len(context), float(values))
        return self.base * values ** (-self.elasticity)


def make_context(days: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=days, freq="D")}
    )


class PriceOptimizerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = PricingConfig(
            min_gross_margin_rate=0.10,
            price_rules=PriceRules(0.5, 1.0, 1.0),
            planning_horizon_days=1,
        )

    def test_respects_margin_floor_and_tie_prefers_regular_price(self) -> None:
        optimizer = PriceOptimizer(ElasticDemandModel(), self.config)
        decision = optimizer.decide(
            make_context(),
            InventoryState(),  # 没有库存：所有价格价值相同，应选最高价
            regular_price=10.0,
            unit_cost=7.5,  # 最低售价 = 8.333，按 1 元一档 -> 9、10 可行
        )
        self.assertAlmostEqual(decision.price, 10.0)
        self.assertAlmostEqual(decision.multiplier, 1.0)
        self.assertEqual(decision.reason, "regular_price")
        self.assertGreaterEqual(decision.price, 7.5 / (1 - 0.10) - 1e-9)

    def test_markdown_when_stock_expires_today(self) -> None:
        config = PricingConfig(
            min_gross_margin_rate=0.10,
            price_rules=PriceRules(0.5, 1.0, 0.1),
            planning_horizon_days=1,
        )
        optimizer = PriceOptimizer(
            ElasticDemandModel(base=2.0, elasticity=2.0), config
        )
        inventory = InventoryState()
        inventory.receive(10, shelf_life_days=1, received_day=0)

        decision = optimizer.decide(
            make_context(),
            inventory,
            regular_price=10.0,
            unit_cost=4.0,
        )

        self.assertEqual(decision.reason, "markdown")
        self.assertAlmostEqual(decision.price, 5.0)
        self.assertAlmostEqual(decision.multiplier, 0.5)
        self.assertAlmostEqual(decision.expected_demand_today, 8.0)
        self.assertAlmostEqual(decision.expected_value, 40.0 - 2.0 * 4.0)
        # 不能修改调用方的库存
        self.assertAlmostEqual(inventory.on_hand, 10)
        self.assertEqual(inventory.batches[0].remaining_days, 1)

    def test_markup_when_stock_is_very_low(self) -> None:
        config = PricingConfig(
            min_gross_margin_rate=0.0,
            price_rules=PriceRules(0.5, 1.2, 0.1),
            planning_horizon_days=1,
        )
        optimizer = PriceOptimizer(ElasticDemandModel(base=2.0, elasticity=2.0), config)
        inventory = InventoryState()
        inventory.receive(1, shelf_life_days=2, received_day=0)

        decision = optimizer.decide(
            make_context(), inventory, regular_price=10.0, unit_cost=4.0
        )

        self.assertEqual(decision.reason, "markup")
        self.assertAlmostEqual(decision.price, 12.0)
        self.assertAlmostEqual(decision.multiplier, 1.2)
        self.assertAlmostEqual(decision.expected_value, 12.0)

    def test_daily_change_limit_filters_candidates(self) -> None:
        config = PricingConfig(
            min_gross_margin_rate=0.0,
            price_rules=PriceRules(0.5, 1.0, 0.1),
            planning_horizon_days=1,
            max_daily_multiplier_change=0.1,
        )
        optimizer = PriceOptimizer(ElasticDemandModel(), config)
        decision = optimizer.decide(
            make_context(),
            InventoryState(),
            regular_price=10.0,
            unit_cost=4.0,
            previous_multiplier=0.6,
        )
        self.assertLessEqual(abs(decision.multiplier - 0.6), 0.1 + 1e-9)
        self.assertAlmostEqual(decision.price, 7.0)

    def test_horizon_uses_future_base_price_demand(self) -> None:
        config = PricingConfig(
            min_gross_margin_rate=0.0,
            price_rules=PriceRules(0.5, 1.0, 0.1),
            planning_horizon_days=2,
        )
        # 今天无库存，价格不会改变价值
        optimizer = PriceOptimizer(ElasticDemandModel(base=1.0, elasticity=1.0), config)
        decision = optimizer.decide(
            make_context(days=2),
            InventoryState(),
            regular_price=10.0,
            unit_cost=4.0,
        )
        self.assertAlmostEqual(decision.expected_value, 0.0)
        self.assertAlmostEqual(decision.price, 10.0)

    def test_explain_lists_all_candidates_and_matches_decision(self) -> None:
        config = PricingConfig(
            min_gross_margin_rate=0.10,
            price_rules=PriceRules(0.5, 1.0, 0.1),
            planning_horizon_days=2,
        )
        optimizer = PriceOptimizer(ElasticDemandModel(base=2.0, elasticity=2.0), config)
        inventory = InventoryState()
        inventory.receive(10, shelf_life_days=1, received_day=0)

        explanation = optimizer.explain(
            make_context(days=2), inventory, regular_price=10.0, unit_cost=4.0
        )

        prices = [candidate.price for candidate in explanation.candidates]
        self.assertEqual(prices, sorted(prices, reverse=True))
        self.assertEqual(len(prices), 51)  # 5.0 ~ 10.0，按 0.1 元一档
        self.assertTrue(all(price >= 4.0 / 0.9 - 1e-9 for price in prices))
        self.assertAlmostEqual(explanation.minimum_price, 4.0 / 0.9)
        selected = [
            candidate
            for candidate in explanation.candidates
            if abs(candidate.price - explanation.decision.price) < 1e-9
        ]
        self.assertEqual(len(selected), 1)
        self.assertAlmostEqual(selected[0].expected_value, explanation.decision.expected_value)
        self.assertAlmostEqual(
            selected[0].expected_demand_today, explanation.decision.expected_demand_today
        )
        # explain 也不应修改调用方库存
        self.assertAlmostEqual(inventory.on_hand, 10)
        self.assertEqual(inventory.batches[0].remaining_days, 1)

    def test_context_validation(self) -> None:
        optimizer = PriceOptimizer(ElasticDemandModel(), self.config)
        with self.assertRaises(ValueError):
            optimizer.decide(
                make_context(days=0), InventoryState(), regular_price=10.0, unit_cost=4.0
            )

        config = PricingConfig(
            planning_horizon_days=2,
            price_rules=PriceRules(0.5, 1.0, 0.1),
        )
        optimizer = PriceOptimizer(ElasticDemandModel(), config)
        with self.assertRaises(ValueError):
            optimizer.decide(
                make_context(days=1), InventoryState(), regular_price=10.0, unit_cost=4.0
            )

        bad_dates = pd.DataFrame(
            {"date": pd.to_datetime(["2024-01-01", "2024-01-03"])}
        )
        with self.assertRaises(ValueError):
            optimizer.decide(bad_dates, InventoryState(), regular_price=10.0, unit_cost=4.0)

        duplicate = pd.DataFrame(
            {"date": pd.to_datetime(["2024-01-01", "2024-01-01"])}
        )
        with self.assertRaises(ValueError):
            optimizer.decide(duplicate, InventoryState(), regular_price=10.0, unit_cost=4.0)


if __name__ == "__main__":
    unittest.main()
