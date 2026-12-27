"""定价输入参数与校验逻辑的单元测试。"""

from __future__ import annotations

import unittest

from src.pricing.config import PriceRules, PricingConfig, PricingInputs


class PriceRulesTest(unittest.TestCase):
    def test_default_is_cent_based(self) -> None:
        rules = PriceRules()
        self.assertEqual(rules.price_step, 0.01)
        self.assertEqual(rules.min_multiplier, 0.5)
        self.assertEqual(rules.max_multiplier, 1.0)

    def test_invalid_rules(self) -> None:
        with self.assertRaises(ValueError):
            PriceRules(min_multiplier=0.0)
        with self.assertRaises(ValueError):
            PriceRules(min_multiplier=0.8, max_multiplier=0.5)
        with self.assertRaises(ValueError):
            PriceRules(price_step=0.0)


class PricingConfigTest(unittest.TestCase):
    def test_feasible_prices_use_cents_and_respect_margin_floor(self) -> None:
        config = PricingConfig(
            min_gross_margin_rate=0.10,
            price_rules=PriceRules(min_multiplier=0.5, max_multiplier=1.0, price_step=0.01),
        )
        prices = config.feasible_prices(regular_price=10.0, unit_cost=6.0)

        # 最低售价 = 6 / 0.9 = 6.666...；按分向上取整后第一个候选价是 6.67
        self.assertAlmostEqual(prices[0], 6.67)
        self.assertAlmostEqual(prices[-1], 10.0)
        self.assertEqual(len(prices), 334)
        self.assertTrue(all(round(price, 2) == price for price in prices))
        self.assertTrue(all(10.0 * 0.5 - 1e-9 <= price <= 10.0 + 1e-9 for price in prices))
        self.assertTrue(all(price >= 6.0 / 0.9 - 1e-9 for price in prices))

    def test_feasible_prices_respect_daily_change_limit(self) -> None:
        config = PricingConfig(
            min_gross_margin_rate=0.0,
            price_rules=PriceRules(min_multiplier=0.5, max_multiplier=1.0, price_step=0.1),
            max_daily_multiplier_change=0.1,
        )
        prices = config.feasible_prices(
            regular_price=10.0, unit_cost=0.0, previous_multiplier=0.8
        )
        # 允许的倍数范围 0.7~0.9，即价格 7.0~9.0，按 0.1 元一档
        self.assertAlmostEqual(prices[0], 7.0)
        self.assertAlmostEqual(prices[-1], 9.0)
        self.assertEqual(len(prices), 21)

    def test_no_feasible_price_raises(self) -> None:
        config = PricingConfig(
            min_gross_margin_rate=0.2,
            price_rules=PriceRules(min_multiplier=0.5, max_multiplier=0.9, price_step=0.01),
        )
        with self.assertRaises(ValueError):
            config.feasible_prices(regular_price=1.0, unit_cost=0.95)

    def test_too_many_candidates_is_rejected(self) -> None:
        config = PricingConfig(price_rules=PriceRules(price_step=0.0001))
        with self.assertRaises(ValueError):
            config.feasible_prices(regular_price=1.0, unit_cost=0.0)

    def test_invalid_config(self) -> None:
        with self.assertRaises(ValueError):
            PricingConfig(min_gross_margin_rate=1.0)
        with self.assertRaises(ValueError):
            PricingConfig(planning_horizon_days=0)
        with self.assertRaises(ValueError):
            PricingConfig(holding_cost_rate_per_day=-0.1)
        with self.assertRaises(ValueError):
            PricingConfig(max_daily_multiplier_change=1.1)

    def test_holding_cost(self) -> None:
        config = PricingConfig(holding_cost_rate_per_day=0.01)
        self.assertAlmostEqual(config.holding_cost_per_unit_day(20.0), 0.2)


class PricingInputsTest(unittest.TestCase):
    def test_defaults_and_derived_values(self) -> None:
        inputs = PricingInputs(regular_price=2.0, cost_ratio=0.5, shelf_life_days=3)
        self.assertAlmostEqual(inputs.unit_cost, 1.0)
        self.assertEqual(inputs.coverage_days, 2)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            PricingInputs(regular_price=0)
        with self.assertRaises(ValueError):
            PricingInputs(cost_ratio=1.0)
        with self.assertRaises(ValueError):
            PricingInputs(shelf_life_days=0)
        with self.assertRaises(ValueError):
            PricingInputs(lead_time_days=0)
        with self.assertRaises(ValueError):
            PricingInputs(review_period_days=0)


if __name__ == "__main__":
    unittest.main()
