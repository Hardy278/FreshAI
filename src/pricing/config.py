"""动态定价模块的输入参数与校验。

这里的所有数值都是“输入参数”：由使用者在运行定价/仿真时通过配置传入，
不是写死在模型里的常量。修改这些参数不会触发任何模型训练。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any, Mapping

_MAX_CANDIDATE_PRICES = 5000


def _require_finite(value: float, name: str) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} 必须是数值，收到：{value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} 必须是有限数值，收到：{value!r}")


def _check_keys(data: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{where} 存在未知配置项：{sorted(unknown)}")


@dataclass(frozen=True)
class PriceRules:
    """允许的价格范围与货币步长。

    价格倍数 = 实际售价 / 常规售价；1.0 表示原价，0.9 表示九折。
    price_step 是货币单位下的调价步长：0.01 表示按“分”穷举候选价。
    """

    min_multiplier: float = 0.5
    max_multiplier: float = 1.0
    price_step: float = 0.01

    def __post_init__(self) -> None:
        _require_finite(self.min_multiplier, "min_multiplier")
        _require_finite(self.max_multiplier, "max_multiplier")
        _require_finite(self.price_step, "price_step")
        if self.min_multiplier <= 0:
            raise ValueError("min_multiplier 必须大于 0")
        if self.max_multiplier < self.min_multiplier:
            raise ValueError("max_multiplier 不能小于 min_multiplier")
        if self.price_step <= 0:
            raise ValueError("price_step 必须大于 0")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "PriceRules":
        payload = dict(data or {})
        _check_keys(payload, {"min_multiplier", "max_multiplier", "price_step"}, "price_rules")
        return cls(**payload)


@dataclass(frozen=True)
class PricingConfig:
    """定价决策参数（输入项）。"""

    min_gross_margin_rate: float = 0.10
    price_rules: PriceRules = field(default_factory=PriceRules)
    planning_horizon_days: int = 7
    holding_cost_rate_per_day: float = 0.0
    max_daily_multiplier_change: float | None = None

    def __post_init__(self) -> None:
        _require_finite(self.min_gross_margin_rate, "min_gross_margin_rate")
        if not 0.0 <= self.min_gross_margin_rate < 1.0:
            raise ValueError("min_gross_margin_rate 必须在 [0, 1) 之间")
        if not isinstance(self.price_rules, PriceRules):
            raise TypeError("price_rules 必须是 PriceRules")
        if not isinstance(self.planning_horizon_days, int) or isinstance(
            self.planning_horizon_days, bool
        ):
            raise TypeError("planning_horizon_days 必须是整数")
        if self.planning_horizon_days < 1:
            raise ValueError("planning_horizon_days 必须大于等于 1")
        _require_finite(self.holding_cost_rate_per_day, "holding_cost_rate_per_day")
        if self.holding_cost_rate_per_day < 0:
            raise ValueError("holding_cost_rate_per_day 不能为负数")
        if self.max_daily_multiplier_change is not None:
            _require_finite(self.max_daily_multiplier_change, "max_daily_multiplier_change")
            if not 0.0 <= self.max_daily_multiplier_change <= 1.0:
                raise ValueError("max_daily_multiplier_change 必须在 [0, 1] 之间")

    def minimum_price(self, unit_cost: float) -> float:
        """满足最低毛利率要求的最低价。"""

        _require_finite(unit_cost, "unit_cost")
        if unit_cost < 0:
            raise ValueError("unit_cost 不能为负数")
        return unit_cost / (1.0 - self.min_gross_margin_rate)

    def holding_cost_per_unit_day(self, regular_price: float) -> float:
        """每单位每天持有成本（金额）。"""

        _require_finite(regular_price, "regular_price")
        if regular_price <= 0:
            raise ValueError("regular_price 必须大于 0")
        return self.holding_cost_rate_per_day * regular_price

    def feasible_prices(
        self,
        *,
        regular_price: float,
        unit_cost: float,
        previous_multiplier: float | None = None,
    ) -> tuple[float, ...]:
        """按货币步长生成所有可行的候选价格（从低到高）。

        候选价同时满足：
        - 价格带：min_multiplier * 常规售价 <= 价格 <= max_multiplier * 常规售价；
        - 最低毛利率：价格 >= 单位成本 / (1 - 最低毛利率)；
        - 价格是最小步长 price_step 的整数倍；
        - 若给出 previous_multiplier 且设置了单日调价幅度，则满足调价限制。
        """

        _require_finite(regular_price, "regular_price")
        if regular_price <= 0:
            raise ValueError("regular_price 必须大于 0")
        _require_finite(unit_cost, "unit_cost")
        if unit_cost < 0:
            raise ValueError("unit_cost 不能为负数")

        if previous_multiplier is not None:
            _require_finite(previous_multiplier, "previous_multiplier")
            if previous_multiplier <= 0:
                raise ValueError("previous_multiplier 必须大于 0")

        rules = self.price_rules
        price_floor = self.minimum_price(unit_cost)
        lower = max(regular_price * rules.min_multiplier, price_floor)
        upper = regular_price * rules.max_multiplier

        if lower > upper + 1e-12:
            raise ValueError(
                "在当前价格范围与毛利下限下没有可用价格："
                f"常规售价={regular_price}, 单位成本={unit_cost}, "
                f"最低售价={price_floor:.4f}, "
                f"价格范围=[{regular_price * rules.min_multiplier:.4f}, {upper:.4f}]"
            )

        step = Decimal(str(rules.price_step))
        first = (Decimal(str(lower)) / step).to_integral_value(rounding=ROUND_CEILING) * step
        last = (Decimal(str(upper)) / step).to_integral_value(rounding=ROUND_FLOOR) * step

        if first > last:
            raise ValueError(
                "价格范围内没有落在调价步长上的候选价格："
                f"范围=[{lower:.4f}, {upper:.4f}]，步长={rules.price_step}"
            )

        count = int((last - first) / step) + 1
        if count > _MAX_CANDIDATE_PRICES:
            raise ValueError(
                f"候选价格过多（{count} 个，上限 {_MAX_CANDIDATE_PRICES}）；"
                "请增大 price_step 或缩小价格范围"
            )

        prices: list[float] = []
        cursor = first
        for _ in range(count):
            price = float(cursor)
            if (
                previous_multiplier is not None
                and self.max_daily_multiplier_change is not None
                and abs(price / regular_price - previous_multiplier)
                > self.max_daily_multiplier_change + 1e-9
            ):
                cursor += step
                continue
            prices.append(price)
            cursor += step

        if not prices:
            raise ValueError(
                "在当前毛利下限、成本与单日调价限制下，没有任何可用的候选价格。"
                f"常规售价={regular_price}, 单位成本={unit_cost}, "
                f"最低售价={price_floor:.4f}"
            )

        return tuple(prices)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "PricingConfig":
        payload = dict(data or {})
        allowed = {
            "min_gross_margin_rate",
            "price_rules",
            "planning_horizon_days",
            "holding_cost_rate_per_day",
            "max_daily_multiplier_change",
        }
        _check_keys(payload, allowed, "pricing")
        if "price_rules" in payload:
            payload["price_rules"] = PriceRules.from_dict(payload["price_rules"])
        return cls(**payload)


@dataclass(frozen=True)
class PricingInputs:
    """库存与成本的输入参数（示例值均可由使用者覆盖）。"""

    regular_price: float = 1.0
    cost_ratio: float = 0.7
    shelf_life_days: int = 3
    initial_inventory_days: float = 3.0
    lead_time_days: int = 1
    review_period_days: int = 1
    safety_stock_days: float = 1.0

    def __post_init__(self) -> None:
        _require_finite(self.regular_price, "regular_price")
        if self.regular_price <= 0:
            raise ValueError("regular_price 必须大于 0")
        _require_finite(self.cost_ratio, "cost_ratio")
        if not 0.0 <= self.cost_ratio < 1.0:
            raise ValueError("cost_ratio 必须在 [0, 1) 之间")
        if not isinstance(self.shelf_life_days, int) or isinstance(self.shelf_life_days, bool):
            raise TypeError("shelf_life_days 必须是整数")
        if self.shelf_life_days < 1:
            raise ValueError("shelf_life_days 必须大于等于 1")
        _require_finite(self.initial_inventory_days, "initial_inventory_days")
        if self.initial_inventory_days < 0:
            raise ValueError("initial_inventory_days 不能为负数")
        if not isinstance(self.lead_time_days, int) or isinstance(self.lead_time_days, bool):
            raise TypeError("lead_time_days 必须是整数")
        if self.lead_time_days < 1:
            raise ValueError("lead_time_days 必须大于等于 1")
        if not isinstance(self.review_period_days, int) or isinstance(
            self.review_period_days, bool
        ):
            raise TypeError("review_period_days 必须是整数")
        if self.review_period_days < 1:
            raise ValueError("review_period_days 必须大于等于 1")
        _require_finite(self.safety_stock_days, "safety_stock_days")
        if self.safety_stock_days < 0:
            raise ValueError("safety_stock_days 不能为负数")

    @property
    def unit_cost(self) -> float:
        return self.regular_price * self.cost_ratio

    @property
    def coverage_days(self) -> int:
        """补货覆盖天数 = 到货等待时间 + 检查周期。"""

        return self.lead_time_days + self.review_period_days

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "PricingInputs":
        payload = dict(data or {})
        allowed = {
            "regular_price",
            "cost_ratio",
            "shelf_life_days",
            "initial_inventory_days",
            "lead_time_days",
            "review_period_days",
            "safety_stock_days",
        }
        _check_keys(payload, allowed, "inputs")
        return cls(**payload)
