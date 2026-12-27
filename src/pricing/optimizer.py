"""动态定价决策器：在候选价格中挑选“当前库存预计价值最高”的一个。

目标由使用者传入的参数与固定需求模型共同决定：
    预计价值 = 计划期内售出收入 − 过期报废损失(按进价计) − 持有成本 + 期末剩余库存价值(按进价计)
需求模型只加载、不训练；更换任何输入参数都不会触发重新训练。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.pricing.config import PricingConfig
from src.pricing.inventory import InventoryState

_TOLERANCE = 1e-9


@dataclass(frozen=True)
class PriceDecision:
    """一次定价决策的结果。"""

    multiplier: float
    price: float
    expected_demand_today: float
    expected_value: float
    reason: str


@dataclass(frozen=True)
class CandidateEvaluation:
    """某个候选价格在计划期内的评估结果。"""

    multiplier: float
    price: float
    expected_demand_today: float
    expected_value: float


@dataclass(frozen=True)
class PriceExplanation:
    """一次定价决策及全部候选价格的评估明细（用于界面解释）。"""

    decision: PriceDecision
    candidates: tuple[CandidateEvaluation, ...]
    minimum_price: float


class PriceOptimizer:
    """按给定需求模型与输入参数计算每日建议价格。"""

    def __init__(self, demand_model, config: PricingConfig) -> None:
        if not hasattr(demand_model, "predict"):
            raise TypeError("demand_model 必须提供 predict(context, discount) 方法")
        self._demand_model = demand_model
        self._config = config

    def decide(
        self,
        context_horizon: pd.DataFrame,
        inventory: InventoryState,
        *,
        regular_price: float,
        unit_cost: float,
        previous_multiplier: float | None = None,
    ) -> PriceDecision:
        """为单个商品在某一天给出建议价格。"""

        return self.explain(
            context_horizon=context_horizon,
            inventory=inventory,
            regular_price=regular_price,
            unit_cost=unit_cost,
            previous_multiplier=previous_multiplier,
        ).decision

    def explain(
        self,
        context_horizon: pd.DataFrame,
        inventory: InventoryState,
        *,
        regular_price: float,
        unit_cost: float,
        previous_multiplier: float | None = None,
    ) -> PriceExplanation:
        """同 decide，但额外返回每个候选价格的预计销量与预计价值。

        参数含义与 decide 一致；inventory 不会被修改。
        """

        window = self._prepare_window(context_horizon)
        _validate_price(regular_price, "regular_price")
        _validate_price(unit_cost, "unit_cost", allow_zero=True)

        horizon = self._config.planning_horizon_days
        feasible_prices = self._config.feasible_prices(
            regular_price=regular_price,
            unit_cost=unit_cost,
            previous_multiplier=previous_multiplier,
        )
        holding_cost_per_unit_day = self._config.holding_cost_per_unit_day(regular_price)

        today = window.iloc[[0]]
        candidate_context = pd.concat([today] * len(feasible_prices), ignore_index=True)
        candidate_discounts = np.asarray(feasible_prices, dtype=float) / regular_price
        candidate_demand = np.asarray(
            self._demand_model.predict(candidate_context, candidate_discounts),
            dtype=float,
        )
        if candidate_demand.shape != (len(feasible_prices),):
            raise ValueError("需求模型返回的预测数量与候选价格数量不一致")
        _validate_demand_array(candidate_demand)

        if horizon > 1:
            future_demand = np.asarray(
                self._demand_model.predict(window.iloc[1:horizon], 1.0), dtype=float
            )
            if future_demand.shape != (horizon - 1,):
                raise ValueError("需求模型返回的未来预测数量不正确")
            _validate_demand_array(future_demand)
        else:
            future_demand = np.empty(0, dtype=float)

        evaluations: list[CandidateEvaluation] = []
        best_price: float | None = None
        best_value = -math.inf
        best_demand_today = 0.0

        # 从高到低遍历，价值并列时优先选择更高的价格（更接近原价）
        for price, demand_value in sorted(
            zip(feasible_prices, candidate_demand), key=lambda item: item[0], reverse=True
        ):
            value, demand_today = self._simulate_horizon(
                inventory=inventory,
                price_today=price,
                demand_today=float(demand_value),
                future_demand=future_demand,
                future_price=regular_price,
                unit_cost=unit_cost,
                holding_cost_per_unit_day=holding_cost_per_unit_day,
            )
            evaluations.append(
                CandidateEvaluation(
                    multiplier=float(price / regular_price),
                    price=float(price),
                    expected_demand_today=float(demand_today),
                    expected_value=float(value),
                )
            )
            if value > best_value + _TOLERANCE:
                best_value = value
                best_price = float(price)
                best_demand_today = demand_today

        if best_price is None:
            raise RuntimeError("未能选出价格，这是不应发生的状态")

        if abs(best_price - regular_price) <= 1e-9:
            reason = "regular_price"
        elif best_price < regular_price:
            reason = "markdown"
        else:
            reason = "markup"

        decision = PriceDecision(
            multiplier=float(best_price / regular_price),
            price=float(best_price),
            expected_demand_today=float(best_demand_today),
            expected_value=float(best_value),
            reason=reason,
        )
        return PriceExplanation(
            decision=decision,
            candidates=tuple(evaluations),
            minimum_price=float(self._config.minimum_price(unit_cost)),
        )

    def _prepare_window(self, context_horizon: pd.DataFrame) -> pd.DataFrame:
        """校验上下文并截取计划期窗口（按日期升序）。"""

        if not isinstance(context_horizon, pd.DataFrame) or context_horizon.empty:
            raise ValueError("context_horizon 必须是非空 DataFrame")
        if "date" not in context_horizon.columns:
            raise ValueError("context_horizon 缺少 date 列")

        dates = pd.to_datetime(context_horizon["date"]).sort_values()
        if dates.duplicated().any():
            raise ValueError("context_horizon 中日期存在重复")
        if len(dates) < self._config.planning_horizon_days:
            raise ValueError(
                f"context_horizon 至少需要 {self._config.planning_horizon_days} 天上下文，"
                f"实际 {len(dates)} 天"
            )

        expected_dates = pd.date_range(dates.iloc[0], periods=len(dates), freq="D")
        if not np.array_equal(dates.to_numpy(), expected_dates.to_numpy()):
            raise ValueError("context_horizon 的日期必须连续")

        horizon = self._config.planning_horizon_days
        return context_horizon.sort_values("date").iloc[:horizon].reset_index(drop=True)

    @staticmethod
    def _simulate_horizon(
        *,
        inventory: InventoryState,
        price_today: float,
        demand_today: float,
        future_demand: np.ndarray,
        future_price: float,
        unit_cost: float,
        holding_cost_per_unit_day: float,
    ) -> tuple[float, float]:
        """用一个候选的今日价格推演计划期，返回（预计价值, 今日预计需求）。"""

        simulated = inventory.copy()
        revenue = 0.0
        waste_value = 0.0
        holding_cost = 0.0

        for day in range(len(future_demand) + 1):
            price = price_today if day == 0 else future_price
            demand = demand_today if day == 0 else float(future_demand[day - 1])

            sold = simulated.sell(demand)
            revenue += price * sold

            expired = simulated.end_of_day()
            waste_value += expired * unit_cost
            holding_cost += simulated.on_hand * holding_cost_per_unit_day

        ending_value = simulated.on_hand * unit_cost
        value = revenue - waste_value - holding_cost + ending_value
        return float(value), float(demand_today)


def _validate_price(value: float, name: str, *, allow_zero: bool = False) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} 必须是数值，收到：{value!r}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{name} 必须是有限数值，收到：{value!r}")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} 不能为负数")
    elif value <= 0:
        raise ValueError(f"{name} 必须大于 0")


def _validate_demand_array(values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise ValueError("需求模型返回了非有限数值")
    if (values < 0).any():
        raise ValueError("需求模型返回了负数需求")
