"""动态定价仿真：同一库存/补货规则下比较“固定原价”与“动态定价”。

重要约定：
- 需求模型只在开始时加载一次，整个仿真过程中不训练、不改权重；
- 库存成本、保质期、到货等待时间、检查周期、安全库存、调价幅度等全部是输入参数；
- 每天只使用“今天及更晚”的上下文做决策，不使用未来真实销量（仿真里的真实销量
  本身就是由固定需求模型按所选价格算出的，因此也不存在未来销量泄漏）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.pricing.config import PricingConfig, PricingInputs
from src.pricing.inventory import InventoryState
from src.pricing.optimizer import PriceOptimizer
from src.features import REQUIRED_CONTEXT_COLUMNS

SERIES_KEY = ["store_id", "product_id"]
STRATEGY_FIXED = "fixed_price"
STRATEGY_DYNAMIC = "dynamic_price"
STRATEGIES = (STRATEGY_FIXED, STRATEGY_DYNAMIC)

_EPS = 1e-9


@dataclass(frozen=True)
class SimulationResult:
    daily: pd.DataFrame
    summary: pd.DataFrame
    by_strategy: pd.DataFrame


class PricingSimulator:
    """按输入参数运行固定价/动态价对照仿真。"""

    def __init__(
        self,
        demand_model,
        pricing_config: PricingConfig,
        inputs: PricingInputs,
        simulation_days: int = 14,
    ) -> None:
        if not isinstance(pricing_config, PricingConfig):
            raise TypeError("pricing_config 必须是 PricingConfig")
        if not isinstance(inputs, PricingInputs):
            raise TypeError("inputs 必须是 PricingInputs")
        if not isinstance(simulation_days, int) or isinstance(simulation_days, bool):
            raise TypeError("simulation_days 必须是整数")
        if simulation_days < 1:
            raise ValueError("simulation_days 必须大于等于 1")

        self._demand_model = demand_model
        self._pricing_config = pricing_config
        self._inputs = inputs
        self._simulation_days = simulation_days
        self._optimizer = PriceOptimizer(demand_model, pricing_config)

    @property
    def required_context_days(self) -> int:
        """每个商品每天至少需要提供的上下文行数（含仿真期之后的缓冲天）。"""

        return self._simulation_days + max(
            self._pricing_config.planning_horizon_days,
            self._inputs.coverage_days,
        ) - 1

    def run(self, context: pd.DataFrame) -> SimulationResult:
        """运行仿真。

        Args:
            context: 每个（门店, 商品, 日期）一行，包含 REQUIRED_CONTEXT_COLUMNS；
                每个商品序列必须从同一天开始、日期连续，并至少覆盖
                required_context_days 天。只截取前 required_context_days 天。
        """

        if not isinstance(context, pd.DataFrame) or context.empty:
            raise ValueError("context 必须是非空 DataFrame")

        missing = set(REQUIRED_CONTEXT_COLUMNS) - set(context.columns)
        if missing:
            raise ValueError(f"context 缺少必要字段：{sorted(missing)}")

        missing_keys = set(SERIES_KEY) - set(context.columns)
        if missing_keys:
            raise ValueError(f"context 缺少商品门店字段：{sorted(missing_keys)}")

        working = context.copy()
        working["date"] = pd.to_datetime(working["date"])
        for column in SERIES_KEY:
            working[column] = working[column].astype(str)

        daily_frames: list[pd.DataFrame] = []
        summary_rows: list[dict] = []

        grouped = working.groupby(SERIES_KEY, sort=True, observed=True)
        if grouped.ngroups == 0:
            raise ValueError("context 中没有可用的商品序列")

        for (store_id, product_id), group in grouped:
            series = group.sort_values("date").reset_index(drop=True)
            self._validate_series_dates(series, store_id, product_id)
            series = series.iloc[: self.required_context_days].reset_index(drop=True)

            base_demand = np.asarray(
                self._demand_model.predict(series, 1.0), dtype=float
            )
            if base_demand.shape != (len(series),):
                raise ValueError("需求模型返回的预测数量与上下文行数不一致")
            if not np.isfinite(base_demand).all() or (base_demand < 0).any():
                raise ValueError("需求模型返回了无效的预计销量")

            for strategy in STRATEGIES:
                daily, summary = self._simulate_series(
                    series=series,
                    base_demand=base_demand,
                    strategy=strategy,
                    store_id=store_id,
                    product_id=product_id,
                )
                daily_frames.append(daily)
                summary_rows.append(summary)

        daily = pd.concat(daily_frames, ignore_index=True)
        summary = pd.DataFrame(summary_rows)
        by_strategy = self._aggregate(summary)

        return SimulationResult(daily=daily, summary=summary, by_strategy=by_strategy)

    def _validate_series_dates(self, series: pd.DataFrame, store_id: str, product_id: str) -> None:
        dates = series["date"]
        if dates.duplicated().any():
            raise ValueError(f"{store_id}/{product_id} 的 context 存在重复日期")
        if len(series) < self.required_context_days:
            raise ValueError(
                f"{store_id}/{product_id} 需要至少 {self.required_context_days} 天上下文，"
                f"实际 {len(series)} 天"
            )
        needed = dates.iloc[: self.required_context_days]
        expected = pd.date_range(needed.iloc[0], periods=self.required_context_days, freq="D")
        if not np.array_equal(needed.to_numpy(), expected.to_numpy()):
            raise ValueError(f"{store_id}/{product_id} 的仿真上下文日期必须连续")

    def _simulate_series(
        self,
        *,
        series: pd.DataFrame,
        base_demand: np.ndarray,
        strategy: str,
        store_id: str,
        product_id: str,
    ) -> tuple[pd.DataFrame, dict]:
        inputs = self._inputs
        config = self._pricing_config

        if strategy not in STRATEGIES:
            raise ValueError(f"未知策略：{strategy}")

        regular_price = inputs.regular_price
        unit_cost = inputs.unit_cost
        shelf_life = inputs.shelf_life_days
        holding_cost_per_unit_day = config.holding_cost_per_unit_day(regular_price)

        inventory = InventoryState()
        initial_units = self._initial_inventory_units(base_demand)
        if initial_units > 0:
            inventory.receive(initial_units, shelf_life_days=shelf_life, received_day=0)

        pipeline: dict[int, list[tuple[float, int]]] = {}
        last_multiplier: float | None = None
        records: list[dict] = []

        units_received = 0.0
        units_ordered = 0.0
        units_expired = 0.0
        total_holding_cost = 0.0

        for day_index in range(self._simulation_days):
            # 1. 当天到货入库
            arrivals = 0.0
            for quantity, arrival_shelf_life in pipeline.pop(day_index, []):
                inventory.receive(
                    quantity, shelf_life_days=arrival_shelf_life, received_day=day_index
                )
                arrivals += quantity
            units_received += arrivals

            # 2. 今日定价（只使用当天及之后的上下文，不使用真实销量）
            if strategy == STRATEGY_FIXED:
                multiplier = 1.0
                price = regular_price
                demand = float(base_demand[day_index])
                reason = "fixed_price"
            else:
                horizon_context = series.iloc[
                    day_index : day_index + config.planning_horizon_days
                ].reset_index(drop=True)
                decision = self._optimizer.decide(
                    context_horizon=horizon_context,
                    inventory=inventory,
                    regular_price=regular_price,
                    unit_cost=unit_cost,
                    previous_multiplier=last_multiplier,
                )
                multiplier = decision.multiplier
                price = decision.price
                demand = decision.expected_demand_today
                reason = decision.reason
                last_multiplier = multiplier

            # 3. 当天销售与过期处理
            sold = inventory.sell(demand)
            lost_sales = max(0.0, demand - sold)
            forecast_demand = float(demand)
            expired = inventory.end_of_day()
            units_expired += expired

            # 4. 当天结束后的持有成本（按剩余在库数量计）
            holding_cost = inventory.on_hand * holding_cost_per_unit_day
            total_holding_cost += holding_cost

            # 5. 到检查日则补货；订单在 lead_time 天后到货
            ordered_today = 0.0
            if day_index % inputs.review_period_days == 0:
                coverage = inputs.coverage_days
                coverage_demand = base_demand[day_index : day_index + coverage]
                if len(coverage_demand) != coverage:
                    raise RuntimeError("上下文缓冲天数不足，无法计算补货目标")
                expected_demand = float(coverage_demand.sum())
                safety_stock = inputs.safety_stock_days * float(coverage_demand.mean())
                target_stock = expected_demand + safety_stock
                on_order = float(sum(q for batches in pipeline.values() for q, _ in batches))
                inventory_position = inventory.on_hand + on_order
                raw_order = max(0.0, target_stock - inventory_position)
                ordered_today = float(math.ceil(raw_order - _EPS)) if raw_order > _EPS else 0.0
                if ordered_today > 0:
                    arrival_day = day_index + inputs.lead_time_days
                    pipeline.setdefault(arrival_day, []).append(
                        (ordered_today, shelf_life)
                    )
                    units_ordered += ordered_today

            on_order_end = float(sum(q for batches in pipeline.values() for q, _ in batches))
            records.append(
                {
                    "date": series.at[day_index, "date"],
                    "store_id": store_id,
                    "product_id": product_id,
                    "strategy": strategy,
                    "day_index": day_index,
                    "multiplier": float(multiplier),
                    "price": float(price),
                    "reason": reason,
                    "demand_forecast": forecast_demand,
                    "demand": float(demand),
                    "sold": float(sold),
                    "lost_sales": float(lost_sales),
                    "expired": float(expired),
                    "arrivals": float(arrivals),
                    "ordered": float(ordered_today),
                    "on_hand": float(inventory.on_hand),
                    "on_order": on_order_end,
                    "holding_cost": float(holding_cost),
                    "revenue": float(price * sold),
                }
            )

        daily = pd.DataFrame(records)
        ending_on_hand = float(inventory.on_hand)
        ending_on_order = float(sum(q for batches in pipeline.values() for q, _ in batches))

        # 库存守恒校验：期初 + 到货 = 售出 + 过期 + 期末在库
        balance = initial_units + units_received - (daily["sold"].sum() + units_expired + ending_on_hand)
        if abs(balance) > 1e-6:
            raise RuntimeError(f"库存不守恒：差异 {balance}")

        total_demand = float(daily["demand"].sum())
        total_sold = float(daily["sold"].sum())
        revenue = float(daily["revenue"].sum())
        cogs = float(unit_cost * total_sold)
        waste_cost = float(unit_cost * units_expired)
        gross_profit = revenue - cogs - waste_cost - total_holding_cost

        summary = {
            "store_id": store_id,
            "product_id": product_id,
            "strategy": strategy,
            "initial_inventory": float(initial_units),
            "units_ordered": float(units_ordered),
            "units_received": float(units_received),
            "total_demand": total_demand,
            "units_sold": total_sold,
            "units_lost": float(daily["lost_sales"].sum()),
            "units_expired": float(units_expired),
            "fill_rate": total_sold / total_demand if total_demand > 0 else 1.0,
            "revenue": revenue,
            "cogs": cogs,
            "waste_cost": waste_cost,
            "holding_cost": float(total_holding_cost),
            "gross_profit": float(gross_profit),
            "ending_on_hand": ending_on_hand,
            "ending_on_order": ending_on_order,
            "ending_inventory_value": float(ending_on_hand * unit_cost),
            "average_inventory": float(daily["on_hand"].mean()),
            "average_multiplier": float(daily["multiplier"].mean()),
            "discount_day_rate": float((daily["multiplier"] < 1.0 - 1e-9).mean()),
        }

        return daily, summary

    def _initial_inventory_units(self, base_demand: np.ndarray) -> float:
        """按输入参数生成期初库存：预测日均需求 × 期初覆盖天数，向上取整。"""

        days = self._inputs.initial_inventory_days
        if days <= 0:
            return 0.0
        lookahead = min(int(math.ceil(days)), len(base_demand))
        if lookahead == 0:
            return 0.0
        mean_daily = float(base_demand[:lookahead].mean())
        return float(math.ceil(mean_daily * days - _EPS)) if mean_daily * days > _EPS else 0.0

    @staticmethod
    def _aggregate(summary: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict] = []
        for strategy, group in summary.groupby("strategy", sort=False):
            total_demand = float(group["total_demand"].sum())
            total_sold = float(group["units_sold"].sum())
            rows.append(
                {
                    "strategy": strategy,
                    "series_count": int(len(group)),
                    "total_demand": total_demand,
                    "units_sold": total_sold,
                    "units_lost": float(group["units_lost"].sum()),
                    "units_expired": float(group["units_expired"].sum()),
                    "units_ordered": float(group["units_ordered"].sum()),
                    "units_received": float(group["units_received"].sum()),
                    "fill_rate": total_sold / total_demand if total_demand > 0 else 1.0,
                    "revenue": float(group["revenue"].sum()),
                    "cogs": float(group["cogs"].sum()),
                    "waste_cost": float(group["waste_cost"].sum()),
                    "holding_cost": float(group["holding_cost"].sum()),
                    "gross_profit": float(group["gross_profit"].sum()),
                    "ending_on_hand": float(group["ending_on_hand"].sum()),
                    "ending_on_order": float(group["ending_on_order"].sum()),
                    "ending_inventory_value": float(group["ending_inventory_value"].sum()),
                    "average_inventory": float(group["average_inventory"].mean()),
                    "average_multiplier": float(group["average_multiplier"].mean()),
                    "discount_day_rate": float(group["discount_day_rate"].mean()),
                }
            )
        return pd.DataFrame(rows)
