"""本地定价工作台的服务层：读取固定模型与数据，计算单日定价建议。

不依赖 HTTP，不包含训练逻辑。修改任何输入参数只会重新计算价格，不会改动模型。
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.features import REQUIRED_CONTEXT_COLUMNS
from src.models.demand import FreshRetailDemandModel
from src.pricing.config import PricingConfig, PricingInputs
from src.pricing.inventory import InventoryState
from src.pricing.optimizer import PriceOptimizer
from src.utils import read_json, resolve_project_path

logger = logging.getLogger(__name__)

REASON_LABELS = {
    "regular_price": "原价",
    "markdown": "降价清货",
    "markup": "提价",
}


def _to_jsonable(value: Any) -> Any:
    """把 numpy / pandas 标量转成可 JSON 序列化的值。"""

    if isinstance(value, Mapping):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, (np.ndarray, pd.Series)):
        return [_to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def _parse_int(
    value: Any,
    name: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是整数")
    if isinstance(value, (int, np.integer)):
        result = int(value)
    elif isinstance(value, (float, np.floating)) and float(value).is_integer():
        result = int(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError as exc:
            raise ValueError(f"{name} 必须是整数") from exc
        if not float(number).is_integer():
            raise ValueError(f"{name} 必须是整数")
        result = int(number)
    else:
        raise ValueError(f"{name} 必须是整数")

    if minimum is not None and result < minimum:
        raise ValueError(f"{name} 不能小于 {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} 不能大于 {maximum}")
    return result


def _parse_float(
    value: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    minimum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是数值")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是数值") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} 必须是有限数值")
    if minimum is not None:
        if minimum_inclusive and result < minimum - 1e-12:
            raise ValueError(f"{name} 不能小于 {minimum}")
        if not minimum_inclusive and result <= minimum + 1e-12:
            raise ValueError(f"{name} 必须大于 {minimum}")
    if maximum is not None and result > maximum + 1e-12:
        raise ValueError(f"{name} 不能大于 {maximum}")
    return result


class PricingService:
    """固定模型、测试上下文与输入参数的封装。"""

    def __init__(
        self,
        model_dir: str = "artifacts/model",
        context_path: str = "data/processed/test_context.parquet",
        config_path: str = "configs/pricing.json",
    ) -> None:
        self.model_dir = resolve_project_path(model_dir)
        self.model = FreshRetailDemandModel.load(self.model_dir)
        self.metadata = self.model.metadata

        context_file = resolve_project_path(context_path)
        if not context_file.is_file():
            raise FileNotFoundError(
                f"找不到测试上下文：{context_file}。请先运行 `python scripts/train.py`。"
            )
        context = pd.read_parquet(context_file)
        missing = set(REQUIRED_CONTEXT_COLUMNS) - set(context.columns)
        if missing:
            raise ValueError(f"测试上下文缺少字段：{sorted(missing)}")

        context = context.copy()
        context["date"] = pd.to_datetime(context["date"])
        for column in ("store_id", "product_id"):
            context[column] = context[column].astype(str)
        context = context.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)

        self._series: dict[tuple[str, str], pd.DataFrame] = {
            (store_id, product_id): group.reset_index(drop=True)
            for (store_id, product_id), group in context.groupby(
                ["store_id", "product_id"], sort=True, observed=True
            )
        }
        self.series: list[dict[str, str]] = [
            {"store_id": store_id, "product_id": product_id}
            for store_id, product_id in sorted(self._series)
        ]
        self.dates: list[str] = [
            date.date().isoformat() for date in sorted(context["date"].drop_duplicates())
        ]

        config_file = resolve_project_path(config_path)
        if config_file.is_file():
            config_data = read_json(config_file)
        else:
            logger.warning("找不到 %s，使用默认参数", config_file)
            config_data = {}
        self.pricing_defaults = PricingConfig.from_dict(config_data.get("pricing"))
        self.input_defaults = PricingInputs.from_dict(config_data.get("inputs"))

    # ------------------------------------------------------------------ 模型信息
    def meta(self) -> dict[str, Any]:
        """界面初始化需要的模型、数据选项与默认输入参数。"""

        metadata = self.metadata
        test_metrics = metadata.get("test_metrics", {}) or {}
        model_metrics = test_metrics.get("model", {}) or {}
        pricing = self.pricing_defaults
        inputs = self.input_defaults
        rules = pricing.price_rules

        return _to_jsonable(
            {
                "model": {
                    "model_type": metadata.get("model_type"),
                    "best_iteration": metadata.get("best_iteration"),
                    "test_mae": model_metrics.get("mae"),
                    "test_wmape": model_metrics.get("wmape"),
                },
                "series": self.series,
                "dates": self.dates,
                "defaults": {
                    "regular_price": inputs.regular_price,
                    "cost_ratio": inputs.cost_ratio,
                    "min_gross_margin_rate": pricing.min_gross_margin_rate,
                    "holding_cost_rate_per_day": pricing.holding_cost_rate_per_day,
                    "planning_horizon_days": pricing.planning_horizon_days,
                    "shelf_life_days": inputs.shelf_life_days,
                    "initial_inventory_days": inputs.initial_inventory_days,
                },
                "price_rules": {
                    "min_multiplier": rules.min_multiplier,
                    "max_multiplier": rules.max_multiplier,
                    "price_step": rules.price_step,
                },
            }
        )

    # ------------------------------------------------------------------ 上下文
    def context_info(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """返回所选商品-日期在计划期内的原价预测与当天数据记录。"""

        horizon = _parse_int(
            payload.get("planning_horizon_days", self.pricing_defaults.planning_horizon_days),
            "计划期天数",
            minimum=1,
            maximum=28,
        )
        window = self._window(payload, horizon)
        base_forecast = np.asarray(self.model.predict(window, 1.0), dtype=float)
        first_row = window.iloc[0]

        initial_days = max(1, int(math.ceil(float(self.input_defaults.initial_inventory_days))))
        days_for_stock = min(initial_days, len(base_forecast))
        default_on_hand = (
            float(math.ceil(float(base_forecast[:days_for_stock].sum())))
            if days_for_stock > 0
            else 0.0
        )

        return _to_jsonable(
            {
                "store_id": str(payload["store_id"]),
                "product_id": str(payload["product_id"]),
                "date": first_row["date"].date().isoformat(),
                "planning_horizon_days": horizon,
                "context": self._row_context(first_row),
                "forecast_dates": [date.date().isoformat() for date in window["date"]],
                "base_forecast": base_forecast,
                "defaults": {
                    "on_hand": default_on_hand,
                    "remaining_days": int(self.input_defaults.shelf_life_days),
                    "regular_price": self.input_defaults.regular_price,
                    "cost_ratio": self.input_defaults.cost_ratio,
                    "min_gross_margin_rate": self.pricing_defaults.min_gross_margin_rate,
                    "holding_cost_rate_per_day": self.pricing_defaults.holding_cost_rate_per_day,
                },
            }
        )

    # ------------------------------------------------------------------ 单日定价
    def quote(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """根据输入条件为单个商品-日期计算建议价格与候选方案。"""

        horizon = _parse_int(
            payload.get("planning_horizon_days", self.pricing_defaults.planning_horizon_days),
            "计划期天数",
            minimum=1,
            maximum=28,
        )
        regular_price = _parse_float(
            payload.get("regular_price", self.input_defaults.regular_price),
            "原价",
            minimum=0.0,
            minimum_inclusive=False,
        )
        cost_ratio = _parse_float(
            payload.get("cost_ratio", self.input_defaults.cost_ratio),
            "进价占比",
            minimum=0.0,
            maximum=0.999999,
        )
        min_margin = _parse_float(
            payload.get("min_gross_margin_rate", self.pricing_defaults.min_gross_margin_rate),
            "最低毛利率",
            minimum=0.0,
            maximum=0.999999,
        )
        holding_rate = _parse_float(
            payload.get(
                "holding_cost_rate_per_day",
                self.pricing_defaults.holding_cost_rate_per_day,
            ),
            "每日持有成本率",
            minimum=0.0,
        )
        on_hand = _parse_float(payload.get("on_hand", 0.0), "现有库存", minimum=0.0)
        remaining_days = _parse_int(
            payload.get("remaining_days", self.input_defaults.shelf_life_days),
            "库存还能卖的天数",
            minimum=1,
            maximum=365,
        )

        window = self._window(payload, horizon)
        pricing_config = PricingConfig(
            min_gross_margin_rate=min_margin,
            price_rules=self.pricing_defaults.price_rules,
            planning_horizon_days=horizon,
            holding_cost_rate_per_day=holding_rate,
            max_daily_multiplier_change=self.pricing_defaults.max_daily_multiplier_change,
        )
        unit_cost = regular_price * cost_ratio
        inventory = InventoryState()
        if on_hand > 0:
            inventory.receive(on_hand, shelf_life_days=remaining_days, received_day=0)

        optimizer = PriceOptimizer(self.model, pricing_config)
        explanation = optimizer.explain(
            context_horizon=window,
            inventory=inventory,
            regular_price=regular_price,
            unit_cost=unit_cost,
        )
        decision = explanation.decision

        base_forecast = np.asarray(self.model.predict(window, 1.0), dtype=float)
        first_row = window.iloc[0]
        all_candidates = [
            {
                "multiplier": candidate.multiplier,
                "price": candidate.price,
                "expected_demand_today": candidate.expected_demand_today,
                "expected_value": candidate.expected_value,
                "is_selected": abs(candidate.price - decision.price) <= 1e-9,
            }
            for candidate in explanation.candidates
        ]
        ranked_candidates = sorted(
            all_candidates,
            key=lambda item: (item["expected_value"], item["price"]),
            reverse=True,
        )
        visible_candidates = ranked_candidates[:5]

        return _to_jsonable(
            {
                "store_id": str(payload["store_id"]),
                "product_id": str(payload["product_id"]),
                "date": first_row["date"].date().isoformat(),
                "decision": {
                    "multiplier": decision.multiplier,
                    "price": decision.price,
                    "expected_demand_today": decision.expected_demand_today,
                    "expected_value": decision.expected_value,
                    "reason": decision.reason,
                    "reason_label": REASON_LABELS.get(decision.reason, decision.reason),
                },
                "candidates": visible_candidates,
                "candidate_count": len(all_candidates),
                "constraints": {
                    "minimum_price": explanation.minimum_price,
                    "minimum_price_multiplier": explanation.minimum_price / regular_price,
                    "unit_cost": unit_cost,
                    "regular_price": regular_price,
                },
                "inputs": {
                    "planning_horizon_days": horizon,
                    "regular_price": regular_price,
                    "cost_ratio": cost_ratio,
                    "min_gross_margin_rate": min_margin,
                    "holding_cost_rate_per_day": holding_rate,
                    "on_hand": on_hand,
                    "remaining_days": remaining_days,
                },
                "context": self._row_context(first_row),
                "forecast_dates": [date.date().isoformat() for date in window["date"]],
                "base_forecast": base_forecast,
            }
        )

    # ------------------------------------------------------------------ 内部工具
    def _window(self, payload: Mapping[str, Any], horizon: int) -> pd.DataFrame:
        store_id = str(payload.get("store_id", "")).strip()
        product_id = str(payload.get("product_id", "")).strip()
        date_text = str(payload.get("date", "")).strip()
        if not store_id or not product_id:
            raise ValueError("缺少商品或门店")
        if not date_text:
            raise ValueError("缺少日期")

        try:
            selected_date = pd.Timestamp(date_text).normalize()
        except Exception as exc:  # noqa: BLE001 - 日期解析失败统一转成中文提示
            raise ValueError("日期格式不正确，应为 YYYY-MM-DD") from exc

        series = self._series.get((store_id, product_id))
        if series is None:
            raise ValueError(f"找不到门店 {store_id}、商品 {product_id} 的测试数据")
        if not (series["date"] == selected_date).any():
            raise ValueError(
                f"所选日期 {selected_date.date()} 没有该商品的数据，"
                f"可选日期范围：{series['date'].min().date()} 至 {series['date'].max().date()}"
            )

        window = series[series["date"] >= selected_date].head(horizon)
        if len(window) < horizon:
            raise ValueError(
                f"所选日期之后只有 {len(window)} 天可用上下文，少于计划期 {horizon} 天；"
                "请选择更早的日期或缩短计划期"
            )
        dates = window["date"].reset_index(drop=True)
        expected = pd.date_range(dates.iloc[0], periods=horizon, freq="D")
        if not np.array_equal(dates.to_numpy(), expected.to_numpy()):
            raise ValueError("所选日期之后的上下文日期不连续，请换一个日期")
        return window.reset_index(drop=True)

    @staticmethod
    def _row_context(row: pd.Series) -> dict[str, Any]:
        return {
            "holiday_flag": int(row["holiday_flag"]),
            "activity_flag": int(row["activity_flag"]),
            "precpt": float(row["precpt"]),
            "avg_temperature": float(row["avg_temperature"]),
            "avg_humidity": float(row["avg_humidity"]),
            "avg_wind_level": float(row["avg_wind_level"]),
            "historical_discount": float(row.get("discount", 1.0)),
        }
