"""消费端定价实验：加载固定模型与输入参数，运行固定价/动态价对照仿真。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import pandas as pd

from src.models.demand import FreshRetailDemandModel
from src.pricing.config import PricingConfig, PricingInputs
from src.pricing.simulation import PricingSimulator, SimulationResult
from src.utils import (
    git_commit,
    library_versions,
    resolve_project_path,
    write_json,
)

logger = logging.getLogger(__name__)


def _check_keys(data: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{where} 存在未知配置项：{sorted(unknown)}")


@dataclass(frozen=True)
class ExperimentConfig:
    """定价仿真实验的输入配置。"""

    model_dir: str = "artifacts/model"
    test_context: str = "data/processed/test_context.parquet"
    output_dir: str = "artifacts/experiment"
    simulation_days: int = 14
    series_limit: int | None = None
    pricing: PricingConfig = field(default_factory=PricingConfig)
    inputs: PricingInputs = field(default_factory=PricingInputs)

    def __post_init__(self) -> None:
        if not isinstance(self.simulation_days, int) or isinstance(self.simulation_days, bool):
            raise TypeError("simulation_days 必须是整数")
        if self.simulation_days < 1:
            raise ValueError("simulation_days 必须大于等于 1")
        if self.series_limit is not None:
            if (
                not isinstance(self.series_limit, int)
                or isinstance(self.series_limit, bool)
                or self.series_limit < 1
            ):
                raise ValueError("series_limit 必须是正整数或 null")
        if not isinstance(self.pricing, PricingConfig):
            raise TypeError("pricing 类型不正确")
        if not isinstance(self.inputs, PricingInputs):
            raise TypeError("inputs 类型不正确")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        _check_keys(
            data,
            {
                "model_dir",
                "test_context",
                "output_dir",
                "simulation_days",
                "series_limit",
                "pricing",
                "inputs",
            },
            "实验配置",
        )
        payload = dict(data)
        if "pricing" in payload:
            payload["pricing"] = PricingConfig.from_dict(payload["pricing"])
        if "inputs" in payload:
            payload["inputs"] = PricingInputs.from_dict(payload["inputs"])
        return cls(**payload)


def _config_snapshot(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "model_dir": config.model_dir,
        "test_context": config.test_context,
        "output_dir": config.output_dir,
        "simulation_days": config.simulation_days,
        "series_limit": config.series_limit,
        "pricing": {
            "min_gross_margin_rate": config.pricing.min_gross_margin_rate,
            "price_rules": {
                "min_multiplier": config.pricing.price_rules.min_multiplier,
                "max_multiplier": config.pricing.price_rules.max_multiplier,
                "price_step": config.pricing.price_rules.price_step,
            },
            "planning_horizon_days": config.pricing.planning_horizon_days,
            "holding_cost_rate_per_day": config.pricing.holding_cost_rate_per_day,
            "max_daily_multiplier_change": config.pricing.max_daily_multiplier_change,
        },
        "inputs": {
            "regular_price": config.inputs.regular_price,
            "cost_ratio": config.inputs.cost_ratio,
            "shelf_life_days": config.inputs.shelf_life_days,
            "initial_inventory_days": config.inputs.initial_inventory_days,
            "lead_time_days": config.inputs.lead_time_days,
            "review_period_days": config.inputs.review_period_days,
            "safety_stock_days": config.inputs.safety_stock_days,
        },
    }


def _select_simulation_context(
    context: pd.DataFrame,
    required_days: int,
    series_limit: int | None,
) -> pd.DataFrame:
    """挑选测试期开头有完整连续上下文的序列，避免仿真中途缺数据。"""

    frame = context.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    for column in ("store_id", "product_id"):
        frame[column] = frame[column].astype(str)

    start_date = frame["date"].min()
    needed_dates = pd.date_range(start_date, periods=required_days, freq="D")
    needed_set = set(needed_dates)

    valid_keys: list[tuple[str, str]] = []
    grouped = frame.groupby(["store_id", "product_id"], sort=True, observed=True)
    for (store_id, product_id), group in grouped:
        dates = set(group["date"])
        if needed_set.issubset(dates):
            valid_keys.append((store_id, product_id))

    if not valid_keys:
        raise ValueError(
            f"没有序列在 {start_date.date()} 起连续 {required_days} 天的完整上下文，"
            "请检查训练时保存的测试上下文或减少 simulation_days"
        )

    if series_limit is not None:
        valid_keys = valid_keys[:series_limit]

    logger.info(
        "仿真序列：%d 个（共 %d 个可用，要求从 %s 起连续 %d 天）",
        len(valid_keys),
        grouped.ngroups,
        start_date.date(),
        required_days,
    )

    key_set = set(valid_keys)
    mask = [
        (store_id, product_id) in key_set
        for store_id, product_id in zip(frame["store_id"], frame["product_id"])
    ]
    selected = frame.loc[mask].copy()
    selected = selected[
        selected["date"].isin(needed_set) & (selected["date"] >= start_date)
    ].copy()
    return selected.reset_index(drop=True)


def run_experiment(config: ExperimentConfig) -> dict[str, Any]:
    """执行一次消费端定价仿真并保存结果，不触发任何模型训练。"""

    started = time.perf_counter()
    model_dir = resolve_project_path(config.model_dir)
    context_path = resolve_project_path(config.test_context)
    output_dir = resolve_project_path(config.output_dir)

    if not context_path.is_file():
        raise FileNotFoundError(
            f"找不到测试上下文：{context_path}。请先运行 `python scripts/train.py`。"
        )

    demand_model = FreshRetailDemandModel.load(model_dir)
    context = pd.read_parquet(context_path)
    simulator = PricingSimulator(
        demand_model=demand_model,
        pricing_config=config.pricing,
        inputs=config.inputs,
        simulation_days=config.simulation_days,
    )
    context_used = _select_simulation_context(
        context,
        required_days=simulator.required_context_days,
        series_limit=config.series_limit,
    )
    result: SimulationResult = simulator.run(context_used)

    output_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = output_dir / "decisions.csv"
    summary_path = output_dir / "summary.csv"
    by_strategy_path = output_dir / "by_strategy.csv"

    result.daily.to_csv(decisions_path, index=False, encoding="utf-8-sig")
    result.summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    result.by_strategy.to_csv(by_strategy_path, index=False, encoding="utf-8-sig")

    metadata = {
        "config": _config_snapshot(config),
        "series_count": int(result.by_strategy["series_count"].max())
        if not result.by_strategy.empty
        else 0,
        "simulation_start": str(context_used["date"].min().date()),
        "simulation_days": config.simulation_days,
        "model_dir": str(model_dir),
        "model_metadata_keys": sorted(demand_model.metadata.keys()),
        "git_commit": git_commit(),
        "library_versions": library_versions(),
        "elapsed_seconds": float(time.perf_counter() - started),
        "outputs": {
            "decisions": str(decisions_path),
            "summary": str(summary_path),
            "by_strategy": str(by_strategy_path),
        },
    }
    write_json(output_dir / "metadata.json", metadata)

    logger.info("仿真完成，比较结果：\n%s", result.by_strategy.to_string(index=False))
    logger.info("结果已保存：%s", output_dir)
    return {
        "result": result,
        "paths": metadata["outputs"],
        "metadata": metadata,
    }
