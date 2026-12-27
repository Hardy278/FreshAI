"""生产端：在 FreshRetailNet-LT 上训练一次需求模型并保存固定产物。

训练完成后，消费端（定价与仿真）只加载产物做预测；修改定价参数不会重新训练。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data import (
    RAW_FILES,
    load_raw,
    select_series,
    sha256_file,
    split_by_time,
    validate_raw,
)
from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    REQUIRED_CONTEXT_COLUMNS,
    TARGET_COLUMN,
    derive_training_frame,
    fit_category_values,
    to_feature_matrix,
)
from src.models.demand import (
    METADATA_FILE_NAME,
    MODEL_FILE_NAME,
    FreshRetailDemandModel,
)
from src.utils import (
    git_commit,
    library_versions,
    resolve_project_path,
    write_json,
)

logger = logging.getLogger(__name__)

_MODEL_NAME = "lightgbm_demand"


def _check_keys(data: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"{where} 存在未知配置项：{sorted(unknown)}")


@dataclass(frozen=True)
class SeriesSelectionConfig:
    max_series: int = 300
    min_rows_per_series: int = 200

    def __post_init__(self) -> None:
        if not isinstance(self.max_series, int) or isinstance(self.max_series, bool) or self.max_series < 1:
            raise ValueError("max_series 必须是正整数")
        if (
            not isinstance(self.min_rows_per_series, int)
            or isinstance(self.min_rows_per_series, bool)
            or self.min_rows_per_series < 1
        ):
            raise ValueError("min_rows_per_series 必须是正整数")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SeriesSelectionConfig":
        _check_keys(data, {"max_series", "min_rows_per_series"}, "series_selection")
        return cls(**data)


@dataclass(frozen=True)
class ModelParams:
    n_estimators: int = 1500
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 20
    max_depth: int = -1
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    random_state: int = 42
    n_jobs: int = -1
    early_stopping_rounds: int = 50
    eval_metric: str = "l1"

    def __post_init__(self) -> None:
        if self.n_estimators < 1:
            raise ValueError("n_estimators 必须大于等于 1")
        if not 0 < self.learning_rate < 1:
            raise ValueError("learning_rate 必须在 (0, 1) 之间")
        if self.num_leaves < 2:
            raise ValueError("num_leaves 必须大于等于 2")
        if self.min_child_samples < 1:
            raise ValueError("min_child_samples 必须大于等于 1")
        if not 0 < self.subsample <= 1:
            raise ValueError("subsample 必须在 (0, 1] 之间")
        if self.subsample_freq < 0:
            raise ValueError("subsample_freq 不能为负数")
        if not 0 < self.colsample_bytree <= 1:
            raise ValueError("colsample_bytree 必须在 (0, 1] 之间")
        if self.reg_lambda < 0:
            raise ValueError("reg_lambda 不能为负数")
        if self.early_stopping_rounds < 1:
            raise ValueError("early_stopping_rounds 必须大于等于 1")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelParams":
        allowed = {
            "n_estimators",
            "learning_rate",
            "num_leaves",
            "min_child_samples",
            "max_depth",
            "subsample",
            "subsample_freq",
            "colsample_bytree",
            "reg_lambda",
            "random_state",
            "n_jobs",
            "early_stopping_rounds",
            "eval_metric",
        }
        _check_keys(data, allowed, "model")
        return cls(**data)


@dataclass(frozen=True)
class DemandTrainingConfig:
    raw_split: str = "train"
    drop_stockout_rows: bool = True
    validation_days: int = 14
    test_days: int = 28
    series_selection: SeriesSelectionConfig = field(default_factory=SeriesSelectionConfig)
    model: ModelParams = field(default_factory=ModelParams)
    output_dir: str = "artifacts/model"
    processed_test_path: str = "data/processed/test_context.parquet"

    def __post_init__(self) -> None:
        if self.raw_split not in RAW_FILES:
            raise ValueError(f"raw_split 必须是 {sorted(RAW_FILES)} 之一")
        if not isinstance(self.drop_stockout_rows, bool):
            raise TypeError("drop_stockout_rows 必须是布尔值")
        for name, value in (("validation_days", self.validation_days), ("test_days", self.test_days)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} 必须是正整数")
        if not isinstance(self.series_selection, SeriesSelectionConfig):
            raise TypeError("series_selection 类型不正确")
        if not isinstance(self.model, ModelParams):
            raise TypeError("model 类型不正确")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DemandTrainingConfig":
        _check_keys(
            data,
            {
                "raw_split",
                "drop_stockout_rows",
                "validation_days",
                "test_days",
                "series_selection",
                "model",
                "output_dir",
                "processed_test_path",
            },
            "训练配置",
        )
        payload = dict(data)
        if "series_selection" in payload:
            payload["series_selection"] = SeriesSelectionConfig.from_dict(payload["series_selection"])
        if "model" in payload:
            payload["model"] = ModelParams.from_dict(payload["model"])
        return cls(**payload)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    error = y_true - y_pred
    absolute = np.abs(error)
    total = float(np.sum(y_true))
    return {
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wmape": float(np.sum(absolute) / total) if total > 0 else float("nan"),
        "rows": int(len(y_true)),
    }


def _build_lightgbm(params: ModelParams, n_estimators: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=n_estimators,
        learning_rate=params.learning_rate,
        num_leaves=params.num_leaves,
        min_child_samples=params.min_child_samples,
        max_depth=params.max_depth,
        subsample=params.subsample,
        subsample_freq=params.subsample_freq,
        colsample_bytree=params.colsample_bytree,
        reg_lambda=params.reg_lambda,
        random_state=params.random_state,
        n_jobs=params.n_jobs,
        deterministic=True,
        verbosity=-1,
    )


def train_demand_model(config: DemandTrainingConfig) -> dict[str, Any]:
    """执行完整生产端训练，保存模型产物，返回元数据。"""

    started = time.perf_counter()

    logger.info("载入原始数据：%s", config.raw_split)
    raw = load_raw(config.raw_split)
    validate_raw(raw)

    selected_raw = select_series(
        raw,
        max_series=config.series_selection.max_series,
        min_rows_per_series=config.series_selection.min_rows_per_series,
    )
    frame = derive_training_frame(selected_raw)
    train_all, validation_all, test_all = split_by_time(
        frame,
        validation_days=config.validation_days,
        test_days=config.test_days,
    )

    def maybe_drop_stockouts(part: pd.DataFrame) -> pd.DataFrame:
        if not config.drop_stockout_rows:
            return part
        return part[part["stock_hour6_22_cnt"] == 0].reset_index(drop=True)

    train = maybe_drop_stockouts(train_all)
    validation = maybe_drop_stockouts(validation_all)
    test_eval = maybe_drop_stockouts(test_all)

    for name, part in (("train", train), ("validation", validation), ("test", test_eval)):
        if part.empty:
            raise ValueError(f"{name} 在筛除断货记录后为空，请检查数据或配置")

    logger.info(
        "建模样本：train=%d, validation=%d, test=%d（drop_stockout_rows=%s）",
        len(train),
        len(validation),
        len(test_eval),
        config.drop_stockout_rows,
    )

    categories = fit_category_values(train)
    X_train = to_feature_matrix(train, categories)
    y_train = np.log1p(train[TARGET_COLUMN].to_numpy(dtype=float))
    X_validation = to_feature_matrix(validation, categories)
    y_validation = np.log1p(validation[TARGET_COLUMN].to_numpy(dtype=float))

    selection_model = _build_lightgbm(config.model, config.model.n_estimators)
    logger.info("开始训练（验证集早停），最多 %d 棵树", config.model.n_estimators)
    selection_model.fit(
        X_train,
        y_train,
        categorical_feature=list(CATEGORICAL_FEATURES),
        eval_X=X_validation,
        eval_y=y_validation,
        eval_metric=config.model.eval_metric,
        callbacks=[lgb.early_stopping(config.model.early_stopping_rounds, verbose=False)],
    )
    best_iteration = int(selection_model.best_iteration_ or config.model.n_estimators)
    logger.info("早停确定的最佳迭代轮数：%d", best_iteration)

    train_valid = pd.concat([train, validation], ignore_index=True)
    X_final = to_feature_matrix(train_valid, categories)
    y_final = np.log1p(train_valid[TARGET_COLUMN].to_numpy(dtype=float))

    final_model = _build_lightgbm(config.model, best_iteration)
    logger.info("使用 train+valid 重训最终固定模型（固定 %d 棵树）", best_iteration)
    final_model.fit(
        X_final,
        y_final,
        categorical_feature=list(CATEGORICAL_FEATURES),
    )

    metadata: dict[str, Any] = {
        "model_name": _MODEL_NAME,
        "model_type": "LightGBMRegressor",
        "target_transform": "log1p",
        "features": list(FEATURE_COLUMNS),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "categories": categories,
        "best_iteration": best_iteration,
        "model_params": {
            "n_estimators": best_iteration,
            "learning_rate": config.model.learning_rate,
            "num_leaves": config.model.num_leaves,
            "min_child_samples": config.model.min_child_samples,
            "max_depth": config.model.max_depth,
            "subsample": config.model.subsample,
            "subsample_freq": config.model.subsample_freq,
            "colsample_bytree": config.model.colsample_bytree,
            "reg_lambda": config.model.reg_lambda,
            "random_state": config.model.random_state,
            "n_jobs": config.model.n_jobs,
        },
        "selection": {
            "raw_split": config.raw_split,
            "drop_stockout_rows": config.drop_stockout_rows,
            "validation_days": config.validation_days,
            "test_days": config.test_days,
            "max_series": config.series_selection.max_series,
            "min_rows_per_series": config.series_selection.min_rows_per_series,
            "selected_series": int(train_valid[["store_id", "product_id"]].drop_duplicates().shape[0]),
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "test_eval_rows": int(len(test_eval)),
            "train_start": str(train["date"].min().date()),
            "train_end": str(train["date"].max().date()),
            "validation_start": str(validation["date"].min().date()),
            "validation_end": str(validation["date"].max().date()),
            "test_start": str(test_all["date"].min().date()),
            "test_end": str(test_all["date"].max().date()),
        },
        "data": {
            "dataset": "FreshRetailNet-LT",
            "file": RAW_FILES[config.raw_split].name,
            "source_url": RAW_FILES[config.raw_split].url,
            "size_bytes": RAW_FILES[config.raw_split].size,
            "sha256": RAW_FILES[config.raw_split].sha256,
        },
        "created_at": pd.Timestamp.now().isoformat(),
        "git_commit": git_commit(),
        "library_versions": library_versions(),
    }

    output_dir = resolve_project_path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_FILE_NAME
    joblib.dump(final_model, model_path)

    # 用消费端同一个预测类评估，提前验证“保存 -> 加载 -> 预测”链路
    demand_model = FreshRetailDemandModel(
        model=final_model,
        categories=categories,
        target_transform="log1p",
        metadata={"features": list(FEATURE_COLUMNS)},
    )
    # 评估时 test_eval 已是（门店, 商品, 日期）顺序，展示行与预测逐行对应
    test_eval = test_eval.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    predictions = demand_model.predict(
        test_eval, test_eval["discount"].to_numpy(dtype=float)
    )
    y_true = test_eval[TARGET_COLUMN].to_numpy(dtype=float)

    series_mean = (
        train_valid.groupby(["store_id", "product_id"], observed=True)[TARGET_COLUMN]
        .mean()
        .rename("series_mean")
        .reset_index()
    )
    baseline_frame = test_eval[["store_id", "product_id"]].merge(
        series_mean, on=["store_id", "product_id"], how="left", validate="many_to_one"
    )
    if baseline_frame["series_mean"].isna().any():
        raise ValueError("部分测试序列缺少训练期均值基线")
    baseline_predictions = baseline_frame["series_mean"].to_numpy(dtype=float)

    metadata["test_metrics"] = {
        "model": _regression_metrics(y_true, predictions),
        "baseline_series_mean": _regression_metrics(y_true, baseline_predictions),
        "evaluated_rows": int(len(y_true)),
        "evaluated_period": [
            str(test_eval["date"].min().date()),
            str(test_eval["date"].max().date()),
        ],
    }

    importance = pd.DataFrame(
        {
            "feature": list(X_final.columns),
            "importance": np.asarray(final_model.feature_importances_, dtype=float),
        }
    ).sort_values("importance", ascending=False, kind="mergesort")
    importance.to_csv(output_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")

    processed_path = resolve_project_path(config.processed_test_path)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    keep_columns = list(
        dict.fromkeys(
            [
                "date",
                *REQUIRED_CONTEXT_COLUMNS[1:],
                "discount",
                TARGET_COLUMN,
                "stock_hour6_22_cnt",
            ]
        )
    )
    test_export = test_all.loc[:, keep_columns].copy()
    test_export.to_parquet(processed_path, index=False)

    metadata["artifacts"] = {
        "model_path": str(model_path),
        "metadata_path": str(output_dir / METADATA_FILE_NAME),
        "processed_test_path": str(processed_path),
        "model_sha256": sha256_file(model_path),
    }
    metadata["test_metrics"]["model"]["mae_log1p"] = float(
        np.mean(np.abs(np.log1p(y_true) - np.log1p(predictions)))
    )
    metadata["elapsed_seconds"] = float(time.perf_counter() - started)

    metadata_path = write_json(output_dir / METADATA_FILE_NAME, metadata)
    logger.info("模型已保存：%s", model_path)
    logger.info("元数据已保存：%s", metadata_path)
    logger.info("测试集指标（模型）：%s", metadata["test_metrics"]["model"])
    logger.info("测试集指标（序列均值基线）：%s", metadata["test_metrics"]["baseline_series_mean"])
    return metadata
