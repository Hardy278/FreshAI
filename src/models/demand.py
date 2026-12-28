"""FreshRetailNet-LT 需求模型的消费端（只加载与预测，不训练）。

训练逻辑在 src/models/train.py 中，仅在“生产端”运行。
本模块刻意不提供 fit/train 方法，避免消费端在改参数时重新训练模型。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import lightgbm  # noqa: F401 - joblib 反序列化 LGBMRegressor 时需要该模块
import numpy as np
import pandas as pd

from src.features import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    build_feature_frame,
    to_feature_matrix,
)

__all__ = ["FreshRetailDemandModel", "MODEL_FILE_NAME", "METADATA_FILE_NAME"]

logger = logging.getLogger(__name__)

MODEL_FILE_NAME = "model.joblib"
METADATA_FILE_NAME = "metadata.json"


class FreshRetailDemandModel:
    """固定下来的需求模型：输入上下文与候选价格，输出预计销量。"""

    def __init__(
        self,
        model: Any,
        categories: Mapping[str, Sequence[str]],
        target_transform: str = "log1p",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        missing = set(CATEGORICAL_FEATURES) - set(categories)
        if missing:
            raise ValueError(f"类别定义缺少字段：{sorted(missing)}")
        if target_transform not in {"log1p", "none"}:
            raise ValueError(f"不支持的 target_transform：{target_transform}")

        self._model = model
        self._categories = {
            column: list(categories[column]) for column in CATEGORICAL_FEATURES
        }
        self._target_transform = target_transform
        self.metadata = dict(metadata or {})

    @classmethod
    def load(cls, model_dir: Path | str) -> "FreshRetailDemandModel":
        """从产物目录加载模型与类别定义。"""

        directory = Path(model_dir)
        model_path = directory / MODEL_FILE_NAME
        metadata_path = directory / METADATA_FILE_NAME

        if not model_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"模型产物不完整：{directory}（需要 {MODEL_FILE_NAME} 和 {METADATA_FILE_NAME}）。"
                "请先运行生产端训练脚本。"
            )

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected_features = metadata.get("features")
        if list(expected_features or []) != list(FEATURE_COLUMNS):
            raise ValueError(
                "模型的特征定义与当前代码不一致，请重新检查训练产物；"
                f"产物={expected_features}"
            )

        categories = metadata.get("categories")
        if not isinstance(categories, dict):
            raise ValueError("模型元数据缺少 categories")

        model = joblib.load(model_path)
        logger.info("已加载固定需求模型：%s", directory)
        return cls(
            model=model,
            categories=categories,
            target_transform=metadata.get("target_transform", "log1p"),
            metadata=metadata,
        )

    def predict(
        self,
        context: pd.DataFrame,
        discount: float | Sequence[float] | np.ndarray = 1.0,
    ) -> np.ndarray:
        """预测给定上下文与价格倍数下的预计销量。

        Args:
            context: 每个商品-门店-日期一行，至少包含建模所需的上下文列
                （date、类别列、节假日/活动/天气等；不需要目标列与断货列）。
            discount: 价格倍数（实际售价 / 常规售价），标量广播到全部行，或逐行数组。
        """

        if not isinstance(context, pd.DataFrame) or context.empty:
            raise ValueError("context 必须是非空的 DataFrame")

        frame = context.copy()
        row_count = len(frame)
        if "discount" not in frame.columns:
            frame["discount"] = 1.0

        discount_array = np.asarray(discount, dtype=float)
        if discount_array.ndim == 0:
            discount_array = np.full(row_count, float(discount_array))
        elif discount_array.shape != (row_count,):
            raise ValueError(
                f"discount 长度（{discount_array.shape}）与上下文行数（{row_count}）不一致"
            )

        if not np.isfinite(discount_array).all() or (discount_array <= 0).any():
            raise ValueError("discount 必须是大于 0 的有限数值")

        frame["discount"] = discount_array
        # 保持输入行顺序，预测值与传入的 context 逐行对应
        features = build_feature_frame(frame, sort=False)
        matrix = to_feature_matrix(features, categories=self._categories)
        predictions = np.asarray(self._model.predict(matrix), dtype=float)

        if self._target_transform == "log1p":
            predictions = np.expm1(predictions)

        predictions = np.maximum(predictions, 0.0)
        predictions = np.nan_to_num(predictions, nan=0.0, posinf=0.0, neginf=0.0)
        return predictions
