"""FreshRetailNet-LT 的特征构建。

训练（生产端）与预测/定价（消费端）共用同一套特征定义，
保证训练与推理时的字段、类型和计算方式一致。
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "discount",
    "log_discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
    "day_of_week",
    "day_of_month",
    "month",
    "week_of_year",
    "is_weekend",
)

FEATURE_COLUMNS: tuple[str, ...] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TARGET_COLUMN = "sale_amount"

# 定价/仿真需要的上下文（不含目标列与断货列）
CONTEXT_COLUMNS: tuple[str, ...] = (
    "date",
    *CATEGORICAL_FEATURES,
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
)

_BASE_REQUIRED_COLUMNS: tuple[str, ...] = (
    *CATEGORICAL_FEATURES,
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
)

# 定价/仿真输入必须提供的上下文列（discount 由定价模块在预测时覆盖）
REQUIRED_CONTEXT_COLUMNS: tuple[str, ...] = (
    "date",
    *CATEGORICAL_FEATURES,
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
)


def normalize_raw_frame(df: pd.DataFrame, *, sort: bool = True) -> pd.DataFrame:
    """把原始数据整理成统一结构：dt 转为 date，类别字段转为字符串。

    Args:
        sort: 是否按（门店, 商品, 日期）排序；预测时需要保持输入行顺序，应设为 False。
    """

    missing = set(_BASE_REQUIRED_COLUMNS) - set(df.columns)
    if "date" not in df.columns and "dt" not in df.columns:
        missing.add("dt/date")
    if missing:
        raise ValueError(f"数据缺少必要字段：{sorted(missing)}")

    result = df.copy()

    if "date" not in result.columns:
        result["date"] = pd.to_datetime(result["dt"])
    else:
        result["date"] = pd.to_datetime(result["date"])

    if (result["date"].isna()).any():
        raise ValueError("date 存在缺失值")

    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].astype(str)

    if sort:
        result = result.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    return result


def add_time_and_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """在已规范化的数据上追加日期与价格特征。"""

    result = df.copy()
    date = pd.to_datetime(result["date"])

    result["day_of_week"] = date.dt.day_of_week
    result["day_of_month"] = date.dt.day
    result["month"] = date.dt.month
    result["week_of_year"] = date.dt.isocalendar().week.astype(int)
    result["is_weekend"] = (result["day_of_week"] >= 5).astype(int)

    discount = pd.to_numeric(result["discount"], errors="raise")
    if (discount <= 0).any():
        raise ValueError("discount 必须大于 0")
    result["discount"] = discount
    result["log_discount"] = np.log(discount)

    return result


def build_feature_frame(df: pd.DataFrame, *, sort: bool = True) -> pd.DataFrame:
    """从原始字段构建完整特征表（保留标识列、日期和目标列）。

    该函数不要求目标列，因此既可用于训练数据，也可用于定价时的上下文数据。
    预测时传入 sort=False 可保持输入行顺序，使返回的预测值与输入逐行对应。
    """

    frame = normalize_raw_frame(df, sort=sort)
    frame = add_time_and_price_features(frame)
    return frame


def derive_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """构建训练/评估用特征表，并校验目标列。"""

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"训练数据缺少目标列：{TARGET_COLUMN}")

    frame = build_feature_frame(df)
    if frame[TARGET_COLUMN].isna().any() or (frame[TARGET_COLUMN] < 0).any():
        raise ValueError(f"{TARGET_COLUMN} 必须为非负且无缺失")
    return frame


def to_feature_matrix(
    df: pd.DataFrame,
    categories: Mapping[str, Sequence[str]] | None = None,
    *,
    fit_categories: bool = False,
) -> pd.DataFrame:
    """提取模型输入矩阵。

    Args:
        df: 已经过 build_feature_frame 的数据。
        categories: 训练时保存的各类别取值；推理时必须传入，避免类别定义漂移。
        fit_categories: 训练时设为 True，由当前数据推导类别取值。
    """

    if fit_categories and categories is not None:
        raise ValueError("fit_categories=True 时不要同时传入 categories")

    missing = set(FEATURE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"特征数据缺少字段：{sorted(missing)}")

    columns: dict[str, pd.Series] = {}

    for column in FEATURE_COLUMNS:
        if column in NUMERIC_FEATURES:
            values = pd.to_numeric(df[column], errors="raise").astype(float)
            if not np.isfinite(values.to_numpy()).all():
                raise ValueError(f"数值特征 {column} 存在无穷值")
            columns[column] = values
            continue

        values = df[column].astype(str)
        if fit_categories:
            columns[column] = values.astype("category")
        else:
            if categories is None or column not in categories:
                raise ValueError(f"推理时缺少类别定义：{column}")
            known = list(categories[column])
            dtype = pd.CategoricalDtype(categories=known, ordered=False)
            # 未见过的类别转为缺失值，交给模型按缺失处理
            mapped = values.where(values.isin(known), np.nan)
            columns[column] = pd.Categorical(mapped, dtype=dtype)

    matrix = pd.DataFrame(columns, index=df.index)
    return matrix[list(FEATURE_COLUMNS)]


def fit_category_values(df: pd.DataFrame) -> dict[str, list[str]]:
    """从训练集推导并保存每个类别字段的取值列表。"""

    missing = set(CATEGORICAL_FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"数据缺少类别字段：{sorted(missing)}")
    return {
        column: sorted(df[column].astype(str).unique().tolist())
        for column in CATEGORICAL_FEATURES
    }


def replace_discount(df: pd.DataFrame, discount: float | np.ndarray) -> pd.DataFrame:
    """返回一个把 discount 替换为候选价格倍数的新表（不修改原表）。"""

    result = df.copy()
    result["discount"] = discount
    result["log_discount"] = np.log(np.asarray(discount, dtype=float))
    return result
