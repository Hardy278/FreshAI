"""FreshRetailNet-LT 原始数据的下载、读取与校验工具。

数据来源：https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT
许可：CC BY 4.0
原始数据体积较大（训练集约 315 MB），不纳入 Git 版本管理，
统一放在 data/raw/ 下。
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd
import requests

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

REPO_ID = "Dingdong-Inc/FreshRetailNet-LT"
BASE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/data"
DATASET_URL = f"https://huggingface.co/datasets/{REPO_ID}"
PAPER_URL = "https://arxiv.org/abs/2505.16319"
LICENSE = "CC BY 4.0"
DATASET_NAME = "FreshRetailNet-LT"
DATASET_AUTHORS = "Dingdong-Inc"


@dataclass(frozen=True)
class RawFile:
    """单个原始数据文件的信息（含完整性校验所需的 SHA-256 与字节数）。"""

    split: str
    name: str
    url: str
    size: int
    sha256: str


RAW_FILES: dict[str, RawFile] = {
    "train": RawFile(
        split="train",
        name="train.parquet",
        url=f"{BASE_URL}/train.parquet",
        size=315_398_578,
        sha256="e744c537ed16a8254c50f8456de7c5614866d4d8b6787e3cc3b67be02ea2f1e3",
    ),
    "eval": RawFile(
        split="eval",
        name="eval.parquet",
        url=f"{BASE_URL}/eval.parquet",
        size=2_009_424,
        sha256="370ca7f995d2a059744e1659eb681e60db694bec2f80a84252426afdd2b6d626",
    ),
}

# README 中声明的全部字段（按天聚合的逐小时序列通常不需要加载）
ALL_COLUMNS: tuple[str, ...] = (
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "dt",
    "sale_amount",
    "hours_sale",
    "stock_hour6_22_cnt",
    "hours_stock_status",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
)

HOURLY_COLUMNS: tuple[str, ...] = ("hours_sale", "hours_stock_status")

# 建模只需要按天聚合的字段，避免读取体积很大的逐小时列表
COMPACT_COLUMNS: tuple[str, ...] = tuple(c for c in ALL_COLUMNS if c not in HOURLY_COLUMNS)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
    "dt",
    "sale_amount",
    "stock_hour6_22_cnt",
    "discount",
    "holiday_flag",
    "activity_flag",
    "precpt",
    "avg_temperature",
    "avg_humidity",
    "avg_wind_level",
)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """分块计算文件 SHA-256，避免把大文件一次性读入内存。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _file_matches(path: Path, raw_file: RawFile) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == raw_file.size
        and sha256_file(path) == raw_file.sha256
    )


def _download_one(
    raw_file: RawFile,
    destination_dir: Path,
    force: bool = False,
    chunk_size: int = 4 * 1024 * 1024,
    max_retries: int = 3,
    timeout: tuple[float, float] = (15.0, 120.0),
) -> Path:
    """下载单个文件：先写 .part，校验通过后再原子改名。"""

    destination = destination_dir / raw_file.name

    if destination.exists() and not force:
        if _file_matches(destination, raw_file):
            logger.info("文件已存在且校验通过，跳过下载：%s", destination)
            return destination
        logger.warning("已有文件校验失败，将重新下载：%s", destination)
        destination.unlink()

    part = destination.with_name(destination.name + ".part")
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            resume_from = part.stat().st_size if part.exists() else 0
            if resume_from >= raw_file.size:
                part.unlink()
                resume_from = 0

            headers = {"Range": f"bytes={resume_from}-"} if resume_from > 0 else {}
            logger.info(
                "下载 %s（第 %d/%d 次尝试，续传起点 %d 字节，目标 %d 字节）",
                raw_file.name,
                attempt,
                max_retries,
                resume_from,
                raw_file.size,
            )
            with requests.get(
                raw_file.url,
                stream=True,
                timeout=timeout,
                headers=headers,
            ) as response:
                response.raise_for_status()

                # 服务器不支持断点续传时会返回整个文件，此时必须从头写入
                if resume_from > 0 and response.status_code == 206:
                    mode = "ab"
                else:
                    mode = "wb"
                    resume_from = 0

                with part.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if chunk:
                            handle.write(chunk)

            actual_size = part.stat().st_size
            if actual_size != raw_file.size:
                raise IOError(
                    f"{raw_file.name} 大小不符：期望 {raw_file.size}，实际 {actual_size}"
                )

            actual_sha256 = sha256_file(part)
            if actual_sha256 != raw_file.sha256:
                part.unlink(missing_ok=True)
                raise IOError(
                    f"{raw_file.name} SHA-256 校验失败：期望 {raw_file.sha256}，"
                    f"实际 {actual_sha256}"
                )

            part.replace(destination)
            logger.info("下载完成并通过校验：%s", destination)
            return destination

        except Exception as exc:  # noqa: BLE001 - 需要重试所有网络/校验异常
            last_error = exc
            logger.warning("第 %d 次下载失败：%s", attempt, exc)
            if attempt < max_retries:
                time.sleep(2.0 * attempt)

    raise RuntimeError(f"下载 {raw_file.name} 失败：{last_error}") from last_error


def download_dataset(
    splits: Iterable[str] = ("train", "eval"),
    destination_dir: Path = RAW_DIR,
    force: bool = False,
) -> dict[str, Path]:
    """下载并校验指定的原始文件，返回 {split: 路径}。"""

    destination_dir.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, Path] = {}

    for split in splits:
        if split not in RAW_FILES:
            raise ValueError(f"未知的数据划分：{split}，可选：{sorted(RAW_FILES)}")
        raw_file = RAW_FILES[split]
        downloaded[split] = _download_one(
            raw_file=raw_file,
            destination_dir=destination_dir,
            force=force,
        )

    return downloaded


def load_raw(
    split: str = "train",
    columns: Sequence[str] | None = None,
    include_hourly: bool = False,
    raw_dir: Path = RAW_DIR,
) -> pd.DataFrame:
    """读取原始 Parquet 文件。

    Args:
        split: "train" 或 "eval"。
        columns: 需要读取的列；默认读取除逐小时序列外的全部字段。
        include_hourly: 为 True 且未指定 columns 时，连同逐小时序列一起读取。
        raw_dir: 原始数据目录。
    """

    if split not in RAW_FILES:
        raise ValueError(f"未知的数据划分：{split}，可选：{sorted(RAW_FILES)}")

    path = raw_dir / RAW_FILES[split].name
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到原始数据：{path}。请先运行 `python scripts/download.py` 下载。"
        )

    if columns is None:
        columns = ALL_COLUMNS if include_hourly else COMPACT_COLUMNS

    unknown = set(columns) - set(ALL_COLUMNS)
    if unknown:
        raise ValueError(f"存在未知字段：{sorted(unknown)}")

    df = pd.read_parquet(path, columns=list(columns))
    logger.info("已读取 %s：%d 行 × %d 列", path.name, len(df), df.shape[1])
    return df


def select_series(
    df: pd.DataFrame,
    max_series: int,
    min_rows_per_series: int = 100,
) -> pd.DataFrame:
    """按固定规则挑选店铺-商品序列，保证每次运行得到同一批序列。

    规则：先按序列行数从多到少排序，保留行数不少于 min_rows_per_series 的序列，
    再取前 max_series 个（并列时按 store_id、product_id 排序）。
    """

    if not isinstance(max_series, int) or isinstance(max_series, bool) or max_series < 1:
        raise ValueError("max_series 必须是正整数")
    if (
        not isinstance(min_rows_per_series, int)
        or isinstance(min_rows_per_series, bool)
        or min_rows_per_series < 1
    ):
        raise ValueError("min_rows_per_series 必须是正整数")
    if df.empty:
        raise ValueError("输入数据为空")

    counts = (
        df.groupby(["store_id", "product_id"], observed=True)
        .size()
        .rename("rows")
        .reset_index()
    )
    eligible = counts[counts["rows"] >= min_rows_per_series].copy()
    if eligible.empty:
        raise ValueError("没有满足最小行数要求的序列，请降低 min_rows_per_series")

    eligible = eligible.sort_values(
        ["rows", "store_id", "product_id"], ascending=[False, True, True]
    ).head(max_series)
    keys = eligible[["store_id", "product_id"]].astype(str)
    selected_keys = set(zip(keys["store_id"], keys["product_id"]))

    mask = [
        (str(store_id), str(product_id)) in selected_keys
        for store_id, product_id in zip(df["store_id"], df["product_id"])
    ]
    selected = df.loc[mask].copy()
    logger.info(
        "选定 %d 个店铺-商品序列（min_rows_per_series=%d, max_series=%d），共 %d 行",
        len(selected_keys),
        min_rows_per_series,
        max_series,
        len(selected),
    )
    return selected.reset_index(drop=True)


def split_by_time(
    df: pd.DataFrame,
    validation_days: int,
    test_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按日期切分 Train / Valid / Test，切分点之后的时间不作为训练数据。"""

    for name, value in (("validation_days", validation_days), ("test_days", test_days)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} 必须是正整数")

    if "date" not in df.columns:
        if "dt" not in df.columns:
            raise ValueError("数据缺少 date 或 dt 列")
        dates = pd.to_datetime(df["dt"])
    else:
        dates = pd.to_datetime(df["date"])

    unique_dates = pd.DatetimeIndex(sorted(dates.unique()))
    if len(unique_dates) < validation_days + test_days + 1:
        raise ValueError(
            f"日期数量不足：共 {len(unique_dates)} 天，"
            f"至少需要 {validation_days + test_days + 1} 天"
        )

    test_dates = unique_dates[-test_days:]
    validation_dates = unique_dates[-(test_days + validation_days) : -test_days]

    train_mask = dates < validation_dates[0]
    validation_mask = (dates >= validation_dates[0]) & (dates < test_dates[0])
    test_mask = dates >= test_dates[0]

    train = df.loc[train_mask].copy().reset_index(drop=True)
    validation = df.loc[validation_mask].copy().reset_index(drop=True)
    test = df.loc[test_mask].copy().reset_index(drop=True)

    if train.empty or validation.empty or test.empty:
        raise ValueError("时间切分后存在空数据集")

    logger.info(
        "时间切分：Train %s~%s (%d 行) | Valid %s~%s (%d 行) | Test %s~%s (%d 行)",
        unique_dates[0].date(),
        validation_dates[0].date() - pd.Timedelta(days=1),
        len(train),
        validation_dates[0].date(),
        validation_dates[-1].date(),
        len(validation),
        test_dates[0].date(),
        test_dates[-1].date(),
        len(test),
    )
    return train, validation, test


def validate_raw(df: pd.DataFrame) -> None:
    """校验原始数据的关键约束，发现明显问题立即报错。"""

    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"原始数据缺少必要字段：{sorted(missing)}")

    if df.empty:
        raise ValueError("原始数据为空")

    if df["store_id"].isna().any() or df["product_id"].isna().any():
        raise ValueError("store_id 或 product_id 存在缺失")

    if df.duplicated(subset=["store_id", "product_id", "dt"]).any():
        raise ValueError("存在重复的（门店, 商品, 日期）记录")

    if df["sale_amount"].isna().any():
        raise ValueError("sale_amount 存在缺失值")

    if (df["sale_amount"] < 0).any():
        raise ValueError("sale_amount 不能为负数")

    if df["discount"].isna().any():
        raise ValueError("discount 存在缺失值")

    if (df["discount"] <= 0).any() or (df["discount"] > 1.0 + 1e-9).any():
        raise ValueError("discount 必须满足 0 < discount <= 1")

    stockout = df["stock_hour6_22_cnt"]
    if stockout.isna().any() or (stockout < 0).any() or (stockout > 17).any():
        raise ValueError("stock_hour6_22_cnt 必须是 0 到 17 之间的整数")

    for column in (
        "holiday_flag",
        "activity_flag",
        "precpt",
        "avg_temperature",
        "avg_humidity",
        "avg_wind_level",
    ):
        if df[column].isna().any():
            raise ValueError(f"{column} 存在缺失值")
