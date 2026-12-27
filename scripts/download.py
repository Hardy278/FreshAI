"""下载并校验 FreshRetailNet-LT 原始数据。

用法（在项目根目录执行）：
    python scripts/download.py
    python scripts/download.py --splits train
    python scripts/download.py --force
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (  # noqa: E402
    DATASET_URL,
    LICENSE,
    RAW_DIR,
    download_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载 FreshRetailNet-LT 原始数据")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "eval"],
        choices=["train", "eval"],
        help="要下载的数据划分，默认 train 和 eval",
    )
    parser.add_argument("--force", action="store_true", help="忽略已有文件，强制重新下载")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()

    logging.getLogger(__name__).info(
        "数据来源：%s（许可：%s），保存目录：%s", DATASET_URL, LICENSE, RAW_DIR
    )
    paths = download_dataset(splits=args.splits, force=args.force)
    for split, path in paths.items():
        logging.getLogger(__name__).info("完成：%s -> %s", split, path)


if __name__ == "__main__":
    main()
