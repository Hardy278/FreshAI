"""生产端训练入口：训练一次需求模型并保存固定产物。

用法（在项目根目录执行）：
    python scripts/train.py
    python scripts/train.py --config configs/train.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.train import (  # noqa: E402
    DemandTrainingConfig,
    train_demand_model,
)
from src.utils import read_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 FreshRetailNet-LT 需求模型（生产端）")
    parser.add_argument(
        "--config",
        default="configs/train.json",
        help="训练配置文件路径（相对项目根目录）",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        args = parse_args()
        config_data = read_json(args.config)
        config = DemandTrainingConfig.from_dict(config_data)
        metadata = train_demand_model(config)
        logging.getLogger(__name__).info(
            "训练完成。模型：%s", metadata["artifacts"]["model_path"]
        )
        return 0
    except Exception:  # noqa: BLE001 - CLI 顶层负责输出清晰的错误信息
        logging.getLogger(__name__).exception("训练失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())
