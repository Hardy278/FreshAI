"""消费端定价实验入口：加载固定模型，按输入参数运行仿真。

用法（在项目根目录执行）：
    python scripts/simulate.py
    python scripts/simulate.py --config configs/pricing.json
    python scripts/simulate.py --override inputs.shelf_life_days=3 \\
        --override output_dir=artifacts/scenario_a

改参数只会改变输入、不会重新训练模型。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pricing.experiment import ExperimentConfig, run_experiment  # noqa: E402
from src.utils import apply_overrides, read_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行固定价/动态价对照仿真（消费端）")
    parser.add_argument(
        "--config",
        default="configs/pricing.json",
        help="实验配置文件路径（相对项目根目录）",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="覆盖配置项（可重复），例如 inputs.shelf_life_days=3",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        args = parse_args()
        config_data = apply_overrides(read_json(args.config), args.override)
        config = ExperimentConfig.from_dict(config_data)
        run_experiment(config)
        return 0
    except Exception:  # noqa: BLE001 - CLI 顶层负责输出清晰的错误信息
        logging.getLogger(__name__).exception("定价实验失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())
