"""启动本地动态定价应用（只读固定模型，不会重新训练）。

用法（在项目根目录执行）：
    python scripts/serve.py
    python scripts/serve.py --port 8080
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.server import create_server  # noqa: E402
from app.service import PricingService  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动 FreshAI 动态定价本地应用")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认仅本机")
    parser.add_argument("--port", type=int, default=8000, help="监听端口，默认 8000")
    parser.add_argument(
        "--model-dir",
        default="artifacts/model",
        help="固定需求模型产物目录",
    )
    parser.add_argument(
        "--context",
        default="data/processed/test_context.parquet",
        help="测试期上下文 Parquet 文件",
    )
    parser.add_argument(
        "--config",
        default="configs/pricing.json",
        help="定价参数配置文件",
    )
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    logger = logging.getLogger(__name__)
    if args.port < 0 or args.port > 65535:
        logger.error("端口必须是 0~65535 的整数")
        return 1
    try:
        service = PricingService(
            model_dir=args.model_dir,
            context_path=args.context,
            config_path=args.config,
        )
        server = create_server(service, host=args.host, port=args.port)
    except Exception:  # noqa: BLE001 - 启动失败给出清晰报错
        logger.exception("定价应用启动失败")
        return 1

    host, port = server.server_address[:2]
    logger.info("定价工作台已启动：http://%s:%s （仅本机访问，按 Ctrl+C 停止）", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("收到中断，正在关闭服务")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
