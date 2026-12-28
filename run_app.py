"""FreshAI 本地桌面应用入口。

用法：
    python run_app.py                 # 打开桌面窗口
    python run_app.py --check         # 只检查模型和数据能否加载（不打开窗口）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def _print_text(text: str) -> None:
    """控制台输出；打包为窗口程序时 stdout 为空，普通终端编码不支持时也不崩溃。"""

    if sys.stdout is None:
        return
    try:
        print(text)
    except UnicodeEncodeError:
        sys.stdout.write(text.encode("ascii", errors="replace").decode("ascii") + "\n")


def run_check(output_path: str | None) -> int:
    from app.service import PricingService

    service = PricingService()
    meta = service.meta()
    first = meta["series"][0]
    params = {
        "store_id": first["store_id"],
        "product_id": first["product_id"],
        "date": meta["dates"][0],
        "planning_horizon_days": meta["defaults"]["planning_horizon_days"],
    }
    context = service.context_info(params)
    payload = {
        **params,
        "regular_price": meta["defaults"]["regular_price"],
        "cost_ratio": meta["defaults"]["cost_ratio"],
        "min_gross_margin_rate": meta["defaults"]["min_gross_margin_rate"],
        "holding_cost_rate_per_day": meta["defaults"]["holding_cost_rate_per_day"],
        "on_hand": context["defaults"]["on_hand"],
        "remaining_days": context["defaults"]["remaining_days"],
    }
    quote = service.quote(payload)
    summary = {
        "status": "ok",
        "model_type": meta["model"].get("model_type"),
        "best_iteration": meta["model"].get("best_iteration"),
        "series_count": len(meta["series"]),
        "date": meta["dates"][0],
        "suggested_price": quote["decision"]["price"],
        "candidate_count": quote["candidate_count"],
    }
    text = json.dumps(summary, ensure_ascii=False)
    if output_path:
        Path(output_path).write_text(text, encoding="utf-8")
    _print_text(text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="FreshAI 本地动态定价应用")
    parser.add_argument("--check", action="store_true", help="只检查模型与数据，不打开窗口")
    parser.add_argument("--gui-check", action="store_true", help="短暂创建窗口并计算一次后关闭（自检用）")
    parser.add_argument("--check-output", default=None, help="检查结果写入的 JSON 路径")
    args, _unknown = parser.parse_known_args()

    if args.check:
        return run_check(args.check_output)

    if args.gui_check:
        import traceback

        try:
            from app.gui import run_gui_check

            summary = {"status": "ok", **run_gui_check()}
            code = 0
        except Exception as exc:  # noqa: BLE001 - 自检需要把异常写出来
            summary = {
                "status": "error",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            code = 1
        text = json.dumps(summary, ensure_ascii=False)
        if args.check_output:
            Path(args.check_output).write_text(text, encoding="utf-8")
        _print_text(text)
        return code

    from app.gui import main as gui_main

    return gui_main()


if __name__ == "__main__":
    sys.exit(main())
