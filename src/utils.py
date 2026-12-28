"""跨模块复用的小工具：项目路径、JSON 读写、可复现性元数据。"""

from __future__ import annotations

import copy
import importlib.metadata
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping


def _detect_project_root() -> Path:
    """源码运行时指向项目根目录；打包成 exe 后指向打包资源所在目录。"""

    if getattr(sys, "frozen", False):
        bundled = getattr(sys, "_MEIPASS", None)
        if bundled:
            return Path(bundled)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


PROJECT_ROOT = _detect_project_root()

logger = logging.getLogger(__name__)


def apply_overrides(
    config: Mapping[str, Any],
    overrides: Iterable[str],
) -> dict[str, Any]:
    """把 `--override a.b=value` 形式的命令行覆盖应用到配置字典。

    值优先按 JSON 解析（数字、布尔、null、列表等），解析失败则按普通字符串处理。
    只允许覆盖已存在的配置项，拼错的路径会直接报错。
    """

    result = copy.deepcopy(dict(config))

    for override in overrides:
        if "=" not in override:
            raise ValueError(f"覆盖项必须形如 路径=值，收到：{override!r}")
        key_path, raw_value = override.split("=", 1)
        parts = [part.strip() for part in key_path.split(".")]
        if any(not part for part in parts):
            raise ValueError(f"覆盖项路径为空：{override!r}")

        cursor: Any = result
        for part in parts[:-1]:
            if not isinstance(cursor, dict) or part not in cursor:
                raise KeyError(f"配置路径不存在：{'.'.join(parts[:-1])}")
            cursor = cursor[part]

        leaf = parts[-1]
        if not isinstance(cursor, dict) or leaf not in cursor:
            raise KeyError(f"配置项不存在：{key_path}")

        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        cursor[leaf] = value

    return result


def resolve_project_path(value: str | Path) -> Path:
    """相对路径一律相对于项目根目录解析。"""

    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_json(path: str | Path) -> dict[str, Any]:
    resolved = resolve_project_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"找不到配置文件：{resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"配置文件顶层必须是对象：{resolved}")
    return payload


def write_json(path: str | Path, payload: Any) -> Path:
    """原子写 JSON：先写临时文件再改名，避免中断留下半截文件。"""

    resolved = resolve_project_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_name(resolved.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(resolved)
    return resolved


def git_commit() -> str | None:
    """当前仓库提交号；不是 git 仓库或命令不可用时返回 None。"""

    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return completed.stdout.strip() or None
    except Exception:  # noqa: BLE001 - 元数据缺失不应中断主流程
        return None


def library_versions(
    packages: Iterable[str] = ("pandas", "numpy", "lightgbm", "joblib", "pyarrow", "requests"),
) -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions
