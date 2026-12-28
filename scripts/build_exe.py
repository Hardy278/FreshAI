"""把桌面应用打包为独立 Windows 应用（PyInstaller）。

默认生成目录版（推荐）：dist/FreshAI/FreshAI.exe + dist/FreshAI/_internal/
  - 启动时不需要解压到临时目录，双击即可运行，适合本地分发；
  - 分发时需整体发送 dist/FreshAI 文件夹（或打包成压缩包）。

可选 --onefile 生成单文件版：dist/FreshAI.exe（运行时需解压到临时目录，
  个别机器的临时目录受限时会无法启动）。

用法（在项目根目录执行）：
    python scripts/build_exe.py
    python scripts/build_exe.py --onefile
    python scripts/build_exe.py --console   # 调试时保留控制台
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
except (AttributeError, ValueError):
    pass

ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = ROOT / "dist"
BUILD_DIR = ROOT / "build"
ONEDIR_EXE = DIST_DIR / "FreshAI" / "FreshAI.exe"
ONEFILE_EXE = DIST_DIR / "FreshAI.exe"

DATA_FILES = (
    (ROOT / "resources" / "model" / "model.joblib", "resources/model"),
    (ROOT / "resources" / "model" / "metadata.json", "resources/model"),
    (ROOT / "resources" / "test_context.parquet", "resources"),
    (ROOT / "configs" / "pricing.json", "configs"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="打包 FreshAI 桌面应用")
    parser.add_argument("--console", action="store_true", help="保留控制台窗口（调试用）")
    parser.add_argument("--onefile", action="store_true", help="生成单文件 exe（默认目录版）")
    parser.add_argument("--skip-check", action="store_true", help="构建后不运行自检")
    return parser.parse_args()


def _bundle_env_and_binaries() -> tuple[dict[str, str], list[tuple[Path, str]]]:
    """补上 conda 环境下 PyInstaller 找不到的 Tcl/Tk 与运行时 DLL。"""

    env = os.environ.copy()
    prefix = Path(sys.prefix)
    conda_bin = prefix / "Library" / "bin"
    if conda_bin.is_dir():
        env["PATH"] = str(conda_bin) + os.pathsep + env.get("PATH", "")
        tcl_dir = prefix / "Library" / "lib" / "tcl8.6"
        tk_dir = prefix / "Library" / "lib" / "tk8.6"
        if tcl_dir.is_dir():
            env.setdefault("TCL_LIBRARY", str(tcl_dir))
        if tk_dir.is_dir():
            env.setdefault("TK_LIBRARY", str(tk_dir))

    binaries: list[tuple[Path, str]] = []
    needed = (
        "tcl86t.dll",
        "tk86t.dll",
        "ffi.dll",
        "libcrypto-3-x64.dll",
        "libssl-3-x64.dll",
        "liblzma.dll",
        "LIBBZ2.dll",
        "libexpat.dll",
        "sqlite3.dll",
        "zlib.dll",
        "expat.dll",
    )
    for name in needed:
        candidate = conda_bin / name
        if candidate.is_file():
            binaries.append((candidate, "."))
    return env, binaries


def build(onefile: bool) -> Path:
    missing = [str(path) for path, _ in DATA_FILES if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"打包所需文件不存在：{missing}")
    try:
        import PyInstaller  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "尚未安装 PyInstaller。请先执行：python -m pip install -r requirements-build.txt"
        ) from exc

    build_env, extra_binaries = _bundle_env_and_binaries()
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--name",
        "FreshAI",
        "--workpath",
        str(BUILD_DIR / "pyinstaller"),
        "--distpath",
        str(DIST_DIR),
        "--specpath",
        str(BUILD_DIR),
        "--paths",
        str(ROOT),
        "--collect-all",
        "lightgbm",
        "--hidden-import",
        "lightgbm.sklearn",
    ]
    if onefile:
        command.append("--onefile")
    if not args.console:
        command.append("--windowed")
    for source, target in DATA_FILES:
        command.extend(["--add-data", f"{source}{os.pathsep}{target}"])
    for source, target in extra_binaries:
        command.extend(["--add-binary", f"{source}{os.pathsep}{target}"])
    command.append(str(ROOT / "run_app.py"))

    print("执行：", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True, env=build_env)

    exe_path = ONEFILE_EXE if onefile else ONEDIR_EXE
    if not exe_path.is_file():
        raise RuntimeError(f"构建完成但找不到 exe：{exe_path}")
    return exe_path


def smoke_check(exe_path: Path) -> None:
    smoke_file = BUILD_DIR / "smoke_check.json"
    if smoke_file.exists():
        smoke_file.unlink()
    env = os.environ.copy()
    temp_dir = BUILD_DIR / "smoke_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = str(temp_dir)
    env["TMP"] = str(temp_dir)

    completed = subprocess.run(
        [str(exe_path), "--check", "--check-output", str(smoke_file)],
        cwd=ROOT,
        timeout=180,
        env=env,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"exe 自检失败，退出码 {completed.returncode}")
    if not smoke_file.is_file():
        raise RuntimeError("exe 自检没有生成结果文件")
    print("exe 自检通过：", smoke_file.read_text(encoding="utf-8"))

    gui_file = BUILD_DIR / "gui_check.json"
    if gui_file.exists():
        gui_file.unlink()
    completed = subprocess.run(
        [str(exe_path), "--gui-check", "--check-output", str(gui_file)],
        cwd=ROOT,
        timeout=180,
        env=env,
    )
    if completed.returncode != 0 or not gui_file.is_file():
        raise RuntimeError(f"exe 界面自检失败，退出码 {completed.returncode}")
    print("exe 界面自检通过：", gui_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    args = parse_args()
    try:
        exe = build(onefile=args.onefile)
        if not args.onefile and ONEFILE_EXE.exists():
            ONEFILE_EXE.unlink()
            print(f"已移除旧的单文件版：{ONEFILE_EXE}")
        if args.onefile:
            print(f"已生成（单文件）：{exe}（{exe.stat().st_size / 1024 / 1024:.1f} MB）")
        else:
            folder_size = sum(
                item.stat().st_size for item in exe.parent.rglob("*") if item.is_file()
            )
            print(
                f"已生成（目录版）：{exe}（整个文件夹约 {folder_size / 1024 / 1024:.1f} MB；"
                "分发时需连同 _internal 文件夹一起发送）"
            )
        if not args.skip_check:
            smoke_check(exe)
    except Exception as exc:  # noqa: BLE001
        print(f"打包失败：{exc}", file=sys.stderr)
        sys.exit(1)
