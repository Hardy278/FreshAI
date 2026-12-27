"""本地 HTTP 服务：把定价工作台的业务逻辑暴露为网页与 JSON 接口。

只监听本机地址的轻量服务，不提供登录或权限控制。
"""

from __future__ import annotations

import json
import logging
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from app.service import PricingService

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_MAX_BODY_BYTES = 64 * 1024


def _resolve_static(static_dir: Path, request_path: str) -> Path | None:
    """把 URL 路径安全地映射到 static 目录内的文件。"""

    relative = request_path.lstrip("/")
    if relative == "":
        relative = "index.html"
    root = static_dir.resolve()
    try:
        candidate = (root / relative).resolve()
    except OSError:
        return None
    if candidate != root and root not in candidate.parents:
        return None
    return candidate if candidate.is_file() else None


class PricingRequestHandler(BaseHTTPRequestHandler):
    server_version = "FreshAI/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - 保持基类签名
        logger.debug("%s - %s", self.address_string(), format % args)

    def _send_json(self, status: HTTPStatus, payload: Any) -> None:
        try:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError):
            logger.exception("响应无法序列化为 JSON")
            status = HTTPStatus.INTERNAL_SERVER_ERROR
            body = json.dumps({"error": "服务器内部错误"}, ensure_ascii=False).encode("utf-8")

        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, status: HTTPStatus, text: str) -> None:
        body = text.encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_json(self, action) -> None:
        try:
            payload = action()
        except (ValueError, KeyError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except Exception:  # noqa: BLE001 - 单个请求失败不应拖垮服务
            logger.exception("处理请求时发生异常")
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "服务器内部错误"})
            return
        self._send_json(HTTPStatus.OK, payload)

    def _serve_static(self, request_path: str) -> None:
        path = _resolve_static(self.server.static_dir, request_path)  # type: ignore[attr-defined]
        if path is None:
            self._send_text(HTTPStatus.NOT_FOUND, "Not Found")
            return
        try:
            body = path.read_bytes()
        except OSError:
            logger.exception("读取静态文件失败：%s", path)
            self._send_text(HTTPStatus.NOT_FOUND, "Not Found")
            return

        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type in {
            "application/javascript",
            "application/json",
        }:
            content_type = f"{content_type}; charset=utf-8"

        self.send_response(int(HTTPStatus.OK))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定名
        parsed = urlparse(self.path)
        service: PricingService = self.server.service  # type: ignore[attr-defined]

        if parsed.path == "/api/meta":
            self._handle_json(service.meta)
        elif parsed.path == "/api/context":
            query = {
                key: values[-1]
                for key, values in parse_qs(parsed.query).items()
                if values
            }
            self._handle_json(lambda: service.context_info(query))
        elif parsed.path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在"})
        else:
            self._serve_static(parsed.path)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定名
        parsed = urlparse(self.path)
        if parsed.path != "/api/quote":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                raise ValueError("请求内容为空")
            if length > _MAX_BODY_BYTES:
                raise ValueError("请求内容过大")
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("请求内容必须是 JSON 对象")
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"请求格式错误：{exc}"})
            return

        service: PricingService = self.server.service  # type: ignore[attr-defined]
        self._handle_json(lambda: service.quote(payload))


class PricingServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        service: PricingService,
        static_dir: Path = STATIC_DIR,
    ) -> None:
        super().__init__(address, PricingRequestHandler)
        self.service = service
        self.static_dir = Path(static_dir)


def create_server(
    service: PricingService,
    host: str = "127.0.0.1",
    port: int = 8000,
    static_dir: Path = STATIC_DIR,
) -> PricingServer:
    if not Path(static_dir).is_dir():
        raise FileNotFoundError(f"找不到前端静态目录：{static_dir}")
    return PricingServer((host, port), service, static_dir)
