"""Loopback-only SelfiePreference v4 server with isolated tab tokens & CSP."""
from __future__ import annotations

import http.server as http
import json
import secrets
import sys
import threading
import time
import traceback
import webbrowser
from base64 import b64encode

try:
    from src.v3_engine import ROOT, Session, V4Engine, create_models, cv2, encode_preview, np
except ImportError:
    from v3_engine import ROOT, Session, V4Engine, create_models, cv2, encode_preview, np

assets = ROOT / "web_v3"
angle_sheet = b"data:image/webp;base64," + b64encode((assets / "angles.webp").read_bytes())

guard = threading.Lock()
media_lock = threading.Lock()
compute = threading.Lock()
engine: V4Engine | None = None
det = mesh = None
current: Session | None = None
token = secrets.token_urlsafe(24)


def work(s: Session) -> None:
    global engine
    with compute:
        if s.closed.is_set():
            return
        try:
            if engine is None:
                engine = V4Engine()
            s.work(engine)
        except Exception:
            traceback.print_exc()
            s.error = "모델을 불러오거나 분석하지 못했어요. weights/v4 및 data/dinov2-base 파일을 확인하세요."


def dispose() -> None:
    global current
    if current is not None:
        current.closed.set()
        current.finish_event.set()
    current = None


def call(key: str, action: str, body: bytes):
    global current, det, mesh
    if action == "start":
        dispose()
        if det is None:
            det, mesh = create_models()
        current = Session(engine_hint=engine)
        current.key = key  # type: ignore[attr-defined]
        threading.Thread(target=work, args=(current,), daemon=True).start()
        return {
            "buckets": list(current.collector.buckets),
            "sprite_sign_mult": engine.sprite_sign_mult if engine else -1,
            "lighting_warn_threshold": current.collector.lighting_threshold,
            "artifact_id": current.artifact_id,
        }

    s = current
    if s is None or getattr(s, "key", None) != key:
        raise ValueError("세션이 종료됐어요. 처음부터 다시 시작해 주세요.")
    s.last = time.monotonic()

    if action == "clear":
        dispose()
        return {}
    if s.error:
        raise ValueError(s.error)
    if action in ("preview", "frame"):
        bgr = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("프레임을 읽지 못했어요.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # MediaPipe runs outside session guard lock (serialized by media_lock)
        with media_lock:
            return s.frame(det, mesh, rgb, action == "frame")
    if action == "finish":
        s.trigger_finish()
        return s.status()
    if action == "status":
        return s.status()
    if action == "photos":
        return {str(b): encode_preview(f.crop_rgb) for b, f in sorted(s.collector.frames.items())}
    if action == "feedback":
        payload = json.loads(body.decode("utf-8"))
        return s.submit_feedback(payload)
    if action == "save":
        return {"path": s.save()}
    raise ValueError("잘못된 요청입니다.")


class Handler(http.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, content: str = "application/json", status: int = 200) -> None:
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionError, OSError):
            pass

    def do_GET(self) -> None:
        if self.headers.get("Host") != self.server.host:
            return self.reply({}, status=403)
        if self.path == "/":
            page = (assets / "index.html").read_bytes().replace(b"__TOKEN__", token.encode())
            return self.reply(page.replace(b"/angles.webp", angle_sheet), "text/html")
        for file, mime in [
            ("app.js", "text/javascript"),
            ("angles.webp", "image/webp"),
            ("style.css", "text/css"),
            ("mark.svg", "image/svg+xml"),
        ]:
            if self.path == "/" + file:
                return self.reply((assets / file).read_bytes(), mime)
        self.reply({}, status=404)

    def do_POST(self) -> None:
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != "http://" + self.server.host
            or self.headers.get("X-App") != token
            or not self.headers.get("X-Tab")
        ):
            return self.reply({}, status=403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 <= n <= 4000000:
                raise ValueError("입력이 너무 커요.")
            body = self.rfile.read(n)
            action = self.path[1:]
            if action in ("preview", "frame"):
                result = call(self.headers["X-Tab"], action, body)
            else:
                with guard:
                    result = call(self.headers["X-Tab"], action, body)
            self.reply(result)
        except ValueError as e:
            self.reply({"error": str(e)}, status=400)
        except Exception:
            traceback.print_exc()
            self.reply({"error": "처리하지 못했어요. 실행 창에서 오류를 확인하세요."}, status=500)


def serve() -> None:
    cv2.setNumThreads(1)
    server = http.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.host = "127.0.0.1:" + str(server.server_port)  # type: ignore[attr-defined]
    url = "http://" + server.host  # type: ignore[attr-defined]
    print("SelfiePreference v4   " + url + "\n종료하려면 이 창을 닫으세요.", flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    server.timeout = 1
    try:
        while True:
            server.handle_request()
            with guard:
                if current and time.monotonic() - current.last > 600:
                    dispose()
    except KeyboardInterrupt:
        pass
    finally:
        with guard:
            dispose()
            if det is not None:
                det.close()
            if mesh is not None:
                mesh.close()
        server.server_close()


if __name__ == "__main__":
    serve()
