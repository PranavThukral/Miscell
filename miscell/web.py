"""Local browser demo. Binds to 127.0.0.1 only and keeps every upload in a private temp dir."""

import base64
import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .pipeline import audit, load_auditor
from .showcase import MAIN, PROFILES, ROOT, SAMPLES
from .view import preview
from .xlsx import MAX_BYTES

WEB = Path(__file__).with_name("web_assets")
WORKBOOKS = {
    "/" + path.relative_to(ROOT).as_posix(): path
    for path in (
        SAMPLES["/audit/one"],
        SAMPLES["/audit/repeated"],
        *(p.with_name("Miscell.xlsx") for pair in PROFILES.values() for p in pair if p),
    )
}
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    **{
        f"/fonts/{name}.woff2": (f"fonts/{name}.woff2", "font/woff2")
        for name in ("garamond", "sheet", "sheetb", "pen")
    },
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/learn.html": ("learn.html", "text/html; charset=utf-8"),
    "/learn.js": ("learn.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
MAX_UPLOAD = 20 * 1024 * 1024
MAX_UNPACKED = MAX_BYTES
HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src 'self'; font-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
    ),
}


class Refused(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def check_archive(path):
    """Reject non-zip uploads and obvious zip bombs before the parser sees them."""
    try:
        with ZipFile(path) as archive:
            if sum(i.file_size for i in archive.infolist()) > MAX_UNPACKED:
                raise Refused(413, "Workbook expands to more than 64 MiB")
    except BadZipFile:
        raise Refused(400, "Not an .xlsx workbook") from None


def run_audit(data, model, operator_model=None):
    with tempfile.TemporaryDirectory(prefix="miscell-web-") as tmp:
        # Constant names only. The browser's file name never reaches the file system.
        source = Path(tmp) / "upload.xlsx"
        source.write_bytes(data)
        check_archive(source)
        out = Path(tmp) / "out"
        try:
            result = audit(source, model, out, operator_model)
            notes = result["findings"] + result.get("operator", {}).get("findings", [])
            notes = sorted(notes, key=lambda f: f["score"], reverse=True)
            view = preview(source, dict.fromkeys((f["sheet"], f["address"]) for f in notes))
        except (
            OSError,
            ValueError,
            KeyError,
            ArithmeticError,
            SyntaxError,
            BadZipFile,
            IndexError,
            TypeError,
        ):
            raise Refused(422, "Could not audit this workbook") from None
        review = (out / "upload.review.xlsx").read_bytes()
    del result["source"]
    result["view"] = view
    result["review"] = base64.b64encode(review).decode("ascii")
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = "miscell"
    sys_version = ""
    timeout = 60

    def log_message(self, format, *args):
        pass  # Never log request details, file names or contents.

    def send(self, status, body, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for k, v in HEADERS.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, status, value):
        self.send(status, json.dumps(value).encode(), "application/json")

    def origins(self):
        port = self.server.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def local_host(self):
        # Blocks DNS rebinding: another site's name resolving to 127.0.0.1 sends its own Host.
        if self.headers.get("Host", "") in self.origins():
            return True
        self.send(403, b"Forbidden host", "text/plain; charset=utf-8")
        return False

    def do_GET(self):
        if not self.local_host():
            return
        if self.path in WORKBOOKS and WORKBOOKS[self.path].is_file():
            self.send(
                200,
                WORKBOOKS[self.path].read_bytes(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            return
        name, kind = STATIC.get(self.path, (None, None))
        if name is None:
            self.send(404, b"Not found", "text/plain; charset=utf-8")
            return
        body = (WEB / name).read_bytes()
        if name == "index.html" and not self.server.showcase:
            body = body.replace(b'id="profiles"', b'id="profiles" hidden')
        self.send(200, body, kind)

    do_HEAD = do_GET

    def do_POST(self):
        if not self.local_host():
            return
        try:
            if self.headers.get("Origin") not in {"http://" + o for o in self.origins()}:
                raise Refused(403, "Cross-site request refused")
            model, operator = self.server.model, self.server.operator_model
            profile = self.headers.get("X-Miscell-Profile")
            if profile is not None:
                if not self.server.showcase or profile not in PROFILES:
                    raise Refused(400, "Unavailable model choice")
                model, operator = PROFILES[profile]
            if self.path in SAMPLES:
                data = SAMPLES[self.path].read_bytes()
            elif self.path == "/audit":
                if self.headers.get("Content-Type") != "application/octet-stream":
                    raise Refused(415, "Send the workbook as application/octet-stream")
                data = self.read_body()
            else:
                raise Refused(404, "Not found")
            if not self.server.slots.acquire(blocking=False):
                raise Refused(503, "Busy with other audits. Try again shortly.")
            try:
                result = run_audit(data, model, operator)
            finally:
                self.server.slots.release()
        except Refused as e:
            self.close_connection = True
            self.send_json(e.status, dict(error=str(e)))
            return
        self.send_json(200, result)

    def read_body(self):
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise Refused(411, "Content-Length required") from None
        if size > MAX_UPLOAD:
            raise Refused(413, "Workbook is larger than 20 MB")
        if size <= 0:
            raise Refused(400, "Empty upload")
        data = self.rfile.read(size)
        if len(data) != size:
            raise Refused(400, "Incomplete upload")
        return data


def make_server(model=None, port=8765, operator_model=None):
    """Validate the models, then bind. Port 0 picks a free port (used by tests)."""
    showcase = model is None and operator_model is None
    model = model or MAIN
    load_auditor(model)
    if operator_model is not None:
        from .operators import load

        load(Path(operator_model))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.showcase = showcase
    server.model = Path(model)
    server.operator_model = None if operator_model is None else Path(operator_model)
    server.slots = threading.BoundedSemaphore(2)
    return server


def serve(model: Path | None = None, port: int = 8765, operator_model: Path | None = None):
    server = make_server(model, port, operator_model)
    print(f"Miscell demo on http://127.0.0.1:{server.server_address[1]}/  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
