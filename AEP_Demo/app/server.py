"""Local web server for the AEP demo. Run:  python server.py   (opens the browser)."""
import json
import os
import socket
import sys
import tempfile
import threading
import traceback
import webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "aep_demo_mpl"))
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
sys.path.insert(0, HERE)

print("Loading MNE-Python (first start from a USB stick can take a minute)...", flush=True)
import eegapp  # noqa: E402

S = eegapp.SESSION
DATA_DIRS = [os.path.join(HERE, "..", "..", "EEG_Datasets"),
             os.path.join(HERE, "..", "EEG_Datasets"),
             os.path.join(HERE, "data")]
STATIC = os.path.join(HERE, "static")
TYPES = {".html": "text/html; charset=utf-8", ".js": "application/javascript", ".css": "text/css"}


def _need(attr, msg):
    if getattr(S, attr) is None:
        raise RuntimeError(msg)


def api(path, body):
    if path == "datasets":
        return {"files": S.list_datasets(DATA_DIRS)}
    if path == "load":
        return S.load(body["file"])
    _need("raw", "Load a dataset first.")
    if path == "window":
        return S.window(float(body["t0"]), float(body["dur"]), bool(body.get("demean", True)))
    if path == "suggest_bads":
        return S.suggest_bads(float(body.get("hp", 0.5) or 0.5), float(body.get("lp", 30) or 30))
    if path == "clean":
        return S.run_clean(body)
    if path == "ica_apply":
        return S.apply_ica(body.get("exclude", []))
    if path == "epoch":
        return S.make_epochs(body)
    _need("epochs", "Run the epoching step first.")
    if path == "epoch_window":
        return S.epoch_window(int(body["start"]), int(body["n"]))
    if path == "automark":
        return S.auto_mark(float(body["thresh"]))
    if path == "erp":
        return S.erp(body)
    if path == "stats":
        return S.run_stats(body)
    if path == "cluster":
        _need("stats", "Run the statistics first.")
        return S.cluster_detail(int(body["id"]))
    raise RuntimeError(f"Unknown endpoint {path}")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, data, ctype="application/json"):
        if not isinstance(data, (bytes, bytearray)):
            data = json.dumps(data, allow_nan=False, default=float).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            p = "/index.html"
        f = os.path.normpath(os.path.join(STATIC, p.lstrip("/")))
        if not f.startswith(STATIC) or not os.path.isfile(f):
            return self._send(404, b"not found", "text/plain")
        with open(f, "rb") as fh:
            self._send(200, fh.read(), TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))

    def do_POST(self):
        if not self.path.startswith("/api/"):
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            with S.lock:
                out = api(self.path[5:], body)
            self._send(200, out)
        except Exception as e:
            traceback.print_exc()
            self._send(400, {"error": f"{type(e).__name__}: {e}"})


def free_port(start=8765):
    for p in range(start, start + 50):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("No free port")


if __name__ == "__main__":
    port = free_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    url = f"http://127.0.0.1:{port}/"
    print(f"AEP demo running at {url}\nClose this window to stop the app.", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
