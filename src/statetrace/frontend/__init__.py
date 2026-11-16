"""Local server for the attribution-graph frontend (vendored).

``assets/`` is the attribution-graphs frontend snapshot (MIT, (c) 2025 Anthropic, see ``assets/LICENSE``) as shipped
in circuit-tracer; this server is adapted from ``circuit_tracer/frontend/local_server.py``
(MIT, (c) 2024 Michael Hanna and Mateusz Piotrowski, see ``LICENSE-circuit-tracer``).

Serves ``/data/graph-metadata.json`` and ``/graph_data/<slug>.json`` from ``data_dir`` (the directory written by
``statetrace.graph.create_graph_files``) and the static frontend from ``assets/``.
"""

from __future__ import annotations

import functools
import gzip
import http.server
import json
import logging
import os
import socketserver
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_FRONTEND_DIR = Path(__file__).resolve().parent / "assets"


class _ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


class _Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, frontend_dir, data_dir, features_dir, **kwargs):
        self.data_dir = str(data_dir)
        self.features_dir = None if features_dir is None else str(features_dir)
        super().__init__(*args, directory=str(frontend_dir), **kwargs)

    def log_message(self, format, *args):  # noqa: A002
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_file(self, local_path: str, content_type: str, allow_gzip: bool):
        with open(local_path, "rb") as f:
            content = f.read()
        self.send_response(200)
        if allow_gzip and len(content) > 1024**2:
            content = gzip.compress(content, compresslevel=3)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _safe_join(self, root: str, rel: str) -> str | None:
        path = os.path.realpath(os.path.join(root, rel))
        return path if path.startswith(os.path.realpath(root) + os.sep) and os.path.isfile(path) else None

    def do_GET(self):  # noqa: N802
        try:
            path = self.path.split("?")[0]
            if self.features_dir is not None and path.startswith("/features/"):
                local = self._safe_join(self.features_dir, path[len("/features/"):])
                if local is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self._send_file(local, "application/octet-stream", allow_gzip=False)
                return
            for prefix in ("/data/", "/graph_data/"):
                if path.startswith(prefix):
                    local = self._safe_join(self.data_dir, path[len(prefix):])
                    if local is None:
                        self.send_response(404)
                        self.end_headers()
                        return
                    self._send_file(local, "application/json", allow_gzip=True)
                    return
            super().do_GET()
        except Exception as e:  # pragma: no cover - server robustness
            logger.exception("GET failed: %s", e)
            self.send_response(500)
            self.end_headers()

    def do_POST(self):  # noqa: N802  (the frontend's "save" button stores qParams back into the graph json)
        if not self.path.startswith("/save_graph/"):
            self.send_response(404)
            self.end_headers()
            return
        try:
            slug = self.path.split("?")[0].strip("/").split("/")[-1]
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            save_path = self._safe_join(self.data_dir, f"{slug}.json")
            if save_path is None:
                raise FileNotFoundError(slug)
            with open(save_path) as f:
                graph = json.load(f)
            graph["qParams"] = data["qParams"]
            with open(save_path, "w") as f:
                json.dump(graph, f, indent=2)
            self.send_response(200)
            self.end_headers()
        except Exception as e:  # pragma: no cover
            logger.exception("save failed: %s", e)
            self.send_response(500)
            self.end_headers()


class Server:
    def __init__(self, httpd, thread):
        self.httpd, self.thread = httpd, thread

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def serve(data_dir, frontend_dir=None, features_dir=None, port: int = 8032, host: str = "127.0.0.1") -> Server:
    """Serve graphs in ``data_dir`` on ``http://host:port/index.html`` in a background thread.

    Binds to localhost by default: view it from a laptop through an SSH tunnel (see README / report), never expose it.
    """
    frontend_dir = Path(frontend_dir) if frontend_dir else DEFAULT_FRONTEND_DIR
    if not frontend_dir.is_dir():
        raise ValueError(f"frontend dir {frontend_dir} does not exist")
    handler = functools.partial(_Handler, frontend_dir=frontend_dir, data_dir=data_dir, features_dir=features_dir)
    httpd = _ReusableTCPServer((host, port), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    logger.info("Serving %s at http://%s:%d/index.html", data_dir, host, port)
    return Server(httpd, thread)
