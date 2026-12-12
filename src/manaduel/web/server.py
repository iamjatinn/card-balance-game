"""A tiny local web server (standard library only) that serves the game page and a JSON API.

    python -m manaduel.cli serve            # then open http://127.0.0.1:8000

It listens on 127.0.0.1 only, so nobody else on your network can reach it.
"""

import json
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from manaduel.web import game

STATIC = Path(__file__).resolve().parent / "static"
MAX_BODY = 20_000


class Handler(BaseHTTPRequestHandler):
    server_version = "ManaDuel"

    def log_message(self, fmt, *args):            # keep the terminal quiet
        pass

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, data) -> None:
        self._send(status, json.dumps(data).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/modes":
            self._json(200, dict(modes=game.all_modes(), lab_bots=list(game.LAB_BOTS), lab_stats=list(game.LAB_STATS)))
        else:
            self._json(404, dict(error="not found"))

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY:
                return self._json(413, dict(error="request too large"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if path == "/api/new":
                out = game.new_game(body.get("mode", "classic"), body.get("opponent", "greedy"),
                                    body.get("seat", "first"), body.get("deck"), body.get("seed"))
            elif path == "/api/act":
                out = game.play_action(str(body.get("id", "")), body.get("action"))
            elif path == "/api/hint":
                out = game.hint(str(body.get("id", "")))
            elif path == "/api/effects":
                out = game.lab_effects(body.get("mode", "classic"), body.get("bot", "greedy"),
                                       body.get("n", 3000), body.get("override"))
            else:
                return self._json(404, dict(error="not found"))
            self._json(200, out)
        except (ValueError, KeyError) as error:          # a bad request, explained to the player
            self._json(400, dict(error=str(error).strip("'\"")))
        except Exception as error:                       # a bug: say so, and keep the server alive
            traceback.print_exc()
            self._json(500, dict(error=f"internal error: {error}"))


def make_server(port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(port: int = 8000, open_browser: bool = True) -> None:
    server = make_server(port)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"ManaDuel is running at {url}   (press Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
