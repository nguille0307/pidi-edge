"""Serve this folder and save the frames POSTed by demo.html?export=1&post=1 to ./frames.

Run it, open http://localhost:8766/demo.html?export=1&lang=en&fps=8&post=1 in a browser, wait
for the tab title "done N", then: python make_demo_gif.py frames demo.gif 8
"""
import http.server
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAMES = HERE / "frames"


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE), **kwargs)

    def do_POST(self):
        name = self.path.rsplit("/", 1)[-1]
        if not (self.path.startswith("/frame/") and name.isdigit()):
            self.send_error(400)
            return
        data = self.rfile.read(int(self.headers["Content-Length"]))
        (FRAMES / f"{name}.png").write_bytes(data)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    FRAMES.mkdir(exist_ok=True)
    http.server.ThreadingHTTPServer(("127.0.0.1", 8766), Handler).serve_forever()
