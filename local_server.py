"""Keep the loopback listener open while refreshing Frameletter's application code."""

import importlib
import logging
import msvcrt
import sys
import threading
import webbrowser
from pathlib import Path

from werkzeug.serving import make_server
from werkzeug.wrappers import Response


HOST = "127.0.0.1"
PORT = 51535
URL = f"http://{HOST}:{PORT}"
ROOT = Path(__file__).resolve().parent
MODULES = ("app", "engine", "chinese", "grouping", "cleanup", "gemini_retry", "codex_review",
           "performance", "pipeline", "english_gaps", "review_profiles", "agy_review", "subtitle_region",
           "smart_review", "english_punctuation", "ocr_readers", "ocr_batch", "burmese")


def revision():
    return tuple((ROOT / f"{name}.py").stat().st_mtime_ns for name in MODULES)


def load_update():
    # Use fresh modules so requests already serving a file keep their old globals.
    original = {name: sys.modules.pop(name, None) for name in MODULES}
    try:
        importlib.invalidate_caches()
        updated = importlib.import_module("app")
        updated.initialize()
        return updated
    except Exception:
        for name, module in original.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        raise


class Workspace:
    def __init__(self, studio):
        self.studio = studio
        self.loaded = revision()
        self.gate = threading.Lock()

    def __call__(self, environ, start_response):
        method, path = environ["REQUEST_METHOD"], environ["PATH_INFO"]
        refresh = method == "GET" and path == "/"
        starting = method == "POST" and path.endswith(("/start", "/review", "/performance"))
        if not (refresh or starting):
            return self.studio.app(environ, start_response)

        # Serialize refresh with job creation. An active worker owns its modules
        # until it finishes or saves a pause checkpoint. Never restart it.
        with self.gate:
            if self.studio.current is None and not self.studio.picker.locked():
                try:
                    latest = revision()
                    if latest != self.loaded:
                        self.studio = load_update()
                        self.loaded = latest
                except Exception:
                    logging.exception("Frameletter could not load the update")
                    message = "Frameletter couldn't load the update. Refresh to try again."
                    response = Response(message, status=503) if refresh else Response(
                        '{"error":"Refresh Frameletter to retry the update."}',
                        status=503, mimetype="application/json",
                    )
                    response.headers["Cache-Control"] = "no-store"
                    return response(environ, start_response)
            return self.studio.app(environ, start_response)


def serve(studio):
    studio.DATA.mkdir(parents=True, exist_ok=True)
    show = "--no-browser" not in sys.argv
    with (studio.DATA / "instance.lock").open("a+b") as instance:
        try:
            msvcrt.locking(instance.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            if show:
                webbrowser.open(URL)
            return
        with make_server(HOST, PORT, Workspace(studio), threaded=True) as server:
            studio.initialize()
            studio.first_calibration()
            (studio.DATA / "address").write_text(URL)
            print(f"Frameletter is running at {URL}. Keep this window open.", flush=True)
            if show:
                webbrowser.open(URL)
            server.serve_forever()
