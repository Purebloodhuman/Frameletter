import contextlib
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import win32crypt
from flask import Flask, Response, jsonify, render_template, request, send_file
from werkzeug.exceptions import HTTPException
from PIL import Image

import engine as e
import burmese
import english_gaps
from english_punctuation import Punctuation
import subtitle_region
import codex_review
import agy_review
import review_profiles as profiles
import chinese
import performance
import ocr_readers as readers
import pipeline
import smart_review as smart
from cleanup import comparison_key, consolidate, english_fixes, ocr_noise_ids
from gemini_retry import DELAYS, PauseGemini, next_retry
from grouping import CaptionGroup

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["MAX_CONTENT_LENGTH"] = 65536
DATA = e.ROOT / ".runtime/workspace"
lock = threading.RLock()
cancel = threading.Event()
picker = threading.Lock()
detection_lock = threading.Lock()
pending_open = None
current = None
retry_status = {}
request_lock = threading.Lock()
test_status = {"state": "idle"}
DEFAULT_MODEL = "gemini-3.5-flash-lite"
CLI = {"codex": codex_review, "agy": agy_review}
CLI_NAMES = {"codex": "Codex", "agy": "AGY"}
DEFAULT_CODEX_MODEL = profiles.defaults("codex")["model"]
DEFAULT_BATCH_SIZE = 10
DEFAULT_CODEX_BATCH = profiles.DEFAULTS["batch_size"]
MAX_BATCH_SIZE = 30


class Notice(Exception):
    pass


@contextlib.contextmanager
def db():
    conn = sqlite3.connect(DATA / "library.db", timeout=20)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize():
    DATA.mkdir(parents=True, exist_ok=True)
    with db() as c:
        c.executescript(
            """
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,path TEXT,name TEXT,duration INTEGER,
          width INTEGER,height INTEGER,size INTEGER,mtime INTEGER,state TEXT DEFAULT 'ready',
          lang TEXT DEFAULT 'eng',region TEXT DEFAULT '[0.03,0.70,0.94,0.28]',mode TEXT DEFAULT 'local',
          pos INTEGER DEFAULT 0,pending TEXT DEFAULT 'null',notice TEXT DEFAULT '',
          calls INTEGER DEFAULT 0,budget INTEGER DEFAULT 100,model TEXT);
        CREATE TABLE IF NOT EXISTS cues(id INTEGER PRIMARY KEY,job TEXT,start INTEGER,end INTEGER,
          text TEXT,original TEXT,score INTEGER);
        CREATE INDEX IF NOT EXISTS cue_time ON cues(job,start);
        CREATE TABLE IF NOT EXISTS cue_deletions(
          id INTEGER PRIMARY KEY AUTOINCREMENT,job TEXT UNIQUE,amount INTEGER,snapshot TEXT);
        CREATE TABLE IF NOT EXISTS ocr_cleanup(
          job TEXT PRIMARY KEY,amount INTEGER,snapshot TEXT);
        CREATE TABLE IF NOT EXISTS smart_cache(job TEXT PRIMARY KEY, analysis TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY,secret BLOB,model TEXT);
        CREATE TABLE IF NOT EXISTS calibration(id INTEGER PRIMARY KEY, scores TEXT NOT NULL);
        UPDATE jobs SET state='paused' WHERE state='running';
        """
        )
        if not any(r["name"] == "review" for r in c.execute("PRAGMA table_info(jobs)")):
            c.execute("ALTER TABLE jobs ADD COLUMN review TEXT")
        if not any(r["name"] == "retries" for r in c.execute("PRAGMA table_info(jobs)")):
            c.execute("ALTER TABLE jobs ADD COLUMN retries INTEGER NOT NULL DEFAULT 0")
        if not any(r["name"] == "fingerprint" for r in c.execute("PRAGMA table_info(jobs)")):
            c.execute("ALTER TABLE jobs ADD COLUMN fingerprint TEXT")
        if not any(r["name"] == "ocr_end" for r in c.execute("PRAGMA table_info(jobs)")):
            c.execute("ALTER TABLE jobs ADD COLUMN ocr_end INTEGER")
        if not any(r["name"] == "ocr_start" for r in c.execute("PRAGMA table_info(jobs)")):
            c.execute("ALTER TABLE jobs ADD COLUMN ocr_start INTEGER NOT NULL DEFAULT 0")
        if not any(r["name"] == "fps" for r in c.execute("PRAGMA table_info(jobs)")):
            # All extractions made before the setting existed sampled at 8 FPS.
            c.execute(f"ALTER TABLE jobs ADD COLUMN fps INTEGER NOT NULL DEFAULT {e.DEFAULT_FPS}")
            c.execute("UPDATE jobs SET fps=8 WHERE state!='ready'")
        if not any(r["name"] == "reviewed" for r in c.execute("PRAGMA table_info(cues)")):
            c.execute("ALTER TABLE cues ADD COLUMN reviewed INTEGER NOT NULL DEFAULT 0")
        if not any(r["name"] == "draft" for r in c.execute("PRAGMA table_info(cues)")):
            c.execute("ALTER TABLE cues ADD COLUMN draft TEXT")
        if not any(r["name"] == "proposal" for r in c.execute("PRAGMA table_info(cues)")):
            c.execute("ALTER TABLE cues ADD COLUMN proposal INTEGER")
        c.execute("CREATE INDEX IF NOT EXISTS cue_proposals ON cues(job,proposal) WHERE proposal IS NOT NULL")
        if not any(r["name"] == "batch_size" for r in c.execute("PRAGMA table_info(settings)")):
            c.execute(f"ALTER TABLE settings ADD COLUMN batch_size INTEGER NOT NULL DEFAULT {DEFAULT_BATCH_SIZE}")
        if not any(r["name"] == "codex_batch_size" for r in c.execute("PRAGMA table_info(settings)")):
            c.execute("ALTER TABLE settings ADD COLUMN codex_batch_size INTEGER NOT NULL DEFAULT 20")
            c.execute("UPDATE settings SET codex_batch_size=batch_size WHERE batch_size!=?", (DEFAULT_BATCH_SIZE,))
        if not any(r["name"] == "codex_parallel" for r in c.execute("PRAGMA table_info(settings)")):
            c.execute("ALTER TABLE settings ADD COLUMN codex_parallel INTEGER NOT NULL DEFAULT 2")
        if not any(r["name"] == "fps" for r in c.execute("PRAGMA table_info(settings)")):
            c.execute(f"ALTER TABLE settings ADD COLUMN fps INTEGER NOT NULL DEFAULT {e.DEFAULT_FPS}")
        if not any(r["name"] == "review_provider" for r in c.execute("PRAGMA table_info(settings)")):
            c.execute("ALTER TABLE settings ADD COLUMN review_provider TEXT NOT NULL DEFAULT 'gemini'")
            c.execute("ALTER TABLE settings ADD COLUMN codex_model TEXT NOT NULL DEFAULT 'gpt-6.1-sol'")
        if not any(r["name"] == "device" for r in c.execute("PRAGMA table_info(settings)")):
            c.execute("ALTER TABLE settings ADD COLUMN device TEXT NOT NULL DEFAULT 'auto'")
            c.execute("ALTER TABLE settings ADD COLUMN workers INTEGER NOT NULL DEFAULT 0")
            c.execute("ALTER TABLE settings ADD COLUMN detect_changes INTEGER NOT NULL DEFAULT 1")
        if not any(r["name"] == "ocr_batch_size" for r in c.execute("PRAGMA table_info(settings)")):
            c.execute(f"ALTER TABLE settings ADD COLUMN ocr_batch_size INTEGER NOT NULL DEFAULT {e.MAX_OCR_BATCH}")
        if not any(r["name"] == "review_tuning" for r in c.execute("PRAGMA table_info(settings)")):
            c.execute("ALTER TABLE settings ADD COLUMN review_tuning TEXT NOT NULL DEFAULT '{}'")
            # Upgrade only the old preset. Keep custom choices and the selected provider.
            c.execute("""UPDATE settings SET codex_model=?,codex_batch_size=?,codex_parallel=4
                         WHERE codex_model='gpt-6.1-sol' AND codex_batch_size=20 AND codex_parallel=2""",
                      (DEFAULT_CODEX_MODEL, DEFAULT_CODEX_BATCH))
        filter_saved_suggestions(c)


def filter_saved_suggestions(c):
    """Clean pending Chinese drafts without deciding merges or touching live subtitles."""
    rows = c.execute(
        """SELECT a.id, j.lang, a.text, a.draft FROM cues a JOIN jobs j ON a.job=j.id
           WHERE j.lang IN ('chi_sim','chi_tra') AND a.proposal=a.id
             AND a.text!='' AND a.draft!=''
             AND NOT EXISTS (SELECT 1 FROM cues b WHERE b.job=a.job
                             AND b.proposal=a.proposal AND b.id!=a.id)"""
    ).fetchall()
    for row in rows:
        draft = chinese.review_draft(row["lang"], row["text"], row["draft"])
        if draft != row["draft"]:
            c.execute("UPDATE cues SET draft=?,proposal=? WHERE id=? AND proposal=id AND draft=?",
                      (draft, row["id"] if draft is not None else None, row["id"], row["draft"]))


@app.before_request
def local_only():
    if request.host.split(":")[0] != "127.0.0.1":
        raise Notice("Open the app from its local launcher.")
    if request.method != "GET" and (
        request.headers.get("X-Frameletter") != "1"
        or request.headers.get("Origin", request.host_url.rstrip("/"))
        != request.host_url.rstrip("/")
    ):
        raise Notice("Reopen this workspace to continue.")


@app.after_request
def secure(resp):
    resp.headers.update(
        {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'",
        }
    )
    return resp


@app.errorhandler(Exception)
def failed(exc):
    if isinstance(exc, Notice):
        return jsonify(error=str(exc)), 400
    if isinstance(exc, HTTPException):
        return jsonify(error="This request could not be completed."), exc.code
    return (
        jsonify(error="The operation could not finish. Check the file and try again."),
        500,
    )


def job(c, ident):
    row = c.execute("SELECT * FROM jobs WHERE id=?", (ident,)).fetchone()
    if not row:
        raise Notice("This video is unavailable.")
    return dict(row)


def local_reader(j):
    if j["mode"] != "local" or j["review"]:
        return None
    if j["state"] == "ready" and j["model"] != "tesseract":
        return READER_NAMES[readers.default_model(j["lang"])]
    if j["model"] in READER_NAMES:
        return READER_NAMES[j["model"]]
    if j["lang"] in ("chi_sim", "chi_tra", "mya"):
        return "Tesseract"
    return None  # Older English entries did not record which reader was used.


READER_NAMES = {spec.model: spec.label for spec in readers.READERS.values()}


def public(j):
    review = json.loads(j["review"]) if j["review"] else None
    if review:
        if review.get("gap_answers"):
            review["buffered_gaps"] = len(review["gap_answers"])
        for field in ("gap_ranges", "smart_ids", "gap_answers", "smart_source", "selective"):
            review.pop(field, None)
    with request_lock:
        retry = min(retry_status.get(j["id"], {}).values(), key=lambda r: r["until"], default=None)
    return {
        **{
            k: j[k]
            for k in (
                "id",
                "name",
                "duration",
                "ocr_start",
                "ocr_end",
                "width",
                "height",
                "lang",
                "state",
                "mode",
                "pos",
                "notice",
                "calls",
                "retries",
                "budget",
            )
        },
        "region": json.loads(j["region"]),
        "fps": j["fps"] if j["state"] != "ready" else None,
        "local_reader": local_reader(j),
        "review": review,
        "retry": retry if j["state"] == "running" else None,
    }


def settings():
    with db() as c:
        row = c.execute("SELECT secret,model,batch_size FROM settings WHERE id=1").fetchone()
    key = (
        win32crypt.CryptUnprotectData(row["secret"], None, None, None, 0)[1].decode()
        if row and row["secret"]
        else os.getenv("GEMINI_API_KEY", "")
    )
    return (key, row["model"], row["batch_size"]) if row else (key, DEFAULT_MODEL, DEFAULT_BATCH_SIZE)


def review_options(c):
    row = c.execute("""SELECT review_provider,codex_model,batch_size,codex_batch_size,codex_parallel,
                              review_tuning FROM settings WHERE id=1""").fetchone()
    result = dict(row) if row else dict(review_provider="agy", batch_size=DEFAULT_BATCH_SIZE)
    extra = json.loads(result.pop("review_tuning", "{}"))
    for name, default in smart.DEFAULTS.items():
        result[name] = extra.get(name, default)
    for provider in CLI:
        for field, default in profiles.defaults(provider).items():
            name = f"{provider}_{field}"
            result.setdefault(name, extra.get(name, default))
    return result


@app.post("/api/<any(codex,agy):provider>/check")
def check_cli(provider):
    try:
        CLI[provider].check_login()
    except codex_review.CodexError as exc:
        raise Notice(str(exc)) from None
    except Exception:
        raise Notice("Could not verify the CLI. Check the installation and sign-in.") from None
    return jsonify(connected=True)


@app.get("/")
def home():
    return render_template("index.html", max_batch_size=MAX_BATCH_SIZE, default_batch_size=DEFAULT_BATCH_SIZE,
                           cli_models=profiles.MODELS, cli_defaults={k: profiles.defaults(k) for k in CLI},
                           cli_efforts={k: {m: profiles.efforts(k, m) for m in models}
                                        for k, models in profiles.MODELS.items()},
                           cli_max_batch=profiles.MAX_BATCH, smart_defaults=smart.DEFAULTS,
                           max_workers=performance.MAX_WORKERS, max_ocr_batch=e.MAX_OCR_BATCH,
                           english_reader=READER_NAMES[readers.default_model("eng")],
                           english_v4=READER_NAMES[e.ENGLISH_V4] if "english_v4" in available_profiles() else None,
                           chinese_reader=READER_NAMES[readers.default_model("chi_sim")],
                           burmese_reader=READER_NAMES[readers.default_model("mya")],
                           burvision=READER_NAMES[burmese.BURVISION] if burmese.available(burmese.BURVISION) else None)


def ocr_limit(value):
    if type(value) is not int or not 1 <= value <= e.MAX_OCR_BATCH:
        raise Notice(f"Choose an OCR batch size from 1 to {e.MAX_OCR_BATCH}.")
    return value


@app.route("/api/settings", methods=["GET", "POST"])
def config():
    if request.method == "POST":
        data = request.get_json()
        with db() as c:
            old = c.execute("SELECT secret,batch_size,fps,model,device,workers,detect_changes,ocr_batch_size FROM settings WHERE id=1").fetchone()
            batch = ocr_limit(data.get("ocr_batch_size", old["ocr_batch_size"] if old else e.MAX_OCR_BATCH))
            model = data.get("model", old["model"] if old else DEFAULT_MODEL)
            if not isinstance(model, str) or not re.fullmatch(r"gemini-[a-zA-Z0-9.\-]{1,80}", model):
                raise Notice("Enter a Gemini model ID.")
            options = review_options(c)
            provider = data.get("review_provider", options["review_provider"])
            if provider not in ("gemini", *CLI):
                raise Notice("Choose a listed subtitle reviewer.")
            extra = {}
            for field in smart.DEFAULTS:
                extra[field] = data.get(field, options[field])
                if type(extra[field]) is not bool:
                    raise Notice("Choose on or off for each Smart review setting.")
            for name in CLI:
                try:
                    profile = profiles.options(name, {**options, **data})
                except ValueError as exc:
                    raise Notice(f"{CLI_NAMES[name]} · {exc}") from None
                extra.update({f"{name}_{k}": v for k, v in profile.items()})
            codex_model = extra.pop("codex_model")
            codex_size = extra.pop("codex_batch_size")
            parallel = extra.pop("codex_parallel")
            fps = data.get("fps", old["fps"] if old else e.DEFAULT_FPS)
            if type(fps) is not int or fps not in e.SUPPORTED_FPS:
                raise Notice("Choose 4 or 8 FPS for extraction.")
            device = data.get("device", old["device"] if old else "auto")
            workers = data.get("workers", old["workers"] if old else 0)
            detect = data.get("detect_changes", bool(old["detect_changes"]) if old else True)
            if device not in ("auto", "cpu", "gpu"):
                raise Notice("Choose Auto, CPU or GPU.")
            if type(workers) is not int or not 0 <= workers <= performance.MAX_WORKERS:
                raise Notice("Choose Auto or a listed worker count.")
            if type(detect) is not bool:
                raise Notice("Choose whether to detect subtitle changes.")
            size = data.get("batch_size", options["batch_size"])
            if type(size) is not int or not 1 <= size <= MAX_BATCH_SIZE:
                raise Notice(f"Choose a whole number from 1 to {MAX_BATCH_SIZE} images per request.")
            key = data.get("key", "").strip()
            encrypted = (
                win32crypt.CryptProtectData(key.encode(), None, None, None, None, 0)
                if key
                else (old[0] if old else None)
            )
            c.execute(
                """REPLACE INTO settings(id,secret,model,batch_size,review_provider,codex_model,
                   fps,device,workers,detect_changes,ocr_batch_size,codex_batch_size,codex_parallel,review_tuning)
                   VALUES(1,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (None if data.get("forget") else encrypted, model, size, provider, codex_model,
                 fps, device, workers, detect, batch, codex_size, parallel, json.dumps(extra)),
            )
    # The provider picker needs availability only. Leave the Gemini key encrypted
    # until the user actually requests Gemini.
    with db() as c:
        row = c.execute("SELECT secret IS NOT NULL AS saved,model,fps FROM settings WHERE id=1").fetchone()
        return jsonify(configured=bool((row and row["saved"]) or os.getenv("GEMINI_API_KEY")),
                       fps=row["fps"] if row else e.DEFAULT_FPS,
                       model=row["model"] if row else DEFAULT_MODEL, **review_options(c), **processing(c))


def processing(c):
    row = c.execute("SELECT device,workers,detect_changes,ocr_batch_size FROM settings WHERE id=1").fetchone()
    if row:
        return dict(row, detect_changes=bool(row["detect_changes"]))
    return dict(device="auto", workers=0, detect_changes=True, ocr_batch_size=e.MAX_OCR_BATCH)


def calibration(c, profile, batch=None):
    if batch is None:
        batch = processing(c)["ocr_batch_size"]
    key = performance.calibration_id(profile, batch)
    row = c.execute("SELECT scores FROM calibration WHERE id=?", (key,)).fetchone()
    return json.loads(row[0]) if row else {}


def calibrate(profiles, batch):
    global current
    failed = []

    def progress(device, workers):
        with lock:
            test_status.update(device=device, workers=workers)

    try:
        for profile in profiles:
            with lock:
                test_status.update(profile=profile, device=None, workers=0)
            try:
                scores = performance.benchmark(profile, progress, batch)
                with db() as c:
                    c.execute("REPLACE INTO calibration VALUES(?,?)",
                              (performance.calibration_id(profile, batch), json.dumps(scores)))
            except Exception:
                # Preserve earlier scores and continue with the other reader.
                failed.append(profile)
    finally:
        with lock:
            test_status.clear()
            test_status.update(state="failed" if failed else "idle", failed=failed, test_batch=batch)
            current = None


def start_calibration(profiles, batch):
    global current
    with lock:
        if current:
            raise Notice("Finish or pause the active task before running a performance test.")
        current = "calibration"
        test_status.clear()
        test_status.update(state="running", profile=profiles[0], test_batch=batch)
        threading.Thread(target=calibrate, args=(profiles, batch), daemon=True).start()


def available_profiles():
    return [name for name in performance.PROFILES
            if name != "english_v4" or readers.resolve("eng", e.ENGLISH_V4).available()]


def first_calibration():
    with db() as c:
        batch = processing(c)["ocr_batch_size"]
        missing = [profile for profile in available_profiles() if not calibration(c, profile, batch)]
    if missing:
        start_calibration(missing, batch)


@app.route("/api/performance", methods=["GET", "POST"])
def performance_test():
    profiles = available_profiles()
    with db() as c:
        batch = processing(c)["ocr_batch_size"]
    if request.method == "POST":
        data = request.get_json()
        if not isinstance(data, dict) or data.get("profile", "all") not in ("all", *profiles):
            raise Notice("Choose an available OCR model or all models.")
        profile = data.get("profile", "all")
        batch = ocr_limit(data.get("ocr_batch_size", batch))
        start_calibration(profiles if profile == "all" else [profile], batch)
    elif "ocr_batch_size" in request.args:
        batch = ocr_limit(request.args.get("ocr_batch_size", type=int))
    with lock, db() as c:
        scores = {name: calibration(c, name, batch) for name in profiles}
        recommended = {}
        for name, trials in scores.items():
            if trials:
                adapter, count = performance.choose("auto", 0, trials)
                recommended[name] = dict(device="gpu" if adapter is not None else "cpu", workers=count)
        return jsonify(**test_status, busy=bool(current), scores=scores, recommended=recommended,
                       ocr_batch_size=batch)


@app.get("/api/jobs")
def library():
    with db() as c:
        return jsonify(
            [
                dict(public(r), suggestions=r["suggestions"])
                for r in c.execute("""SELECT jobs.*, (SELECT count(DISTINCT proposal) FROM cues
                    WHERE job=jobs.id AND proposal IS NOT NULL) AS suggestions
                    FROM jobs ORDER BY rowid DESC""")
            ]
        )


def file_version(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino, stat.st_ctime_ns


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_video(path):
    version = file_version(path)
    duration, width, height = e.probe(path)
    digest = fingerprint(path)
    if file_version(path) != version:
        raise Notice("The video changed while opening. Select it again.")
    return dict(path=str(path), name=path.name, duration=duration, width=width, height=height,
                size=version[0], mtime=version[1], fingerprint=digest, version=version)


def new_job(c, video, previous=None):
    ident = uuid.uuid4().hex
    c.execute(
        """INSERT INTO jobs(id,path,name,duration,width,height,size,mtime,fingerprint)
           VALUES(:id,:path,:name,:duration,:width,:height,:size,:mtime,:fingerprint)""",
        dict(video, id=ident),
    )
    if previous:
        c.execute("UPDATE jobs SET lang=?,region=?,mode=?,budget=?,model=?,ocr_start=?,ocr_end=? WHERE id=?",
                  (previous["lang"], previous["region"], previous["mode"], previous["budget"],
                   None if previous["review"] else previous["model"], previous["ocr_start"], previous["ocr_end"], ident))
    return ident


def import_video(path):
    video = inspect_video(path)
    with db() as c:
        return new_job(c, video)


def saved_runs(video):
    with db() as c:
        rows = c.execute(
            """SELECT jobs.*, (SELECT count(*) FROM cues WHERE job=jobs.id AND text!='') AS lines
               FROM jobs WHERE size=:size AND duration=:duration AND width=:width AND height=:height
               AND (fingerprint=:fingerprint OR fingerprint IS NULL)
               AND (state IN ('complete','paused') OR
                    (state='ready' AND EXISTS(SELECT 1 FROM cues WHERE job=jobs.id)))
               ORDER BY state='complete' DESC, rowid DESC""", video
        ).fetchall()
    # Older libraries only recorded file metadata. Check accessible originals once
    # per path, even if several OCR runs and reviews refer to the same file.
    known = {Path(video["path"]): video["fingerprint"]}
    matches = []
    for row in rows:
        digest = row["fingerprint"]
        if digest is None:
            path = Path(row["path"])
            try:
                before = file_version(path)
                if before[:2] != (row["size"], row["mtime"]):
                    continue
                if path not in known:
                    digest = fingerprint(path)
                    if file_version(path) != before:
                        continue
                    known[path] = digest
                digest = known[path]
            except FileNotFoundError:
                if row["mtime"] != video["mtime"]:
                    continue
            except OSError:
                continue
        if digest is not None and digest != video["fingerprint"]:
            continue
        info = public(row)
        matches.append(dict(id=row["id"], name=row["name"], lang=row["lang"], mode=row["mode"],
                            reader=info["local_reader"], review=bool(row["review"]), state=row["state"],
                            provider=(info["review"] or {}).get("provider", "gemini"),
                            lines=row["lines"], fps=info["fps"], ocr_start=row["ocr_start"],
                            ocr_end=row["ocr_end"], verified=digest is not None))
    return sorted(matches, key=lambda m: not m["verified"])


def open_video(path):
    global pending_open
    video = inspect_video(path)
    matches = saved_runs(video)
    if not matches:
        with db() as c:
            return jsonify(id=new_job(c, video))
    # Only the native picker can provide a file path. A second selection
    # invalidates the old dialog, including one left open in another tab.
    selection = uuid.uuid4().hex
    pending_open = selection, video, {m["id"]: m for m in matches}
    return jsonify(selection=selection, name=video["name"], matches=matches)


def pick_video():
    result = subprocess.run(
        [sys.executable, str(e.ROOT / "pick_video.py")],
        capture_output=True,
        creationflags=e.HIDDEN,
    )
    if result.returncode:
        raise Notice("The Windows file picker could not open.")
    path = result.stdout.decode("utf-8").strip()
    return Path(path) if path else None


@app.post("/api/open")
def choose():
    global pending_open
    if not picker.acquire(False):
        raise Notice("A file picker is already open.")
    try:
        path = pick_video()
        if not path:
            return jsonify(id=None)
        pending_open = None
        return open_video(path)
    finally:
        picker.release()


@app.post("/api/open/resolve")
def resolve_open():
    global pending_open
    data = request.get_json()
    with picker, lock, db() as c:
        if not pending_open or data.get("selection") != pending_open[0]:
            raise Notice("This selection expired. Choose Open video again.")
        _, video, matches = pending_open
        match = matches.get(data.get("id"))
        if not match or data.get("action") not in ("load", "extract"):
            raise Notice("Choose a saved version or extract again.")
        if file_version(Path(video["path"])) != video["version"]:
            raise Notice("The selected video changed. Choose Open video again.")
        c.execute("BEGIN IMMEDIATE")
        previous = job(c, match["id"])
        confirmed = match["verified"] or data.get("confirm") is True
        if data["action"] == "load" and not confirmed:
            raise Notice("Confirm that this is the same video before loading.")
        if previous["state"] == "running":
            raise Notice("Pause the active task before reconnecting this video.")
        if confirmed:
            # Keep sibling extractions and review copies from the same source
            # playable without modifying their cues or resume checkpoints.
            c.execute(
                """UPDATE jobs SET path=:path,name=:name,mtime=:mtime,fingerprint=:fingerprint
                   WHERE path=:old_path AND mtime=:old_mtime AND size=:size AND duration=:duration
                   AND width=:width AND height=:height AND state!='running'
                   AND (fingerprint=:fingerprint OR (fingerprint IS NULL AND :legacy))""",
                dict(video, old_path=previous["path"], old_mtime=previous["mtime"],
                     legacy=previous["fingerprint"] is None),
            )
        ident = previous["id"]
        if data["action"] == "extract":
            ident = new_job(c, video, previous if confirmed else None)
        result = public(job(c, ident))
        pending_open = None
    return jsonify(job=result)


def source(j):
    path = Path(j["path"])
    if not path.is_file():
        raise Notice("Video missing. Choose Open video, select the file and load saved subtitles.")
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (j["size"], j["mtime"]):
        raise Notice("The video has changed. Choose Open video to check for a saved match.")
    return path


def extraction_range(j, data):
    begin = data.get("ocr_start", j["ocr_start"])
    if begin is None:
        begin = 0
    if type(begin) is not int or not 0 <= begin < j["duration"]:
        raise Notice("Choose a start time within the video, before its end.")
    end = data.get("ocr_end", j["ocr_end"])
    if end is not None and (type(end) is not int or not 0 < end <= j["duration"]):
        raise Notice("Choose a stop time after zero and within the video.")
    if end is not None and begin >= end:
        raise Notice("Choose a start time earlier than the stop time.")
    return begin, None if end == j["duration"] else end


@app.post("/api/jobs/<ident>/detect-region")
def detect_region(ident):
    """Preview a crop without editing a job or starting an extraction."""
    data = request.get_json()
    with db() as c:
        j = job(c, ident)
    if current or j["state"] == "running":
        raise Notice("Wait for the active task or pause it before detecting subtitles.")
    if not isinstance(data, dict) or data.get("lang") not in tuple(e.LANGUAGES):
        raise Notice("Select a subtitle language first.")
    start, stop = extraction_range(j, data)
    source(j)
    if not detection_lock.acquire(blocking=False):
        raise Notice("A subtitle scan is in progress. Try again shortly.")
    try:
        result = subtitle_region.detect(j, start, stop or j["duration"], data["lang"])
    except Exception:
        raise Notice("Couldn’t scan this video. Try another time range or draw the box manually.") from None
    finally:
        detection_lock.release()
    source(j)
    return jsonify(result)


@app.get("/api/jobs/<ident>/frame")
def frame(ident):
    with db() as c:
        j = job(c, ident)
    ms = max(0, min(int(request.args.get("ms", 0)), max(0, j["duration"] - 250)))
    data = e.preview(source(j), ms)
    if not data:
        raise Notice("This frame could not be previewed.")
    if request.args.get("crop") == "1":
        image = Image.open(io.BytesIO(data))
        x, y, w, h = json.loads(j["region"])
        width, height = image.size
        image = image.crop(
            (
                int(x * width),
                int(y * height),
                int((x + w) * width),
                int((y + h) * height),
            )
        )
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=90)
        data = output.getvalue()
    return Response(data, mimetype="image/jpeg")


@app.get("/api/jobs/<ident>/video")
def video(ident):
    with db() as c:
        j = job(c, ident)
    return send_file(source(j), conditional=True, download_name=j["name"])


def insert_cue(c, ident, cue, lang=None):
    draft = cue["draft"] if "draft" in cue.keys() else None
    text = cue["text"] if draft is None else cue["original"]
    if draft is not None:
        draft = chinese.review_draft(lang or job(c, ident)["lang"], text, draft)
    result = c.execute(
        "INSERT INTO cues(job,start,end,text,original,score) VALUES(?,?,?,?,?,?)",
        (ident, cue["start"], cue["end"], text, cue["original"], cue["score"]),
    )
    if draft is not None:
        c.execute("UPDATE cues SET draft=?,proposal=id WHERE id=?", (draft, result.lastrowid))


def provider_call(j, send, *args, capped=False, cli=None):
    """Count every attempt, including retries. Never exceed an extraction cap."""
    ident = j["id"]
    attempt = 0
    while not cancel.is_set():
        if capped and j["calls"] >= j["budget"]:
            return None
        with db() as c:
            c.execute("UPDATE jobs SET calls=calls+1,retries=retries+? WHERE id=?",
                      (int(attempt > 0), ident))
        with request_lock:
            j["calls"] += 1
        try:
            return send(*args)
        except codex_review.CodexError:
            raise
        except Exception as exc:
            if cli:
                if not isinstance(exc, (ConnectionError, TimeoutError, ValueError, KeyError, TypeError)) or attempt >= len(DELAYS):
                    raise PauseGemini(f"{CLI_NAMES[cli]} could not finish the batch. Check login and connection, then resume.")
                reason, seconds = f"{CLI_NAMES[cli]} request interrupted", DELAYS[attempt]
            else:
                reason, seconds = next_retry(exc, attempt)
        if capped and j["calls"] >= j["budget"]:
            return None
        attempt += 1
        token = object()
        with request_lock:
            retry_status.setdefault(ident, {})[token] = dict(reason=reason, attempt=attempt, limit=len(DELAYS),
                                                           until=round((time.time() + seconds) * 1000))
        try:
            cancel.wait(seconds)
        finally:
            with request_lock:
                del retry_status[ident][token]
                if not retry_status[ident]:
                    del retry_status[ident]
    raise PauseGemini("")


def cloud_chunks(j, key):
    # Keep requests, suggestions, retry accounting and the budget sequential.
    previous = None
    cached = None
    reader = None
    if j["lang"] in ("chi_sim", "chi_tra") and chinese.model() is not None:
        reader = chinese.Reader(chinese.model(), j["lang"], fps=j["fps"])

    def samples(scan):
        nonlocal previous, cached
        for ms, pixels in scan:
            if cancel.is_set():
                raise pipeline.Paused
            sig = e.signature(pixels)
            if not e.same_frame(previous, sig):
                if reader is not None:
                    original, score, mask = reader.read(ms, pixels)
                else:
                    original, score, mask = e.local_read(api, pixels, j["lang"])
                text, suggestion = original, None
                if j["mode"] == "gemini" or (original and score < 80):
                    result = provider_call(j, e.gemini, pixels, j["lang"], key,
                                           j["model"], capped=True)
                    if result is None:
                        j["notice"] = "Gemini request limit reached. Local OCR continued."
                    elif result != original:
                        suggestion = result
                        text = original or result
                previous, cached = sig, ((text, original, score), mask, suggestion)
            yield ms, cached

    with e.tesserocr.PyTessBaseAPI(
        path=str(e.MODELS), lang=j["lang"], psm=e.tesserocr.PSM.SINGLE_BLOCK
    ) as api:
        end = e.extraction_end(j)
        for start in range(j["pos"], end, e.CHUNK):
            stop = min(start + e.CHUNK, end)
            with contextlib.closing(e.frames(j, start, stop)) as scan:
                yield start, samples(scan)


def consume(j, chunks, analysis=None):
    ident = j["id"]
    end = e.extraction_end(j)
    local = j["mode"] == "local"
    step = e.sample_step(j["fps"])
    english = local and j["lang"] == "eng"
    pending = json.loads(j["pending"])
    punctuation = Punctuation((pending or {}).pop("punctuation", None)) if english else None
    group = CaptionGroup(pending, bridge_dropout=english, english=english)
    with contextlib.closing(chunks):
        for start, samples in chunks:
            stop = min(start + e.CHUNK, end)
            finished = []
            for ms, item in samples:
                if cancel.is_set():
                    raise pipeline.Paused
                if local:
                    original, score, mask = item[:3]
                    reading, suggestion = (original, original, score), None
                else:
                    reading, mask, suggestion = item
                closed = group.observe(ms, min(ms + step, stop), reading, mask, suggestion)
                if punctuation:
                    if closed:
                        punctuation.finish(closed)
                    if reading[0] and len(item) == 4:
                        punctuation.observe(item[3])
                if analysis:
                    analysis.extracted(closed, group.cue["start"] if group.cue else ms)
                if closed:
                    finished.append(closed)
            if cancel.is_set():
                raise pipeline.Paused
            if stop == end and group.cue:
                if stop - group.cue["end"] < step:
                    group.cue["end"] = stop
                if punctuation:
                    punctuation.finish(group.cue)
                if analysis:
                    analysis.extracted(group.cue, stop)
                finished.append(group.cue)
                group = CaptionGroup(None)
            pending = group.checkpoint()
            if punctuation and pending:
                pending["punctuation"] = punctuation.checkpoint(pending["text"])
            with db() as c:
                for cue in finished:
                    insert_cue(c, ident, cue, j["lang"])
                if stop == end:
                    clean_extraction(c, ident, english=english)
                c.execute(
                    "UPDATE jobs SET pos=?,pending=?,notice=? WHERE id=?",
                    (stop, json.dumps(pending), j["notice"] or j.get("processing", ""), ident),
                )


def smart_rows(c, ident):
    return [tuple(row) for row in c.execute(
        "SELECT start,end,text,score FROM cues WHERE job=? ORDER BY start,id", (ident,))]


def cache_analysis(c, ident, analysis):
    if analysis is not None:
        c.execute("INSERT OR REPLACE INTO smart_cache VALUES(?,?)", (ident, json.dumps(analysis)))


def cached_analysis(c, ident, selective):
    record = c.execute("SELECT analysis FROM smart_cache WHERE job=?", (ident,)).fetchone()
    if record:
        analysis = json.loads(record[0])
        if analysis["signature"] == smart.signature(smart_rows(c, ident), selective):
            return analysis


@app.get("/api/jobs/<ident>/smart")
def smart_count(ident):
    with db() as c:
        j = job(c, ident)
        if j["lang"] not in smart.LANGUAGES or j["state"] != "complete":
            raise Notice("Choose a completed English or Chinese extraction.")
        options = smart.options(review_options(c), j["lang"])
        cached = cached_analysis(c, ident, options["selective"])
        return jsonify(lines=len(cached["selected"]) if cached else None,
                       gaps=len(cached["gaps"]) if cached and j["lang"] != "eng" else None)


def run_local(j):
    ident = j["id"]
    spec = readers.resolve(j["lang"], j["model"])
    with db() as c:
        options = processing(c)
        tuning = smart.options(review_options(c), j["lang"]) if j["lang"] in smart.LANGUAGES else None
        batch = options["ocr_batch_size"]
        scores = calibration(c, spec.profile, batch) if spec.profile else {}
    adapter, count = performance.choose(options["device"], options["workers"], scores, neural=spec.gpu)
    if spec.gpu and options["device"] == "gpu" and adapter is None:
        j["notice"] = "GPU unavailable. Using CPU."
    while True:
        label = "GPU" if adapter is not None else "CPU"
        status = f"{label} · {count} worker" + ("s" if count != 1 else "")
        j["processing"] = status
        with db() as c:
            c.execute("UPDATE jobs SET notice=? WHERE id=?", (status, ident))
        try:
            args = (j, adapter, count, options["detect_changes"], cancel, batch)
            if tuning and tuning["parallel"] and j["pos"] == j["ocr_start"] and j.get("path"):
                with contextlib.closing(smart.Analysis(j, tuning["selective"], cancel)) as analysis:
                    consume(j, pipeline.local_chunks(*args, analysis.observe), analysis)
                    with db() as c:
                        rows = smart_rows(c, ident)
                    # Speculative work can be repeated later. Its failure must
                    # never invalidate a completed local extraction.
                    try:
                        result = analysis.result(rows)
                    except Exception:
                        result = None
                    with db() as c:
                        cache_analysis(c, ident, result)
            else:
                consume(j, pipeline.local_chunks(*args))
            return
        except pipeline.WorkerError:
            if cancel.is_set():
                raise pipeline.Paused
            # Discard prefetch and any uncommitted votes. Replay only the open
            # section from the previous atomic timeline checkpoint.
            with db() as c:
                saved = job(c, ident)
            j.update(pos=saved["pos"], pending=saved["pending"])
            if adapter is not None:
                adapter, count = performance.choose("cpu", options["workers"], scores)
                j["notice"] = "GPU processing stopped. Continued on CPU."
            elif spec.batching and batch > 1:
                batch = 1
                j["notice"] = "Batch processing stopped. Continued with single images on CPU."
            elif count > 1:
                count = 1
                j["notice"] = "Parallel processing stopped. Continued with one CPU worker."
            else:
                raise


def run(j, key):
    global current
    ident = j["id"]
    state = "complete"
    try:
        if j["mode"] == "local":
            run_local(j)
        else:
            consume(j, cloud_chunks(j, key))
    except pipeline.Paused:
        state = "paused"
    except PauseGemini as exc:
        state, j["notice"] = "paused", str(exc)
    except Exception:
        state, j["notice"] = (
            "paused",
            "Processing stopped. Check the video and installed OCR models, then resume.",
        )
    finally:
        with lock, db() as c:
            c.execute(
                "UPDATE jobs SET state=?,notice=? WHERE id=?", (state, j["notice"], ident)
            )
            current = None


def cleanup_review(j, progress):
    """Propose merges on projected text, keeping every live cue intact."""
    ident = j["id"]
    if progress["done"] != progress["total"]:
        raise ValueError("Incomplete review")
    if "merged" in progress:
        return True
    with db() as c:
        rows = [dict(row) for row in c.execute(
            """SELECT id,start,end,COALESCE(draft,text) AS text,score,reviewed FROM cues
               WHERE job=? AND COALESCE(draft,text)!='' ORDER BY start,id""", (ident,)
        )]

    def crop(ms):
        source(j)
        return e.review_crop(j, ms)

    cleaned = consolidate(rows, crop, cancel.is_set, include_members=True)
    if cleaned is None or cancel.is_set():
        return False
    progress["merged"] = len(rows) - len(cleaned)
    with db() as c:
        # A merge is one decision covering every affected cue, including timing.
        c.executemany("UPDATE cues SET proposal=?,draft=? WHERE job=? AND id=?",
                      ((r["members"][0], r["text"], ident, member)
                       for r in cleaned if len(r["members"]) > 1 for member in r["members"]))
        c.execute("UPDATE jobs SET review=? WHERE id=?", (json.dumps(progress), ident))
    return True


def scan_review_gaps(j, progress, checkpoint_lock):
    """Scan saved timings only. Drafts and merges never change the original time ranges."""
    source(j)
    pos = progress.get("gap_pos", j["ocr_start"])
    stop = e.extraction_end(j)
    ranges = list(progress.get("gap_ranges", []))
    with db() as c:
        rows = c.execute("SELECT start,end FROM cues WHERE job=? AND text!='' ORDER BY start,id",
                         (j["id"],)).fetchall()

    def checkpoint(end, finished=False):
        nonlocal pos
        if not finished and end - pos < 30000:
            return
        pos = end
        with checkpoint_lock, db() as c:
            progress.update(gap_pos=pos, gap_ranges=ranges.copy())
            if finished:
                progress.update(gap_total=len(ranges), gap_done=0, added=0)
            c.execute("UPDATE jobs SET review=? WHERE id=?", (json.dumps(progress), j["id"]))

    gaps = list(english_gaps.uncovered(rows, pos, stop))
    for interval in english_gaps.candidates(j, gaps, cancel.is_set, checkpoint):
        ranges.append(interval)
    if not cancel.is_set():
        checkpoint(stop, finished=True)


def review_gaps(j, progress, batch_size, client, key=None):
    """Confirm gap candidates in order so adjacent additions can share one decision."""
    ident = j["id"]
    with db() as c:
        rows = c.execute("""SELECT start,end,COALESCE(draft,text) AS text FROM cues
                            WHERE job=? AND text!='' ORDER BY start,id""", (ident,)).fetchall()
        previous = c.execute("""SELECT id,end,draft FROM cues WHERE job=? AND text='' AND draft IS NOT NULL
                                ORDER BY start DESC LIMIT 1""", (ident,)).fetchone()
    ranges = progress.get("gap_ranges", [])

    def save(c):
        c.execute("UPDATE jobs SET review=? WHERE id=?", (json.dumps(progress), ident))

    while progress["gap_done"] < len(ranges):
        if cancel.is_set():
            return False
        offset = progress["gap_done"]
        texts = progress.pop("gap_answers", None)
        batch = ranges[offset:offset + (len(texts) if texts else batch_size)]
        if not texts:
            crops = [review_image(j, {"start": a, "end": b}) for a, b in batch]
            provider = progress.get("provider", "gemini")
            if provider in CLI:
                texts = provider_call(j, CLI[provider].review_batch, crops, j["lang"], j["model"],
                                      cancel, client, cli=provider)
            else:
                texts = provider_call(j, e.gemini_batch, crops, j["lang"], key, j["model"])
        with db() as c:
            for (start, end), text in zip(batch, texts, strict=True):
                # A caption may extend slightly beyond its sampled OCR interval.
                if not text or any((abs(row["end"] - start) <= 150 or abs(row["start"] - end) <= 150)
                                   and comparison_key(row["text"]) == comparison_key(text) for row in rows):
                    continue
                # A scene cut can split a single subtitle across candidate batches.
                if previous and previous[1] == start and previous[2] == text:
                    c.execute("UPDATE cues SET end=? WHERE job=? AND id=?", (end, ident, previous[0]))
                    previous = (previous[0], end, text)
                    continue
                result = c.execute("""INSERT INTO cues(job,start,end,text,original,score,reviewed,draft)
                                      VALUES(?,?,?,'','',0,1,?)""", (ident, start, end, text))
                c.execute("UPDATE cues SET proposal=id WHERE id=?", (result.lastrowid,))
                previous = (result.lastrowid, end, text)
                progress["added"] += 1
            progress["gap_done"] += len(batch)
            save(c)
    progress.pop("gap_ranges", None)
    with db() as c:
        save(c)
    return True


def review_image(j, row):
    if cancel.is_set():
        raise PauseGemini("")
    source(j)
    return e.review_crop(j, (row["start"] + row["end"]) // 2)


def cli_lines(j, targets, size, clients, save_batch, provider, profile):
    """Overlap bounded crop preparation with independent requests. Commit by cue ID."""
    if not targets:
        return
    available = list(clients)
    pending = {}
    ready = deque()
    offsets = iter(range(0, len(targets), size))
    # Avoid prefetching large full-frame selections beyond the active requests.
    pixels = (j.get("width") or 0) * (j.get("height") or 0)
    if pixels:
        _, width, height = e.crop_filter(j)
        pixels = width * height
    depth = len(clients) if not profile["prefetch"] or pixels * size > 24 * 1024**2 else 2 * len(clients)

    def send(client, images):
        crops = [future.result() for future in images]
        return provider_call(j, CLI[provider].review_batch, crops, j["lang"], j["model"],
                             cancel, client, cli=provider)

    with ThreadPoolExecutor(profile["crop_workers"]) as prep, ThreadPoolExecutor(len(clients)) as requests:
        failure = None
        try:
            while True:
                while not cancel.is_set() and len(ready) + len(pending) < depth:
                    offset = next(offsets, None)
                    if offset is None:
                        break
                    rows = targets[offset:offset + size]
                    ready.append((rows, [prep.submit(review_image, j, row) for row in rows]))
                while available and ready and not cancel.is_set():
                    rows, images = ready.popleft()
                    client = available.pop()
                    pending[requests.submit(send, client, images)] = (rows, client)
                if not pending:
                    break
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    rows, client = pending.pop(future)
                    available.append(client)
                    if future.exception() is not None:
                        # Stop new work and drain any other completed responses before pausing.
                        failure = failure or future.exception()
                        cancel.set()
                    else:
                        save_batch(rows, future.result())
            if failure:
                raise failure
        finally:
            if pending:
                cancel.set()
            for _, images in ready:
                for image in images:
                    image.cancel()


def prepare_smart(j, progress):
    """Freeze the selection once, before the first external request."""
    ident = j["id"]
    with db() as c:
        rows = smart_rows(c, ident)
        result = cached_analysis(c, ident, progress["selective"])
    if not result:
        last = j["ocr_start"]

        def checkpoint(ms):
            nonlocal last
            if ms - last >= 12000:
                progress["analysis_pos"] = last = ms
                with db() as c:
                    c.execute("UPDATE jobs SET review=? WHERE id=?", (json.dumps(progress), ident))

        result = smart.analyze(j, rows, progress["selective"], cancel, checkpoint)
        if result is None:
            raise Notice("Try a smaller subtitle region or choose All lines.")
    with db() as c:
        ids = [r[0] for r in c.execute("SELECT id FROM cues WHERE job=? ORDER BY start,id", (ident,))]
        selected = [ids[i] for i in result["selected"]]
        if progress["scan_gaps"] and j["lang"] != "eng":
            gaps = result["gaps"]
            progress.update(gap_total=len(gaps), gap_done=0, gap_ranges=gaps, added=0)
        progress.update(analyzing=False, smart_ids=selected, total=len(selected))
        progress.pop("analysis_pos", None)
        cache_analysis(c, progress.pop("smart_source"), result)
        cache_analysis(c, ident, result)
        c.execute("UPDATE jobs SET review=? WHERE id=?", (json.dumps(progress), ident))


def review_lines(j, key, progress, batch_size, parallel=2, profile=None):
    """Commit each complete batch with its checkpoint so resume skips finished lines."""
    global current
    ident = j["id"]
    progress.setdefault("approved", 0)
    progress.setdefault("kept", 0)
    state, notice = "paused", ""
    try:
        if progress.get("analyzing"):
            prepare_smart(j, progress)
        with db() as c:
            targets = c.execute(
                """SELECT id,start,end,text FROM cues WHERE job=? AND reviewed=0
                   AND (?!='low' OR score<80) ORDER BY start,id""",
                (ident, progress["scope"]),
            ).fetchall()
        if progress["scope"] == "smart":
            selected = set(progress["smart_ids"])
            targets = [row for row in targets if row["id"] in selected]
        checkpoint_lock = threading.Lock()

        def save_batch(rows, texts):
            with checkpoint_lock, db() as c:
                for row, text in zip(rows, texts, strict=True):
                    if row["id"] is None:
                        # Checkpoint the mixed batch atomically. Apply its gap
                        # responses in time order after the duplicate pass.
                        progress.setdefault("gap_answers", []).append(text)
                        continue
                    # NULL means no change. An empty draft proposes deletion.
                    draft = chinese.review_draft(j["lang"], row["text"], text)
                    c.execute("UPDATE cues SET draft=?,proposal=?,reviewed=1 WHERE job=? AND id=?",
                              (draft, row["id"] if draft is not None else None, ident, row["id"]))
                    if draft is not None:
                        progress["changed" if text else "removed"] += 1
                progress["done"] += sum(row["id"] is not None for row in rows)
                c.execute("UPDATE jobs SET review=? WHERE id=?", (json.dumps(progress), ident))
        with contextlib.ExitStack() as stack:
            provider = progress.get("provider", "gemini")
            clients = []
            if provider in CLI:
                profile = profile or profiles.defaults(provider)
                session = CLI[provider].ReviewSession
                clients = [stack.enter_context(contextlib.closing(session(profile["effort"], profile["combine"])))
                           for _ in range(parallel)]

            def send(lines):
                if clients:
                    cli_lines(j, lines, batch_size, clients, save_batch, provider, profile)
                else:
                    for offset in range(0, len(lines), batch_size):
                        rows = lines[offset:offset + batch_size]
                        crops = [review_image(j, row) for row in rows]
                        save_batch(rows, provider_call(j, e.gemini_batch, crops, j["lang"], key, j["model"]))

            scan = None
            if progress.get("scan_gaps") and "gap_total" not in progress:
                scanner = stack.enter_context(ThreadPoolExecutor(1))
                scan = scanner.submit(scan_review_gaps, j, progress, checkpoint_lock)
            try:
                space = (-len(targets)) % batch_size
                if space and progress.get("combine_gaps") and not progress.get("gap_answers"):
                    if scan:
                        split = len(targets) - len(targets) % batch_size
                        send(targets[:split])
                        targets = targets[split:]
                        scan.result()
                    if cancel.is_set():
                        return
                    start = progress.get("gap_done", 0)
                    for a, b in progress.get("gap_ranges", [])[start:start+space]:
                        targets.append(dict(id=None, start=a, end=b))
                send(targets)
                if scan:
                    scan.result()
            except Exception:
                cancel.set()
                raise
            if cancel.is_set() or not cleanup_review(j, progress):
                return
            if progress.get("scan_gaps") and not review_gaps(j, progress, batch_size, clients[0] if clients else None, key):
                return
        state = "complete"
    except pipeline.Paused:
        pass
    except smart.MissingReader:
        notice = "Smart review needs another local OCR model. Run setup and restart Frameletter, or choose All lines."
    except Notice as exc:
        notice = str(exc)
    except codex_review.ModelUnavailable as exc:
        action = (f"Change the {CLI_NAMES[provider]} model ID in Settings, then resume." if not progress["done"] else
                  "Resume when access returns or start a new review from the original.")
        notice = f"{exc} {action}"
    except (PauseGemini, codex_review.CodexError) as exc:
        notice = str(exc)
    except Exception:
        notice = "Review paused. Check the original video and resume."
    finally:
        with lock, db() as c:
            c.execute("UPDATE jobs SET state=?,notice=? WHERE id=?", (state, notice, ident))
            current = None


@app.post("/api/jobs/<ident>/review")
def review(ident):
    global current
    data = request.get_json()
    with lock, db() as c:
        if current == "calibration":
            raise Notice("The performance test is running. Try again when it finishes.")
        if current:
            raise Notice("Pause the active task before starting a review.")
        c.execute("BEGIN IMMEDIATE")
        j = job(c, ident)
        source(j)
        resume = data.get("resume") is True
        if resume and (j["state"] != "paused" or not j["review"]):
            raise Notice("Choose a paused review.")
        prior = json.loads(j["review"]) if resume else {}
        provider = prior.get("provider", "gemini") if resume else data.get("provider", "gemini")
        if data.get("provider", provider) != provider or provider not in ("gemini", *CLI):
            raise Notice("Reopen the review to check the selected provider.")
        profile = None
        if provider in CLI:
            profile = profiles.options(provider, review_options(c))
            key, batch_size = None, profile["batch_size"]
            if resume and prior["done"]:
                profile["model"] = j["model"]
                profile["effort"] = prior.get("effort", "low")
            model = profile["model"]
            for field, value in profile.items():
                if data.get(f"{provider}_{field}", value) != value:
                    raise Notice("Review settings changed. Reopen the review to continue.")
            try:
                CLI[provider].command()
            except codex_review.CodexError as exc:
                raise Notice(str(exc)) from None
        else:
            key, model, batch_size = settings()
        if data.get("batch_size", batch_size) != batch_size:
            raise Notice("The batch size changed. Reopen the review to check the new request count.")
        if provider == "gemini" and not key:
            raise Notice("Add a Gemini API key in Settings before reviewing.")
        if resume:
            progress = prior
            if profile:
                progress.update(model=model, effort=profile["effort"])
                c.execute("UPDATE jobs SET review=? WHERE id=?", (json.dumps(progress), ident))
        else:
            scope = data.get("scope")
            if j["state"] != "complete" or scope not in ("all", "low", "smart"):
                raise Notice("Choose a review option for a completed extraction.")
            if c.execute("SELECT 1 FROM cues WHERE job=? AND proposal IS NOT NULL LIMIT 1", (ident,)).fetchone():
                raise Notice("Finish the pending suggestions before reviewing this copy again.")
            count = c.execute(
                """SELECT count(*) FROM cues WHERE job=?
                   AND (?!='low' OR (score<80 AND reviewed=0))""", (ident, scope)
            ).fetchone()[0]
            if not count or count != data.get("count"):
                raise Notice("The selection changed. Refresh the page and check the line count.")
            progress = dict(scope=scope, total=count, done=0, changed=0, removed=0, approved=0, kept=0)
            if scope == "smart":
                if j["lang"] not in smart.LANGUAGES:
                    raise Notice("Smart review supports English and Chinese subtitles.")
                tuning = smart.options(review_options(c), j["lang"])
                if data.get("smart", tuning) != tuning:
                    raise Notice("Smart review settings changed. Reopen the review to continue.")
                scan_gaps = data.get("scan_gaps", True) is True
                progress.update(analyzing=True, smart_source=ident, selective=tuning["selective"],
                                combine_gaps=scan_gaps and tuning["combine"], scan_gaps=scan_gaps)
            if profile:
                progress.update(provider=provider, model=model, effort=profile["effort"])
                if j["lang"] == "eng" and scope == "all" and data.get("scan_gaps", True) is True:
                    progress["scan_gaps"] = True
            ident = uuid.uuid4().hex
            c.execute(
                """INSERT INTO jobs(id,path,name,duration,width,height,size,mtime,fingerprint,lang,region,pos,review,fps,ocr_start,ocr_end)
                   SELECT ?,path,name,duration,width,height,size,mtime,fingerprint,lang,region,COALESCE(ocr_end,duration),?,fps,ocr_start,ocr_end
                   FROM jobs WHERE id=?""", (ident, json.dumps(progress), j["id"])
            )
            c.execute(
                """INSERT INTO cues(job,start,end,text,original,score,reviewed)
                   SELECT ?,start,end,text,original,score,CASE WHEN ?!='low' THEN 0 ELSE reviewed END
                   FROM cues WHERE job=? ORDER BY start,id""", (ident, scope, j["id"])
            )
            if scope == "smart":
                c.execute("INSERT INTO smart_cache SELECT ?,analysis FROM smart_cache WHERE job=?", (ident, j["id"]))
        c.execute("UPDATE jobs SET state='running',notice='',model=? WHERE id=?", (model, ident))
        c.commit()
        copy = job(c, ident)
        current = ident
        cancel.clear()
        parallel = profile["parallel"] if profile else 1
        threading.Thread(target=review_lines, args=(copy, key, progress, batch_size, parallel, profile), daemon=True).start()
    return jsonify(job=public(copy))


@app.post("/api/jobs/<ident>/start")
def start(ident):
    global current
    with lock, db() as c:
        if current == "calibration":
            raise Notice("The performance test is running. Check progress in Settings and try again.")
        j = job(c, ident)
        data = request.get_json()
        if j["review"] and j["state"] != "complete":
            raise Notice("Resume the review from the subtitle page.")
        rerun = data.get("rerun") is True and j["state"] in ("paused", "complete")
        if current or (not rerun and j["state"] not in ("ready", "paused")):
            raise Notice("Finish or pause the active extraction first.")
        source(j)
        key, model, _ = settings()
        if j["state"] == "ready" or rerun:
            # The source duration stays intact for playback and file matching.
            begin, end = extraction_range(j, data)
            region = data["region"]
            if len(region) != 4 or not all(
                isinstance(v, (int, float)) and math.isfinite(v) for v in region
            ):
                raise Notice("Choose a valid subtitle region.")
            x, y, w, h = region
            if min(x, y) < 0 or min(w, h) < 0.025 or x + w > 1.00001 or y + h > 1.00001:
                raise Notice("Keep the subtitle region inside the picture.")
            lang, mode, budget = data["lang"], data["mode"], int(data["budget"])
            if lang == "eng" and mode == "english_v4":
                if not readers.resolve(lang, e.ENGLISH_V4).available():
                    raise Notice("Run setup to install the English v4 reader, then restart Frameletter.")
                model, mode = e.ENGLISH_V4, "local"
            elif lang == "mya" and mode == burmese.BURVISION:
                if not readers.resolve(lang, mode).available():
                    raise Notice("BurVision-Lite is unavailable. Choose another reader or run setup.")
                model, mode = burmese.BURVISION, "local"
            elif (lang in readers.HAN or lang == "mya") and mode == "tesseract":
                model, mode = "tesseract", "local"
            elif mode == "local":
                model = readers.default_model(lang)
            if (
                lang not in e.LANGUAGES
                or mode not in ("local", "assist", "gemini")
                or not 1 <= budget <= 5000
            ):
                raise Notice("Check the extraction settings.")
            if rerun:
                # A new crop needs a fresh timeline. Keep the prior edits
                # and any resumable checkpoint together in their own job.
                ident = uuid.uuid4().hex
                c.execute(
                    """INSERT INTO jobs(id,path,name,duration,width,height,size,mtime,fingerprint)
                       SELECT ?,path,name,duration,width,height,size,mtime,fingerprint
                       FROM jobs WHERE id=?""",
                    (ident, j["id"]),
                )
            # Capture the rate once. Resume always uses the saved timeline.
            preference = c.execute("SELECT fps FROM settings WHERE id=1").fetchone()
            fps = preference["fps"] if preference else e.DEFAULT_FPS
            c.execute(
                "UPDATE jobs SET region=?,lang=?,mode=?,budget=?,model=?,fps=?,ocr_start=?,ocr_end=?,pos=? WHERE id=?",
                (json.dumps(region), lang, mode, budget, model, fps, begin, end, begin, ident),
            )
            j = job(c, ident)
        if j["mode"] != "local" and not key:
            raise Notice("Add a Gemini key in Settings or select Local OCR.")
        if j["mode"] == "local":
            model = j["model"]
            spec = readers.READERS.get((j["lang"], model))
            if spec is None:
                # Older jobs stored the cloud preference instead of the local model.
                model = e.ENGLISH_V4 if j["lang"] == "eng" else "tesseract"
                spec = readers.resolve(j["lang"], model)
            if not spec.available():
                raise Notice("The original OCR reader is unavailable. Run setup or choose Extract again.")
        j.update(notice="", model=model)
        c.execute("UPDATE jobs SET state='running',notice='',model=? WHERE id=?", (model, ident))
        c.commit()
        started = public(job(c, ident))
        current = ident
        cancel.clear()
        threading.Thread(target=run, args=(j, key), daemon=True).start()
    return jsonify(ok=True, job=started)


@app.post("/api/jobs/<ident>/pause")
def pause(ident):
    with lock:
        if current == ident:
            cancel.set()
    return jsonify(ok=True)


@app.get("/api/jobs/<ident>/cues")
def cues(ident):
    with db() as c:
        c.execute("BEGIN")
        rows = [dict(r) for r in c.execute(
            """SELECT id,start,end,text,original,score,reviewed,draft,proposal
               FROM cues WHERE job=? ORDER BY start,id""", (ident,))]
        if request.args.get("withUndo") == "1":
            undo = c.execute("SELECT id,amount FROM cue_deletions WHERE job=?", (ident,)).fetchone()
            if not undo:
                undo = c.execute("SELECT 'cleanup' AS id,amount FROM ocr_cleanup WHERE job=?",
                                 (ident,)).fetchone()
            return jsonify(rows=rows, undo=dict(undo) if undo else None)
        return jsonify(rows)


@app.post("/api/jobs/<ident>/suggestions")
def decide_suggestion(ident):
    data = request.get_json()
    proposal, choice = data.get("proposal"), data.get("choice")
    if type(proposal) is not int or choice not in ("approve", "keep"):
        raise Notice("Choose a pending suggestion to approve or keep the original.")
    with lock, db() as c:
        c.execute("BEGIN IMMEDIATE")
        j = job(c, ident)
        if j["state"] != "complete":
            raise Notice("Wait for the task to finish before deciding on suggestions.")
        rows = c.execute("""SELECT id,text,draft,start,end FROM cues
                            WHERE job=? AND proposal=? ORDER BY start,id""", (ident, proposal)).fetchall()
        if not rows:
            raise Notice("That suggestion has already been handled. Refresh to see the latest lines.")
        if choice == "approve":
            first = rows[0]
            if first["draft"]:
                c.execute("""UPDATE cues SET text=draft,end=?,draft=NULL,proposal=NULL,reviewed=1
                             WHERE job=? AND id=?""", (rows[-1]["end"], ident, first["id"]))
            # A removal has no survivor. For a merge the first cue now spans the group.
            c.execute("DELETE FROM cues WHERE job=? AND proposal=?", (ident, proposal))
        else:
            # A suggested addition has no original caption to keep.
            c.execute("DELETE FROM cues WHERE job=? AND proposal=? AND text=''", (ident, proposal))
            c.execute("UPDATE cues SET draft=NULL,proposal=NULL WHERE job=? AND proposal=?", (ident, proposal))
        if j["review"]:
            progress = json.loads(j["review"])
            progress["approved" if choice == "approve" else "kept"] += 1
            c.execute("UPDATE jobs SET review=? WHERE id=?", (json.dumps(progress), ident))
        return jsonify(job=public(job(c, ident)))


def clean_extraction(c, ident, *, english=False):
    rows = c.execute("""SELECT id,start,end,text,original,score,reviewed,proposal,draft
                        FROM cues WHERE job=? ORDER BY start,id""", (ident,))
    if english:
        rows = rows.fetchall()
        updates, duplicates = english_fixes(rows)
        if updates:
            c.executemany("UPDATE cues SET text=?,original=?,end=?,score=? WHERE job=? AND id=?",
                          ((text, text, end, score, ident, key)
                           for key, (text, end, score) in updates.items()))
            c.executemany("DELETE FROM cues WHERE job=? AND id=?",
                          ((ident, key) for key in duplicates))
            rows = c.execute("SELECT * FROM cues WHERE job=? ORDER BY start,id", (ident,))
    ids = ocr_noise_ids(rows)
    if ids:
        delete_cues(c, ident, ids, automatic=True)


def delete_cues(c, ident, ids, *, automatic=False):
    if (not isinstance(ids, list) or not ids
            or any(type(i) is not int or not 0 < i < 2**63 for i in ids)
            or len(set(ids)) != len(ids)):
        raise Notice("Select one or more subtitle lines.")
    # Validate every line before replacing the previous undo, including when
    # the selection spans more rows than SQLite's parameter limit.
    params = (ident, json.dumps(ids))
    where = "job=? AND id IN (SELECT value FROM json_each(?))"
    rows = c.execute(
        "SELECT id,start,end,text,original,score,reviewed,proposal FROM cues WHERE "
        + where + " ORDER BY start,id", params).fetchall()
    if len(rows) != len(ids):
        raise Notice("Some lines are no longer available. Refresh and select them again.")
    if any(row["proposal"] is not None for row in rows):
        raise Notice("Decide on pending suggestions before deleting those lines.")
    snapshot = json.dumps([dict(row) for row in rows], ensure_ascii=False)
    # A manual deletion made while paused must remain undoable after resume.
    if automatic:
        c.execute("INSERT INTO ocr_cleanup(job,amount,snapshot) VALUES(?,?,?)",
                  (ident, len(rows), snapshot))
    else:
        c.execute("INSERT OR REPLACE INTO cue_deletions(job,amount,snapshot) VALUES(?,?,?)",
                  (ident, len(rows), snapshot))
    c.execute("DELETE FROM cues WHERE " + where, params)


def undo_deletion(c, ident, deletion):
    if deletion == "cleanup":
        saved = c.execute("SELECT snapshot FROM ocr_cleanup WHERE job=?", (ident,)).fetchone()
    elif type(deletion) is int and 0 < deletion < 2**63:
        saved = c.execute("SELECT snapshot FROM cue_deletions WHERE job=? AND id=?",
                          (ident, deletion)).fetchone()
    else:
        raise Notice("Choose the latest deletion to undo.")
    if not saved:
        raise Notice("The last deletion has changed. Refresh to see the latest lines.")
    # SQLite may reuse an ID when the last row was deleted. Never overwrite
    # a later addition, even if it belongs to a different video.
    c.executemany(
        """INSERT INTO cues(id,job,start,end,text,original,score,reviewed)
           VALUES(CASE WHEN NOT EXISTS(SELECT 1 FROM cues WHERE id=:id) THEN :id END,
                  :job,:start,:end,:text,:original,:score,:reviewed)""",
        (dict(row, job=ident) for row in json.loads(saved["snapshot"])))
    if deletion == "cleanup":
        c.execute("DELETE FROM ocr_cleanup WHERE job=?", (ident,))
    else:
        c.execute("DELETE FROM cue_deletions WHERE job=?", (ident,))


@app.post("/api/jobs/<ident>/edit")
def edit(ident):
    # Long movies can have tens of thousands of selected cue IDs.
    request.max_content_length = 2 * 1024 * 1024
    d = request.get_json()
    if not isinstance(d, dict):
        raise Notice("Choose a subtitle action.")
    with lock, db() as c:
        c.execute("BEGIN IMMEDIATE")
        j = job(c, ident)
        if j["review"] and j["state"] != "complete":
            raise Notice("Finish the review before editing this copy.")
        if j["state"] == "running":
            raise Notice("Pause extraction before editing.")
        if d.get("delete") is True:
            delete_cues(c, ident, d.get("ids", [d.get("id")]))
        elif "undo" in d:
            undo_deletion(c, ident, d["undo"])
        elif d.get("id") and c.execute(
            "SELECT 1 FROM cues WHERE job=? AND id=? AND proposal IS NOT NULL", (ident, d["id"])
        ).fetchone():
            raise Notice("Approve the suggestion or keep the original before editing this line.")
        else:
            a, b, text = int(d["start"]), int(d["end"]), d["text"].strip()
            if not text or not 0 <= a < b <= j["duration"]:
                raise Notice("Enter subtitle text and a valid time interval.")
            if d.get("id"):
                c.execute(
                    """UPDATE cues SET start=?,end=?,text=?,
                       reviewed=CASE WHEN ?='paused' THEN 1 ELSE reviewed END
                       WHERE job=? AND id=?""",
                    (a, b, text, j["state"], ident, d["id"]),
                )
            else:
                insert_cue(
                    c, ident, dict(start=a, end=b, text=text, original="", score=100)
                )
    return jsonify(ok=True)


@app.get("/api/jobs/<ident>/export/<fmt>")
def export(ident, fmt):
    if fmt not in ("srt", "txt"):
        raise Notice("Choose SRT or TXT.")
    with db() as c:
        rows = c.execute(
            "SELECT * FROM cues WHERE job=? AND text!='' ORDER BY start,id", (ident,)
        ).fetchall()
        name = Path(job(c, ident)["name"]).stem
    parts = [
        (
            f"{i}\r\n{e.stamp(r['start'])} --> {e.stamp(r['end'])}\r\n{r['text']}\r\n"
            if fmt == "srt"
            else r["text"]
        )
        for i, r in enumerate(rows, 1)
    ]
    return send_file(
        io.BytesIO(("\r\n".join(parts) + "\r\n").encode("utf-8")),
        mimetype="text/plain",
        as_attachment=True,
        download_name=f"{name}.{fmt}",
    )


if __name__ == "__main__":
    from local_server import serve

    serve(sys.modules[__name__])
