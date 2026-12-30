"""Classify Gemini failures without forwarding provider messages to the UI."""

import http.client
import json
import math
import re
import time
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError


DELAYS = (5, 15, 30, 60)


class PauseGemini(Exception):
    """A safe, user-facing reason for pausing the current job."""


def retry_after(value):
    if not value:
        return 0
    try:
        seconds = float(value)
        return math.ceil(seconds) if math.isfinite(seconds) else 0
    except ValueError:
        try:
            return math.ceil(parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError, OSError):
            return 0


def http_failure(exc):
    delay = retry_after((exc.headers or {}).get("Retry-After"))
    try:
        with exc:
            error = json.loads(exc.read(65536)).get("error", {})
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        error = {}
    # Gemini can report a daily quota and a transient rate limit with the same HTTP code.
    description = re.sub(r"[^a-z0-9]", "", json.dumps(error).lower())
    if exc.code in (401, 403) or "apikeyinvalid" in description or "apikeyexpired" in description:
        raise PauseGemini("Gemini access was denied. Check your API key and permissions in Settings.")
    if exc.code == 429:
        if any(word in description for word in ("perday", "daily", "requestsday", "rpdquota")):
            raise PauseGemini("Gemini daily quota reached. Resume after your quota resets.")
        if "limit0" in description:
            raise PauseGemini("No Gemini quota is available. Check your model and plan before resuming.")
    if exc.code not in (408, 429, 500, 502, 503, 504):
        raise PauseGemini("Gemini rejected the request. Check the model, API key and batch size in Settings.")
    if not isinstance(error, dict):
        error = {}
    details = error.get("details")
    if not isinstance(details, list):
        details = []
    for detail in details:
        if isinstance(detail, dict):
            match = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(detail.get("retryDelay", "")))
            if match:
                delay = max(delay, retry_after(match[1]))
    if delay <= 0:
        match = re.search(r"retry in\s+(\d+(?:\.\d+)?)s\b", str(error.get("message", "")), re.I)
        if match:
            delay = retry_after(match[1])
    return ("Rate limit" if exc.code == 429 else "Gemini unavailable"), delay


def next_retry(exc, attempt):
    delay = 0
    if isinstance(exc, HTTPError):
        reason, delay = http_failure(exc)
    elif isinstance(exc, (TimeoutError, ConnectionError, URLError, http.client.HTTPException)):
        reason = "Connection issue"
    elif isinstance(exc, (ValueError, KeyError, IndexError, TypeError)):
        reason = "Invalid Gemini response"
    else:
        raise PauseGemini("Gemini could not complete the request. Check Settings and resume.")
    if attempt >= len(DELAYS):
        raise PauseGemini(f"{reason}. All {len(DELAYS)} retries failed. Resume to try again.")
    return reason, delay if delay > 0 else DELAYS[attempt]
