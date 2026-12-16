"""Small HTTP + .env helpers shared by the free-source downloaders (stdlib only)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_USER_AGENT = "apex-research-downloader/1.0"


class DownloadError(RuntimeError):
    """Raised when a request keeps failing or returns an unusable answer."""


class NotFoundError(DownloadError):
    """Raised on HTTP 404 (unknown ticker, CIK or series)."""


def load_dotenv(path: str | Path) -> dict[str, str]:
    """Read KEY=VALUE lines from a .env file. Missing file -> empty dict."""
    values: dict[str, str] = {}
    env_path = Path(path)
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def get_secret(name: str, env_file: str | Path | None) -> str | None:
    """Environment variable first, then the .env file."""
    value = os.environ.get(name)
    if value:
        return value
    if env_file is None:
        return None
    return load_dotenv(env_file).get(name) or None


class RateLimiter:
    """Keeps at least ``min_interval`` seconds between calls."""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = max(0.0, float(min_interval))
        self._last = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        delay = self._last + self.min_interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()


def fetch_bytes(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    max_retries: int = 3,
    backoff_seconds: float = 5.0,
) -> bytes:
    """GET ``url`` with retries on 429/5xx and network errors. 404 -> NotFoundError."""
    request_headers = {"User-Agent": DEFAULT_USER_AGENT}
    request_headers.update(headers or {})
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(url, headers=request_headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise NotFoundError(f"404 for {redact(url)}") from exc
            if exc.code not in (429, 500, 502, 503, 504):
                body = exc.read()[:300].decode("utf-8", "replace")
                raise DownloadError(f"HTTP {exc.code} for {redact(url)}: {body}") from exc
            last_error = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
        if attempt < max_retries:
            time.sleep(backoff_seconds * (2**attempt))
    raise DownloadError(f"Giving up on {redact(url)} after {max_retries + 1} tries: {last_error}")


def fetch_json(url: str, **kwargs: Any) -> Any:
    payload = fetch_bytes(url, **kwargs)
    try:
        return json.loads(payload)
    except json.JSONDecodeError as exc:
        raise DownloadError(f"Not JSON from {redact(url)}: {payload[:200]!r}") from exc


def redact(url: str) -> str:
    """Hide API keys in URLs before they go into error messages or logs."""
    for marker in ("token=", "api_key=", "apikey="):
        if marker in url:
            head, tail = url.split(marker, 1)
            rest = tail.split("&", 1)
            url = head + marker + "***" + ("&" + rest[1] if len(rest) > 1 else "")
    return url
