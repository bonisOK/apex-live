"""Run many small JSON-answer LLM requests through the Anthropic Message Batches API.

Batches cost half the normal price and usually finish within an hour (max 24 h). The job
is resumable: submitted batch ids are kept in ``<job_dir>/batches.json`` and answers are
appended to ``<job_dir>/answers.csv.gz`` (custom_id, answer_json). Running ``submit``
again only sends requests that have no answer and are not already waiting in a batch.

Needs ``pip install anthropic`` and ANTHROPIC_API_KEY (environment or .env).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_MODEL = "claude-haiku-5-5"
# USD per million tokens (Claude Haiku 5.5, prompts under 100K tokens); batch = half.
PRICE_INPUT = 0.10
PRICE_OUTPUT = 0.50
BATCH_DISCOUNT = 0.5
MAX_REQUESTS_PER_BATCH = 20_000
MAX_BYTES_PER_BATCH = 150_000_000


@dataclass
class LLMRequest:
    custom_id: str
    system: str
    prompt: str
    schema: dict
    max_tokens: int = 2000


def safe_id(*parts: str) -> str:
    """Batch custom ids allow letters, digits, '_' and '-' only, up to 64 characters."""
    raw = "-".join(str(p) for p in parts)
    return re.sub(r"[^A-Za-z0-9_-]", "_", raw)[:64]


def estimate_cost(requests: Iterable[LLMRequest], output_tokens: int, batch: bool = True) -> dict:
    """Rough cost: ~4 characters per token; ``output_tokens`` per answer incl. brief thinking."""
    n = 0
    chars = 0
    for request in requests:
        n += 1
        chars += len(request.system) + len(request.prompt) + len(json.dumps(request.schema))
    tokens_in = chars / 4.0
    tokens_out = n * output_tokens
    usd = tokens_in / 1e6 * PRICE_INPUT + tokens_out / 1e6 * PRICE_OUTPUT
    if batch:
        usd *= BATCH_DISCOUNT
    return {"requests": n, "input_tokens_m": round(tokens_in / 1e6, 1), "output_tokens_m": round(tokens_out / 1e6, 1), "usd": round(usd, 4)}


def answered_ids(job_dir: Path) -> set[str]:
    path = Path(job_dir) / "answers.csv.gz"
    if not path.is_file():
        return set()
    return set(pd.read_csv(path, usecols=["custom_id"])["custom_id"].astype(str))


def read_answers(job_dir: Path) -> pd.DataFrame:
    path = Path(job_dir) / "answers.csv.gz"
    if not path.is_file():
        return pd.DataFrame(columns=["custom_id", "answer_json"])
    return pd.read_csv(path).drop_duplicates("custom_id", keep="last")


def _state(job_dir: Path) -> dict:
    path = Path(job_dir) / "batches.json"
    return json.loads(path.read_text()) if path.is_file() else {"batches": []}


def _save_state(job_dir: Path, state: dict) -> None:
    (Path(job_dir) / "batches.json").write_text(json.dumps(state, indent=1))


def _client(api_key: str | None):
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("The 'anthropic' package is missing: run  .venv/bin/pip install anthropic") from exc
    return anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()


def _params(request: LLMRequest, model: str) -> dict:
    return {
        "model": model,
        "max_tokens": request.max_tokens,
        "system": request.system,
        "messages": [{"role": "user", "content": request.prompt}],
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": request.schema}},
    }


def submit(requests: list[LLMRequest], job_dir: Path, *, api_key: str | None = None, model: str = DEFAULT_MODEL, limit: int | None = None) -> int:
    """Send requests that have no answer yet and aren't in a pending batch. Returns count sent."""
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    state = _state(job_dir)
    pending = {cid for b in state["batches"] if not b.get("collected") for cid in b.get("ids", [])}
    done = answered_ids(job_dir)
    todo = [r for r in requests if r.custom_id not in done and r.custom_id not in pending]
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        print("Nothing to submit.")
        return 0
    client = _client(api_key)
    chunk: list[LLMRequest] = []
    size = 0
    sent = 0

    def flush() -> None:
        nonlocal chunk, size, sent
        if not chunk:
            return
        batch = client.messages.batches.create(
            requests=[{"custom_id": r.custom_id, "params": _params(r, model)} for r in chunk]
        )
        state["batches"].append({"id": batch.id, "ids": [r.custom_id for r in chunk], "collected": False, "model": model})
        _save_state(job_dir, state)
        print(f"  submitted batch {batch.id} with {len(chunk)} requests")
        sent += len(chunk)
        chunk, size = [], 0

    for request in todo:
        request_bytes = len(request.prompt) + len(request.system) + 2000
        if chunk and (len(chunk) >= MAX_REQUESTS_PER_BATCH or size + request_bytes > MAX_BYTES_PER_BATCH):
            flush()
        chunk.append(request)
        size += request_bytes
    flush()
    return sent


def collect(job_dir: Path, *, api_key: str | None = None, wait: bool = False, poll_seconds: int = 120) -> dict:
    """Download finished batches into answers.csv.gz. With ``wait`` keep polling until done."""
    job_dir = Path(job_dir)
    state = _state(job_dir)
    client = _client(api_key)
    totals = {"succeeded": 0, "errored": 0, "pending_batches": 0}
    while True:
        open_batches = [b for b in state["batches"] if not b.get("collected")]
        still_running = 0
        for entry in open_batches:
            batch = client.messages.batches.retrieve(entry["id"])
            if batch.processing_status != "ended":
                still_running += 1
                print(f"  batch {entry['id']}: {batch.processing_status} ({batch.request_counts.processing} processing)")
                continue
            rows = []
            usage_in = usage_out = 0
            for result in client.messages.batches.results(entry["id"]):
                if result.result.type != "succeeded":
                    totals["errored"] += 1
                    continue
                message = result.result.message
                if getattr(message, "stop_reason", None) in ("refusal", "max_tokens"):
                    totals["errored"] += 1
                    continue
                text = next((b.text for b in message.content if b.type == "text"), "")
                rows.append({"custom_id": result.custom_id, "answer_json": text})
                usage_in += message.usage.input_tokens
                usage_out += message.usage.output_tokens
            if rows:
                path = job_dir / "answers.csv.gz"
                pd.DataFrame(rows).to_csv(path, mode="a", header=not path.is_file(), index=False, compression="gzip")
            totals["succeeded"] += len(rows)
            entry.update(collected=True, input_tokens=usage_in, output_tokens=usage_out)
            _save_state(job_dir, state)
            print(f"  batch {entry['id']}: {len(rows)} answers saved ({usage_in:,} in / {usage_out:,} out tokens)")
        totals["pending_batches"] = still_running
        if not wait or still_running == 0:
            return totals
        time.sleep(poll_seconds)


def spent_usd(job_dir: Path) -> float:
    """Actual cost so far from recorded token usage (batch prices)."""
    state = _state(Path(job_dir))
    tin = sum(b.get("input_tokens", 0) for b in state["batches"])
    tout = sum(b.get("output_tokens", 0) for b in state["batches"])
    return round((tin / 1e6 * PRICE_INPUT + tout / 1e6 * PRICE_OUTPUT) * BATCH_DISCOUNT, 2)
