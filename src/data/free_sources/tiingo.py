"""Daily adjusted prices from Tiingo's free plan (needs TIINGO_API_KEY in .env).

Free-plan limits (Dec 2026): 50 requests/hour, 1,000/day, 500 unique tickers/month,
1 GB/month. One request returns a ticker's whole history, so the downloader:
- waits 75 s between requests by default (stays under 50/hour),
- saves one CSV per ticker and skips tickers already saved, so you can stop and re-run,
- stops after ``max_tickers`` new tickers (default 450) to stay under the monthly cap.

Output columns match the old SimFin price file: Ticker, Date, Adj. Close, plus
Close, Open, High, Low, Volume, Dividend, Split Factor.
"""

from __future__ import annotations

import json
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.data.free_sources.http import (
    DownloadError,
    NotFoundError,
    RateLimiter,
    fetch_json,
    get_secret,
)

BASE_URL = "https://api.tiingo.com/tiingo/daily"
PRICE_COLUMNS = {
    "date": "Date",
    "adjClose": "Adj. Close",
    "close": "Close",
    "open": "Open",
    "high": "High",
    "low": "Low",
    "volume": "Volume",
    "divCash": "Dividend",
    "splitFactor": "Split Factor",
}


def to_tiingo_symbol(ticker: str) -> str:
    """S&P list style (BRK.B, BF-B) -> Tiingo style (brk-b)."""
    return ticker.strip().replace(".", "-").replace("/", "-").lower()


def parse_prices(ticker: str, rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["Ticker", *PRICE_COLUMNS.values()])
    frame = pd.DataFrame(rows)
    missing = [c for c in ("date", "adjClose") if c not in frame.columns]
    if missing:
        raise DownloadError(f"Tiingo answer for {ticker} lacks {missing}")
    frame = frame.loc[:, [c for c in PRICE_COLUMNS if c in frame.columns]].rename(columns=PRICE_COLUMNS)
    frame["Date"] = pd.to_datetime(frame["Date"]).dt.strftime("%Y-%m-%d")
    frame.insert(0, "Ticker", ticker)
    return frame.drop_duplicates("Date").sort_values("Date").reset_index(drop=True)


@dataclass
class TiingoDownloader:
    api_key: str
    out_dir: Path
    start_date: str = "1996-01-01"
    min_interval_seconds: float = 75.0
    _limiter: RateLimiter = field(init=False)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self._limiter = RateLimiter(self.min_interval_seconds)

    @classmethod
    def from_env(cls, env_file: str | Path, out_dir: Path, **kwargs) -> "TiingoDownloader":
        key = get_secret("TIINGO_API_KEY", env_file)
        if not key:
            raise SystemExit(
                "TIINGO_API_KEY is missing. Get a free token at tiingo.com (Account > API > Token) "
                f"and add the line TIINGO_API_KEY=... to {env_file}"
            )
        return cls(api_key=key, out_dir=out_dir, **kwargs)

    @property
    def prices_dir(self) -> Path:
        return self.out_dir / "prices"

    @property
    def status_path(self) -> Path:
        return self.out_dir / "prices_status.json"

    def _load_status(self) -> dict[str, str]:
        if self.status_path.is_file():
            return json.loads(self.status_path.read_text(encoding="utf-8"))
        return {}

    def _save_status(self, status: dict[str, str]) -> None:
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.status_path.write_text(json.dumps(status, indent=1, sort_keys=True), encoding="utf-8")

    def fetch(self, ticker: str) -> pd.DataFrame:
        symbol = to_tiingo_symbol(ticker)
        query = urllib.parse.urlencode({"startDate": self.start_date, "token": self.api_key})
        self._limiter.wait()
        rows = fetch_json(
            f"{BASE_URL}/{urllib.parse.quote(symbol)}/prices?{query}",
            headers={"Content-Type": "application/json"},
        )
        if isinstance(rows, dict):  # error payloads come back as {"detail": "..."}
            raise DownloadError(f"Tiingo error for {ticker}: {rows.get('detail', rows)}")
        return parse_prices(ticker, rows)

    def download(self, tickers: list[str], max_tickers: int = 450, retry_failed: bool = False) -> dict[str, int]:
        """Download missing tickers. Returns counts of saved/skipped/not_found/failed."""
        self.prices_dir.mkdir(parents=True, exist_ok=True)
        status = self._load_status()
        counts = {"saved": 0, "already_had": 0, "not_found": 0, "failed": 0}
        new_requests = 0
        for ticker in tickers:
            path = self.prices_dir / f"{ticker}.csv"
            previous = status.get(ticker)
            if path.is_file() or (previous == "not_found" and not retry_failed):
                counts["already_had" if path.is_file() else "not_found"] += 1
                continue
            if previous == "failed" and not retry_failed:
                counts["failed"] += 1
                continue
            if new_requests >= max_tickers:
                print(f"Reached {max_tickers} new tickers this run (free plan: 500 unique/month). Re-run next month.")
                break
            new_requests += 1
            try:
                prices = self.fetch(ticker)
            except NotFoundError:
                status[ticker] = "not_found"
                counts["not_found"] += 1
                print(f"  {ticker}: not on Tiingo")
            except DownloadError as exc:
                status[ticker] = "failed"
                counts["failed"] += 1
                print(f"  {ticker}: failed ({exc})")
            else:
                if prices.empty:
                    status[ticker] = "not_found"
                    counts["not_found"] += 1
                    print(f"  {ticker}: no rows")
                else:
                    prices.to_csv(path, index=False)
                    status[ticker] = "ok"
                    counts["saved"] += 1
                    print(f"  {ticker}: {len(prices)} days {prices['Date'].iloc[0]} to {prices['Date'].iloc[-1]}")
            self._save_status(status)
        return counts


def combine(prices_dir: Path, output: Path) -> Path:
    """Merge per-ticker files into one long CSV (like the old us-shareprices-daily.csv)."""
    files = sorted(Path(prices_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No price files in {prices_dir}")
    combined = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output, index=False)
    return output
