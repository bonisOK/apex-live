"""Free downloads for the industry trend inputs (stdlib + pandas).

- SIC code per company: SEC EDGAR submissions API, one small JSON per CIK
  (https://data.sec.gov/submissions/CIK##########.json, field ``sic``). Needs the same
  SEC_USER_AGENT as the fundamentals downloader. The SEC only gives the CURRENT SIC code;
  for large S&P 500 companies it rarely changes, which we accept as a known limitation.
- Fama-French 49 industry definitions (SIC ranges): Ken French data library, Siccodes49.zip.
  If this download fails the builder falls back to the built-in Fama-French 12 definitions.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from src.data.free_sources.http import DownloadError, NotFoundError, RateLimiter, fetch_bytes, fetch_json
from src.data.industry import parse_siccodes

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SICCODES49_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes49.zip"


def download_ff49_definitions(out_path: Path) -> Path:
    """Download Siccodes49.zip and save the parsed SIC ranges as CSV."""
    payload = fetch_bytes(SICCODES49_URL)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        name = next(n for n in archive.namelist() if n.lower().endswith(".txt"))
        text = archive.read(name).decode("latin-1")
    ranges = parse_siccodes(text)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ranges.to_csv(out_path, index=False)
    return out_path


def fetch_sic_codes(
    ticker_cik: pd.DataFrame,
    out_path: Path,
    *,
    user_agent: str,
    min_interval_seconds: float = 0.15,
) -> dict[str, int]:
    """Fetch SIC codes for (ticker, cik) pairs, resuming from an existing ``out_path``."""
    existing = pd.read_csv(out_path, dtype={"ticker": str}) if out_path.is_file() else pd.DataFrame(
        columns=["ticker", "cik", "sic", "sic_description"]
    )
    have = set(existing["ticker"].astype(str))
    limiter = RateLimiter(min_interval_seconds)
    rows: list[dict] = []
    counts = {"saved": 0, "already_had": 0, "failed": 0}
    pairs = ticker_cik.dropna(subset=["cik"]).drop_duplicates("ticker")
    for row in pairs.itertuples(index=False):
        ticker = str(row.ticker)
        if ticker in have:
            counts["already_had"] += 1
            continue
        cik = int(row.cik)
        limiter.wait()
        try:
            data = fetch_json(
                SUBMISSIONS_URL.format(cik=cik),
                headers={"User-Agent": user_agent, "Accept-Encoding": "identity"},
            )
        except (NotFoundError, DownloadError) as exc:
            print(f"  {ticker} (CIK {cik}): failed: {exc}")
            counts["failed"] += 1
            continue
        sic = pd.to_numeric(data.get("sic"), errors="coerce")
        rows.append({"ticker": ticker, "cik": cik, "sic": sic, "sic_description": data.get("sicDescription")})
        counts["saved"] += 1
        if len(rows) % 50 == 0:
            _write(existing, rows, out_path)
    _write(existing, rows, out_path)
    return counts


def _write(existing: pd.DataFrame, rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True) if rows else existing
    combined.drop_duplicates("ticker", keep="last").to_csv(out_path, index=False)
