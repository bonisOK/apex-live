"""SEC EDGAR filing lists and filing text (free, no key) for the company "story" inputs.

Two things come from here:

1. The filing list of every company (``submissions`` API). It gives each filing's form,
   exact acceptance time and, for 8-Ks, the item numbers (2.05 restructuring, 4.02
   restatement, 5.02 officer change, ...). Item numbers alone give the event flags, no
   document download needed.
2. The text of 10-K and 10-Q filings, cut down to the two sections the story card needs:
   Management's Discussion and Analysis (MD&A) and Risk Factors. Only those sections are
   kept (capped in length, gzipped), never the whole document.

Point in time: a filing is usable from the day AFTER its SEC acceptance time
(``available_date``), so a filing accepted at 17:30 is never used for that day's decision.

SEC rules for automated access: at most 10 requests/second and a User-Agent with a contact
email (SEC_USER_AGENT in .env, same as the fundamentals downloader).
"""

from __future__ import annotations

import gzip
import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.data.free_sources.http import DownloadError, NotFoundError, RateLimiter, fetch_bytes

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

STORY_FORMS = ("10-K", "10-Q", "10-K405", "10-KT", "10-QT")
EVENT_FORMS = ("8-K",)
SECTION_CHAR_CAP = 40_000  # per section kept on disk (~10k tokens)

INDEX_COLUMNS = [
    "ticker",
    "cik",
    "company_name",
    "form",
    "accession",
    "filing_date",
    "acceptance",
    "available_date",
    "report_date",
    "items",
    "primary_document",
]


# ---------------------------------------------------------------------------
# Filing index
# ---------------------------------------------------------------------------


def _rows_from_block(block: dict) -> list[dict]:
    keys = ["accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form", "items", "primaryDocument"]
    n = len(block.get("accessionNumber", []))
    rows = []
    for i in range(n):
        rows.append({k: (block.get(k) or [None] * n)[i] for k in keys})
    return rows


def parse_submissions(payload: dict, pages: Iterable[dict] = ()) -> pd.DataFrame:
    """Flatten a submissions JSON (+ its older pages) into one row per filing."""
    rows = _rows_from_block(payload.get("filings", {}).get("recent", {}))
    for page in pages:
        rows.extend(_rows_from_block(page))
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=INDEX_COLUMNS)
    frame = frame.rename(
        columns={
            "accessionNumber": "accession",
            "filingDate": "filing_date",
            "reportDate": "report_date",
            "acceptanceDateTime": "acceptance",
            "primaryDocument": "primary_document",
        }
    )
    frame["company_name"] = payload.get("name", "")
    frame["filing_date"] = pd.to_datetime(frame["filing_date"], errors="coerce")
    acceptance = pd.to_datetime(frame["acceptance"], errors="coerce", utc=True).dt.tz_convert(None)
    frame["acceptance"] = acceptance.fillna(frame["filing_date"])
    # Usable from the next calendar day: never on the day of release.
    frame["available_date"] = frame["acceptance"].dt.normalize() + pd.Timedelta(days=1)
    frame["report_date"] = pd.to_datetime(frame["report_date"], errors="coerce")
    frame["items"] = frame["items"].fillna("").astype(str)
    return frame


def company_name_variants(name: str, former_names: Iterable[str] = ()) -> list[str]:
    """Names to hide from the LLM: legal name, name without suffix and a short name.

    The ticker is handled separately by ``anonymise`` (exact case only)."""
    generic = {
        "american", "general", "first", "united", "national", "international", "global",
        "the", "new", "west", "east", "north", "south", "southern", "northern", "western",
        "eastern", "bank", "capital", "financial", "energy", "health", "data", "digital",
    }
    suffix = re.compile(
        r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|holdings?|"
        r"group|n\.?v|s\.?a|ag|se|trust|the|de|/de/|/md/|/new/|class [a-c])\b\.?",
        re.IGNORECASE,
    )
    variants: set[str] = set()
    for raw in [name, *former_names]:
        if not raw:
            continue
        raw = re.sub(r"/[A-Z]{2,3}/?$", "", raw.strip()).strip()
        variants.add(raw)
        cleaned = re.sub(r"\s+", " ", suffix.sub(" ", raw.replace(",", " ").replace("&", " & "))).strip(" .&-")
        if len(cleaned) >= 3:
            variants.add(cleaned)
        words = cleaned.split()
        if words and len(words[0]) >= 4 and words[0].lower() not in generic:
            variants.add(words[0])
    return sorted(variants, key=len, reverse=True)


def anonymise(text: str, names: Iterable[str], ticker: str = "", placeholder: str = "the Company") -> str:
    """Replace company names (whole words, any case) and the ticker (exact case) with a placeholder.

    Possessives ("Intel's") are covered because the match stops at the apostrophe."""
    out = text
    for name in names:
        if name:
            out = re.sub(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])", placeholder, out, flags=re.IGNORECASE)
    if ticker and len(ticker) >= 2:
        # Exact case only, so tickers like "ALL" or "ON" don't hit ordinary words.
        out = re.sub(rf"(?<![A-Za-z0-9$]){re.escape(ticker.upper())}(?![A-Za-z0-9])", placeholder, out)
        out = out.replace(f"${ticker.upper()}", placeholder)
    return out


# ---------------------------------------------------------------------------
# Section extraction
# ---------------------------------------------------------------------------

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"[ \t\r\f\v\xa0]+")


def html_to_text(raw: bytes | str) -> str:
    """Very small HTML -> text: drop scripts/styles/hidden XBRL header, tags, entities."""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    text = re.sub(r"(?is)<(script|style|ix:header|head)\b.*?</\1>", " ", text)
    text = re.sub(r"(?i)<\s*(br|/p|/div|/tr|/li|/h\d)\b[^>]*>", "\n", text)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    text = _WS.sub(" ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


# (start pattern, end pattern) per form and section. Headings vary a lot across companies,
# so the extractor tries every start match and keeps the longest start->end span: the table
# of contents gives a tiny span, the real section a long one.
_SECTION_PATTERNS: dict[tuple[str, str], tuple[str, str]] = {
    ("10-K", "mdna"): (
        r"item\s*7\s*[\.\:\-–—]?\s*management[’'`s]*\s+discussion",
        r"item\s*7a\s*[\.\:\-–—]?\s*quantitative|item\s*8\s*[\.\:\-–—]?\s*financial\s+statements",
    ),
    ("10-K", "risk"): (
        r"item\s*1a\s*[\.\:\-–—]?\s*risk\s+factors",
        r"item\s*1b\s*[\.\:\-–—]?\s*unresolved|item\s*1c\s*[\.\:\-–—]?\s*cybersecurity|item\s*2\s*[\.\:\-–—]?\s*properties",
    ),
    ("10-K", "business"): (
        r"item\s*1\s*[\.\:\-–—]?\s*business\b",
        r"item\s*1a\s*[\.\:\-–—]?\s*risk\s+factors|item\s*1b\s*[\.\:\-–—]?\s*unresolved|item\s*2\s*[\.\:\-–—]?\s*properties",
    ),
    ("10-Q", "mdna"): (
        r"item\s*2\s*[\.\:\-–—]?\s*management[’'`s]*\s+discussion",
        r"item\s*3\s*[\.\:\-–—]?\s*quantitative|item\s*4\s*[\.\:\-–—]?\s*controls",
    ),
    ("10-Q", "risk"): (
        r"item\s*1a\s*[\.\:\-–—]?\s*risk\s+factors",
        r"item\s*2\s*[\.\:\-–—]?\s*unregistered|item\s*3\s*[\.\:\-–—]?\s*defaults|item\s*5\s*[\.\:\-–—]?\s*other|item\s*6\s*[\.\:\-–—]?\s*exhibits",
    ),
}


def base_form(form: str) -> str:
    form = str(form).upper()
    return "10-K" if form.startswith("10-K") else "10-Q" if form.startswith("10-Q") else form


# Fallback for "cross-reference" layouts (e.g. Intel, GE): the Item list only points to page
# numbers and the real section sits elsewhere under a plain heading without an item number.
_FALLBACK_PATTERNS: dict[str, tuple[str, str]] = {
    "mdna": (
        r"management[’'`s]*\s+discussion\s+and\s+analysis",
        r"quantitative\s+and\s+qualitative\s+disclosures|financial\s+statements\s+and\s+supplementary|"
        r"consolidated\s+statements\s+of\s+(?:income|operations)|controls\s+and\s+procedures",
    ),
    "risk": (
        r"risk\s+factors",
        r"unresolved\s+staff\s+comments|legal\s+proceedings|unregistered\s+sales|"
        r"management[’'`s]*\s+discussion\s+and\s+analysis|properties\b|cybersecurity\b",
    ),
}
MIN_SECTION_CHARS = 2_000


def _longest_span(text: str, start_re: re.Pattern, end_re: re.Pattern, cap: int, min_gap: int = 0) -> str:
    best = ""
    for start in start_re.finditer(text):
        end = end_re.search(text, start.end() + min_gap)
        stop = end.start() if end else min(len(text), start.end() + cap * 2)
        span = text[start.start() : stop]
        if len(span) > len(best):
            best = span
    return best.strip()


def extract_section(text: str, form: str, section: str, cap: int = SECTION_CHAR_CAP) -> str:
    """Return the longest plausible span for ``section`` ('mdna' or 'risk'); '' if none.

    First the "Item 7. Management's Discussion..." style heading; if that only finds a short
    stub (a cross-reference index), fall back to the plain heading anywhere in the document.
    """
    patterns = _SECTION_PATTERNS.get((base_form(form), section))
    if not patterns:
        return ""
    start_re, end_re = (re.compile(p, re.IGNORECASE) for p in patterns)
    best = _longest_span(text, start_re, end_re, cap)
    if len(best) < MIN_SECTION_CHARS and section in _FALLBACK_PATTERNS:
        fb_start, fb_end = (re.compile(p, re.IGNORECASE) for p in _FALLBACK_PATTERNS[section])
        # min_gap skips end words that appear in the opening sentence of the section itself.
        fallback = _longest_span(text, fb_start, fb_end, cap, min_gap=300)
        if len(fallback) > len(best):
            best = fallback
    return best[:cap]


def extract_sections(raw: bytes | str, form: str, cap: int = SECTION_CHAR_CAP) -> dict[str, str]:
    text = html_to_text(raw)
    return {name: extract_section(text, form, name, cap) for name in ("mdna", "risk")}


# ---------------------------------------------------------------------------
# Downloader
# ---------------------------------------------------------------------------


@dataclass
class FilingDownloader:
    user_agent: str
    out_dir: Path
    start_date: str = "2009-01-01"
    min_interval_seconds: float = 0.12  # <= ~8 requests/second, under the SEC's 10/s
    _limiter: RateLimiter = field(init=False)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self._limiter = RateLimiter(self.min_interval_seconds)

    def _get(self, url: str) -> bytes:
        self._limiter.wait()
        return fetch_bytes(url, headers={"User-Agent": self.user_agent, "Accept-Encoding": "identity"}, timeout=90)

    def _drop_short_records(self, tickers: Iterable[str] | None) -> None:
        wanted = set(tickers) if tickers is not None else None
        dropped = 0
        for path in sorted(p for p in self.sections_dir.glob("*.jsonl.gz") if not p.name.startswith("._")):
            if wanted is not None and path.name.split(".")[0] not in wanted:
                continue
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                records = [json.loads(line) for line in handle if line.strip()]
            keep = [r for r in records if not is_short_record(r)]
            if len(keep) < len(records):
                dropped += len(records) - len(keep)
                tmp = path.with_suffix(".tmp")
                with gzip.open(tmp, "wt", encoding="utf-8") as handle:
                    for record in keep:
                        handle.write(json.dumps(record) + "\n")
                tmp.replace(path)
        print(f"  dropped {dropped} stub filings to fetch again")

    @property
    def index_path(self) -> Path:
        return self.out_dir / "filings_index.csv.gz"

    @property
    def sections_dir(self) -> Path:
        return self.out_dir / "filing_sections"

    def filing_index(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """One row per 10-K/10-Q/8-K since ``start_date`` for each (ticker, cik)."""
        frames = []
        for row in pairs.itertuples(index=False):
            try:
                payload = json.loads(self._get(SUBMISSIONS_URL.format(cik=int(row.cik))))
            except (NotFoundError, DownloadError) as exc:
                print(f"  {row.ticker}: no filing list ({exc})")
                continue
            pages = []
            for page in payload.get("filings", {}).get("files", []):
                if str(page.get("filingTo", "9999")) < self.start_date:
                    continue
                try:
                    pages.append(json.loads(self._get(SUBMISSIONS_PAGE_URL.format(name=page["name"]))))
                except DownloadError as exc:
                    print(f"  {row.ticker}: older page {page.get('name')} failed ({exc})")
            frame = parse_submissions(payload, pages)
            if frame.empty:
                continue
            frame["ticker"] = row.ticker
            frame["cik"] = int(row.cik)
            frame["former_names"] = "|".join(x.get("name", "") for x in payload.get("formerNames", []))
            keep = frame["form"].isin(STORY_FORMS + EVENT_FORMS) & (frame["filing_date"] >= self.start_date)
            frames.append(frame.loc[keep])
            print(f"  {row.ticker}: {int(keep.sum())} filings")
        index = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=INDEX_COLUMNS)
        index = index.drop_duplicates(["ticker", "accession"]).sort_values(["ticker", "acceptance"])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        index.to_csv(self.index_path, index=False, compression="gzip")
        return index

    def download_sections(
        self,
        index: pd.DataFrame,
        tickers: Iterable[str] | None = None,
        refetch_short: bool = False,
    ) -> dict[str, int]:
        """Fetch each 10-K/10-Q, keep MD&A + Risk Factors only. Resumable (one file per ticker).

        ``refetch_short`` re-downloads filings saved with a stub MD&A (or a stub 10-K risk
        section), e.g. from before the cross-reference fallback existed, and rewrites the file.
        """
        self.sections_dir.mkdir(parents=True, exist_ok=True)
        if refetch_short:
            self._drop_short_records(tickers)
        wanted = index.loc[index["form"].isin(STORY_FORMS)]
        if tickers is not None:
            wanted = wanted.loc[wanted["ticker"].isin(set(tickers))]
        counts = {"saved": 0, "already_had": 0, "failed": 0, "empty": 0}
        for ticker, group in wanted.groupby("ticker", sort=True):
            path = self.sections_dir / f"{ticker}.jsonl.gz"
            done = set()
            if path.is_file():
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    done = {json.loads(line)["accession"] for line in handle if line.strip()}
            todo = group.loc[~group["accession"].isin(done)]
            counts["already_had"] += len(group) - len(todo)
            if todo.empty:
                continue
            with gzip.open(path, "at", encoding="utf-8") as handle:
                for filing in todo.itertuples(index=False):
                    url = ARCHIVE_URL.format(
                        cik=int(filing.cik),
                        accession=str(filing.accession).replace("-", ""),
                        document=filing.primary_document,
                    )
                    try:
                        sections = extract_sections(self._get(url), filing.form)
                    except DownloadError as exc:
                        counts["failed"] += 1
                        print(f"  {ticker} {filing.accession}: failed ({exc})")
                        continue
                    if not sections["mdna"] and not sections["risk"]:
                        counts["empty"] += 1
                    record = {
                        "ticker": ticker,
                        "accession": filing.accession,
                        "form": filing.form,
                        "available_date": str(pd.Timestamp(filing.available_date).date()),
                        "report_date": None if pd.isna(filing.report_date) else str(pd.Timestamp(filing.report_date).date()),
                        **sections,
                    }
                    handle.write(json.dumps(record) + "\n")
                    counts["saved"] += 1
            print(f"  {ticker}: {len(todo)} filings fetched")
        return counts


def download_business(self, index: pd.DataFrame, tickers: Iterable[str] | None = None, cap: int = 8_000) -> dict[str, int]:
    """Fetch each 10-K and keep the opening of Item 1 "Business" (what the company does).

    Separate from download_sections so it can run beside it. Resumable; one file per ticker in
    filing_business/. Cross-reference filers without an "Item 1. Business" heading get "".
    """
    out_dir = self.out_dir / "filing_business"
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = index.loc[index["form"].map(base_form) == "10-K"]
    if tickers is not None:
        wanted = wanted.loc[wanted["ticker"].isin(set(tickers))]
    counts = {"saved": 0, "already_had": 0, "failed": 0, "empty": 0}
    for ticker, group in wanted.groupby("ticker", sort=True):
        path = out_dir / f"{ticker}.jsonl.gz"
        done = set()
        if path.is_file():
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                done = {json.loads(line)["accession"] for line in handle if line.strip()}
        todo = group.loc[~group["accession"].isin(done)]
        counts["already_had"] += len(group) - len(todo)
        if todo.empty:
            continue
        with gzip.open(path, "at", encoding="utf-8") as handle:
            for filing in todo.itertuples(index=False):
                url = ARCHIVE_URL.format(cik=int(filing.cik), accession=str(filing.accession).replace("-", ""), document=filing.primary_document)
                try:
                    text = extract_section(html_to_text(self._get(url)), filing.form, "business", cap)
                except DownloadError as exc:
                    counts["failed"] += 1
                    print(f"  {ticker} {filing.accession}: failed ({exc})")
                    continue
                counts["empty" if not text else "saved"] += 1
                record = {"ticker": ticker, "accession": filing.accession, "form": filing.form,
                          "available_date": str(pd.Timestamp(filing.available_date).date()), "business": text}
                handle.write(json.dumps(record) + "\n")
        print(f"  {ticker}: {len(todo)} 10-K business sections", flush=True)
    return counts


FilingDownloader.download_business = download_business


def read_business(out_dir: Path, tickers: Iterable[str] | None = None) -> pd.DataFrame:
    """Saved Item 1 Business openings (ticker, accession, form, available_date, business)."""
    rows = []
    wanted = set(tickers) if tickers is not None else None
    for path in sorted(p for p in (Path(out_dir) / "filing_business").glob("*.jsonl.gz") if not p.name.startswith("._")):
        if wanted is not None and path.name.split(".")[0] not in wanted:
            continue
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    frame = pd.DataFrame(rows, columns=["ticker", "accession", "form", "available_date", "business"])
    if not frame.empty:
        frame["available_date"] = pd.to_datetime(frame["available_date"])
        frame = frame.drop_duplicates(["ticker", "accession"]).sort_values(["ticker", "available_date"])
    return frame.reset_index(drop=True)


def is_short_record(record: dict) -> bool:
    """A saved filing whose MD&A (or 10-K Risk Factors) looks like a cross-reference stub."""
    short_mdna = len(str(record.get("mdna") or "")) < MIN_SECTION_CHARS
    short_risk = base_form(record.get("form", "")) == "10-K" and len(str(record.get("risk") or "")) < MIN_SECTION_CHARS
    return short_mdna or short_risk


def read_sections(sections_dir: Path, tickers: Iterable[str] | None = None) -> pd.DataFrame:
    """All saved sections as one frame (ticker, accession, form, available_date, mdna, risk)."""
    rows = []
    wanted = set(tickers) if tickers is not None else None
    for path in sorted(p for p in Path(sections_dir).glob("*.jsonl.gz") if not p.name.startswith("._")):
        if wanted is not None and path.name.split(".")[0] not in wanted:
            continue
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["available_date"] = pd.to_datetime(frame["available_date"])
        frame = frame.drop_duplicates(["ticker", "accession"]).sort_values(["ticker", "available_date"])
    return frame.reset_index(drop=True)
