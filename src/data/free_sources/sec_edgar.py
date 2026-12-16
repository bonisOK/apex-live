"""As-reported quarterly fundamentals from SEC EDGAR XBRL "company facts" (free, no key).

Why this source: every number carries ``filed``, the date the 10-Q/10-K reached the SEC.
Using that date (instead of the fiscal period end, as the old SimFin path did) removes the
fundamentals look-ahead. XBRL became mandatory in 2009-2011, so history starts around 2009.

SEC rules for automated access: at most 10 requests/second and a User-Agent that names you
and gives a contact email. Set SEC_USER_AGENT in .env, for example
``SEC_USER_AGENT=Your Name your.email@example.com``.

How values are built (point-in-time):
- For each (concept, start, end) we keep the value from the EARLIEST filing, i.e. as first
  reported. Later restatements are ignored.
- 10-Qs report cash-flow items year-to-date and 10-Ks report full years, so quarterly values
  for additive items are derived as YTD(end) - YTD(previous quarter end, same start). The
  derived value's ``filed`` is the later of the two filings.
- ``available_date`` in the wide table is the period's own report: the ``filed`` date that
  supplies the most numbers (ties -> earliest). Numbers first published later than that (e.g.
  as prior-year comparatives a year on) are left out of the row, so nothing is look-ahead and
  the row is not held back a year by one late number.

Delisted companies: the SEC ticker list only maps current tickers to CIKs. For old tickers,
add rows to ``data/raw/free/cik_overrides.csv`` (columns ticker,cik). The downloader writes
``fundamentals_unmapped.csv`` listing tickers it could not map.
"""

from __future__ import annotations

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

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
REPORT_FORMS = ("10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT", "10-QT")

# output column -> (kind, unit, [us-gaap tags in priority order])
# kind: "flow" = additive over time (derive quarters from YTD), "ratio" = per-share/avg
# (direct quarterly values only), "stock" = balance-sheet level at period end.
CONCEPTS: dict[str, tuple[str, str, list[str]]] = {
    "revenue": ("flow", "USD", [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ]),
    "cost_of_revenue": ("flow", "USD", ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"]),
    "gross_profit": ("flow", "USD", ["GrossProfit"]),
    "sga_expense": ("flow", "USD", ["SellingGeneralAndAdministrativeExpense"]),
    "rd_expense": ("flow", "USD", ["ResearchAndDevelopmentExpense"]),
    "operating_income": ("flow", "USD", ["OperatingIncomeLoss"]),
    "interest_expense": ("flow", "USD", ["InterestExpense", "InterestExpenseNonoperating"]),
    "income_tax": ("flow", "USD", ["IncomeTaxExpenseBenefit"]),
    "net_income": ("flow", "USD", ["NetIncomeLoss", "ProfitLoss"]),
    "depreciation": ("flow", "USD", [
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
    ]),
    "operating_cash_flow": ("flow", "USD", [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ]),
    "capex": ("flow", "USD", ["PaymentsToAcquirePropertyPlantAndEquipment"]),
    "buybacks": ("flow", "USD", ["PaymentsForRepurchaseOfCommonStock"]),
    "dividends_paid": ("flow", "USD", ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"]),
    "eps_diluted": ("ratio", "USD/shares", ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"]),
    "diluted_shares": ("ratio", "shares", ["WeightedAverageNumberOfDilutedSharesOutstanding"]),
    "total_assets": ("stock", "USD", ["Assets"]),
    "current_assets": ("stock", "USD", ["AssetsCurrent"]),
    "total_liabilities": ("stock", "USD", ["Liabilities"]),
    "current_liabilities": ("stock", "USD", ["LiabilitiesCurrent"]),
    "equity": ("stock", "USD", [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ]),
    "retained_earnings": ("stock", "USD", ["RetainedEarningsAccumulatedDeficit"]),
    "cash": ("stock", "USD", [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ]),
    "receivables": ("stock", "USD", ["AccountsReceivableNetCurrent"]),
    "ppe_net": ("stock", "USD", ["PropertyPlantAndEquipmentNet"]),
    "long_term_debt": ("stock", "USD", ["LongTermDebtNoncurrent", "LongTermDebt"]),
}

QUARTER_DAYS = (80, 100)


def _facts_frame(company_facts: dict, tag: str, unit: str) -> pd.DataFrame:
    concept = company_facts.get("facts", {}).get("us-gaap", {}).get(tag)
    if not concept:
        return pd.DataFrame()
    rows = concept.get("units", {}).get(unit, [])
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    if "form" not in frame.columns or "filed" not in frame.columns:
        return pd.DataFrame()
    frame = frame.loc[frame["form"].isin(REPORT_FORMS)].copy()
    if frame.empty:
        return frame
    frame["end"] = pd.to_datetime(frame["end"])
    frame["filed"] = pd.to_datetime(frame["filed"])
    if "start" in frame.columns:
        frame["start"] = pd.to_datetime(frame["start"])
    else:
        frame["start"] = pd.NaT
    frame["tag"] = tag
    return frame.loc[:, ["tag", "start", "end", "val", "filed", "form", "accn"]]


def _first_reported(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return (
        frame.sort_values("filed", kind="stable")
        .drop_duplicates(subset=keys, keep="first")
        .reset_index(drop=True)
    )


def quarterly_flow(frame: pd.DataFrame, derive: bool = True) -> pd.DataFrame:
    """Facts for one tag -> one row per quarter end with columns end, value, filed, derived."""
    if frame.empty or frame["start"].isna().all():
        return pd.DataFrame(columns=["end", "value", "filed", "derived"])
    facts = _first_reported(frame.dropna(subset=["start"]), ["start", "end"])
    facts["days"] = (facts["end"] - facts["start"]).dt.days + 1
    lo, hi = QUARTER_DAYS
    direct = facts.loc[facts["days"].between(lo, hi)]
    out = {
        row.end: (float(row.val), row.filed, False)
        for row in direct.sort_values("filed").itertuples(index=False)
    }
    if derive:
        by_start = {start: grp.set_index("end") for start, grp in facts.groupby("start")}
        for row in facts.loc[facts["days"] > hi].itertuples(index=False):
            if row.end in out:
                continue
            same_start = by_start[row.start]
            gap = (row.end - same_start.index).days
            prev = same_start.loc[(gap >= lo) & (gap <= hi)]
            if len(prev) == 1:
                prev_row = prev.iloc[0]
                out[row.end] = (
                    float(row.val) - float(prev_row["val"]),
                    max(row.filed, prev_row["filed"]),
                    True,
                )
    result = pd.DataFrame(
        [(end, v, f, d) for end, (v, f, d) in out.items()],
        columns=["end", "value", "filed", "derived"],
    )
    return result.sort_values("end").reset_index(drop=True)


def stock_values(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=["end", "value", "filed", "derived"])
    facts = _first_reported(frame, ["end"])
    return pd.DataFrame(
        {"end": facts["end"], "value": facts["val"].astype(float), "filed": facts["filed"], "derived": False}
    ).sort_values("end").reset_index(drop=True)


def extract_concepts(company_facts: dict, ticker: str, start_date: str | None = None) -> pd.DataFrame:
    """Long table: ticker, cik, concept, tag, period_end, value, filed, derived."""
    cik = int(company_facts.get("cik", 0) or 0)
    pieces = []
    for name, (kind, unit, tags) in CONCEPTS.items():
        chosen = None
        for tag in tags:
            facts = _facts_frame(company_facts, tag, unit)
            if facts.empty:
                continue
            values = stock_values(facts) if kind == "stock" else quarterly_flow(facts, derive=kind == "flow")
            if values.empty:
                continue
            values = values.assign(tag=tag)
            # Companies switch tags over time (e.g. Revenues -> RevenueFromContract...).
            # Fill gaps from lower-priority tags instead of picking just one.
            if chosen is None:
                chosen = values
            else:
                extra = values.loc[~values["end"].isin(chosen["end"])]
                chosen = pd.concat([chosen, extra], ignore_index=True)
        if chosen is not None:
            pieces.append(chosen.assign(concept=name))
    if not pieces:
        return pd.DataFrame(columns=["ticker", "cik", "concept", "tag", "period_end", "value", "filed", "derived"])
    long = pd.concat(pieces, ignore_index=True).rename(columns={"end": "period_end"})
    if start_date:
        long = long.loc[long["period_end"] >= pd.Timestamp(start_date)]
    long.insert(0, "cik", cik)
    long.insert(0, "ticker", ticker)
    long["period_end"] = long["period_end"].dt.strftime("%Y-%m-%d")
    long["filed"] = pd.to_datetime(long["filed"]).dt.strftime("%Y-%m-%d")
    return long.loc[:, ["ticker", "cik", "concept", "tag", "period_end", "value", "filed", "derived"]] \
        .sort_values(["concept", "period_end"]).reset_index(drop=True)


def to_wide(long: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, period_end) with one column per concept and available_date.

    Only period ends that have at least one flow value (a real reporting quarter) are kept,
    which drops stray balance-sheet dates such as acquisition dates.
    """
    if long.empty:
        return pd.DataFrame(columns=["ticker", "cik", "period_end", "available_date"])
    flow_names = [n for n, (k, _, _) in CONCEPTS.items() if k != "stock"]
    quarter_keys = long.loc[long["concept"].isin(flow_names), ["ticker", "period_end"]].drop_duplicates()
    data = long.merge(quarter_keys, on=["ticker", "period_end"], how="inner")
    # Date each quarter by its own report: the filing date that supplies the most numbers
    # (ties -> earliest). Numbers first reported later (e.g. as a prior-year comparative in a
    # filing a year on) are dropped from that row, so the row is neither stale nor look-ahead.
    keys = ["ticker", "cik", "period_end"]
    counts = data.groupby(keys + ["filed"]).size().rename("n").reset_index()
    counts = counts.sort_values(keys + ["n", "filed"], ascending=[True, True, True, False, True])
    primary = counts.drop_duplicates(keys)[keys + ["filed"]].rename(columns={"filed": "available_date"})
    data = data.merge(primary, on=keys, how="left")
    data = data.loc[data["filed"] <= data["available_date"]]
    wide = data.pivot_table(index=keys, columns="concept", values="value", aggfunc="first")
    available = primary.set_index(keys)["available_date"]
    wide = wide.join(available).reset_index()
    ordered = ["ticker", "cik", "period_end", "available_date"] + [c for c in CONCEPTS if c in wide.columns]
    return wide.loc[:, ordered].sort_values(["ticker", "period_end"]).reset_index(drop=True)


def parse_ticker_map(payload: dict) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for entry in payload.values():
        ticker = str(entry.get("ticker", "")).upper().replace(".", "-")
        if ticker and ticker not in mapping:
            mapping[ticker] = int(entry["cik_str"])
    return mapping


def normalise_ticker(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-")


@dataclass
class EdgarDownloader:
    user_agent: str
    out_dir: Path
    start_date: str = "2009-01-01"
    min_interval_seconds: float = 0.15
    _limiter: RateLimiter = field(init=False)

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        self._limiter = RateLimiter(self.min_interval_seconds)

    @classmethod
    def from_env(cls, env_file: str | Path, out_dir: Path, **kwargs) -> "EdgarDownloader":
        agent = get_secret("SEC_USER_AGENT", env_file)
        if not agent:
            raise SystemExit(
                "SEC_USER_AGENT is missing. The SEC asks automated tools to say who they are. "
                f"Add a line like  SEC_USER_AGENT=Your Name your.email@example.com  to {env_file}"
            )
        if "@" not in agent:
            print("Note: SEC_USER_AGENT has no contact email; the SEC may refuse requests (HTTP 403).")
        return cls(user_agent=agent, out_dir=out_dir, **kwargs)

    @property
    def per_ticker_dir(self) -> Path:
        return self.out_dir / "fundamentals"

    def _get(self, url: str) -> dict:
        self._limiter.wait()
        return fetch_json(url, headers={"User-Agent": self.user_agent, "Accept-Encoding": "identity"})

    def ticker_map(self) -> dict[str, int]:
        mapping = parse_ticker_map(self._get(TICKER_MAP_URL))
        overrides = self.out_dir / "cik_overrides.csv"
        if overrides.is_file():
            extra = pd.read_csv(overrides, dtype={"ticker": str})
            for row in extra.itertuples(index=False):
                mapping[normalise_ticker(row.ticker)] = int(row.cik)
        return mapping

    def download(self, tickers: list[str]) -> dict[str, int]:
        self.per_ticker_dir.mkdir(parents=True, exist_ok=True)
        mapping = self.ticker_map()
        counts = {"saved": 0, "already_had": 0, "unmapped": 0, "failed": 0}
        unmapped = []
        for ticker in tickers:
            path = self.per_ticker_dir / f"{ticker}.csv"
            if path.is_file():
                counts["already_had"] += 1
                continue
            cik = mapping.get(normalise_ticker(ticker))
            if cik is None:
                unmapped.append(ticker)
                counts["unmapped"] += 1
                continue
            try:
                facts = self._get(COMPANY_FACTS_URL.format(cik=cik))
            except NotFoundError:
                unmapped.append(ticker)
                counts["unmapped"] += 1
                continue
            except DownloadError as exc:
                counts["failed"] += 1
                print(f"  {ticker}: failed ({exc})")
                continue
            long = extract_concepts(facts, ticker, start_date=self.start_date)
            long.to_csv(path, index=False)
            counts["saved"] += 1
            quarters = long["period_end"].nunique() if not long.empty else 0
            print(f"  {ticker} (CIK {cik}): {quarters} period ends, {len(long)} values")
        pd.DataFrame({"ticker": unmapped}).to_csv(self.out_dir / "fundamentals_unmapped.csv", index=False)
        return counts


def combine(per_ticker_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    files = sorted(Path(per_ticker_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No fundamentals files in {per_ticker_dir}")
    long = pd.concat((pd.read_csv(f, dtype={"ticker": str}) for f in files), ignore_index=True)
    long_path = out_dir / "fundamentals_facts.csv"
    wide_path = out_dir / "fundamentals_quarterly.csv"
    long.to_csv(long_path, index=False)
    to_wide(long).to_csv(wide_path, index=False)
    return long_path, wide_path
