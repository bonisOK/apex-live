"""Build data/cleaned/sentiment.csv: a daily CNN-style Fear & Greed score.

Usage (from the code folder):
    python scripts/build_fear_greed.py \
        --prices data/raw/free/prices_daily.csv \
        --fred-dir data/raw/free/fred \
        --out data/cleaned/sentiment.csv

* FRED series (VIXCLS, BAMLH0A0HYM2, BAA10Y, DGS10) are read from --fred-dir as
  <SERIES_ID>.csv (date,value). Missing ones are downloaded from FRED (no key needed)
  and saved there, unless --no-download is given.
* --prices is optional. Without it only the volatility and junk-bond parts can be built
  (momentum, strength, breadth and safe-haven need stock prices). The fg_components column
  says how many parts went into each day's score.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.fear_greed import build_fear_greed, load_fred_series  # noqa: E402
from src.data.feature_engineering import load_price_panel  # noqa: E402

FRED_SERIES = ["VIXCLS", "BAMLH0A0HYM2", "BAA10Y", "DGS10"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prices", type=Path, default=None, help="daily price file (optional)")
    parser.add_argument("--fred-dir", type=Path, default=Path("data/raw/free/fred"))
    parser.add_argument("--out", type=Path, default=Path("data/cleaned/sentiment.csv"))
    parser.add_argument("--start", default="1995-01-01", help="first date to keep in the output")
    parser.add_argument("--window", type=int, default=504, help="percentile look-back, trading days")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)

    fred = {}
    for series_id in FRED_SERIES:
        try:
            fred[series_id] = load_fred_series(
                series_id, cache_dir=args.fred_dir, download=not args.no_download
            )
            series = fred[series_id]
            span = f"{series.index.min():%Y-%m-%d} to {series.index.max():%Y-%m-%d}" if len(series) else "empty"
            print(f"FRED {series_id}: {len(series)} rows, {span}")
        except Exception as exc:  # network or parse problems should not stop the other parts
            print(f"FRED {series_id}: skipped ({exc})")

    prices = None
    if args.prices is not None:
        prices = load_price_panel(args.prices)
        print(f"Prices: {prices['ticker'].nunique()} tickers, {prices['date'].min():%Y-%m-%d} to {prices['date'].max():%Y-%m-%d}")

    result = build_fear_greed(prices=prices, fred=fred, window=args.window)
    result = result.loc[result["date"] >= args.start]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False, float_format="%.4f")
    print(f"Wrote {len(result)} rows to {args.out}")
    print(result["fg_components"].value_counts().sort_index().rename("days by parts used").to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
