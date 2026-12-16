"""Downloaders for the free long-history data setup (chosen 2026-12-07).

Sources and what they replace:
- ``sp500_membership``: historical S&P 500 members since 1996 (GitHub, hanshof/sp500_constituents).
  Fixes survivorship bias (the old setup used today's S&P 100 list for every date).
- ``tiingo``: daily split/dividend-adjusted prices, 30+ years (free plan, needs TIINGO_API_KEY).
  Replaces SimFin share prices.
- ``sec_edgar``: as-reported quarterly fundamentals from SEC XBRL (about 2009 onward), with the
  date each number was filed. Replaces SimFin fundamentals and removes the fundamentals look-ahead.
- ``fred``: macro series, plus VIX and credit spreads, from FRED. With FRED_API_KEY it can also
  fetch first-release values from ALFRED, which removes the macro look-ahead.
- ``fnspid``: S&P 500 news headlines 1999-2023 from the FNSPID dataset (Hugging Face).
  Replaces Alpha Vantage news.

Everything writes plain CSVs under ``data/raw/free/``. Nothing here changes the existing
preparers; wiring these files into preprocessing is a separate step.
"""
