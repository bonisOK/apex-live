#!/bin/bash
# Keeps the job's working data between runs on the orphan branch `data` (one commit, force-pushed).
# Holds: price history per ticker (Yahoo), SEC fundamentals per ticker, FRED series, S&P 500 membership,
# FinBERT news SCORES (no headline text), Kronos forecasts, and the newest trained models.
#   scripts/state.sh pull      # unpack into the working tree (no-op if the branch does not exist yet)
#   scripts/state.sh push      # pack and force-push
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "${GITHUB_TOKEN:-}" ]; then REMOTE="https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"
else REMOTE="$(git remote get-url origin)"; fi
TMP=state_tmp
PATHS=(data/raw/free/prices data/raw/free/fundamentals data/raw/free/fred data/raw/free/sp500_membership.csv
       data/raw/free/sp500_membership_snapshots.csv data/raw/free/news_scored.csv.gz data/raw/free/news_seen.json
       data/cleaned_free/kronos_parts)
case "$1" in
  pull)
    rm -rf $TMP
    if git clone -q --depth 1 --branch data "$REMOTE" $TMP 2>/dev/null; then
      cat $TMP/state.tar.xz.* | tar -xJf -
      echo "state restored: $(cat $TMP/STAMP)"
    else
      echo "no data branch yet"
    fi
    rm -rf $TMP ;;
  push)
    rm -rf $TMP && mkdir $TMP
    keep=()
    for p in "${PATHS[@]}"; do [ -e "$p" ] && keep+=("$p"); done
    newest=$(ls -d models_live_krn/*/ 2>/dev/null | sort | tail -1 || true)
    [ -n "$newest" ] && keep+=("${newest%/}")
    tar --exclude='._*' --exclude='.hydra' --exclude='*.log' -cf - "${keep[@]}" | xz -6 -T0 | split -b 90m - $TMP/state.tar.xz.
    date -u '+%F %T UTC' > $TMP/STAMP
    cd $TMP && git init -q -b data && git add -A && \
      git -c user.name="apex-bot" -c user.email="apex-bot@users.noreply.github.com" commit -qm "state $(cat STAMP)" && \
      git push -qf "$REMOTE" data
    cd .. && du -sh $TMP && rm -rf $TMP ;;
esac
