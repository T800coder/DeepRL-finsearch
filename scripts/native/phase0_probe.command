#!/bin/bash
# Phase 0 shell probe. Records system toolchain and endpoint reachability.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p runs/phase0
OUT="runs/phase0/probe_native.txt"
{
echo "== probe run at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "== system"; sw_vers 2>/dev/null; uname -m
echo "== python"
for p in python3 /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
  if command -v "$p" >/dev/null 2>&1; then echo "$p -> $("$p" --version 2>&1) [$(command -v "$p")]"; fi
done
echo "brew: $(command -v brew || echo none)"
echo "git: $(git --version 2>&1)"
echo "== hosts (http status)"
for u in \
 "https://query1.finance.yahoo.com/v8/finance/chart/NIFTYBEES.NS?range=5d&interval=1d" \
 "https://www.nseindia.com/" \
 "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20241114_F_0000.csv.zip" \
 "https://fred.stlouisfed.org/graph/fredgraph.csv?id=INDIR3TIB01STM" \
 "https://www.rbi.org.in/" \
 "https://data.rbi.org.in/" \
 "https://www.fbil.org.in/" \
 "https://www.ccilindia.com/" \
 "https://pypi.org/simple/gymnasium/"; do
  code=$(curl -s -o /dev/null -w "%{http_code}" -m 15 -A "Mozilla/5.0" "$u"); echo "$code $u"
done
echo "== done"
} 2>&1 | tee "$OUT"
