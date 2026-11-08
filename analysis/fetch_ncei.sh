#!/bin/sh
# NOAA NCEI nClimDiv monthly bulk files, then reshape to Washington-only tidy CSVs.
# Avoids the Climate-at-a-Glance web form, which serves one series at a time.
set -e
D=20261006
OUT="$(dirname "$0")/../data/ncei"
mkdir -p "$OUT"
for el in pcpn tmpc tmax tmin pdsi phdi pmdi zndx sp03 sp12; do
  for lv in st dv cy; do
    f="climdiv-${el}${lv}-v1.0.0-${D}"
    curl -sfL -o "$OUT/$f" "https://www.ncei.noaa.gov/pub/data/cirs/climdiv/$f" || echo "skip $f"
  done
done
echo "Downloaded. Washington is state code 45. See data/ncei/ncei_source.json."
echo "The tidy wa_climate_*.csv files were produced from these; SPI is not published at county level."
