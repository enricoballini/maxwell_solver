#!/bin/bash
# https://space.fmi.fi/image/www/wget_instructions.php
set -e -o pipefail
cd "$(dirname "$0")"

date=${1:-20240510}  # YYYYMMDD, UT
minutes_per_day=$((60 * 24))
sample_interval=10  # seconds

mkdir -p data

# text: station codes in the header, text2: station latitudes and longitudes
for format in text text2; do
    output_file="data/IMAGE_${date}_${format}.txt"
    wget -nv "https://space.fmi.fi/image/www/data_download.php?starttime=${date}&length=${minutes_per_day}&format=${format}&sample_rate=${sample_interval}" -O "${output_file}.part"
    mv "${output_file}.part" "$output_file"
done
