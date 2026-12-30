#!/bin/bash
# The IMAGE magnetometer data of one day, 10 s samples.
# https://space.fmi.fi/image/www/wget_instructions.php
set -e -o pipefail
cd "$(dirname "$0")"

date=${1:-20240510}  # YYYYMMDD, UT
minutes_per_day=$((60 * 24))
sample_interval=10  # seconds
url="https://space.fmi.fi/image/www/data_download.php?starttime=${date}&length=${minutes_per_day}&sample_rate=${sample_interval}"

mkdir -p data

# format "text": the station codes in the header, then the data
data_file="data/IMAGE_${date}_text.txt"
wget -nv "${url}&format=text" -O "${data_file}.part"
mv "${data_file}.part" "$data_file"

# format "text2": the station latitudes and longitudes in the first line, the only one kept here
coordinates_file="data/IMAGE_${date}_coordinates.txt"
wget -nv "${url}&format=text2" -O "${coordinates_file}.part"
head -n 1 "${coordinates_file}.part" > "$coordinates_file"
rm "${coordinates_file}.part"
