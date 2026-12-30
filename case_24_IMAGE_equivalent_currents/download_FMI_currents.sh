#!/bin/bash
# FMI's online equivalent currents of one day, shown in the figures for comparison (not a 1D
# reference), once for each of the two quiet intervals. FMI computes 2D equivalent currents from all IMAGE stations and gives their
# eastward component along the meridian of 22.06 degrees east.
# https://space.fmi.fi/MIRACLE/iono_1D.php
# At 1 min, FMI's default resolution: a whole day at 10 s ends in "503 Service Unavailable".
set -e -o pipefail
cd "$(dirname "$0")"

date=${1:-20240510}  # YYYYMMDD, UT
year=${date:0:4}
month=$((10#${date:4:2}))
day=$((10#${date:6:2}))
website="https://space.fmi.fi/MIRACLE"

mkdir -p data
for quiet_start_hour in 5 8; do  # results/quiet_start_hours.json
    quiet_end_hour=$((quiet_start_hour + 3))
    event="start_year=$year&start_month=$month&start_day=$day&start_hour=0&start_minute=0&evlength=86400&timeres=60"
    baseline="BL_start_year=$year&BL_start_month=$month&BL_start_day=$day&BL_start_hour=$quiet_start_hour&BL_start_minute=0&BL_end_year=$year&BL_end_month=$month&BL_end_day=$day&BL_end_hour=$quiet_end_hour&BL_end_minute=0"
    # the answer is a web page with a link to the file
    answer=$(curl -fsS "$website/iono_1D.php" --data "$event&$baseline&submit_all=Go%21")
    if ! link=$(grep -m 1 -oE 'tmp/ECLAT_ECslice_[0-9A-Za-z_]+\.csv' <<<"$answer"); then
        echo "FMI gave no file, try again later: $website/iono_1D.php" >&2
        exit 1
    fi
    output_file=$(printf "data/FMI_currents_%s_quiet_%02d_%02d.csv" "$date" "$quiet_start_hour" "$quiet_end_hour")
    curl -fsS "$website/$link" -o "$output_file.part"
    mv "$output_file.part" "$output_file"
    echo "written $output_file"
done
