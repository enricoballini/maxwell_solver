#!/bin/bash
# The data files of FMI's electrojet indicator tool for one day, once with all the stations of the data
# and once with the magnetometer chain of this case. Their header gives the baseline period that FMI
# chose and the X baseline of every station.
# https://space.fmi.fi/image/www/il_index_panel.php
set -e -o pipefail
cd "$(dirname "$0")"

date=${1:-20240510}  # YYYYMMDD, UT
year=${date:0:4}
month=${date:4:2}
day=${date:6:2}
website="https://space.fmi.fi/image/www"

magnetometer_file="data/IMAGE_${date}_text.txt"
all_station_codes=$(head -n 1 "$magnetometer_file" | awk '{for (i = 7; i <= NF; i += 6) printf "%s ", $i}')
chain_station_codes="NAL LYR HOR BJN SOR MAS MUO PEL OUJ HAN NUR TAR"  # as in preprocess_baselines.py

mkdir -p data
for station_set in all_stations chain_stations; do
    if [ "$station_set" = all_stations ]; then
        station_codes=${all_station_codes% }
    else
        station_codes=$chain_station_codes
    fi
    # the server computes the indicators and answers with the address of its result folder
    answer=$(curl -fsS "$website/il_index_generate.php" \
        --data "startYear=$year&startMonth=$month&startDay=$day&dayCount=01&startPlotDay=$day&startPlotHour=00&endPlotDay=$day&endPlotHour=24&dataDirectory=" \
        --data-urlencode "stations=$station_codes")
    result_folder=$(python3 -c 'import json, sys; print(json.loads(sys.argv[1])["url"])' "$answer")
    output_file="data/FMI_indicators_${date}_${station_set}.il"
    curl -fsSL "${result_folder/#http:/https:}/data.il" -o "$output_file.part"
    mv "$output_file.part" "$output_file"
    echo "written $output_file"
done
