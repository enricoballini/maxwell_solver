#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
gprmax_directory="$(cd ../../../gprMax && pwd)"
headers="$gprmax_directory/build/python_headers"

python3 -m venv --without-pip "$gprmax_directory/.venv"
../../venv/bin/python -m pip --python "$gprmax_directory/.venv/bin/python" install pip

rm -rf "$headers"
mkdir -p "$headers"
(cd "$headers" && apt-get download libpython3.12-dev && dpkg -x libpython3.12-dev_*.deb .)

CFLAGS="-I$headers/usr/include/python3.12 -I$headers/usr/include" "$gprmax_directory/.venv/bin/python" -m pip install -e "$gprmax_directory"
