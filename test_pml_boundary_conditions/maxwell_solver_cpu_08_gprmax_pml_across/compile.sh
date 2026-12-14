#!/bin/bash
clear

set -e
headers="$HOME/Desktop/work/code/gprMax/build/python_headers"

python3 -m venv --without-pip "$HOME/Desktop/work/code/gprMax/.venv"
"$HOME/Desktop/work/code/venv/bin/python" -m pip --python "$HOME/Desktop/work/code/gprMax/.venv/bin/python" install pip

rm -rf "$headers"
mkdir -p "$headers"
(cd "$headers" && apt-get download libpython3.12-dev && dpkg -x libpython3.12-dev_*.deb .)

CFLAGS="-I$headers/usr/include/python3.12 -I$headers/usr/include" "$HOME/Desktop/work/code/gprMax/.venv/bin/python" -m pip install -e "$HOME/Desktop/work/code/gprMax"
