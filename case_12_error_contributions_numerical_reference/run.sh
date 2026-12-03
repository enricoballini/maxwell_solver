#!/bin/bash
clear
set -e -o pipefail
cd "$(dirname "$0")"

if [ -f "$HOME/Desktop/work/code/venv/bin/activate" ]; then source "$HOME/Desktop/work/code/venv/bin/activate"; fi
rm -rf results
mkdir -p results
../src/build_library.sh
python -u main.py 2>&1 | tee results/log.txt
