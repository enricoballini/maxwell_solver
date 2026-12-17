#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")"

if [ -f "$HOME/Desktop/work/code/venv/bin/activate" ]; then source "$HOME/Desktop/work/code/venv/bin/activate"; fi

rm -rf results
mkdir -p results

../src/build_library.sh

python -u main_reference.py 2>&1 | tee results/log_reference.txt
python -u main_reconstruction.py 2>&1 | tee results/log_reconstruction.txt
