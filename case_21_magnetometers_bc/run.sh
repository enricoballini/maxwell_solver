#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")"

if [ -f "$HOME/Desktop/work/code/venv/bin/activate" ]; then source "$HOME/Desktop/work/code/venv/bin/activate"; fi

rm -rf results
mkdir -p results/reference results/reconstruction

../src/build_library.sh

(cd reference && python -u main_reference.py 2>&1 | tee ../results/reference/log_reference.txt)
(cd reconstruction && python -u main_reconstruction.py 2>&1 | tee ../results/reconstruction/log_reconstruction.txt)
