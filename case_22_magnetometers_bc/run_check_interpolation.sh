#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")"

if [ -f ../venv/bin/activate ]; then source ../venv/bin/activate; fi

mkdir -p results/reference

../src/build_library.sh

(cd reference && python -u main_reference.py 2>&1 | tee ../results/reference/log_reference.txt)
python -u check_interpolation.py
