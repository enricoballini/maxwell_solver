#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")"

if [ -f ../venv/bin/activate ]; then source ../venv/bin/activate; fi
mkdir -p results
../src/build_library.sh
./run_preprocess.sh
python -u main.py 2>&1 | tee results/log.txt
