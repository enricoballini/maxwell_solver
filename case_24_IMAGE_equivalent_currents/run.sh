#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")"

if [ -f ../venv/bin/activate ]; then source ../venv/bin/activate; fi
mkdir -p results
{
    python -u preprocess_baselines.py
    python -u check_synthetic_currents.py
    python -u main.py
} 2>&1 | tee results/log.txt
