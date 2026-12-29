#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
source ../../venv/bin/activate

python -u segment_convergence_test.py
