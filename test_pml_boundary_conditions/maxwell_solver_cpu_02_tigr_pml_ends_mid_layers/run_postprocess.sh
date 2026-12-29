#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
source ../../venv/bin/activate

python -u gic_postprocess.py tigr_pml_ends_mid_layers
