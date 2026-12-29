#!/bin/bash
clear

set -e
cd "$(dirname "$0")"
source ../../venv/bin/activate

python -u solution_animation.py
