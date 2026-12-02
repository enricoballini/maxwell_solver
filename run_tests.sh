#!/bin/bash
set -e
cd "$(dirname "$0")"

if [ -f venv/bin/activate ]; then source venv/bin/activate; fi
src/build_library.sh
for test in tests/test_*.py; do
    echo "== $test"
    python -u "$test"
done
