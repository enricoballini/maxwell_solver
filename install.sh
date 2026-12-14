#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")"

venv_directory="$HOME/Desktop/work/code/venv"

if [ ! -e "$venv_directory" ]; then
    mkdir -p "$(dirname "$venv_directory")"
    if ! python3 -m venv "$venv_directory"; then
        rm -rf "$venv_directory"
        python3 -m venv --without-pip "$venv_directory"
        get_pip_directory=$(mktemp -d)
        curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$get_pip_directory/get-pip.py"
        "$venv_directory/bin/python" "$get_pip_directory/get-pip.py"
        rm -rf "$get_pip_directory"
    fi
elif [ ! -f "$venv_directory/bin/activate" ]; then
    echo "$venv_directory exists but is not a venv" >&2
    exit 1
fi

"$venv_directory/bin/python" -m pip install -r requirements.txt
