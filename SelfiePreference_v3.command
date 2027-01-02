#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1
unset PYTHONPATH PYTHONHOME HF_HUB_OFFLINE

python=.venv/bin/python
if [ ! -x "$python" ]; then
    if ! command -v python3.12 >/dev/null; then
        echo "Python 3.12를 설치한 뒤 터미널을 다시 열어 주세요."
        exit 1
    fi
    python3.12 -m venv .venv
fi

if ! "$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo "Python 3.12 환경이 필요합니다. 새 폴더에 압축을 풀어 실행해 주세요."
    exit 1
fi

if ! cmp -s requirements-macos.txt .venv/installed-macos.txt; then
    "$python" -m pip install --upgrade pip
    "$python" -m pip install --only-binary=:all: -r requirements-macos.txt
    cp requirements-macos.txt .venv/installed-macos.txt
fi

"$python" prepare_models.py
export HF_HUB_OFFLINE=1
exec "$python" -B -X utf8 -m src.v3_server "$@"
