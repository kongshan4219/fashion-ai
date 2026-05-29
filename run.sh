#!/bin/bash
# Fashion-AI 方案B+ 便捷启动脚本
# 用法: bash run.sh setup | bash run.sh search NEW001 | bash run.sh search --all

set -e
cd "$(dirname "$0")"
VENV_PYTHON="venv/bin/python"

if [ ! -f "$VENV_PYTHON" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    venv/bin/pip install -q -r requirements.txt
    echo "✅ Dependencies installed."
fi

exec "$VENV_PYTHON" search_pipeline.py "$@"
