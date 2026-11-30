#!/bin/sh
# The pinned Transformers used only as the oracle of tests/test_ink2_reference.py, installed in
# build/ink2/hf next to (not into) tools/venv: tools/venv keeps its own transformers for qwen4.
set -e
cd "$(dirname "$0")/../.."
REV=b62646bbda836d467060b7e3d64028202079b77d
uv pip install --python tools/venv/bin/python --target build/ink2/hf --no-deps \
    "https://github.com/huggingface/transformers/archive/$REV.tar.gz"
uv pip install --python tools/venv/bin/python --target build/ink2/hf \
    "huggingface-hub>=1.31.0,<3.0" "tokenizers>=0.23.1,<0.24.0"
