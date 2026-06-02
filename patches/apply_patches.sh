#!/usr/bin/env bash
set -euo pipefail

echo "[patches] Verifying patch module..."
python -c "from patches.patch_cosmos import apply_all; apply_all(); print('[patches] OK')"

echo "[patches] Running patch tests..."
python patches/test_patches.py

echo "[patches] All done."
