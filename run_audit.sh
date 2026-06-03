#!/usr/bin/env bash
# Run the audit report generator.
# Usage: bash run_audit.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "${SCRIPT_DIR}/generate_audit_complete.py"
