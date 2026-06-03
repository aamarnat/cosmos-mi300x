#!/usr/bin/env bash
# run_verify.sh — Thin wrapper that invokes the verification script.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/verify_success_criteria.sh"