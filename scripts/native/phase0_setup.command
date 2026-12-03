#!/bin/bash
# Phase 0 setup. Runs natively on macOS.
# Creates .venv with Homebrew Python, installs pinned packages, runs offline tests, lint, typecheck, and probe.
cd "$(dirname "$0")/../.." || exit 1
LOG="runs/phase0/setup_native.log"
mkdir -p runs/phase0
{
echo "== setup run at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
make setup || { echo "SETUP FAILED"; exit 1; }
echo "== tests"
make test
echo "== lint"
make lint
echo "== typecheck"
make typecheck
echo "== probe"
make probe
echo "== done"
} 2>&1 | tee "$LOG"
