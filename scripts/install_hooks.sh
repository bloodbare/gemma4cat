#!/usr/bin/env bash
# scripts/install_hooks.sh
# Activa els hooks de seguretat del repositori (.githooks/pre-commit).

set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
chmod +x "${REPO_ROOT}/.githooks/pre-commit" "${REPO_ROOT}/scripts/check_secrets.py"
git -C "${REPO_ROOT}" config core.hooksPath .githooks
echo "✅ Git pre-commit hook activat (core.hooksPath = .githooks)."
