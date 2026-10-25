#!/usr/bin/env bash
# One-time setup for macOS / Linux. Run from anywhere:  bash scripts/setup.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "==> Python backend"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt
python scripts/download_models.py
python scripts/generate_sample_garments.py

echo "==> Flutter frontend"
if [ ! -d frontend/macos ] && [ ! -d frontend/windows ] && [ ! -d frontend/linux ]; then
  # `flutter create .` may touch existing files, so keep our sources safe.
  TMP="$(mktemp -d)"
  cp -r frontend/lib frontend/pubspec.yaml frontend/analysis_options.yaml frontend/test "$TMP"/
  (cd frontend && flutter create --platforms=windows,macos,linux --project-name virtual_tryon .)
  rm -rf frontend/lib frontend/test
  cp -r "$TMP"/lib "$TMP"/test frontend/
  cp "$TMP"/pubspec.yaml "$TMP"/analysis_options.yaml frontend/
fi
python scripts/configure_platform_permissions.py
(cd frontend && flutter pub get)

echo
echo "Setup done. Start the app:"
echo "  1) source .venv/bin/activate && cd backend && python run.py"
echo "  2) cd frontend && flutter run -d macos     # or: -d linux"
