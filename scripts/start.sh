#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
BACKEND_DIR="${ROOT_DIR}/backend"
FRONTEND_DIR="${ROOT_DIR}/frontend"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"

cleanup() {
  if [[ -n "${BACKEND_PID:-}" ]]; then
    kill "${BACKEND_PID}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${FRONTEND_PID:-}" ]]; then
    kill "${FRONTEND_PID}" >/dev/null 2>&1 || true
  fi
}

trap cleanup EXIT INT TERM

if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip >/dev/null
pip install -r "${BACKEND_DIR}/requirements.txt"

if [[ ! -d "${FRONTEND_DIR}/node_modules" ]]; then
  npm --prefix "${FRONTEND_DIR}" install
fi

export NEXT_PUBLIC_API_URL="${NEXT_PUBLIC_API_URL:-http://${BACKEND_HOST}:${BACKEND_PORT}}"

(
  cd "${BACKEND_DIR}"
  uvicorn app.main:app --host "${BACKEND_HOST}" --port "${BACKEND_PORT}"
) &
BACKEND_PID=$!

(
  cd "${FRONTEND_DIR}"
  npm run dev -- --hostname 127.0.0.1 --port "${FRONTEND_PORT}"
) &
FRONTEND_PID=$!

echo "TrackSight backend:  http://${BACKEND_HOST}:${BACKEND_PORT}"
echo "TrackSight studio:   http://127.0.0.1:${FRONTEND_PORT}"
echo "Press Ctrl+C to stop both services."

wait
