#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Activate virtual environment
source .venv/bin/activate

echo "Starting backend on http://localhost:8000 ..."
nohup uvicorn backend.main:app --reload --port 8000 > /tmp/ebm_backend.log 2>&1 &
BACKEND_PID=$!

echo "Starting frontend on http://localhost:5173 ..."
cd frontend
nohup npm run dev > /tmp/ebm_frontend.log 2>&1 &
FRONTEND_PID=$!
cd "$ROOT"

echo ""
echo "Backend PID : $BACKEND_PID  (logs: /tmp/ebm_backend.log)"
echo "Frontend PID: $FRONTEND_PID  (logs: /tmp/ebm_frontend.log)"
echo ""
echo "Dashboard → http://localhost:5173"
echo ""
echo "To stop: kill $BACKEND_PID $FRONTEND_PID"
echo "      or: pkill -f 'uvicorn|vite'"
