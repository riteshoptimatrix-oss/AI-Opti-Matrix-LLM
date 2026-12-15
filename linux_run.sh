#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p logs

MODEL_FILE="./Qwen_Qwen3-1.7B-Q4_K_M.gguf"
THREADS="$(nproc 2>/dev/null || echo 4)"

if [[ ! -f "$MODEL_FILE" ]]; then
    echo "[ERROR] Model file not found: $MODEL_FILE"
    exit 1
fi

# Locate Linux llama-server binary
if [[ -x "./llama-server" ]]; then
    LLAMA_BIN="./llama-server"
elif command -v llama-server >/dev/null 2>&1; then
    LLAMA_BIN="$(command -v llama-server)"
else
    echo "[ERROR] Linux 'llama-server' binary not found in $SCRIPT_DIR or PATH."
    echo "        Download/build llama.cpp for Linux and place 'llama-server' here."
    exit 1
fi

PYTHON_BIN="python3"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN="python"
fi

is_up() {
    curl -fsS "$1" >/dev/null 2>&1
}

LLAMA_PID=""
RAG_PID=""

cleanup() {
    echo ""
    echo "[..] Stopping servers..."
    [[ -n "$RAG_PID" ]] && kill "$RAG_PID" 2>/dev/null || true
    [[ -n "$LLAMA_PID" ]] && kill "$LLAMA_PID" 2>/dev/null || true
    exit 0
}
trap cleanup INT TERM

echo "============================================"
echo "  Opti Matrix Local AI Assistant (Linux)"
echo "============================================"

# 1. Start llama-server on port 8080
if is_up "http://127.0.0.1:8080/v1/models"; then
    echo "[OK] llama-server is already running on port 8080."
else
    echo "[..] Starting llama-server ($LLAMA_BIN) with $THREADS threads on port 8080..."
    "$LLAMA_BIN" -m "$MODEL_FILE" -c 2048 -np 1 -t "$THREADS" --port 8080 > logs/llama-server.log 2>&1 &
    LLAMA_PID=$!
    for _ in $(seq 1 30); do
        if is_up "http://127.0.0.1:8080/v1/models"; then
            echo "[OK] llama-server is ready on http://127.0.0.1:8080"
            break
        fi
        sleep 0.5
    done
fi

# 2. Start Python RAG backend on port 8001
if is_up "http://127.0.0.1:8001/health"; then
    echo "[OK] RAG backend is already running on port 8001."
else
    echo "[..] Starting RAG backend on port 8001..."
    "$PYTHON_BIN" ./backend/server.py > logs/rag-backend.log 2>&1 &
    RAG_PID=$!
    for _ in $(seq 1 20); do
        if is_up "http://127.0.0.1:8001/health"; then
            echo "[OK] RAG backend is ready on http://127.0.0.1:8001"
            break
        fi
        sleep 0.5
    done
fi

# 3. Open ChatUI if desktop session is available
if [[ -n "${DISPLAY:-}" ]] && command -v xdg-open >/dev/null 2>&1; then
    xdg-open "./ChatUI/index.html" >/dev/null 2>&1 &
fi

echo ""
echo "[DONE] Open ./ChatUI/index.html in your browser."
echo "       Logs: logs/llama-server.log, logs/rag-backend.log"
echo "       Press Ctrl+C to stop."

wait
