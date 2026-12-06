#!/usr/bin/env bash
# Start the Smart Sort server (classifier + Supabase logging) on port 8000.
#   ./run.sh              start the server
#   ./run.sh dashboard    start the Streamlit dashboard instead
set -euo pipefail
cd "$(dirname "$0")"

# 1. Python environment with the requirements installed (first run only).
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
if [ ! -f .venv/.installed ] || [ requirements.txt -nt .venv/.installed ]; then
    pip install -q -r requirements.txt
    touch .venv/.installed
fi

# 2. Settings file.
if [ ! -f .env ]; then
    cp .env.example .env
    echo "Created .env from .env.example: add your Supabase keys to save results."
fi

if [ "${1:-}" = "dashboard" ]; then
    exec streamlit run app/dashboard.py
fi

# 3. Show the address the ESP32 needs (firmware/include/secrets.h).
IP=$(ipconfig getifaddr en0 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || true)
echo
echo "Put this in firmware/include/secrets.h:"
echo "  #define SERVER_HOST \"${IP:-<this-computer-ip>}\""
echo "  #define SERVER_PORT 8000"
echo

exec uvicorn server.server:app --host 0.0.0.0 --port 8000
