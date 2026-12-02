#!/bin/sh
cd "$(dirname "$0")"
echo "EdgeWise: open http://localhost:8000 in your browser. Press Ctrl+C to stop."
python3 -m http.server 8000 --bind 127.0.0.1
