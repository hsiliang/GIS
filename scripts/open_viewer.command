#!/bin/bash
# Double-click: opens the walk-through viewer in the browser. Only this computer can reach it. Close the window to stop.
cd "$(dirname "$0")/../data/local/p1/viewer" || exit 1
PORT=8765
(sleep 1; open "http://127.0.0.1:$PORT/") &
exec python3 -m http.server "$PORT" --bind 127.0.0.1
