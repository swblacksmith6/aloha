#!/bin/bash
# Stop the local llama-server and free its memory.
if pkill -x llama-server; then
  for _ in 1 2 3 4 5 6 7 8 9 10; do pgrep -x llama-server >/dev/null || break; sleep 0.5; done
  pgrep -x llama-server >/dev/null && { echo "still running, forcing"; pkill -9 -x llama-server; }
  echo "llama-server stopped; memory released"
else
  echo "llama-server is not running"
fi
