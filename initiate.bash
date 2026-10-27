#!/usr/bin/env bash
# Launch Talos Discourse Studio from this checkout, using its venv.
set -euo pipefail

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
source venv/bin/activate

# A moved checkout keeps the old absolute path inside venv/bin/activate, so
# activation can silently fall through to whatever python3 is next on PATH.
prefix="$(python3 -c 'import sys; print(sys.prefix)')"
if [ "$prefix" != "$PWD/venv" ]; then
    echo "initiate.bash: venv activation failed — running $prefix" >&2
    echo "initiate.bash: expected $PWD/venv" >&2
    exit 1
fi

# uvicorn.run() blocks forever, so the server goes in the background and
# Firefox opens only once it actually answers. The trap (and the final wait)
# keep the server attached to this terminal: Ctrl+C takes it down.
url="http://0.0.0.0:7860"
health="http://127.0.0.1:7860/api/health"

python3 app.py &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null' EXIT INT TERM

opened=0
for _ in $(seq 1 120); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "initiate.bash: server exited during startup" >&2
        exit 1
    fi
    if curl -sf -o /dev/null "$health"; then
        firefox "$url" >/dev/null 2>&1 &
        opened=1
        break
    fi
    sleep 0.5
done

if [ "$opened" -eq 0 ]; then
    echo "initiate.bash: server not answering after 60 s — open $url manually" >&2
fi

wait "$server_pid"
