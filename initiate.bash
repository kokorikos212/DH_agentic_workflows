#!/usr/bin/env bash
# Launch Talos Discourse Studio in one of two fixed slots:
#
#   ./initiate.bash -test   Current working tree on 127.0.0.1:7861.
#                           Local mode + a separate dist-local/ SPA build.
#                           Safe to run while the stable server owns 7860.
#
#   ./initiate.bash -run    Stable slot on 0.0.0.0:7860 using the repository
#                           .env (public mode for the Pangaia deployment).
#                           Builds the production SPA into dist-public/ and
#                           serves both API and SPA from 7860. Replaces the
#                           Talos server already on 7860, if any.
#
# Ports are process endpoints, not git branches: both slots read this same
# checkout.  A running Python server keeps the modules it imported at start,
# so -test lets you review changes in a fresh process without touching the
# approved process on 7860; -run is the explicit restart that adopts the
# current checkout on the stable port.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./initiate.bash -test | -run

  -test, --test   Build dist-local/ and run the current checkout in local mode
                  on http://127.0.0.1:7861 (port 7861).  Restarts a previous
                  Talos test instance on 7861 if one is already running.

  -run,  --run    Build the production frontend into dist-public/ and
                  (re)start the stable server on port 7860 using this
                  repository's .env.  Serves both API and SPA on 7860 for
                  the Pangaia reverse proxy.  Stops the current Talos server
                  on 7860 first.  Use this only after approving changes on
                  7861.

Environment:
  TALOS_NO_BROWSER=1   Do not open a browser window (both modes).
EOF
}

if [ "$#" -ne 1 ]; then
    usage >&2
    exit 2
fi

case "$1" in
    -test|--test) slot="test" ;;
    -run|--run)   slot="run" ;;
    -h|--help)    usage; exit 0 ;;
    *)
        echo "initiate.bash: unknown argument '$1'" >&2
        usage >&2
        exit 2
        ;;
esac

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

open_browser() {
    local target="$1"
    if command -v firefox >/dev/null 2>&1; then
        firefox "$target" >/dev/null 2>&1 &
    elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$target" >/dev/null 2>&1 &
    else
        echo "Open $target in your browser." >&2
    fi
}

probe_mode() {
    local port="$1" body
    body="$(curl -sf --max-time 2 "http://127.0.0.1:${port}/api/health" \
        2>/dev/null)" || return 0
    python3 - "$body" <<'PY' 2>/dev/null || true
import json, sys
try:
    data = json.loads(sys.argv[1])
except Exception:
    raise SystemExit(0)
if data.get("ok") is not True or not isinstance(data.get("backends"), list):
    raise SystemExit(0)
mode = data.get("public_mode")
if mode is False:
    print("local")
elif mode is True:
    print("public")
PY
}

port_pids() {
    local port="$1"
    {
        ss -ltnpH "sport = :${port}" 2>/dev/null \
            | grep -oE 'pid=[0-9]+' | cut -d= -f2
        lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null || true
    } | sort -u
}

pid_in_this_checkout() {
    local pid="$1" cwd
    kill -0 "$pid" 2>/dev/null || return 1
    cwd="$(readlink "/proc/$pid/cwd" 2>/dev/null || true)"
    [ "$cwd" = "$PWD" ]
}

stop_pid() {
    local pid="$1" label="$2"
    if ! kill -0 "$pid" 2>/dev/null; then
        return 0
    fi
    echo "Stopping $label (PID $pid)..."
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 40); do
        if ! kill -0 "$pid" 2>/dev/null; then
            return 0
        fi
        sleep 0.25
    done
    echo "initiate.bash: PID $pid did not stop after 10 s; sending SIGKILL" >&2
    kill -9 "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
        kill -0 "$pid" 2>/dev/null || return 0
        sleep 0.25
    done
    echo "initiate.bash: could not stop PID $pid" >&2
    return 1
}

clear_pid_file() {
    local file="$1"
    [ -f "$file" ] || return 0
    local recorded
    recorded="$(cat "$file" 2>/dev/null || true)"
    if [ -n "$recorded" ] && kill -0 "$recorded" 2>/dev/null \
            && pid_in_this_checkout "$recorded"; then
        stop_pid "$recorded" "previous Talos instance"
    fi
    rm -f "$file"
}

pid_file="$PWD/.talos-${slot}.pid"

# The frontend toolchain (Vite 8 / rolldown) requires Node ^20.19.0 or
# >=22.12.0.  A shell can easily be sitting on an older nvm default (Node 18),
# so select a compatible interpreter instead of relying on PATH's first node.
node_supported() {
    local bin="$1" version major minor
    [ -x "$bin" ] || return 1
    version="$("$bin" -v 2>/dev/null)" || return 1
    version="${version#v}"
    major="${version%%.*}"
    case "$major" in ''|*[!0-9]*) return 1 ;; esac
    minor="${version#*.}"; minor="${minor%%.*}"
    case "$minor" in ''|*[!0-9]*) minor=0 ;; esac
    if [ "$major" -eq 20 ]; then
        [ "$minor" -ge 19 ]
    elif [ "$major" -eq 22 ]; then
        [ "$minor" -ge 12 ]
    else
        [ "$major" -gt 22 ]
    fi
}

find_supported_node() {
    local versions_dir candidate ver best="" best_ver=""
    for versions_dir in \
            "${NVM_DIR:-$HOME/.nvm}/versions/node" \
            "$HOME/.local/share/fnm/node-versions"; do
        [ -d "$versions_dir" ] || continue
        for candidate in \
                "$versions_dir"/*/bin/node \
                "$versions_dir"/*/installation/bin/node; do
            [ -x "$candidate" ] || continue
            node_supported "$candidate" || continue
            ver="$("$candidate" -v 2>/dev/null)"
            if [ -z "$best" ] || [ "$(printf '%s\n%s\n' "${ver#v}" \
                    "${best_ver#v}" | sort -V | tail -n 1)" = "${ver#v}" ]; then
                best="$candidate"
                best_ver="$ver"
            fi
        done
    done
    [ -n "$best" ] && printf '%s\n' "$best"
}

node_bin="$(command -v node 2>/dev/null || true)"
if ! { [ -n "$node_bin" ] && node_supported "$node_bin"; }; then
    if ! supported_node="$(find_supported_node)"; then
        echo "initiate.bash: Node.js ^20.19.0 or >=22.12.0 is required to build the frontend." >&2
        if [ -n "$node_bin" ]; then
            echo "initiate.bash: found $node_bin ($("$node_bin" -v 2>/dev/null || echo 'unknown version'))." >&2
        fi
        echo "initiate.bash: install Node.js 22+ (e.g. 'nvm install 22') and retry." >&2
        exit 1
    fi
    PATH="$(dirname "$supported_node"):$PATH"
    export PATH
    echo "Using Node $("$supported_node" -v) from $(dirname "$supported_node") for the frontend build."
fi

if ! command -v npm >/dev/null 2>&1; then
    echo "initiate.bash: npm not found; install Node.js 22+ and npm." >&2
    exit 1
fi
if [ ! -d frontend/node_modules ]; then
    echo "Installing frontend dependencies..."
    (cd frontend && npm ci)
fi

if [ "$slot" = "test" ]; then
    port=7861

    echo "Building local frontend bundle..."
    if ! (
        cd frontend
        BASE_PATH=/ VITE_API_BASE_URL= VITE_DEMO_MODE=false \
            npm run build -- --outDir ../dist-local --emptyOutDir >/dev/null
    ); then
        echo "initiate.bash: local frontend build failed" >&2
        exit 1
    fi

    # Restart any previous test instance on 7861.  Only a local-mode Talos
    # server from this checkout is replaced; an unrelated listener is refused.
    clear_pid_file "$pid_file"
    for existing in $(port_pids "$port"); do
        if ! pid_in_this_checkout "$existing" \
                || [ "$(probe_mode "$port")" != "local" ]; then
            echo "initiate.bash: port $port is in use by another process" \
                 "(PID $existing); refusing to replace it." >&2
            exit 1
        fi
        stop_pid "$existing" "previous test server on $port"
    done

    # Local mode: full SPA and host/admin routes, loopback only.  These values
    # are exported for this process and override the deployment values from
    # .env because app.py loads .env with setdefault.
    export TALOS_PUBLIC_MODE=false
    export TALOS_ALLOW_REGISTRATION="${TALOS_ALLOW_REGISTRATION:-true}"
    export TALOS_SPA_DIST="$PWD/dist-local"
    if [ -n "$(probe_mode 7860)" ] \
            && [ -z "${TALOS_PREWARM_EMBEDDINGS:-}" ]; then
        # Avoid loading a second bge-m3 copy while the stable backend runs.
        export TALOS_PREWARM_EMBEDDINGS=false
    fi
    host="127.0.0.1"
    url="http://127.0.0.1:$port"
    health="$url/api/health"

    echo "Test slot: current working tree on $url"
    if [ -n "$(probe_mode 7860)" ]; then
        echo "Note: test and stable processes share data/; embedded Qdrant" \
             "is single-writer, so avoid heavy retrieval work in both at once."
    fi
else
    port=7860
    # Stable slot: build the production bundle for the Pangaia path before
    # stopping the old process, so a build failure cannot take the site down.
    echo "Building public frontend bundle..."
    if ! (
        cd frontend
        BASE_PATH=/talos/ \
        VITE_API_BASE_URL=https://pangaia.ics.forth.gr/talos \
        VITE_DEMO_MODE=false \
            npm run build -- --outDir ../dist-public --emptyOutDir >/dev/null
    ); then
        echo "initiate.bash: public frontend build failed" >&2
        exit 1
    fi

    # Stable slot: keep the repository .env authoritative (currently
    # TALOS_PUBLIC_MODE=true for the Pangaia deployment), and serve the
    # production SPA from this process so Pangaia only needs to proxy.
    export TALOS_PUBLIC_SPA=true
    export TALOS_SPA_DIST="$PWD/dist-public"
    clear_pid_file "$pid_file"
    for existing in $(port_pids "$port"); do
        if [ "$(probe_mode "$port")" = "" ]; then
            echo "initiate.bash: port $port is in use by a non-Talos" \
                 "process (PID $existing); refusing to replace it." >&2
            exit 1
        fi
        stop_pid "$existing" "stable Talos server on $port"
    done
    host="0.0.0.0"
    url="http://127.0.0.1:$port"
    health="$url/api/health"
fi

python3 -m uvicorn app:app --host "$host" --port "$port" &
server_pid=$!
echo "$server_pid" > "$pid_file"

cleanup() {
    trap - EXIT INT TERM
    if [ -n "${server_pid:-}" ] && kill -0 "$server_pid" 2>/dev/null; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    if [ -f "$pid_file" ] \
            && [ "$(cat "$pid_file" 2>/dev/null || true)" = "${server_pid:-}" ]; then
        rm -f "$pid_file"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

opened=0
for _ in $(seq 1 120); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "initiate.bash: server exited during startup" >&2
        exit 1
    fi
    if curl -sf -o /dev/null "$health"; then
        opened=1
        break
    fi
    sleep 0.5
done

if [ "$opened" -eq 0 ]; then
    echo "initiate.bash: server not answering after 60 s — open $url manually" >&2
else
    mode="$(probe_mode "$port")"
    if [ "$slot" = "test" ]; then
        echo "Talos test site: $url"
        if [ "${TALOS_NO_BROWSER:-0}" != "1" ]; then
            open_browser "$url"
        fi
    elif [ "$mode" = "public" ]; then
        echo "Talos stable server (public mode, API + SPA) listening on $host:$port."
    else
        echo "Talos stable server: $url ($mode mode)"
        if [ "${TALOS_NO_BROWSER:-0}" != "1" ]; then
            open_browser "$url"
        fi
    fi
fi

wait "$server_pid"
