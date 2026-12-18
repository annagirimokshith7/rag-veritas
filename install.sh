#!/usr/bin/env bash
# RAG-Veritas one-click installer / updater for Linux and macOS.
#
# Download it and run:
#   bash install.sh
#
# What it does:
#   1. Downloads the latest released wheel from the GitHub Releases page.
#   2. Creates a virtual environment in ~/rag-veritas (first run only).
#   3. Installs or UPDATES RAG-Veritas (rerunning this script = updating).
#   4. Starts the web app on http://localhost:8501
#
set -euo pipefail

REPO="annagirimokshith7/rag-veritas"
APP_DIR="${RAG_VERITAS_HOME:-$HOME/rag-veritas}"

say() { printf '\n\033[1;36m==>\033[0m %s\n' "$*"; }
fail() { printf '\n\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

for cmd in python3 curl; do
  command -v "$cmd" >/dev/null 2>&1 || fail "'$cmd' is required. Install Python 3.10+ and curl, then re-run."
done

mkdir -p "$APP_DIR"
cd "$APP_DIR"

say "Fetching the latest RAG-Veritas release..."
URL=$(python3 - <<'PY'
import json, urllib.request
req = urllib.request.Request(
    "https://api.github.com/repos/annagirimokshith7/rag-veritas/releases/latest",
    headers={"User-Agent": "rag-veritas-installer"})
try:
    data = json.load(urllib.request.urlopen(req))
    wheels = [a["browser_download_url"] for a in data.get("assets", [])
              if a["name"].endswith(".whl")]
    print(wheels[0] if wheels else "")
except Exception:
    print("")
PY
)
if [ -z "$URL" ]; then
  URL=$(curl -fsSL -H "User-Agent: rag-veritas-installer" \
    "https://api.github.com/repos/$REPO/releases/latest" | python3 -c "
import json, sys
data = json.load(sys.stdin)
wheels = [a['browser_download_url'] for a in data.get('assets', []) if a['name'].endswith('.whl')]
print(wheels[0] if wheels else '')
" || true)
fi
[ -n "$URL" ] || fail "no release wheel found. Check https://github.com/$REPO/releases"

WHEEL="$APP_DIR/$(basename "$URL")"
say "Downloading $(basename "$URL")"
curl -fL --retry 3 -o "$WHEEL" "$URL"

if [ ! -d "$APP_DIR/.venv" ]; then
  say "Creating virtual environment in $APP_DIR/.venv"
  python3 -m venv "$APP_DIR/.venv"
fi

say "Installing / updating RAG-Veritas (dependencies download on first run)"
"$APP_DIR/.venv/bin/pip" install --upgrade pip
"$APP_DIR/.venv/bin/pip" install --upgrade "$WHEEL"

say "Environment check"
"$APP_DIR/.venv/bin/veritas" doctor || true

if [ -d "$HOME/.local/bin" ]; then
  mkdir -p "$HOME/.local/bin"
  ln -sf "$APP_DIR/.venv/bin/veritas" "$HOME/.local/bin/veritas"
  say "'veritas' linked into ~/.local/bin (usable in new terminals if it is on your PATH)"
fi

cat <<EOF

=====================================================================
 Installed. The veritas command lives INSIDE the private venv, so it
 may not be on your PATH. Use it like this:

   $APP_DIR/.venv/bin/veritas app          (web UI on http://localhost:8501)
   $APP_DIR/.venv/bin/veritas doctor       (environment check)
   $APP_DIR/.venv/bin/veritas run-all --dataset halueval --limit 200

 Or activate the venv in a terminal first:
   source $APP_DIR/.venv/bin/activate      then run:  veritas app
=====================================================================
EOF

say "Starting the web app on http://localhost:8501 (press Ctrl+C to stop)"
exec "$APP_DIR/.venv/bin/veritas" app
