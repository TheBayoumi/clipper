#!/usr/bin/env bash
# Rebuild the private Clipper working directory from GitHub, the vault and Drive.
# No secrets, no book text. Credentials and the private archive are fetched by the
# agent with `tools` first (see docs/PRIVATE_WORKSPACE_DURABILITY.md, step 1 and 2).
# Usage: scripts/private_workspace_bootstrap.sh [COMMIT]   (default: branch head)
set -euo pipefail
W="${CLIPPER_W:-$HOME/w}"
BRANCH="review/unified-tts-cleanup"
REPO="https://github.com/TheBayoumi/clipper.git"
COMMIT="${1:-}"
GH_TOKEN_FILE="$HOME/.vault/github-token-instinct-harness-7d-0fd0fe/password"
MODAL_DIR="$HOME/.vault/modal-mm-api-token-id-in-username-token-secret-in-password-4d662f"
mkdir -p "$W"; chmod 700 "$W"
cd "$W"

[ -s "$GH_TOKEN_FILE" ] || { echo "missing GitHub token file; run vault write-file first"; exit 1; }
ASK="$(mktemp)"; trap 'rm -f "$ASK"' EXIT
printf '#!/bin/sh\ncase "$1" in *sername*) echo x-access-token;; *) cat "%s";; esac\n' "$GH_TOKEN_FILE" > "$ASK"
chmod 700 "$ASK"
if [ ! -d clipper/.git ]; then GIT_ASKPASS="$ASK" git clone -q "$REPO" clipper; fi
cd clipper
GIT_ASKPASS="$ASK" git fetch -q origin "$BRANCH"
if [ -n "$COMMIT" ]; then git checkout -q --detach "$COMMIT"; else git checkout -q -B "$BRANCH" "origin/$BRANCH"; fi
cd "$W"

if [ ! -x e/bin/python ]; then
  command -v uv >/dev/null && uv venv -q --python 3.12 e || python3 -m venv e
fi
if command -v uv >/dev/null; then
  uv pip install -q --python e/bin/python -e "clipper[dev]" modal==1.5.5 huggingface-hub
else
  e/bin/pip install -q -e "clipper[dev]" modal==1.5.5 huggingface-hub
fi

# Modal env file: reads the vault files at source time, never prints them.
cat > env10.sh <<ENV
export MODAL_TOKEN_ID="\$(cat $MODAL_DIR/username)"
export MODAL_TOKEN_SECRET="\$(cat $MODAL_DIR/password)"
export MODAL_ENVIRONMENT=main
ENV
chmod 600 env10.sh

# Verification (no Modal call, no private text printed).
echo "HEAD $(git -C clipper rev-parse HEAD)"
e/bin/python -c "import modal,importlib.metadata as m;print('modal',m.version('modal'))"
( cd clipper && ../e/bin/python -m pytest -q --no-cov tests/test_books_hybrid_messages_are_code_authored.py tests/test_books_chapter_integration.py 2>&1 | tail -2 )
for f in "$GH_TOKEN_FILE" "$MODAL_DIR/username" "$MODAL_DIR/password"; do [ -s "$f" ] && echo "cred file present: $(basename "$(dirname "$f")")/$(basename "$f")" || echo "MISSING: $f"; done
echo "bootstrap OK"
