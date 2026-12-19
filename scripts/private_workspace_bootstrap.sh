#!/usr/bin/env bash
# Rebuild the private Clipper working directory from GitHub, the vault and Drive.
# No secrets, no book text. Credentials and the private archive are fetched by the
# agent with `tools` first (see docs/PRIVATE_WORKSPACE_DURABILITY.md, step 1 and 2).
# Usage: scripts/private_workspace_bootstrap.sh [COMMIT]   (default: branch head)
set -euo pipefail
umask 077
W="${CLIPPER_W:-$HOME/w}"
BRANCH="review/unified-tts-cleanup"
REPO="https://github.com/TheBayoumi/clipper.git"
COMMIT="${1:-}"
GH_TOKEN_FILE="$HOME/.vault/github-token-instinct-harness-7d-0fd0fe/password"
mkdir -p "$W"; chmod 700 "$W"
# This fragment is safe to keep on disk. It resolves the selected pair only when sourced.
write_modal_environment() {
  local destination="$1" temporary
  temporary="$(mktemp "$destination.XXXXXXXX")"
  cat > "$temporary" <<'ENV'
# Source from Bash after setting the slot and its independently verified configuration.
unset MODAL_TOKEN_ID MODAL_TOKEN_SECRET MODAL_EXPECTED_WORKSPACE
clipper_bind_modal_workspace() {
  local slot="${MODAL_ACCOUNT_SLOT-}" id_key secret_key workspace_key dir_key
  local token_id token_secret workspace directory
  [[ $- != *x* && -z "${MODAL_PROFILE-}" ]] || return 1
  [[ "$slot" =~ ^([2-9]|[1-9][0-9]+)$ ]] || return 1
  id_key="MODAL_TOKEN_ID_$slot"
  secret_key="MODAL_TOKEN_SECRET_$slot"
  workspace_key="MODAL_EXPECTED_WORKSPACE_$slot"
  dir_key="CLIPPER_MODAL_CREDENTIAL_DIR_$slot"
  workspace="${!workspace_key-}"
  [[ "$workspace" =~ ^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$ ]] || return 1
  directory="${!dir_key-}"
  if [[ -n "$directory" ]]; then
    [[ ! -v "$id_key" && ! -v "$secret_key" ]] || return 1
    [[ -s "$directory/username" && -s "$directory/password" ]] || return 1
    token_id="$(<"$directory/username")" || return 1
    token_secret="$(<"$directory/password")" || return 1
  else
    token_id="${!id_key-}"
    token_secret="${!secret_key-}"
  fi
  [[ -n "$token_id" && -n "$token_secret" ]] || return 1
  export MODAL_EXPECTED_WORKSPACE="$workspace" MODAL_ENVIRONMENT=main
  export MODAL_TOKEN_ID="$token_id" MODAL_TOKEN_SECRET="$token_secret"
}
if ! clipper_bind_modal_workspace; then
  unset -f clipper_bind_modal_workspace
  echo "Modal selection missing, invalid or ambiguous. No account activated." >&2
  return 1
fi
unset -f clipper_bind_modal_workspace
ENV
  chmod 600 "$temporary"
  mv -fT -- "$temporary" "$destination"
}
if [[ "$COMMIT" == "--modal-env-only" ]]; then
  write_modal_environment "$W/env10.sh"
  exit 0
fi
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

write_modal_environment "$W/env10.sh"
# Check only in a subshell. Never expose the active pair to verification tests.
( source "$W/env10.sh" )

# Verification (no Modal call, no private text printed).
echo "HEAD $(git -C clipper rev-parse HEAD)"
e/bin/python -c "import modal,importlib.metadata as m;print('modal',m.version('modal'))"
( cd clipper && ../e/bin/python -m pytest -q --no-cov tests/test_books_hybrid_messages_are_code_authored.py tests/test_books_chapter_integration.py 2>&1 | tail -2 )
echo "bootstrap OK"
