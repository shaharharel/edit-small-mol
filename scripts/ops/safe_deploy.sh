#!/usr/bin/env bash
# safe_deploy.sh -- the ONLY sanctioned way for an agent to push code to a host.
#
# WHY THIS EXISTS
#   On 2026-12-25 `rsync -az --delete -e "<shell>" src/` -- no destination argument --
#   deleted an entire repository working tree, including .git. Reproduced in a sandbox:
#     exit code 0, stderr 0 bytes, stdout a normal-looking file listing, cwd annihilated.
#   macOS ships openrsync, where a single path argument plus --delete deletes the CWD.
#   There is NO diagnostic signal. Validation before the call is the only defence.
#
# RULES ENFORCED HERE
#   1. --delete is never passed. Remote-side deletion is not a supported operation.
#   2. The destination is validated non-empty AND of the form host:/absolute/path.
#   3. The source is validated to exist.
#   4. The command is printed before it runs.
set -euo pipefail

usage() { echo "usage: safe_deploy.sh <src-path> <host>:<absolute-dest-path> [ssh-key]" >&2; exit 2; }

SRC="${1:-}"; DEST="${2:-}"; KEY="${3:-$HOME/.ssh/google_compute_engine}"

[ -n "$SRC" ]  || { echo "REFUSED: no source given" >&2; usage; }
[ -n "$DEST" ] || { echo "REFUSED: no destination given -- this is the exact 2026-12-25 defect" >&2; usage; }
[ -e "$SRC" ]  || { echo "REFUSED: source does not exist: $SRC" >&2; exit 3; }

case "$DEST" in
  *:/*) : ;;
  *:*)  echo "REFUSED: destination path must be absolute: $DEST" >&2; exit 4 ;;
  *)    echo "REFUSED: destination must be host:/absolute/path, got: $DEST" >&2; exit 4 ;;
esac

HOST="${DEST%%:*}"; RPATH="${DEST#*:}"
[ -n "$HOST" ]  || { echo "REFUSED: empty host in destination: $DEST" >&2; exit 4; }
[ -n "$RPATH" ] || { echo "REFUSED: empty remote path in destination: $DEST" >&2; exit 4; }

SSH_CMD="ssh -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 -o BatchMode=yes"
echo "+ rsync -az --exclude=__pycache__ -e \"$SSH_CMD\" -- \"$SRC\" \"$DEST\""
rsync -az --exclude='__pycache__' --exclude='.git' -e "$SSH_CMD" -- "$SRC" "$DEST"
echo "DEPLOYED: $SRC -> $DEST (no deletion performed)"
