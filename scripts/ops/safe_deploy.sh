#!/usr/bin/env bash
# safe_deploy.sh -- the ONLY sanctioned way for an agent to push code to a host.
#
# NAMING A DEPLOYMENT: DO NOT USE `git rev-parse HEAD`.
#   This is a SHARED CHECKOUT -- several agents commit to the same tree. On 2026-12-27 HEAD
#   moved BETWEEN two calls of one deploy sequence, so the files landed under one revision
#   name and the verification looked for another, found nothing, and reported an empty
#   directory. Name a deployment by something that cannot move while you are using it: a date,
#   a purpose (`budgetfix_20261227`), or a hash of the content you are sending. Never by HEAD.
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
# APPLEDOUBLE IS A MECHANICAL FIX, NOT A DEPLOYER'S HABIT.
#   macOS injects AppleDouble `._*` sidecars, and `._trainer.py` MATCHES `*.py`. A 120-file
#   tree once arrived as 240, and on 2026-12-27 a deploy to A100-B landed 18 .py files beside
#   22 `._*` files -- the same trap, hit again by someone who had read the note about it.
#   Hitting a documented trap twice is evidence the fix belongs in the tool, so it lives here
#   now and no deployer has to remember COPYFILE_DISABLE.
export COPYFILE_DISABLE=1

echo "+ COPYFILE_DISABLE=1 rsync -az --exclude=__pycache__ --exclude='._*' -e \"$SSH_CMD\" -- \"$SRC\" \"$DEST\""
rsync -az --exclude='__pycache__' --exclude='.git' --exclude='._*' \
      -e "$SSH_CMD" -- "$SRC" "$DEST"

# AND VERIFY IT, because an exclusion that silently stops working is worse than none: a
# transfer tool reports on its own invocation, never on the bytes that arrived.
_host="${DEST%%:*}"; _path="${DEST#*:}"
# $SSH_CMD, not $SSH_OPTS: the latter is never defined, and under `set -u` this line aborted
# the script AFTER a successful transfer -- so the AppleDouble verification below has never
# executed, and a deploy that worked reported failure. A guard that cannot run is worse than a
# missing one, because the comment above claims it is there.
_ad=$($SSH_CMD "$_host" "find '$_path' -name '._*' 2>/dev/null | wc -l" 2>/dev/null || echo unknown)
if [ "$_ad" = "unknown" ]; then
  echo "WARNING: could not count AppleDouble files at the destination -- NOT a clean result"
elif [ "$_ad" -gt 0 ] 2>/dev/null; then
  echo "REFUSING TO REPORT SUCCESS: $_ad AppleDouble ._* file(s) reached $DEST" >&2
  echo "  They are NOT deleted here. Redeploy to a FRESH directory and quarantine this one." >&2
  exit 86
else
  echo "verified: 0 AppleDouble ._* files at the destination"
fi
echo "DEPLOYED: $SRC -> $DEST (no deletion performed)"
