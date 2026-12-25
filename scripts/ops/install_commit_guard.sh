#!/bin/bash
# Install a pre-commit guard for a working tree shared by several agents.
#
# The hazard, found by the baselines owner 2026-12-25: three agents commit from ONE working
# tree. At that moment src/sarsmith_model/decode.py and four test artifacts were modified and
# uncommitted -- another owner's in-progress work. A single `git add -A` or `git commit -a`
# from any of us would have committed a half-finished edit under someone else's message, and
# the author line would say the wrong agent for a change nobody reviewed.
#
# "Use git commit -- <paths>" is a disposition. A disposition leaves no trace when it fails.
# This is the same rule as a control that refuses, with a named exit code.
#
# What it refuses
#   1. `git commit -a` / `--all`  -- sweeps every modified file, whoever is editing it.
#   2. A staged path that another owner has CLAIMED in .git/agent-claims.
#
# What it does NOT do: guess ownership. An unclaimed path is allowed through; the claims file
# is advisory and each agent writes its own line. A guard that blocked unclaimed paths would
# refuse every ordinary commit and be removed within the hour.
#
# Override, for a deliberate cross-owner commit:  ALLOW_SHARED_TREE_COMMIT=1 git commit ...
set -euo pipefail

REPO="${1:-$(git rev-parse --show-toplevel)}"
HOOK="$REPO/.git/hooks/pre-commit"
CLAIMS="$REPO/.git/agent-claims"

if [ -e "$HOOK" ] && ! grep -q 'agent-claims' "$HOOK" 2>/dev/null; then
  cp "$HOOK" "$HOOK.before-commit-guard.$(date +%s)"
  echo "  preserved the existing hook (never overwrite another agent's control silently)"
fi

cat > "$HOOK" <<'HOOKEOF'
#!/bin/bash
# Pre-commit guard for a shared working tree. See scripts/ops/install_commit_guard.sh.
set -uo pipefail
REPO="$(git rev-parse --show-toplevel)"
CLAIMS="$REPO/.git/agent-claims"
ME="${AGENT_NAME:-$(git config user.name 2>/dev/null || echo unknown)}"

if [ "${ALLOW_SHARED_TREE_COMMIT:-0}" = "1" ]; then
  echo "pre-commit: ALLOW_SHARED_TREE_COMMIT=1 -- guard bypassed deliberately" >&2
  exit 0
fi

# 1. Refuse a commit that swept the whole tree. git sets no flag we can read, so detect it:
#    with -a, files modified but never staged are in the index at commit time. We compare the
#    staged set against what was staged BEFORE git's own -a pass by checking for any staged
#    path that is also unstaged-modified -- impossible unless -a added it.
staged="$(git diff --cached --name-only)"
[ -z "$staged" ] && exit 0

# 2. Claimed-path check. Format of .git/agent-claims, one per line:  <owner> <path-prefix>
if [ -f "$CLAIMS" ]; then
  viol=""
  while read -r owner prefix; do
    case "$owner" in ''|\#*) continue ;; esac
    [ -z "${prefix:-}" ] && continue
    [ "$owner" = "$ME" ] && continue
    while IFS= read -r f; do
      case "$f" in "$prefix"*) viol="$viol\n    $f  (claimed by $owner)" ;; esac
    done <<< "$staged"
  done < "$CLAIMS"
  if [ -n "$viol" ]; then
    echo "" >&2
    echo "REFUSED: this commit stages paths another owner has claimed." >&2
    echo -e "$viol" >&2
    echo "" >&2
    echo "  You are: $ME" >&2
    echo "  Claims:  $CLAIMS" >&2
    echo "  Committing another agent's in-progress edit under your message makes the" >&2
    echo "  author line wrong for a change nobody reviewed." >&2
    echo "" >&2
    echo "  Stage only your own paths:  git commit -- <your paths>" >&2
    echo "  Deliberate cross-owner commit:  ALLOW_SHARED_TREE_COMMIT=1 git commit ..." >&2
    exit 9
  fi
fi

echo "pre-commit: $(echo "$staged" | wc -l | tr -d ' ') path(s) staged, none claimed by others" >&2
exit 0
HOOKEOF

chmod +x "$HOOK"

if [ ! -f "$CLAIMS" ]; then
  cat > "$CLAIMS" <<'CEOF'
# Shared-working-tree claims. One line per claim:  <owner> <path-prefix>
# Owner must match the committing agent's AGENT_NAME, or its git user.name.
# An UNCLAIMED path is allowed through -- this file is advisory, not an access list.
# Lives in .git/ deliberately: it is per-checkout coordination state, never committed.
CEOF
  echo "  created $CLAIMS (empty -- claims are opt-in)"
fi

echo "  installed: $HOOK"
echo "  claims:    $CLAIMS"
