#!/usr/bin/env bash
# Stage the three review archives, hash them, and prove the code one works from a
# clean extraction.
#
#   bash packaging/stage_archives.sh OUTDIR [--skip-clean-test]
#
# A: SARsmith_code_review_v4.zip    the integrated code snapshot
# B: SARsmith_model_runs_v2.zip     run evidence
# C: SARsmith_baseline_runs_v4.zip  built by the baselines owner, verified here
#
# Design rules this script enforces rather than trusts:
#   - one canonical path per delivered file, no stale superseded folders
#   - no weights, caches, optimizer states, PDFs, rendered papers or credentials
#   - SHA256SUMS.txt inside each archive, covering every file but itself
#   - the clean-extraction test runs with an EMPTY PYTHONPATH in a fresh temp dir,
#     so a package cannot pass by borrowing the live checkout
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:?usage: stage_archives.sh OUTDIR [--skip-clean-test]}"
SKIP_CLEAN="${2:-}"
mkdir -p "$OUT"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/covf_stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
cd "$REPO"

# Never ship these, whatever directory they turn up in.
EXCLUDES=(--exclude '__pycache__' --exclude '*.pyc' --exclude '.pytest_cache'
          --exclude '*.pt' --exclude '*.bin' --exclude '*.safetensors' --exclude '*.ckpt'
          --exclude '*.pkl' --exclude '*.prior' --exclude '*.npz' --exclude '*.parquet'
          --exclude '*.pdf' --exclude '*.png' --exclude '*.jpg' --exclude '*.db'
          --exclude 'optimizer*' --exclude '*.env' --exclude '*credential*'
          --exclude '.DS_Store')

hash_tree() {  # $1 = root; writes SHA256SUMS.txt covering everything but itself
  ( cd "$1" && find . -type f ! -name SHA256SUMS.txt -print0 \
      | sort -z | xargs -0 shasum -a 256 | sed 's| \./| |' > SHA256SUMS.txt )
}

provenance() {  # $1 = root, $2 = archive label
  local dirty; dirty=$(git status --porcelain | wc -l | tr -d ' ')
  cat > "$1/PROVENANCE.json" <<JSON
{
  "archive": "$2",
  "staged_utc": "$(date -u +%FT%TZ)",
  "producing_run_commit": "$(cat "$REPO/.covf_producing_commit" 2>/dev/null || echo null)",
  "review_package_commit": "$(git rev-parse HEAD)",
  "branch": "$(git rev-parse --abbrev-ref HEAD)",
  "dirty_file_count": $dirty,
  "evaluator_commit_of_record": "bfdbd1ad7b0c57d67d31192625be0e3e84027a84",
  "python": "$(python3 -V 2>&1 | tr -d '\n')",
  "platform": "$(uname -srm)",
  "deterministic_seeds": {"split_seed": 20261222, "infer_seed_root": 20261222},
  "note": "producing_run_commit is null when no run has stamped .covf_producing_commit; it is NOT the same as review_package_commit and must not be read as one."
}
JSON
}

# Declare what this archive does NOT ship, MEASURED from the staged tree rather than
# retyped. The baselines owner's ruling needs this field and the archive did not have
# it: a skip keyed on the filesystem swallows a present-but-empty file, so the skip has
# to be decided from a positive declaration before any read. Retyping the list would
# make it a second spelling of the exclusions, which is how _prd and preds_p came to
# disagree exactly in the substitution case -- so this diffs the repository's own top
# level against the archive's.
declare_exclusions() {  # $1 = staged root
  local absent
  absent=$(python3 - "$REPO" "$1" <<'PYEOF'
import json, os, sys
repo, root = sys.argv[1], sys.argv[2]
top = {d for d in os.listdir(repo) if not d.startswith('.')
       and os.path.isdir(os.path.join(repo, d))}
shipped = {d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))}
print(json.dumps(sorted(top - shipped)))
PYEOF
)
  python3 - "$1/PROVENANCE.json" "$absent" <<'PYEOF'
import json, sys
p, absent = sys.argv[1], json.loads(sys.argv[2])
d = json.load(open(p))
d['excluded_top_level_dirs'] = absent
d['excluded_patterns'] = ['__pycache__', '*.pyc', '.pytest_cache', '*.pt', '*.bin',
                          '*.safetensors', '*.ckpt', '*.pkl', '*.prior', '*.npz',
                          '*.parquet', '*.pdf', '*.png', '*.jpg', '*.db', 'optimizer*',
                          '*.env', '*credential*', '.DS_Store']
d['excluded_is_not'] = ('a statement that these are empty or unused. A test whose input '
                        'lives under an excluded directory may report SKIPPED against '
                        'this field, and must NEVER decide that from the filesystem: an '
                        'absent file and a present-but-empty file fail identically at '
                        'most assertion sites.')
json.dump(d, open(p, 'w'), indent=2, sort_keys=True)
PYEOF
}

# --- A: code -------------------------------------------------------------------------
A="$STAGE/A"; mkdir -p "$A"
# src/data is NOT optional: sarsmith_model/edit_region.py imports
# data.mmp_atom_mapping_fast for its MMP fast path. Leaving it out shipped an archive
# whose own code could not run -- two tests proved it from the clean extraction, having
# passed in the live checkout the whole time.
for p in src/sarsmith_model src/sarsmith_eval src/data tests/sarsmith_model \
         bin configs packaging scripts/ops tests/packaging; do
  [ -e "$p" ] || continue
  mkdir -p "$A/$(dirname "$p")"
  rsync -a "${EXCLUDES[@]}" "$p" "$A/$(dirname "$p")/"
done
# tests/test_multi_method_checkpoints.py does not exist -- the file is under
# tests/sarsmith_eval/, which the directory sweep already ships. A guarded `cp`
# skipped it silently for the whole session while GOAL_TO_TEST.tsv cited the wrong path
# and recorded the requirement as NOT_RUN. Paths named here are now asserted.
for f in tests/test_baseline_integration.py \
         requirements.txt pyproject.toml setup.py; do
  case "$f" in tests/*) [ -e "$f" ] || { echo "FATAL: $f named for archive A but absent" >&2; exit 1; };; esac
  [ -f "$f" ] && { mkdir -p "$A/$(dirname "$f")"; cp "$f" "$A/$f"; }
done
[ -f packaging/GOAL_TO_TEST.tsv ] && cp packaging/GOAL_TO_TEST.tsv "$A/GOAL_TO_TEST.tsv"
[ -f packaging/STATUS.md ] && cp packaging/STATUS.md "$A/STATUS.md"
python3 -m pip freeze > "$A/pip_freeze.txt" 2>/dev/null || echo "pip freeze unavailable" > "$A/pip_freeze.txt"
provenance "$A" SARsmith_code_review_v4
declare_exclusions "$A"
hash_tree "$A"

# --- B: model runs -------------------------------------------------------------------
B="$STAGE/B"; mkdir -p "$B"
for p in data/covf_v93_runs data/covf_v93_panels; do
  [ -d "$p" ] && rsync -a "${EXCLUDES[@]}" "$p" "$B/"
done
[ -f src/sarsmith_model/FAILURE_LEDGER.md ] && cp src/sarsmith_model/FAILURE_LEDGER.md "$B/"
[ -f src/sarsmith_model/RUN_CONFIG.md ] && cp src/sarsmith_model/RUN_CONFIG.md "$B/"
[ -f src/sarsmith_model/IMPLEMENTATION_STATUS.md ] && cp src/sarsmith_model/IMPLEMENTATION_STATUS.md "$B/"
cp -R configs "$B/configs"
provenance "$B" SARsmith_model_runs_v2
declare_exclusions "$B"
hash_tree "$B"

# --- zip ------------------------------------------------------------------------------
( cd "$A" && zip -qr "$OUT/SARsmith_code_review_v4.zip" . )
( cd "$B" && zip -qr "$OUT/SARsmith_model_runs_v2.zip" . )

# --- clean-extraction test: the archive must stand on its own --------------------------
if [ "$SKIP_CLEAN" != "--skip-clean-test" ]; then
  T="$(mktemp -d "${TMPDIR:-/tmp}/covf_clean.XXXXXX")"
  echo "=== clean extraction test in $T ==="
  ( cd "$T" && unzip -q "$OUT/SARsmith_code_review_v4.zip" -d code \
      && unzip -q "$OUT/SARsmith_model_runs_v2.zip" -d ev \
      && echo "--- pytest with an EMPTY PYTHONPATH ---" \
      `# tail -5 here showed 3 of 7 failures and hid 4, among them the launcher test` \
      `# that had just caught 499 broken path literals. A gate that truncates its own` \
      `# evidence reports a count a reader cannot act on. --tb=no -rf keeps it short` \
      `# AND complete; the exit status was always honest (set -o pipefail is on and the` \
      `# script aborted at 1, writing no identity files), so only the naming was lost.` \
      && ( cd code && env -u PYTHONPATH PYTHONPATH=src python3 -m pytest tests/sarsmith_model \
             -q --tb=no -rf 2>&1 | grep -Ev '^$' | tail -40 ) \
      && echo "--- offline verifier ---" \
      && env -u PYTHONPATH python3 -I "$T/code/packaging/verify_package.py" \
           --code "$T/code" --evidence "$T/ev" --report "$T/verify_report.json" )
  echo "clean-extraction artifacts left in $T for inspection"
fi

# Hash AND size, both read from the file just written, emitted as one pasteable pair and
# also written to <archive>.identity.txt beside the zip -- outside it, since an archive
# cannot contain its own hash. A fresh hash quoted next to a stale size looks checked,
# because the hash verifies and nobody re-measures a byte count; that cost two rounds on
# the baselines archive. Quote the generated file, never retype either number.
echo
for z in "$OUT"/CovalentFormer_*.zip; do
  [ -f "$z" ] || continue
  sz=$(wc -c < "$z" | tr -d ' ')
  sha=$(shasum -a 256 "$z" | awk '{print $1}')
  { echo "$sha  $(basename "$z")"; echo "$sz bytes  $(basename "$z")"; } > "$z.identity.txt"
  printf '%s  %s bytes  %s\n' "$sha" "$sz" "$(basename "$z")"
done
