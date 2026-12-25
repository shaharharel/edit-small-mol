#!/usr/bin/env bash
# Shared gating helpers for the v9.3 launch scripts.
#
# The rule every caller enforces: a preflight or gate that is MISSING, FAILED or
# NOT_EXAMINABLE must prevent dependent execution. NOT_EXAMINABLE blocking is the point --
# it is not a pass. An absent artifact is also not a pass, and neither is an artifact whose
# verdict key we cannot find: a launcher that treats "I could not read it" as "it is fine"
# is the same defect as a rate computed from nothing.
set -euo pipefail

PY="${PY:-$HOME/miniconda3/envs/quris/bin/python}"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
die() { printf '[%s] ABORT: %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; exit 1; }

# require_file PATH DESCRIPTION
require_file() {
  [ -s "$1" ] || die "expected artifact missing or empty: $1 ($2)"
  log "artifact ok: $1"
}

# require_disk MIN_GB  -- bescratch only; root is 93% full and must never be written to
require_disk() {
  local avail
  avail=$(df --output=avail -BG /mnt/bescratch | tail -1 | tr -dc '0-9')
  [ "${avail:-0}" -ge "$1" ] || die "/mnt/bescratch has ${avail}G, need ${1}G"
  log "disk ok: /mnt/bescratch ${avail}G free"
}

require_gpu_free() {
  local used
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "${used:-99999}" -lt 2000 ] || die "GPU already holds ${used} MiB; one heavy job at a time"
  log "gpu ok: ${used} MiB in use"
}

# require_verdict FILE JSON_PATH  -- blocks on FAIL, on NOT_EXAMINABLE and on unreadable.
#   JSON_PATH is a dotted path, e.g. truncated_by_our_token_budget.verdict
require_verdict() {
  local f="$1" path="$2" v
  require_file "$f" "verdict source"
  v=$("$PY" - "$f" "$path" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1]))
node = doc
for part in sys.argv[2].split('.'):
    if not isinstance(node, dict) or part not in node:
        print('UNREADABLE:missing_key:' + part); raise SystemExit(0)
    node = node[part]
print('VALUE:' + str(node))
PYEOF
)
  case "$v" in
    VALUE:OK|VALUE:KNOWN_TAIL|VALUE:True|VALUE:true)
      log "verdict ok: $f $path = ${v#VALUE:}" ;;
    VALUE:NOT_EXAMINABLE)
      die "$f $path is NOT_EXAMINABLE -- nothing was generated, so this is NOT a pass. \
Look at the run, not at the model. Dependent steps are blocked." ;;
    VALUE:None|VALUE:null)
      die "$f $path is None -- unmeasured, which is neither a pass nor a fail. \
Dependent steps are blocked until it is measured." ;;
    UNREADABLE:*)
      die "$f: cannot read verdict at '$path' (${v#UNREADABLE:}). An unreadable verdict \
is not a pass." ;;
    *)
      die "$f $path = ${v#VALUE:} -- not a passing verdict. Dependent steps are blocked." ;;
  esac
}

# require_checkpoint DIR -- shards, by the INDEX and by BYTES, not by config.json.
#
# `hf download --include` with several patterns prints a green success, exits 0 in under a
# second, and can have fetched 5 MB of configs and tokenizer files with NOT ONE of the six
# weight shards -- measured on this exact checkpoint. config.json would be present, so a
# existence check on it passes and the next symptom is a load error whose obvious
# hypothesis (a bad revision pin) is the wrong one. Verified here against the index's own
# weight_map, which is the only thing that knows how many shards there should be.
require_checkpoint() {
  local d="$1"
  # ABSENT and EMPTY are different states and a glob with stderr suppressed reports both
  # as zero. I made exactly that mistake reading a staged path: `ls .../*.safetensors
  # 2>/dev/null | wc -l` printed 0 for a directory that did not exist, and I read the zero
  # as a count. Say which it is.
  [ -d "$d" ] || die "checkpoint directory does not exist: $d (NOT an empty checkpoint -- absent. If this path was built by appending a model name to a parent directory, check the vendor prefix: the staged copies are OpenDFM__ChemDFM-v2.0-14B and Qwen__Qwen3-8B.)"
  require_file "$d/config.json" "checkpoint config"
  require_file "$d/model.safetensors.index.json" "shard index"
  "$PY" - "$d" <<'PYEOF'
import json, os, sys
d = sys.argv[1]
idx = json.load(open(os.path.join(d, 'model.safetensors.index.json')))
need = set(idx['weight_map'].values())
have = {f for f in os.listdir(d) if f.endswith('.safetensors')}
missing = sorted(need - have)
if missing:
    raise SystemExit('ABORT: %d of %d shards missing from %s: %s. A present config.json is '
                     'not evidence of weights.' % (len(missing), len(need), d, missing))
want = int(idx['metadata']['total_size'])
got = sum(os.path.getsize(os.path.join(d, f)) for f in need)
if got < want:
    raise SystemExit('ABORT: shards total %d bytes, index says %d. Short by %.1f MB -- a '
                     'truncated or still-downloading shard.' % (got, want,
                                                                (want - got) / 1e6))
print('checkpoint ok: %d/%d shards, %.1f GB, index-verified' % (len(need), len(need),
                                                                got / 1e9))
PYEOF
}

# persist_resolved RUN_DIR  -- the resolved settings travel with the run
persist_resolved() {
  require_file "$1/resolved_config.json" "resolved configuration echoed by cli.main"
}
