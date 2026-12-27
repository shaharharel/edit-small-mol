#!/bin/bash
# Pull COMPLETE BIU generation shards to durable local storage. Never deletes, never
# overwrites, never synchronises destructively.
#
# Each shard is pulled under a DISTINCT name. Every shard writes its streams with the
# same basenames, so a single remote glob collapses N files into 1 at the destination
# while scp exits 0 and the listing shows a file of plausible size -- that happened here
# and cost five files. The collapse check below is therefore `files == distinct hashes`,
# which catches the collapse RECURRING rather than trusting a retry.
#
# Completeness is decided by check_biu_shard_complete.py against each shard's OWN panel,
# never a constant: the 381-query panel shards as 9x32 + 3x31, so shards 09-11 hold
# 1,550 rows at K=50 and a hardcoded 32*K would re-pull them forever.
set -uo pipefail

H=${BIU_HOST:-harelsh2@slurm-login.lnx.biu.ac.il}
RUNS=${BIU_RUNS:-/private/chechik-lab/harelsh2/runs}
PANELS=${BIU_PANELS:-/home/lab/harelsh2/biu-experiments/run-20261226T230920Z-bce97a3897/panels}
RPY=${BIU_PY:-/home/lab/harelsh2/envs/sarsmith-v1/bin/python}
DEST=${1:?usage: pull_biu_shards.sh <dest-dir> [K]}
K=${2:-50}

[ -d "$DEST" ] || { echo "REFUSING: destination is not a directory: $DEST"; exit 2; }
case "$DEST" in
  *" "*) echo "REFUSING: destination contains a space; quoting below assumes none"; exit 2 ;;
esac

echo "host      $H"
echo "dest      $DEST"
echo "budget K  $K   (declared, not defaulted into a comparison)"

# Which shards are COMPLETE remotely? Decided remotely, by the stream, per panel.
LIST=$(ssh -o BatchMode=yes -o ConnectTimeout=30 "$H" "
  for d in $RUNS/e2dev_k50_*; do
    n=\$(basename \$d)
    idx=\$(echo \$n | grep -oE 'shard[0-9]+' | grep -oE '[0-9]+')
    p=$PANELS/E2Dev_inputs_shard\${idx}of12.json
    [ -f \"\$p\" ] || continue
    nq=\$($RPY -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' \$p 2>/dev/null) || continue
    exp=\$((nq*$K))
    tot=0
    for s in \$d/*.predictions.jsonl; do
      case \"\$(basename \$s)\" in predictions.jsonl) continue;; esac
      [ -f \"\$s\" ] && tot=\$((tot+\$(wc -l < \$s)))
    done
    rp=\$(ls \$d/*.predictions.jsonl 2>/dev/null | grep -v '/predictions.jsonl\$' | head -1)
    [ \"\$tot\" -eq \"\$exp\" ] && echo \"\$n \$exp \$rp\"
  done") || { echo "REFUSING: could not reach the host; this is NOT a statement that no shard is complete"; exit 3; }

if [ -z "$LIST" ]; then
  echo "no COMPLETE shard found remotely (this is a measurement, not an error)"; exit 0
fi

NEW=0
while read -r name exp rp; do
  [ -n "$name" ] || continue
  for f in traces.jsonl raw_log.jsonl accounting.json; do
    out="$DEST/${name}__${f}"
    if [ -e "$out" ]; then continue; fi          # never overwrite
    if scp -q -o BatchMode=yes "$H:$RUNS/$name/$f" "$out" 2>/dev/null; then
      echo "  pulled $(basename "$out")"; NEW=$((NEW+1))
    else
      # scp FAILING is not the same as the file being ABSENT. During the BIU outage of
      # 2026-12-27 this branch labelled two shards' files "MISSING remotely" while they were
      # demonstrably present -- the same files had been pulled successfully an hour earlier and
      # sit in the durable store. An unreachable host reported as a missing file is the
      # absent-versus-unreachable conflation, in the instrument built to detect omissions.
      # So: probe the host before saying anything about the file.
      if ssh -o BatchMode=yes -o ConnectTimeout=20 "$H" true 2>/dev/null; then
        echo "  MISSING remotely (host reachable, file genuinely absent): $name/$f"
      else
        echo "REFUSING 8: the host became UNREACHABLE mid-pull. This is NOT a statement that" >&2
        echo "  $name/$f is absent, and the shard counts below would be a survey of a broken" >&2
        echo "  connection rather than of the source. Nothing deleted; re-run when access returns." >&2
        exit 8
      fi
    fi
  done
  # the scoreable stream keeps its own run-id name; pull it under the shard prefix
  out="$DEST/${name}__run_id.predictions.jsonl"
  if [ ! -e "$out" ]; then
    if [ -n "$rp" ] && scp -q -o BatchMode=yes "$H:$rp" "$out" 2>/dev/null; then
      got=$(wc -l < "$out" | tr -d ' ')
      if [ "$got" -ne "$exp" ]; then
        echo "  REFUSING to accept $name: scoreable stream has $got rows, expected $exp"
        mv "$out" "$out.SHORT_DO_NOT_USE"; exit 4
      fi
      echo "  pulled $(basename "$out")  rows=$got == expected $exp"; NEW=$((NEW+1))
    fi
  fi
done <<< "$LIST"

echo "newly pulled files: $NEW"
shopt -s nullglob
F=( "$DEST"/*__traces.jsonl )
if [ "${#F[@]}" -eq 0 ]; then
  echo "REFUSING: zero traces files at the destination -- an empty glob is not a pass"; exit 5
fi
D=$(shasum -a 256 "${F[@]}" | awk '{print $1}' | sort -u | wc -l | tr -d ' ')
echo "collapse check: ${#F[@]} traces files, $D distinct hashes"
[ "${#F[@]}" -eq "$D" ] || { echo "REFUSING: collapse or duplication detected"; exit 6; }
echo "PASS: no collapse"

# --- RECONCILE AGAINST THE SOURCE, not against this run's own survey ---
# The collapse check above proves the files that ARRIVED are distinct, and the row-count
# check proves each stream examined is complete. NEITHER can see a shard that was never
# looked at. A guard on what you processed cannot speak to what you skipped: when an ssh
# inside the pull loop silently ate the listing, both guards passed while 22 files were
# missing. The only instrument that catches an OMISSION is a count taken against the
# SOURCE. This is that count, and it is why it lives after the collapse check rather than
# instead of it -- they answer different questions.
SRC_N=$(printf '%s\n' "$LIST" | grep -c . )
DST_N=$(ls "$DEST" 2>/dev/null | sed -n 's/^\(e2dev_k50_[A-Za-z0-9-]*_shard[0-9]*\)__.*/\1/p' | sort -u | wc -l | tr -d ' ')
echo "reconciliation: $SRC_N shard(s) COMPLETE at the source, $DST_N present at the destination"
if [ "$DST_N" -lt "$SRC_N" ]; then
  echo "REFUSING: the destination holds FEWER shards than the source reports complete."
  printf '%s\n' "$LIST" | awk '{print $1}' | sort > /tmp/.pbs_src.$$
  ls "$DEST" 2>/dev/null | sed -n 's/^\(e2dev_k50_[A-Za-z0-9-]*_shard[0-9]*\)__.*/\1/p' | sort -u > /tmp/.pbs_dst.$$
  echo "  complete at the source but ABSENT here:"
  comm -23 /tmp/.pbs_src.$$ /tmp/.pbs_dst.$$ | sed 's/^/    /'
  rm -f /tmp/.pbs_src.$$ /tmp/.pbs_dst.$$
  exit 7
fi
echo "PASS: destination accounts for every shard the source reports complete"
