#!/bin/bash
# Durable 20-minute incremental backup loop. macOS cron cannot read ~/Documents without Full Disk
# Access, so the cron entry silently never fired; this loop runs with the session's permissions.
SELF=/Users/shaharharel/Documents/github/edit-small-mol/scripts/ops
PIDF=/Users/shaharharel/Documents/github/edit-small-mol/data/v93_cofold_out/.sync_loop.pid
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then exit 0; fi
echo $$ > "$PIDF"
while true; do
  bash "$SELF/sync_v93_cofold.sh"
  sleep 1200
done
