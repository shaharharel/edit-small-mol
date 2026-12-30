#!/bin/bash
# Run from this checkout. Read-only snapshot of sealed inference outputs. No dispatcher actions.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=experiments/sarsmith_takeover/evaluation
M="$HOME/Documents/SARsmith/Meeting"
export PYTHONPATH="src:experiments/covalentformer/v9_3_1:$D"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/opt/miniconda3/envs/quris/bin/python
test -s "$M/common100.json"
if [[ "${1:-}" != --render-only ]]; then
 "$py" -Bu "$D/meeting_snapshot.py"
 "$py" -Bu "$D/meeting_score.py"
 "$py" -Bu "$D/meeting_extra.py" &
 extra=$!
 "$py" -Bu "$D/meeting_cases.py"
 wait "$extra"
fi
"$py" -Bu "$D/meeting_report.py"
"$py" -Bu "$D/meeting_gallery.py"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --disable-background-networking --no-pdf-header-footer --user-data-dir="$(mktemp -d)" --print-to-pdf="$M/Gallery.pdf" "file://$M/Gallery.html"
pdfinfo "$M/Gallery.pdf" |grep -E '^Pages: +50$'
