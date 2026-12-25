#!/usr/bin/env bash
# Build the extraction packets still missing from the Claude cohort, then assemble the
# workspaces they unblock.
#
# Why this exists: stage 1 (build_v9_tasks.py) only ever ran over the PDFs that had been
# staged into claude_cohort/pdfs_fresh (1,850 of them). The assignment plan needs 2,300
# distinct papers, so the balance never got a raw packet and their sessions could not be
# assembled -- the extraction fleet was being starved of workspaces, not of workers.
#
# The chain is the frozen v9.3.1 one, unchanged:
#   build_v9_tasks.py -> packet_repair.py -> page_render.py --annotate-out --render-lost
# then the rendered pages are staged where make_workspaces.py looks for them, and the
# assembler runs. Everything is nice'd: the extraction workers come first.
set -uo pipefail

R=/Users/shaharharel/Documents/github/edit-small-mol
B=/private/tmp/claude-501/s/859600023788/scratchpad/claude_cohort
L=$B/logs
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
cd "$R" || exit 1
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate quris

say(){ echo "[$(date -u +%H:%M:%SZ)] $*"; }

# 1. Stage the PDFs of every assigned paper that has no packet yet.
say "staging PDFs for papers with no packet"
python3 -I - <<'PY'
import json, glob, os, shutil
B = '/private/tmp/claude-501/s/859600023788/scratchpad/claude_cohort'
A = json.load(open(os.path.join(B, 'ASSIGNMENT_CLAUDE.json')))
have = {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(B, 'tasks_final', '*.json'))}
have |= {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(B, 'tasks_shared_from_prod', '*.json'))}
need = {p for s in A['sessions'] for p in s['papers']} - have
out = os.path.join(B, 'pdfs_missing')
os.makedirs(out, exist_ok=True)
n = absent = 0
for p in sorted(need):
    src = os.path.expanduser(A['meta'][p]['pdf'])
    if not os.path.exists(src):
        absent += 1
        continue
    dst = os.path.join(out, os.path.basename(src))
    if not os.path.exists(dst):
        shutil.copy2(src, dst)
    n += 1
print('papers needing a packet :', len(need))
print('PDFs staged             :', n)
print('PDFs not found on disk  :', absent)
PY

NPDF=$(ls "$B/pdfs_missing"/*.pdf 2>/dev/null | wc -l | tr -d ' ')
say "pdfs_missing holds $NPDF files"
[ "$NPDF" -eq 0 ] && { say "nothing to build"; exit 0; }

# 2. Stage 1: raw packets. The answer key it writes is never shipped to an extractor.
say "stage 1: build_v9_tasks"
nice -n 15 python3 experiments/covalentformer/v9/build_v9_tasks.py \
    --pdfs "$B/pdfs_missing" \
    --out "$B/tasks_raw_missing" \
    --key-out "$B/ANSWER_KEY_MISSING.json" \
    > "$L/stage1_missing_$STAMP.log" 2>&1
say "raw packets: $(ls "$B/tasks_raw_missing"/*.json 2>/dev/null | wc -l | tr -d ' ')"

# 3. Repair.
say "stage 2: packet_repair"
nice -n 15 python3 experiments/covalentformer/v9_3_1/packet_repair.py \
    --tasks "$B/tasks_raw_missing" \
    --pdf-root "$B/pdfs_missing" \
    --out "$B/tasks_repaired_missing" \
    --report "$L/repair_missing_$STAMP.json" \
    --keep-original 'usable+lost' --no-benchmark \
    > "$L/repair_missing_$STAMP.log" 2>&1
say "repaired: $(ls "$B/tasks_repaired_missing"/*.json 2>/dev/null | wc -l | tr -d ' ')"

# 4. Render the lost tables and annotate the packets with page_evidence.
say "stage 3: page_render"
nice -n 15 python3 experiments/covalentformer/v9_3_1/page_render.py \
    --scan "$B/tasks_repaired_missing" \
    --annotate-out "$B/tasks_final_missing" \
    --render-lost \
    --out "$L/render_missing_$STAMP.json" \
    > "$L/render_missing_$STAMP.log" 2>&1
say "annotated: $(ls "$B/tasks_final_missing"/*.json 2>/dev/null | wc -l | tr -d ' ')"

# 5. Stage the renders where the assembler looks, and merge the packets.
say "staging renders and merging packets"
python3 -I - <<'PY'
import json, glob, os, shutil
B = '/private/tmp/claude-501/s/859600023788/scratchpad/claude_cohort'
R = '/Users/shaharharel/Documents/github/edit-small-mol'
imgs = papers = merged = 0
for f in sorted(glob.glob(os.path.join(B, 'tasks_final_missing', '*.json'))):
    paper = os.path.basename(f)[:-5]
    d = json.load(open(f))
    srcs = [x['render']['path'] for x in d.get('page_evidence', {}).get('render_directives', [])
            if x.get('render', {}).get('path')]
    if srcs:
        dst = os.path.join(B, 'pages', paper)
        os.makedirs(dst, exist_ok=True)
        got = 0
        for s in srcs:
            sp = os.path.join(R, s)
            if os.path.exists(sp):
                shutil.copy2(sp, os.path.join(dst, os.path.basename(sp)))
                got += 1
        if got:
            papers += 1
            imgs += got
    t = os.path.join(B, 'tasks_final', os.path.basename(f))
    if not os.path.exists(t):
        shutil.copy2(f, t)
        merged += 1
print('papers given staged renders :', papers)
print('page images staged          :', imgs)
print('packets merged              :', merged)
print('tasks_final total           :', len(glob.glob(os.path.join(B, 'tasks_final', '*.json'))))
PY

# 6. Assemble every session the new packets unblock.
say "assembling workspaces"
python3 -I /private/tmp/claude-501/s/859600023788/scripts/make_workspaces.py
say "done"
