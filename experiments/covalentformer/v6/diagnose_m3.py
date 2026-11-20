#!/usr/bin/env python3
"""Why is M3 worse than the g-series on the 262-pair benchmark? Three hypotheses, one script.

THE COMPARISON THAT PROMPTED THIS. On the identical 262-pair benchmark, M3 matches the best
g-series arms on validity (0.973 vs g3+g4 0.973) and uniqueness, sits just under the TC band
(0.637 vs the reference 0.680), and then falls off a cliff on two things: warhead retention
0.576 against g3's 0.818 and the human 0.760, and -- from the blind panel -- atom attribution
20.8% against M2's 83.3%.

A CONFOUND TO STATE BEFORE ANY EXPLANATION. The g-series arms are trained on the crystal-pair
corpus whose val split IS this benchmark, so g2/g3/g4 are IN-DISTRIBUTION there. M3 is trained
on ChEMBL potency pairs with a different instruction string, so its row measures cross-corpus
transfer as well as model quality. M1 and M2 share that handicap and are the fair comparison for
M3; the g-series is the ceiling, not the peer.

  H1  DATA COMPOSITION. The g-series learned on covalent crystal pairs, where keeping the
      warhead is most of the task. If M3's training inputs barely contain warheads, nothing
      taught it to preserve one, and warhead 0.576 is a property of the corpus, not the method.
      Measured here as warhead prevalence in each corpus's INPUT molecules.

  H2  THE LABELS TEACH MISATTRIBUTION. The panel's finding was not fabricated residues -- every
      residue M3 names exists (grounded 1.000) -- but residues attached to the wrong atom. If
      the v15 labels do that too, M3 is faithful and the fix is upstream in the contract. Rule 2
      of the checker only tests that a (residue, distance) pair co-occurs in SOME table row, so
      it cannot catch a residue credited to the wrong ligand atom; that is exactly the gap.

  H3  CONTEXT AMPLIFICATION. A 5 A table is ~31 rows and the block another ~23. If the model
      cites more residues per sentence than its labels do, the context is teaching volume rather
      than selection, and more residues per sentence means more chances to misattribute.

    python diagnose_m3.py --v15 <pkg dir> [--v15 <pkg dir>] --gens <f.jsonl> --bench <f.jsonl>
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import covalent_stats as C  # noqa: E402

RES = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|'
                 r'TYR|VAL)[ -]?(\d{1,4})\b', re.I)
NUM = re.compile(r'(\d+\.\d+)\s*(?:A|Å|angstrom)', re.I)


def residues(text):
    return {('%s%s' % (m.group(1), m.group(2))).upper() for m in RES.finditer(text or '')}


def table_from_prompt(prompt):
    """[(ligand atom, residue, distance)] parsed out of the POCKET CONTACTS block of a prompt.

    The generations carry no structured table, so the only record of what the model was SHOWN is
    the prompt itself. Parsing that is also the honest test: a row the prompt does not contain is
    a row the model could not have read.
    """
    out = []
    if 'POCKET CONTACTS' not in (prompt or ''):
        return out
    body = prompt.split('POCKET CONTACTS', 1)[1]
    for line in body.splitlines():
        m = RES.search(line)
        d = NUM.search(line)
        if not m:
            continue
        atom = line.strip().split()[0]
        out.append((atom, ('%s%s' % (m.group(1), m.group(2))).upper(),
                    float(d.group(1)) if d else None))
    return out


def attrib(sent, rows):
    """1a: every distance cited exists in the table. 1b: (residue, distance) share one row.

    Same nearest-number-after-the-residue heuristic as g34_attrib.py, so the numbers are
    comparable to the 0.709 floor the reference labels score on it.
    """
    dists = [float(x) for x in NUM.findall(sent or '')]
    tbl_d = {round(d, 2) for _, _, d in rows if d is not None}
    a_ok = sum(1 for d in dists if round(d, 2) in tbl_d)
    pairs = []
    for m in RES.finditer(sent or ''):
        nm = ('%s%s' % (m.group(1), m.group(2))).upper()
        after = NUM.search(sent[m.end():m.end() + 60] or '')
        if after:
            pairs.append((nm, round(float(after.group(1)), 2)))
    rowset = {(r, round(d, 2)) for _, r, d in rows if d is not None}
    b_ok = sum(1 for p in pairs if p in rowset)
    return a_ok, len(dists), b_ok, len(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v15', action='append', default=[],
                    help='a shipped v15 package: packets/ for the tables, submissions/ for labels')
    ap.add_argument('--gens', action='append', default=[], metavar='TAG=PATH')
    ap.add_argument('--bench', action='append', default=[], metavar='TAG=PATH')
    ap.add_argument('--corpus', action='append', default=[], metavar='TAG=PATH',
                    help='an sft jsonl, for the warhead-prevalence comparison (H1)')
    a = ap.parse_args()

    # ---------- H1: warhead prevalence in the training inputs ----------
    if a.corpus:
        print('H1  WARHEAD PREVALENCE IN TRAINING INPUTS')
        for spec in a.corpus:
            tag, path = spec.split('=', 1)
            seen, wh = set(), 0
            for line in open(os.path.expanduser(path)):
                r = json.loads(line)
                if r.get('split') != 'train':
                    continue
                s = r.get('input_smiles')
                if not s or s in seen:
                    continue
                seen.add(s)
                if C.warheads_in(s):
                    wh += 1
            print('  %-14s %5d distinct inputs | carrying a warhead %5d (%4.1f%%)'
                  % (tag, len(seen), wh, 100.0 * wh / max(1, len(seen))))
        print()

    # ---------- H2 / H3 on the LABELS ----------
    if a.v15:
        print('H2/H3  THE LABELS THEMSELVES')
        tables, nres_block = {}, {}
        for d in a.v15:
            for f in glob.glob(os.path.join(os.path.expanduser(d), 'packets', '*.json')):
                p = json.load(open(f))
                rows = [(c.get('atom'), re.sub(r'[^A-Z0-9]', '', str(c.get('faces') or '').upper()
                                               .split('.')[0]), c.get('dist_A'))
                        for c in (p.get('pocket_contacts') or [])]
                blk = {re.sub(r'[^A-Z0-9]', '', str(b.get('residue') or '').upper()): b.get('dist_A')
                       for b in (p.get('pocket_residues') or [])}
                for t in (p.get('tasks') or []):
                    tables[t['task_id']] = rows
                    nres_block[t['task_id']] = blk
        a_ok = a_n = b_ok = b_n = 0
        nres, words, named_rows, rows_tot = [], [], 0, 0
        unknown = 0
        for d in a.v15:
            for f in glob.glob(os.path.join(os.path.expanduser(d), 'submissions', '*.json')):
                try:
                    recs = json.load(open(f))
                except ValueError:
                    continue
                for r in (recs if isinstance(recs, list) else [recs]):
                    tid = r.get('task_id')
                    sent = r.get('reasoning') or ''
                    rows = tables.get(tid)
                    if rows is None:
                        unknown += 1
                        continue
                    rows_tot += 1
                    nm = residues(sent)
                    named_rows += bool(nm)
                    nres.append(len(nm))
                    words.append(len(sent.split()))
                    x = attrib(sent, rows + [(None, k, v) for k, v in
                                             (nres_block.get(tid) or {}).items()])
                    a_ok += x[0]; a_n += x[1]; b_ok += x[2]; b_n += x[3]
        if rows_tot:
            print('  labels %d (%d had no packet and were skipped)' % (rows_tot, unknown))
            print('  rows naming >=1 residue      %5.1f%%' % (100.0 * named_rows / rows_tot))
            print('  residues per label           %.2f  (median %d, max %d)'
                  % (statistics.mean(nres), statistics.median(nres), max(nres)))
            print('  words per label              %.1f' % statistics.mean(words))
            print('  1a distance exists in table  %d/%d (%.1f%%)'
                  % (a_ok, a_n, 100.0 * a_ok / max(1, a_n)))
            print('  1b (residue,distance) co-occur %d/%d (%.1f%%)   [reference-label floor 70.9%%]'
                  % (b_ok, b_n, 100.0 * b_ok / max(1, b_n)))
        print()

    # ---------- H2 / H3 on the GENERATIONS ----------
    bench = {}
    for spec in a.bench:
        tag, path = spec.split('=', 1)
        bench[tag] = {json.loads(l)['pair']: json.loads(l)
                      for l in open(os.path.expanduser(path))}
    if a.gens:
        print('H2/H3  THE GENERATIONS (same metrics, same heuristic)')
        print('  %-22s %6s %7s %7s %8s %8s %8s' %
              ('arm', 'n', 'named%', 'res/row', 'words', '1a', '1b'))
        for spec in a.gens:
            tag, path = spec.split('=', 1)
            btag = tag.split(':')[0]
            B = bench.get(btag) or {}
            a_ok = a_n = b_ok = b_n = 0
            nres, words, named_rows, n = [], [], 0, 0
            for line in open(os.path.expanduser(path)):
                r = json.loads(line)
                b = B.get(r['pair'])
                if b is None:
                    continue
                sent = (r.get('gen_sentence')
                        or (r.get('completion') or '').split('SMILES:', 1)[0]).strip()
                rows = table_from_prompt(b.get('prompt'))
                n += 1
                nm = residues(sent)
                named_rows += bool(nm)
                nres.append(len(nm))
                words.append(len(sent.split()))
                x = attrib(sent, rows)
                a_ok += x[0]; a_n += x[1]; b_ok += x[2]; b_n += x[3]
            if n:
                print('  %-22s %6d %6.1f%% %7.2f %8.1f %7s %8s'
                      % (tag.split(':', 1)[-1], n, 100.0 * named_rows / n,
                         statistics.mean(nres), statistics.mean(words),
                         '%d/%d' % (a_ok, a_n) if a_n else '-',
                         '%.0f%%' % (100.0 * b_ok / b_n) if b_n else '-'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
