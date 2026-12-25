"""Emit the incremental-CLM work list, largest series first.

Largest first on purpose: if the run has to be cut short, the papers that survived are the ones
where their method had the most to work with, which is the version of the comparison that favours
THEM. Stopping early on a random order would quietly bias the result our way.
"""
import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
m = json.load(open(os.path.join(here, '../../data/baselines/ift_series/manifest.json')))
fair = sorted([x for x in m if x['fair_test']], key=lambda y: -y['n_compounds'])
if not fair:
    sys.exit('no series large enough')
for x in fair:
    print('%s\t%s\t%d' % (x['doc_id'], x['identifier'], x['n_compounds']))
