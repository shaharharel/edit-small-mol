"""Does the 512-episode cap actually CONTROL panel construction?

The user flagged this directly: `CONFIG_CONTRACT['max_train_episodes'] = 512` exists, and
`data/cli.py:137` calls `matched_core(...)` with no `n_episodes`, so the FUNCTION DEFAULT
does the work and the contract key is decorative. "Verify the cap actually controls panel
construction rather than assuming the config key does anything."

Two separate questions, and only the first is about the code's capability:

  1. Does the n_episodes PARAMETER bind?  -> tested here by changing it and watching the
     output change, on a synthetic panel whose episode count we chose.
  2. Does anything PASS it?               -> a source check of the call site.

A contract key that cannot change the build is a claim with no mechanism. Answering (1)
"yes" and (2) "no" is the finding; answering only (1) would read as the cap working.

Run:  PYTHONPATH=src python experiments/covalentformer/v9_3_1/verify_episode_cap_binds.py
"""
import ast
import json
import os
import sys

import pandas as pd

sys.path.insert(0, 'src')
from sarsmith_model.data import panels                      # noqa: E402


def synthetic(n_train_eps=100, n_dev_eps=30, rows_per_ep=3):
    """A panel whose episode count WE choose, so 'the cap bound' is checkable.

    Every row is complete on X/G/H/S/Y, because matched_core's own completeness filter
    runs first and a row failing it would be excluded for a reason unrelated to the cap --
    which would make a reduced count ambiguous between 'the cap bound' and 'the data was
    incomplete'. The point of a synthetic input is to remove that ambiguity.
    """
    rows, assignment = [], {}
    for part, n_eps, tag in (('train', n_train_eps, 't'), ('validation', n_dev_eps, 'v')):
        for e in range(n_eps):
            paper = '%s_paper_%03d' % (tag, e)           # distinct papers per partition,
            assignment[paper] = part                     # so the no-shared-paper guard holds
            for r in range(rows_per_ep):
                rows.append({
                    'paper_id': paper, 'episode_uid': '%s_ep_%04d' % (tag, e),
                    'pair_uid': '%s_pair_%04d_%d' % (tag, e, r),
                    'parent_smiles': 'CCO', 'product_smiles': 'CCOC',
                    'objective': 'increase potency', 'hypothesis': 'h', 'strategy': 's',
                    'engine': panels.ENGINES[0], 'proxy_product_revealing': False,
                })
    ann = pd.DataFrame(rows)
    return ann, pd.Series([True] * len(ann)), assignment


def main():
    ann, mask, assignment = synthetic()
    n_train_eps = ann[ann.paper_id.map(assignment) == 'train'].episode_uid.nunique()

    out = {'synthetic_train_episodes_available': int(n_train_eps), 'probes': {}}
    print('synthetic panel: %d train episodes available (3 rows each)' % n_train_eps)
    print()
    print('  n_episodes | train_episodes | train_rows | cap bound?')
    for k in (512, 100, 50, 10):
        core = panels.matched_core(ann, mask, assignment, n_episodes=k)
        rep = core['report']
        bound = rep['train_episodes'] < n_train_eps
        out['probes'][str(k)] = {'train_episodes': rep['train_episodes'],
                                 'train_rows': rep['train_rows'], 'cap_bound': bound}
        print('  %10d | %14d | %10d | %s'
              % (k, rep['train_episodes'], rep['train_rows'], 'YES' if bound else 'no'))

    # (1) the parameter binds: a smaller k must give strictly fewer episodes
    eps = [out['probes'][str(k)]['train_episodes'] for k in (512, 100, 50, 10)]
    out['parameter_binds'] = eps[0] == eps[1] == n_train_eps and eps[2] == 50 and eps[3] == 10
    # NON-VACUITY: 512 and 100 must NOT reduce a 100-episode panel, or the probe would
    # report "binds" for a function that simply returns fewer rows every time.
    out['does_not_truncate_when_k_exceeds_supply'] = (eps[0] == n_train_eps)

    # (2) does anything pass it? Read the call site rather than trusting the contract key.
    src_path = 'src/sarsmith_model/data/cli.py'
    with open(src_path) as fh:
        tree = ast.parse(fh.read(), src_path)
    passes, call_lines = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = getattr(f, 'attr', None) or getattr(f, 'id', None)
            if name == 'matched_core':
                kws = [k.arg for k in node.keywords]
                call_lines.append({'line': node.lineno, 'keywords': kws})
                passes.append('n_episodes' in kws)
    out['call_sites_in_data_cli'] = call_lines
    out['any_call_site_passes_n_episodes'] = any(passes)

    cc = panels.CONFIG_CONTRACT.get('max_train_episodes')
    out['CONFIG_CONTRACT_max_train_episodes'] = cc
    out['contract_key_is_decorative'] = (cc is not None
                                         and not out['any_call_site_passes_n_episodes'])

    print()
    print('  parameter binds                     : %s' % out['parameter_binds'])
    print('  no truncation when k exceeds supply : %s  (non-vacuity)'
          % out['does_not_truncate_when_k_exceeds_supply'])
    print('  matched_core call sites in data/cli : %s' % call_lines)
    print('  any call site passes n_episodes     : %s' % out['any_call_site_passes_n_episodes'])
    print('  CONFIG_CONTRACT[max_train_episodes] : %s' % cc)
    print('  => contract key is DECORATIVE       : %s' % out['contract_key_is_decorative'])

    dest = 'data/covf_v93_runs/EPISODE_CAP_VERIFICATION.json'
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print()
    print('wrote %s' % dest)


if __name__ == '__main__':
    main()
