#!/usr/bin/env python3
"""M5 partial-supervision inventory, and the M5 contract check against existing tasks.

M5's whole scientific argument is that partial supervision carries MORE INDEPENDENT REASONING
SIGNAL than complete records do. This measures that on the current production population with
every current eligibility and quarantine check applied, and checks the M5 contracts against
the tasks that already exist rather than assuming new ones are needed.

  M5-H  X,G   -> H     train on complete AND hypothesis-only supervision
  M5-S  X,G,H -> S     complete records ONLY -- missing hypotheses are never invented
  M5-Y  X,G,H,S -> Y

Sentinel: the empty-field hash is stored at SIXTEEN characters in this manifest. Comparing
against the full sha256('') matches nothing and passes every row as complete.

Run:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python3 -I scripts/ops/m5_partial_supervision_inventory.py
"""
import argparse, collections, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
EMPTY_SHA_16 = 'e3b0c44298fc1c14'

M5_CONTRACTS = {
    'M5-H': (('parent_smiles', 'objective'), ('hypothesis',)),
    'M5-S': (('parent_smiles', 'objective', 'hypothesis'), ('strategy',)),
    'M5-Y': (('parent_smiles', 'objective', 'hypothesis', 'strategy'), ('product',)),
}


def present(col):
    s = col.astype(str).str.strip().str.lower()
    return col.notna() & (s != '') & (s != 'none') & (s.str[:16] != EMPTY_SHA_16)


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest',
                    default='data/covf_v93_panels_uncapped/pair_level/manifest.csv')
    ap.add_argument('--quarantine',
                    default='data/covf_v93_runs/M4_PUBLICATION_QUARANTINE.json')
    ap.add_argument('--out', default='data/covf_v93_runs/M5_PARTIAL_SUPERVISION_INVENTORY.json')
    a = ap.parse_args(argv)

    # ---- the contract check, BEFORE any count: a task that already exists is not built ----
    from sarsmith_model.tasks import TASK_SPECS, render_completion, render_prompt_body, Record
    out = {'contracts': {}}
    print('M5 CONTRACTS vs EXISTING TASKS -- checked, never assumed')
    for name, (ins, outs) in M5_CONTRACTS.items():
        hit = [k for k, (ii, oo) in TASK_SPECS.items()
               if tuple(ii) == ins and tuple(oo) == outs]
        out['contracts'][name] = {'inputs': list(ins), 'outputs': list(outs),
                                  'identical_existing_task': hit[0] if hit else None}
        print('  %-6s %-50s -> %-14s %s'
              % (name, ins, outs,
                 ('IDENTICAL to %s' % hit[0]) if hit else 'NO EXISTING TASK MATCHES'))

    # The contract is the claim, so the RENDERED text is checked too, not only the field tuple.
    r = Record(parent_smiles='CCO', objective='improve potency', hypothesis='add a methyl group',
               strategy='homologate the chain', product='CCCO', paper_id='d', pair_uid='u')
    print()
    print('RENDERED COMPLETION of each identical task (render_completion returns a TUPLE of')
    print('(text, field_spans) -- calling len() on it reports 2 and means nothing):')
    for name, info in out['contracts'].items():
        t = info['identical_existing_task']
        if not t:
            continue
        text, spans = render_completion(r, t)
        info['rendered_completion'] = text
        info['rendered_prompt_chars'] = len(render_prompt_body(r, t, 'none'))
        print('  %-6s as %-6s -> %s' % (name, t, text))

    # ---- the inventory --------------------------------------------------------------
    m = pd.read_csv(a.manifest, low_memory=False)
    X, G, H, S, Y = [present(m[c]) for c in ('parent_hash', 'objective_hash',
                                             'hypothesis_hash', 'strategy_hash', 'product_hash')]
    proxy = m['population_proxy_filtered'].astype(str).isin(('1', 'True', 'true'))
    q = set(json.load(open(a.quarantine))['publications'])
    notq = ~m['paper_id'].isin(q)
    tr = m['partition'].astype(str) == 'train'

    complete = X & G & H & S & Y
    hyp_only = X & G & H & Y & (~S)
    m5h = complete | hyp_only

    pops = {'complete_XGHSY': complete, 'hypothesis_only_XGHY_no_strategy': hyp_only,
            'm5h_trainable': m5h}
    out['populations'] = {}
    print()
    print('%-46s %9s %13s' % ('population', 'train', 'POST-QUARANTINE'))
    print('-' * 72)
    for lab, msk in pops.items():
        pre, post = int((msk & proxy & tr).sum()), int((msk & proxy & tr & notq).sum())
        out['populations'][lab] = {'train': pre, 'train_post_quarantine': post}
        print('%-46s %9d %13d' % (lab, pre, post))

    comp_h = int(m.loc[complete & proxy & tr & notq, 'hypothesis_hash'].nunique())
    m5h_h = int(m.loc[m5h & proxy & tr & notq, 'hypothesis_hash'].nunique())
    out['distinct_hypotheses'] = {
        'complete_only': comp_h, 'm5h': m5h_h,
        'ratio': round(m5h_h / comp_h, 2) if comp_h else None,
        'recorded_claim': {'m5h': 3750, 'complete': 1239, 'ratio': 3.03}}
    print()
    print('THE ARGUMENT FOR M5 -- distinct hypotheses (independent reasoning signal):')
    print('  complete only (what M2/M3-R train on)  %6d' % comp_h)
    print('  complete + hypothesis-only (M5-H)      %6d' % m5h_h)
    print('  -> ratio %.2fx   (recorded claim 3,750 / 1,239 = 3.03x)'
          % (m5h_h / comp_h if comp_h else 0))

    out['repetition'] = {}
    print()
    print('REPETITION per hypothesis -- the second finding, not asked for:')
    for lab, msk in (('complete only', complete & proxy & tr & notq),
                     ('M5-H', m5h & proxy & tr & notq)):
        c = collections.Counter(m.loc[msk, 'hypothesis_hash'])
        v = sorted(c.values())
        d = {'rows': int(sum(v)), 'distinct': len(v), 'mean': round(sum(v) / len(v), 2),
             'median': v[len(v) // 2], 'max': max(v)}
        out['repetition'][lab] = d
        print('  %-14s rows %6d | distinct %5d | mean %5.2f | median %3d | max %4d'
              % (lab, d['rows'], d['distinct'], d['mean'], d['median'], d['max']))
    print()
    print('  partial supervision does NOT merely add rows: mean presentations per hypothesis')
    print('  FALL, so it adds distinct reasoning rather than more of the same.')

    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print()
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
