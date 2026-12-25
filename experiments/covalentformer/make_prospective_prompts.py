"""Build R prompts for molecules with NO paper -- the prospective case the models exist for.

The training corpus is assembled from literature pairs, so its prompt builder needs an analogue
and a reason. A real request has neither: a hit, a target, a cofold, and the question "what would
you change and why". This emits exactly the training prompt format for such inputs, reusing the
SAME contact-table code (build_w3_pocket_prompts.read_cofold/nearest and evidence_v4.type_contact)
so the model sees bytes it recognises. A hand-rolled table with different column spacing would
silently put the prompt off-distribution and we would read the result as a model failure.

    python make_prospective_prompts.py --out prompts.jsonl --samples 200 \
        --case 'ZAP70 mol1|Tyrosine-protein kinase ZAP-70|CHEMBL2803|C=CC(=O)N1Cc2...|path/to.cif'
"""
import argparse
import importlib.util
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # repo root, not experiments/


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def build_prompt(w3, ev4, tname, smiles, cif, radius=5.0, jitter=0.0, rng=None):
    """One prompt from one predicted pose, optionally with the distances jittered.

    A cofold is a PREDICTION and must not be handed over as if measured. For ZAP70 mol1 the three
    Boltz models put Cys346.SG at 1.40, 2.24 and 1.28 A from the acrylamide C1 -- none of them a
    valid C-S thioether (~1.8 A) -- and 12 of 24 ligand atoms disagree on their nearest residue
    across the three. Conditioning a rationale on one model's second decimal place would be
    reading noise as structure.

    So: sample across the model ensemble AND jitter each distance by N(0, jitter). The jitter is
    applied to the printed distance only, after the nearest-atom choice, so the table stays
    self-consistent; it represents "this number is approximate", which is true.
    """
    prot, lig = w3.read_cofold(cif)
    if not prot or not lig:
        return None, 'cofold unreadable or has no ligand'
    lines, missing = [], []
    for L in lig:
        best, bd = w3.nearest(L, prot)
        if best is None or bd > radius:
            missing.append(L['name'])
            continue
        if jitter and rng is not None:
            bd = max(1.2, bd + rng.gauss(0.0, jitter))
        typ, ang = ev4.type_contact(L['el'], best, bd)
        lines.append('%-5s %-2s %-15s %-6s %5.2f  %4s | %s'
                     % (L['name'], L['el'],
                        '%s%s.%s' % (best['res'], best['rn'], best['name']),
                        best['chain'], bd, ang if ang is not None else '-', typ))
    if not lines:
        return None, 'no contacts within %.1f A' % radius
    prompt = ('### Instruction:\n'
              'You are a medicinal chemist. Given a target, an input ligand and the measured '
              'contacts that ligand makes in the binding site, propose one analogue and give the '
              'design reason for it. Answer with the reason, then a line beginning "SMILES: " and '
              'nothing else.\n\n'
              '### Input:\n'
              'TARGET: %s\n'
              'INPUT SMILES: %s\n\n'
              'MEASURED POCKET CONTACTS of the input ligand, one row per heavy atom '
              '(nearest protein atom within %.1f A):\n'
              'atom  el faces           chain  dist   ang | interaction\n'
              '%s\n' % (tname, smiles, radius, '\n'.join(lines)))
    if missing:
        prompt += ('NOTHING WITHIN %.1f A (listed, so the table is complete): %s\n'
                   % (radius, ', '.join(missing)))
    prompt += '\n### Response:\n'
    # residues actually offered, so a generated rationale can be checked against its own input
    res = sorted({'%s%s' % (l.split()[2].split('.')[0][:3], l.split()[2].split('.')[0][3:])
                  for l in lines if '.' in l.split()[2]})
    return {'prompt': prompt, 'target': tname, 'input_smiles': smiles,
            'table_residues': res, 'n_contact_rows': len(lines)}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', action='append', required=True,
                    help='label|target_name|target_chembl_id|smiles|cif_path')
    ap.add_argument('--samples', type=int, default=200,
                    help='prompt repeats per case. gen_from_prompts emits one completion per '
                         'row, so diversity comes from repeating the prompt under sampling.')
    ap.add_argument('--radius', type=float, default=5.0)
    ap.add_argument('--jitter', type=float, default=0.25,
                    help='sd in angstrom added to each printed contact distance. Default 0.25 is '
                         'the scale of real disagreement between Boltz models on this system '
                         '(median 0.18 A, max 1.08 A). 0 disables it.')
    ap.add_argument('--ensemble', action='store_true',
                    help='if the cif is model_0, also use model_1/model_2 when present, cycling '
                         'across them. Real pose diversity beats synthetic jitter alone.')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    w3 = load(os.path.join(HERE, 'build_w3_pocket_prompts.py'), 'w3pp')
    ev4 = load(os.path.join(HERE, 'v6', 'evidence_v4.py'), 'ev4')

    n = 0
    with open(a.out, 'w') as out:
        for spec in a.case:
            parts = spec.split('|')
            if len(parts) != 5:
                print('SKIP (need 5 fields): %s' % spec[:60])
                continue
            label, tname, tgt, smiles, cif = parts
            cif = cif if os.path.isabs(cif) else os.path.join(ROOT, cif)
            if not os.path.exists(cif):
                print('SKIP %s: cif not found %s' % (label, cif))
                continue
            cifs = [cif]
            if a.ensemble and 'model_0' in cif:
                cifs = [c for c in (cif.replace('model_0', 'model_%d' % k) for k in (0, 1, 2))
                        if os.path.exists(c)]
            rng = random.Random(abs(hash(label)) % (2 ** 31))
            made = 0
            for i in range(a.samples):
                use = cifs[i % len(cifs)]
                rec, err = build_prompt(w3, ev4, tname, smiles, use, a.radius, a.jitter, rng)
                if rec is None:
                    if i == 0:
                        print('SKIP %s: %s' % (label, err))
                    continue
                out.write(json.dumps({**rec, 'case': label, 'target_chembl_id': tgt,
                                      'eval_id': '%s_%04d' % (label.replace(' ', '_'), i),
                                      'doc_id': label, 'ref_reason': '', 'arm': 'pocket',
                                      'pose_model': os.path.basename(use),
                                      'jitter_sd': a.jitter}) + '\n')
                n += 1
                made += 1
            if made:
                print('%-18s %d prompts over %d pose model(s), jitter sd %.2f A'
                      % (label, made, len(cifs), a.jitter))
    print('\nwrote %d prompt rows -> %s' % (n, a.out))


if __name__ == '__main__':
    main()
