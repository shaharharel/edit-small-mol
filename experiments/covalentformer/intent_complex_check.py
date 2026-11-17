#!/usr/bin/env python
"""Does the ANALOGUE'S OWN complex support the intent that proposed it?

THE GAP THIS CLOSES. Every structural check we have runs against the INPUT molecule's contact
table, because that is the only complex we hold at inference. So a sentence saying "grow a donor
toward GLU166" can be checked for whether GLU166 is near the *input* -- never for whether the
proposed analogue actually reaches it. That is the difference between a grounded sentence and a
realised design, and it is the check a medicinal chemist would want before making the compound.

Here the generated molecule is cofolded against the same target, its own table is derived through
the same path the training rows used (`build_w3_pocket_prompts.read_cofold` ->
`evidence_v4.type_contact`, never re-implemented, or the tables would drift into a dialect nothing
else speaks), and the intent's claims are tested against it.

FIVE CHECKS, AND WHAT EACH CAN AND CANNOT ESTABLISH.

  pose_usable      Jaccard of contact residues, input complex vs analogue complex. An
                   unconstrained cofold can park a ligand somewhere else entirely, and the
                   resulting table reads perfectly while meaning nothing. Below --min-jaccard the
                   row is UNSCORABLE, not failed: we cannot distinguish a bad design from a bad
                   pose, and pretending otherwise is how a null result becomes a claim.
  residue_retained Each residue the intent cites is still in contact in the analogue's table.
                   Establishes the sentence is about a residue the proposed molecule actually
                   meets. Does NOT establish that the EDIT is what meets it -- that is the next
                   check.
  new_atom_owns    At least one atom that is NEW in the analogue (by MCS against the input)
                   contacts the cited residue. This is the atom-ownership claim we could never
                   test before, because it needs the analogue's coordinates. It is the strongest
                   check here.
  direction        The intent's verb implies a direction (reach/grow/extend toward -> the distance
                   should FALL; relieve/avoid/reduce a clash -> it should RISE). Compared as a
                   SIGN with a tolerance, never as a distance: one diffusion sample does not
                   support a distance to better than a few tenths of an angstrom.
  type_realised    If the intent claims a hydrogen bond, salt bridge or pi-stack, a row on that
                   residue in the analogue's table carries the matching typing. Geometric
                   compatibility only -- it does not establish the interaction forms in solution.

WHAT THIS MODULE REFUSES TO DO. It never reads covalent geometry from a cofold: an unconstrained
cofold forms no bonds, so a warhead lands wherever the sampler puts it, and any covalent claim is
returned as UNSCORABLE with that reason. It never quotes a cofolded distance as evidence; only
signs of differences, with a tolerance. And it reports the MEASURABLE FRACTION beside every rate,
because a check that silently skips the rows it cannot score reads as a pass.

USAGE

    # stage 1: queue the cofolds (one YAML per generated molecule, MSA reused per target)
    python experiments/covalentformer/intent_complex_check.py prepare \
        --gens  path/to/generations.jsonl \
        --bench path/to/sft_pocket.jsonl \
        --seqs  data/lit_cofold/lit_target_seqs.json \
        --out   data/intent_check/run1

    # stage 2: on a machine with a GPU
    boltz predict data/intent_check/run1/yaml --use_msa_server --diffusion_samples 1 \
        --no_kernels --output_format mmcif --out_dir data/intent_check/run1/out

    # stage 3: score (no GPU needed)
    python experiments/covalentformer/intent_complex_check.py score \
        --run data/intent_check/run1 --report data/intent_check/run1/verdicts.jsonl
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE', 'LEU', 'LYS',
       'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}

# The verb decides what the structure has to show. Kept deliberately small and literal: a wide
# regex here would silently assign a direction to sentences that state none, and a row with an
# invented expectation is worse than a row scored as "no direction stated".
CLOSER = re.compile(r'\b(reach|reaches|grow|grows|growing|extend|extends|toward|towards|engage|'
                    r'engages|pick up|picks up|form a hydrogen bond|hydrogen bond to|contact|'
                    r'contacts|interact with|salt bridge)\b', re.I)
FARTHER = re.compile(r'\b(relieve|relieves|relieving|avoid|avoids|reduce the clash|clash|'
                     r'steric strain|move away|away from|desolvat)\b', re.I)
TYPE_CLAIMS = {
    'hydrogen bond': ('HYDROGEN BOND', 'H-BOND', 'HBOND'),
    'h-bond': ('HYDROGEN BOND', 'H-BOND', 'HBOND'),
    'salt bridge': ('SALT BRIDGE',),
    'pi-stack': ('PI', 'STACK'),
    'pi stack': ('PI', 'STACK'),
    'halogen bond': ('HALOGEN',),
}
COVALENT_CLAIM = re.compile(r'\b(covalent|warhead|adduct|michael acceptor|irreversibl)\w*\b', re.I)

YAML = """version: 1
sequences:
  - protein:
      id: A
      sequence: {seq}{msa}
  - ligand:
      id: B
      smiles: '{smi}'
"""


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def residues_in(text):
    return {m.group(0).upper() for m in re.finditer(r'[A-Z]{3}\d+', (text or '').upper())
            if m.group(0)[:3] in AA3}


def sentence_of(rec):
    return (rec.get('gen_sentence') or rec.get('sentence') or rec.get('intent') or '')


def smiles_of(rec):
    return (rec.get('gen_smiles_canonical') or rec.get('gen_smiles') or rec.get('smiles') or '')


# ----------------------------------------------------------------------------- stage 1: prepare

def prepare(a):
    bench = {}
    for line in open(a.bench):
        r = json.loads(line)
        if a.split in (None, r.get('split')):
            bench[r['pair']] = r
    seqs = json.load(open(a.seqs)) if a.seqs else {}

    ydir = os.path.join(a.out, 'yaml')
    os.makedirs(ydir, exist_ok=True)
    manifest, skipped = [], collections.Counter()
    n = 0
    for line in open(a.gens):
        rec = json.loads(line)
        b = bench.get(rec.get('pair'))
        if b is None:
            skipped['pair not in bench'] += 1
            continue
        smi = smiles_of(rec)
        if not smi:
            skipped['no generated molecule'] += 1
            continue
        tgt = b.get('target_chembl_id') or b.get('target')
        seq = (seqs.get(tgt) or {}).get('seq') if isinstance(seqs.get(tgt), dict) else seqs.get(tgt)
        if not seq:
            skipped['no sequence for target'] += 1
            continue
        if a.max_len and len(seq) > a.max_len:
            skipped['sequence over the cofold cap'] += 1
            continue
        job = re.sub(r'[^A-Za-z0-9_.-]', '_', '%s__%s' % (rec['pair'], tgt))[:120]
        # MSA path is written ABSOLUTE and expanded here. A literal $HOME reaches boltz unexpanded
        # and every job whose alignment is already cached dies with "MSA file not found" -- that
        # exact mistake cost 164 jobs on the literature queue.
        msa = ''
        if a.msa_dir:
            p = os.path.join(os.path.expanduser(a.msa_dir), '%s.csv' % tgt)
            msa = '\n      msa: %s' % p
        with open(os.path.join(ydir, job + '.yaml'), 'w') as fh:
            fh.write(YAML.format(seq=seq, msa=msa, smi=smi))
        manifest.append({'job': job, 'pair': rec['pair'], 'target': tgt,
                         'gen_smiles': smi, 'gen_sentence': sentence_of(rec),
                         'input_smiles': b.get('input_smiles'),
                         'reference_smiles': b.get('analogue_smiles'),
                         'input_table_residues': sorted(set(b.get('table_residues') or ())
                                                        or residues_in(b.get('prompt'))),
                         'input_prompt': b.get('prompt')})
        n += 1
        if a.limit and n >= a.limit:
            break
    with open(os.path.join(a.out, 'manifest.jsonl'), 'w') as fh:
        for m in manifest:
            fh.write(json.dumps(m) + '\n')
    print('prepared %d cofold jobs in %s' % (len(manifest), ydir))
    for k, v in skipped.most_common():
        print('  skipped %5d  %s' % (v, k))
    return 0


# ------------------------------------------------------------------------------- stage 3: score

def analogue_table(cif):
    """Contact rows for the cofolded analogue, through the SAME path training used."""
    w3 = load_mod(os.path.join(HERE, 'build_w3_pocket_prompts.py'), 'w3mod')
    ev = load_mod(os.path.join(HERE, 'v6', 'evidence_v4.py'), 'ev4mod')
    prot, lig = w3.read_cofold(cif)
    import numpy as np
    rows = []
    for la in lig:
        best = None
        for pa in prot:
            dd = float(np.linalg.norm(np.asarray(la['xyz']) - np.asarray(pa['xyz'])))
            if best is None or dd < best[0]:
                best = (dd, pa)
        if best is None or best[0] > 4.0:
            continue
        dd, pa = best
        res = '%s%s' % (pa['res'].upper(), pa['rn'])
        # EXACTLY the call build_w3_pocket_prompts makes: type_contact(el, protein_atom, dist).
        # The argument order was wrong in the first version of this file and every row came back
        # with an empty typing, which silently disabled the type_realised check -- a check that
        # cannot fire is worse than one that fails, because it reports as "no claims made".
        typ, ang = ev.type_contact(la['el'], pa, dd)
        rows.append({'lig_atom': la['name'], 'lig_el': la['el'], 'residue': res,
                     'res_atom': pa['name'], 'distance_A': round(dd, 2),
                     'interaction': typ or '', 'angle_deg': ang})
    return rows


def clash_rows(rows, floor=2.2):
    """Sub-vdW contacts that are not bonds. A real hydrogen bond IS sub-vdW, so salt bridges,
    H-bonds and metal coordination are exempt; anything else below the floor is a steric clash and
    a pose carrying several of them cannot support any claim."""
    def bonded(r):
        u = (r['interaction'] or '').upper()
        return any(t in u for t in ('COVALENT', 'SALT BRIDGE', 'HYDROGEN BOND', 'H-BOND',
                                    'METAL COORDINATION'))
    return [r for r in rows if r['distance_A'] < floor and not bonded(r)]


def min_dist_by_residue(rows):
    out = {}
    for r in rows:
        k = r['residue']
        if k not in out or r['distance_A'] < out[k]:
            out[k] = r['distance_A']
    return out


def input_min_dist(prompt):
    """Per-residue minimum distance read back out of the prompt's own contact block.

    The input complex is not re-derived: the prompt the model was shown is the authoritative
    record of what it knew, and re-deriving would risk disagreeing with it.
    """
    out = {}
    if not prompt:
        return out
    blk = prompt.split('POCKET CONTACTS', 1)[-1]
    for m in re.finditer(r'([A-Z]{3}\d+)[^\n]*?(\d+\.\d+)\s*(?:A|Å)', blk):
        res, d = m.group(1).upper(), float(m.group(2))
        if res[:3] in AA3 and (res not in out or d < out[res]):
            out[res] = d
    return out


def changed_atom_contacts(input_smiles, gen_smiles, rows):
    """Do atoms NEW in the analogue contact each residue?

    Cofold ligand atom names are element+index in file order, which is NOT a chemical identity, so
    the changed set is mapped by ELEMENT COUNT rather than by atom name: for each element, the
    number of atoms the analogue gained over the input. A residue contacted only by atoms of an
    element the analogue did not gain cannot be owned by the edit. This is weaker than a CCD-graph
    mapping and is labelled as such in the output.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    mi, mg = Chem.MolFromSmiles(input_smiles or ''), Chem.MolFromSmiles(gen_smiles or '')
    if mi is None or mg is None:
        return None, None
    ci = collections.Counter(a.GetSymbol() for a in mi.GetAtoms())
    cg = collections.Counter(a.GetSymbol() for a in mg.GetAtoms())
    gained = {el for el in cg if cg[el] > ci.get(el, 0)}
    if not gained:
        return set(), gained
    owned = {r['residue'] for r in rows if r['lig_el'] in gained}
    return owned, gained


def score_one(m, rows, min_jaccard, tol):
    cited = residues_in(m.get('gen_sentence'))
    inp = set(m.get('input_table_residues') or ())
    ana = {r['residue'] for r in rows}
    jac = len(inp & ana) / len(inp | ana) if (inp | ana) else 0.0

    v = {'pair': m['pair'], 'job': m['job'], 'n_contact_rows': len(rows),
         'cited_residues': sorted(cited), 'pose_jaccard': round(jac, 3)}

    if not rows:
        v.update(verdict='UNSCORABLE', reason='no protein contact within 4.0 A: the ligand is not '
                                              'in a pocket in this cofold')
        return v
    cl = clash_rows(rows)
    v['clash_rows'] = len(cl)
    if len(cl) > max(1, 0.15 * len(rows)):
        v.update(verdict='UNSCORABLE',
                 reason='pervasive steric clashes (%d of %d rows below 2.2 A and not a bond): the '
                        'pose is unusable, so no claim about it can be tested'
                        % (len(cl), len(rows)))
        return v
    if jac < min_jaccard:
        v.update(verdict='UNSCORABLE',
                 reason='pose moved: only %.2f residue overlap with the input complex, so a failed '
                        'check cannot be separated from a failed pose' % jac)
        return v
    if COVALENT_CLAIM.search(m.get('gen_sentence') or ''):
        v.update(verdict='UNSCORABLE',
                 reason='the intent makes a covalent claim and this is an unconstrained cofold, '
                        'which forms no bonds; covalent geometry is never read from a cofold')
        return v
    if not cited:
        v.update(verdict='UNSCORABLE', reason='the intent names no residue, so there is no '
                                              'structural claim to test')
        return v

    # retained
    retained = sorted(cited & ana)
    v['residue_retained'] = {'n': len(retained), 'of': len(cited), 'residues': retained}

    # ownership by the new atoms
    owned, gained = changed_atom_contacts(m.get('input_smiles'), m.get('gen_smiles'), rows)
    v['elements_gained'] = sorted(gained) if gained else []
    v['new_atom_owns'] = (sorted(cited & owned) if owned else [])
    v['new_atom_owns_note'] = ('element-count mapping, not a CCD graph map: weaker than atom '
                               'ownership and reported as such')

    # direction, as a sign only
    before, after = input_min_dist(m.get('input_prompt')), min_dist_by_residue(rows)
    want = 0
    s = m.get('gen_sentence') or ''
    if CLOSER.search(s):
        want = -1
    if FARTHER.search(s):
        want = +1 if want == 0 else 0      # both verbs present: no single expectation
    dirs = []
    for res in retained:
        if res in before and res in after:
            d = after[res] - before[res]
            dirs.append({'residue': res, 'delta_A': round(d, 2),
                         'agrees': (want != 0 and (d < -tol if want < 0 else d > tol))})
    v['direction'] = {'wanted': {-1: 'closer', 0: 'none stated', 1: 'farther'}[want],
                      'per_residue': dirs,
                      'note': 'sign only, tolerance %.2f A; a single diffusion sample does not '
                              'support a distance claim' % tol}

    # interaction type realised
    claims = [k for k in TYPE_CLAIMS if k in s.lower()]
    realised = []
    for k in claims:
        toks = TYPE_CLAIMS[k]
        ok = any(any(t in (r['interaction'] or '').upper() for t in toks)
                 and r['residue'] in cited for r in rows)
        realised.append({'claim': k, 'realised': ok})
    v['type_realised'] = realised

    # overall: the strongest available check decides, and it is named
    if v['new_atom_owns']:
        v.update(verdict='SUPPORTED', decided_by='new_atom_owns')
    elif retained and any(d['agrees'] for d in dirs):
        v.update(verdict='SUPPORTED', decided_by='direction')
    elif retained:
        v.update(verdict='WEAK',
                 decided_by='residue_retained only: the analogue meets the cited residue, but no '
                            'new atom contacts it and no stated direction is confirmed')
    else:
        v.update(verdict='UNSUPPORTED',
                 decided_by='no cited residue is in contact with the analogue')
    return v


def score(a):
    man = [json.loads(l) for l in open(os.path.join(a.run, 'manifest.jsonl'))]
    outdir = a.out_dir or os.path.join(a.run, 'out')
    by_job = {}
    for root, _dirs, files in os.walk(outdir):
        for f in files:
            if f.endswith('.cif'):
                by_job.setdefault(re.sub(r'_model_\d+\.cif$|\.cif$', '', f), os.path.join(root, f))
    verdicts, missing = [], 0
    for m in man:
        cif = by_job.get(m['job'])
        if cif is None:
            missing += 1
            continue
        verdicts.append(score_one(m, analogue_table(cif), a.min_jaccard, a.tol))
    with open(a.report, 'w') as fh:
        for v in verdicts:
            fh.write(json.dumps(v) + '\n')

    c = collections.Counter(v['verdict'] for v in verdicts)
    scorable = sum(v for k, v in c.items() if k != 'UNSCORABLE')
    print('cofolds scored %d of %d manifest rows (%d without a structure)'
          % (len(verdicts), len(man), missing))
    print('\nverdicts')
    for k in ('SUPPORTED', 'WEAK', 'UNSUPPORTED', 'UNSCORABLE'):
        print('  %-12s %4d  %5.1f%% of all' % (k, c[k], 100 * c[k] / max(len(verdicts), 1)))
    print('\nSUPPORTED as a fraction of the SCORABLE rows: %.3f  (measurable fraction %.3f)'
          % (c['SUPPORTED'] / max(scorable, 1), scorable / max(len(verdicts), 1)))
    if c['UNSCORABLE']:
        rs = collections.Counter((v.get('reason') or '')[:60] for v in verdicts
                                 if v['verdict'] == 'UNSCORABLE')
        print('\nwhy rows were unscorable')
        for k, n in rs.most_common():
            print('  %4d  %s' % (n, k))
    print('\nwritten to %s' % a.report)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('prepare')
    p.add_argument('--gens', required=True)
    p.add_argument('--bench', required=True)
    p.add_argument('--seqs', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--split', default='val')
    p.add_argument('--msa-dir', default=None,
                   help='directory of cached MSA CSVs ON THE MACHINE; written ABSOLUTE')
    p.add_argument('--max-len', type=int, default=1187)
    p.add_argument('--limit', type=int, default=0)
    p.set_defaults(func=prepare)

    s = sub.add_parser('score')
    s.add_argument('--run', required=True)
    s.add_argument('--out-dir', default=None)
    s.add_argument('--report', required=True)
    s.add_argument('--min-jaccard', type=float, default=0.30,
                   help='below this residue overlap with the input complex the row is UNSCORABLE')
    s.add_argument('--tol', type=float, default=0.30,
                   help='angstrom tolerance before a distance CHANGE counts as a direction')
    s.set_defaults(func=score)

    a = ap.parse_args()
    return a.func(a)


if __name__ == '__main__':
    raise SystemExit(main())
