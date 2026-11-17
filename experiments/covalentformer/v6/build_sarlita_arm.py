#!/usr/bin/env python3
"""Build a sarlitA training arm against the SAME frozen 262-pair benchmark as g2/g3/g4.

WHY A SEPARATE BUILDER. `build_sft_arms.py` resolves `--train-gens` to a `label_out_*` directory
and reads the g-generation record schema: a chair verdict (ADOPT/REWRITE/REJECT), a `MODEL_INPUT`
block already computed by the labelling pipeline, and an `ANSWER` carrying the analogue. sarlitA has
none of that. It is author-stated rationale keyed on compound labels from a paper, and its pocket
evidence was never built, because the labelling job never needed it -- the worker read prose, not a
crystal. So the adapter's real work is not field renaming; it is running `evidence_v4.build()` over
the A-side accessions to manufacture the per-atom contact table `render_prompt` requires.

WHAT IS AND IS NOT VARIED. The validation rows are copied verbatim out of `sft_out_g2`, the same
262 prompts every number in section 3 was scored on, so this arm drops into that table as a row
rather than starting a second table. Training rows are dropped if they share a target, a PDB, or an
input SMILES with any benchmark pair -- the same three guards, re-measured on what is written.

THE CCD CODE PROBLEM. `evidence_v4.build()` needs A's three-to-five letter chemical-component id to
find its copy in the mmCIF, and a worker wrote down a compound label from a paper ("compound 14"),
not a CCD code. Two routes, in order: `expected_pairs.json` carries (accession, ligand code, SMILES)
for every pair the PDB sweep found, which covers the accessions that sweep produced; for the rest
the component is identified by matching A's canonical SMILES against the het components actually
present in that accession's mmCIF. A pair whose component cannot be identified is DROPPED, never
guessed -- the contact table is the model's whole view of the pocket, and a table computed from the
wrong ligand is worse than no pair at all.

TARGET IS REQUIRED, NOT COSMETIC. `target` is one of the three leakage keys, so a pair whose UniProt
accession cannot be resolved is dropped too: without it there is no way to prove the pair does not
share a protein with the benchmark.

    python build_sarlita_arm.py --out-dir sft_out_sarlitA
    python build_sarlita_arm.py --out-dir sft_out_sarlitA_obs --reason-mode observation_only
"""
import argparse
import collections
import gzip
import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)

from rdkit import Chem, DataStructs, RDLogger                             # noqa: E402
from rdkit.Chem import Crippen, rdMolDescriptors                          # noqa: E402
from rdkit.Chem import rdFingerprintGenerator as _fpg                     # noqa: E402

RDLogger.DisableLog('rdApp.*')
_GEN = _fpg.GetMorganGenerator(radius=2, fpSize=2048)

import sft_data as S                                                      # noqa: E402
import evidence_v4 as E                                                   # noqa: E402

PAPERS = os.path.join(ROOT, 'data', 'source_papers')
MIRROR = os.path.join(ROOT, 'data', 'pdb_mirror', 'cif')
SKIP_COMP = {'HOH', 'DOD', 'SO4', 'PO4', 'GOL', 'EDO', 'PEG', 'DMS', 'ACT', 'CL', 'NA', 'MG',
             'ZN', 'CA', 'K', 'MN', 'FE', 'NI', 'CU', 'BR', 'IOD', 'NO3', 'TRS', 'MES', 'EPE',
             'FMT', 'ACY', 'MPD', 'PG4', 'P6G', '1PE', 'BME', 'CIT', 'TLA', 'SCN', 'AZI'}


def canon(s):
    if not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else None


def props(smi):
    """The same six descriptors `build_g5a_pairs.py` computes, in the same rounding.

    `evidence_v4.build()` reads `heavy`/`clogp`/`tpsa`/`rotb`/`hbd`/`hba` as [A, B] pairs and uses
    the heavy-atom delta to decide whether the edit added a group or substituted one -- so these
    are not decoration, they pick the wording of the anchor row the model is trained on.
    """
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return dict(heavy=m.GetNumHeavyAtoms(), clogp=round(Crippen.MolLogP(m), 2),
                tpsa=round(rdMolDescriptors.CalcTPSA(m), 1),
                rotb=rdMolDescriptors.CalcNumRotatableBonds(m),
                hbd=rdMolDescriptors.CalcNumHBD(m), hba=rdMolDescriptors.CalcNumHBA(m))


def tanimoto(sa, sb):
    ma, mb = Chem.MolFromSmiles(sa), Chem.MolFromSmiles(sb)
    if ma is None or mb is None:
        return None
    return round(DataStructs.TanimotoSimilarity(_GEN.GetFingerprint(ma),
                                                _GEN.GetFingerprint(mb)), 3)


def cif_path(pdb):
    return os.path.join(MIRROR, '%s.cif.gz' % pdb.upper())


def fetch_cif(pdb):
    """Pull one mmCIF into the mirror. -> True if it is there afterwards."""
    p = cif_path(pdb)
    if os.path.exists(p) and os.path.getsize(p) > 2000:
        return True
    url = 'https://files.rcsb.org/download/%s.cif.gz' % pdb.upper()
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'edit-small-mol/1.0'})
        blob = urllib.request.urlopen(req, timeout=90).read()
    except Exception:
        return False
    if blob[:2] != b'\x1f\x8b':
        return False
    open(p, 'wb').write(blob)
    return True


def cif_facts(pdb):
    """-> (set of candidate het component ids, UniProt accession or None), read from the mmCIF.

    Only the two things the builder cannot get elsewhere. Components are filtered against the
    crystallisation-additive list before any CCD lookup, because resolving every sulfate in every
    structure costs more than the whole run.
    """
    p = cif_path(pdb)
    if not os.path.exists(p):
        return set(), None
    comps, uni = set(), None
    hdr, idx = [], None
    try:
        with gzip.open(p, 'rt', errors='ignore') as fh:
            for ln in fh:
                if uni is None and 'UNP' in ln:
                    m = re.search(r'\b([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9][A-Z][A-Z0-9]{2}'
                                  r'[0-9])\b', ln)
                    if m:
                        uni = m.group(1)
                if ln.startswith('_atom_site.'):
                    hdr.append(ln.strip().split('.', 1)[1])
                    idx = None
                    continue
                if hdr and idx is None:
                    try:
                        idx = {k: hdr.index(k) for k in ('group_PDB', 'label_comp_id')}
                    except ValueError:
                        break
                if not ln.startswith('HETATM'):
                    continue
                f = ln.split()
                if len(f) <= max(idx.values()):
                    continue
                c = f[idx['label_comp_id']].strip().upper()
                if c not in SKIP_COMP and 2 <= len(c) <= 5:
                    comps.add(c)
    except Exception:
        return comps, uni
    return comps, uni


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', default=os.path.join(PAPERS, 'sarlitA', 'sarlitA_pairs.json'))
    ap.add_argument('--expected', default=os.path.join(PAPERS, 'expected_pairs.json'))
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--val-from', default=os.path.join(HERE, 'sft_out_g2', 'sft_pocket.jsonl'))
    ap.add_argument('--reason-mode', default='reasoning',
                    choices=['reasoning', 'observation_only', 'all'],
                    help='reasoning = explicit_design_intent + post_hoc_explanation (the default '
                         'arm); observation_only = the no-rationale control; all = both')
    ap.add_argument('--min-labellers', type=int, default=1)
    ap.add_argument('--no-fetch', action='store_true', help='do not download missing mmCIFs')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # ---- the frozen benchmark, verbatim ----------------------------------------------------
    val_pocket, val_blind = [], []
    blind_path = a.val_from.replace('sft_pocket.jsonl', 'sft_blind.jsonl')
    for path, sink in ((a.val_from, val_pocket), (blind_path, val_blind)):
        for line in open(path):
            row = json.loads(line)
            if row.get('split') == 'val':
                sink.append(row)
    assert val_pocket, 'no val rows in %s' % a.val_from
    assert len(val_pocket) == len(val_blind), 'pocket/blind val sizes differ'
    val_pairs = {r['pair'] for r in val_pocket}
    val_targets = {r['target'] for r in val_pocket}
    val_smiles = {r['input_smiles'] for r in val_pocket}
    val_pdbs = {r['pdb'] for r in val_pocket}
    print('benchmark: %d val pairs, %d targets' % (len(val_pocket), len(val_targets)))

    # ---- accession -> (ligand code -> SMILES), accession -> UniProt, from the PDB sweep ------
    exp = json.load(open(a.expected))
    lig = collections.defaultdict(dict)
    tgt = {}
    for pm, v in exp.items():
        for p in (v.get('pairs') or []):
            code = (p.get('pdb') or '').upper()
            if not code:
                continue
            if p.get('target'):
                tgt.setdefault(code, p['target'])
            for side in 'ab':
                c, smi = p.get('ligand_%s' % side), p.get('smiles_%s' % side)
                if c and smi:
                    lig[code][c.upper()] = smi

    # `expected_pairs.json` is version A's PDB sweep, keyed on version A's papers. Tranche B's
    # papers are disjoint from it, so for B every accession falls through to a regex over `UNP`
    # lines in the mmCIF -- and whatever the file does not state is a dropped pair. 644 of tranche
    # B's candidates died there. `v2_entry_meta.json` carries a UniProt list for all 112,039 PDB
    # entries, taken from the PDB API when B's paper pool was selected; it answers for 622 of them.
    # The sweep still wins where both speak, since it is the pair's own recorded target.
    meta_path = os.path.join(PAPERS, 'v2_entry_meta.json')
    n_meta = 0
    if os.path.exists(meta_path):
        for code, v in json.load(open(meta_path)).items():
            unp = (v.get('uniprot') or [None])[0]
            if unp and code.upper() not in tgt:
                tgt[code.upper()] = unp
                n_meta += 1
    print('targets: %d from the sweep, %d added from v2_entry_meta' % (len(tgt) - n_meta, n_meta))

    # ---- candidate pairs ---------------------------------------------------------------------
    want = {'reasoning': lambda r: r['is_reasoning'],
            'observation_only': lambda r: not r['is_reasoning'],
            'all': lambda r: True}[a.reason_mode]
    rows = json.load(open(a.pairs))
    cand = [r for r in rows
            if want(r) and r['has_structures'] and r['has_pocket']
            and r['n_labellers'] >= a.min_labellers]
    print('sarlitA %s pairs with structures + an A-side accession: %d'
          % (a.reason_mode, len(cand)))

    # ---- make sure the mmCIFs are on disk ---------------------------------------------------
    need = sorted({(r.get('pdb_id_a') or '').upper() for r in cand})
    missing = [p for p in need if not os.path.exists(cif_path(p))]
    print('A-side accessions: %d distinct, %d not in the mirror' % (len(need), len(missing)))
    if missing and not a.no_fetch:
        got = sum(1 for p in missing if fetch_cif(p))
        print('  downloaded %d/%d' % (got, len(missing)))

    # ---- resolve A's chemical component per accession ---------------------------------------
    facts = {}
    for p in need:
        facts[p] = cif_facts(p)
    ccd_cache = {}

    def ccd_smiles(code):
        if code not in ccd_cache:
            try:
                m, _names = E.ccd_mol(code)
                ccd_cache[code] = canon(Chem.MolToSmiles(m)) if m else None
            except Exception:
                ccd_cache[code] = None
        return ccd_cache[code]

    def skel(smi):
        """InChIKey's first block: the connectivity skeleton, blind to stereo and protonation."""
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            return None
        try:
            return Chem.MolToInchiKey(m).split('-')[0]
        except Exception:
            return None

    skel_cache = {}

    def ccd_skel(code):
        if code not in skel_cache:
            skel_cache[code] = skel(ccd_smiles(code))
        return skel_cache[code]

    def resolve_code(pdb, smi_a):
        """-> (CCD id of the component that IS compound A here, route) or (None, None).

        Route 3 exists because routes 1 and 2 demand EXACT canonical SMILES equality, and a worker
        who derived compound A from an IUPAC name in prose will not reproduce the deposited
        ligand's protonation state, tautomer or stereo annotation even when it is unarguably the
        same compound. Matching on InChIKey's connectivity block instead is still an identity
        claim about the skeleton -- not a similarity threshold, which is what the docstring's "a
        table computed from the wrong ligand is worse than no pair at all" rules out. It is a
        weaker claim than route 1 or 2, so the route is written onto the row and can be held out.

        Measured on A+B: route 3 recovers 90 of the 940 components an exact match missed. The other
        850 are compound A genuinely not being present in the accession the worker cited, which is
        a limit of the data, not of the matcher.
        """
        ca = canon(smi_a)
        if not ca:
            return None, None
        for code, smi in (lig.get(pdb) or {}).items():      # route 1: the PDB sweep's own record
            if canon(smi) == ca:
                return code, 'sweep_exact'
        comps = sorted(facts.get(pdb, (set(), None))[0])
        for code in comps:                                  # route 2: match against the file
            if ccd_smiles(code) == ca:
                return code, 'cif_exact'
        sa = skel(ca)
        if sa:
            for code in comps:                              # route 3: connectivity only
                if ccd_skel(code) == sa:
                    return code, 'cif_skeleton'
        return None, None

    # ---- build the evidence and the rows -----------------------------------------------------
    drop = collections.Counter()
    built, excluded = [], []

    def reject(r, why):
        """Record a dropped candidate so it stays on disk instead of vanishing.

        `sft_data.load_rows_jsonl` asserts that an arm HAS excluded rows and that every one is a
        REJECT with an empty completion -- the mechanism that guarantees no pair is ever quietly
        dropped from a corpus. sarlitA's equivalent of a chair REJECT is a pair this builder could
        not turn into evidence, so those are what go here, each carrying the reason.
        """
        drop[why] += 1
        excluded.append((r, why))

    for i, r in enumerate(cand, 1):
        pdb = (r.get('pdb_id_a') or '').upper()
        if not os.path.exists(cif_path(pdb)):
            reject(r, 'no mmCIF on disk')
            continue
        target = tgt.get(pdb) or facts.get(pdb, (set(), None))[1]
        if not target:
            reject(r, 'no UniProt target (cannot prove no leakage)')
            continue
        if target in val_targets:
            reject(r, 'shares a benchmark target')
            continue
        if pdb in val_pdbs:
            reject(r, 'shares a benchmark PDB')
            continue
        code, code_route = resolve_code(pdb, r.get('smiles_a'))
        if not code:
            reject(r, "A's chemical component not identifiable")
            continue
        smi_a, smi_b = canon(r.get('smiles_a')), canon(r.get('smiles_b'))
        if not smi_a or not smi_b:
            reject(r, 'unparseable SMILES')
            continue
        if smi_a == smi_b:
            reject(r, 'A and B are the same molecule')
            continue
        if smi_a in val_smiles:
            reject(r, 'shares a benchmark input SMILES')
            continue
        sentence = (r.get('author_reason') or r.get('evidence_quote') or '').strip()
        if len(sentence) < 15:
            reject(r, 'no usable rationale sentence')
            continue
        qa, qb = props(smi_a), props(smi_b)
        if not qa or not qb:
            reject(r, 'descriptors uncomputable')
            continue
        # `analogue_pdb`/`analogue_code` are the LABEL side: the analogue's own crystal, which
        # sarlitA pairs do not have and which the model must never see anyway. Passed empty with
        # with_label_side=False so the label half is never assembled.
        rec = {'pdb': pdb, 'input_code': code, 'input': smi_a, 'analogue': smi_b,
               'target': target, 'analogue_pdb': None, 'analogue_code': None,
               'tanimoto': tanimoto(smi_a, smi_b),
               'heavy': [qa['heavy'], qb['heavy']], 'clogp': [qa['clogp'], qb['clogp']],
               'tpsa': [qa['tpsa'], qb['tpsa']], 'rotb': [qa['rotb'], qb['rotb']],
               'hbd': [qa['hbd'], qb['hbd']], 'hba': [qa['hba'], qb['hba']]}
        try:
            ev = E.build(rec, with_label_side=False)
        except Exception as ex:
            reject(r, 'evidence_v4 raised: %s' % type(ex).__name__)
            continue
        if not ev or not ev.get('MODEL_INPUT', {}).get('atoms'):
            reject(r, 'no describable complex (ligand/pocket unusable)')
            continue
        built.append((r, ev, target, pdb, sentence, code_route))
        if i % 100 == 0:
            print('  %d/%d scanned, %d built' % (i, len(cand), len(built)), flush=True)

    print('\nbuilt %d training pairs; dropped %d:' % (len(built), sum(drop.values())))
    for k, n in drop.most_common():
        print('    %-48s %d' % (k, n))

    # ---- write both arms ---------------------------------------------------------------------
    rows_pocket, rows_blind = list(val_pocket), list(val_blind)
    for r, ev, target, pdb, sentence, code_route in built:
        mi = ev['MODEL_INPUT']
        pid = '%s %s->%s' % (pdb, r.get('compound_a'), r.get('compound_b'))
        for pocket, sink in ((True, rows_pocket), (False, rows_blind)):
            prompt = S.alpaca_prompt(S.render_prompt(target, mi, pocket=pocket))
            S.assert_no_leak(prompt, ev)
            sink.append({
                'pair': pid,
                'target': target,
                'pdb': pdb,
                'split': 'train',
                'verdict': 'ADOPT',
                'label_generation': 'sarlitA',
                'tranche': r.get('tranche') or 'A',
                # Which identity claim put compound A in this pocket. 'cif_skeleton' is the weaker
                # connectivity-only match, kept separable so it can be held out.
                'code_route': code_route,
                'arm': 'pocket' if pocket else 'blind',
                'prompt': prompt,
                'completion': S.render_assistant(sentence, ev['ANSWER']['analogue_smiles']),
                'reference_sentence': sentence,
                'analogue_smiles': ev['ANSWER']['analogue_smiles'],
                'input_smiles': mi['input_smiles'],
                'n_atom_rows': len(mi['atoms']),
                'table_residues': sorted(S.table_residues(mi)),
                'reference_residues': sorted(S.residue_tokens(sentence)),
                'n_labellers': r.get('n_labellers'),
                'reason_type': r.get('reason_type'),
                'structure_route_a': r.get('structure_route_a'),
                'structure_route_b': r.get('structure_route_b'),
                'pmid': r.get('pmid'),
            })

    for r, why in excluded:
        pid = '%s %s->%s' % ((r.get('pdb_id_a') or '?').upper(),
                             r.get('compound_a'), r.get('compound_b'))
        for pocket, sink in ((True, rows_pocket), (False, rows_blind)):
            sink.append({
                'pair': pid,
                'target': None,
                'pdb': (r.get('pdb_id_a') or '').upper(),
                'split': 'excluded',
                'verdict': 'REJECT',
                'label_generation': 'sarlitA',
                'tranche': r.get('tranche') or 'A',
                # A rejected candidate has no component route by definition -- and reading the
                # loop variable left over from the built-rows loop above would stamp every REJECT
                # with the last adopted pair's route.
                'code_route': None,
                'arm': 'pocket' if pocket else 'blind',
                'prompt': '',
                'completion': '',
                'reference_sentence': '',
                'analogue_smiles': '',
                'input_smiles': r.get('smiles_a') or '',
                'n_atom_rows': 0,
                'table_residues': [],
                'reference_residues': [],
                'reject_reason': why,
                'pmid': r.get('pmid'),
            })

    # the three leakage guarantees, re-measured on what was actually written
    tr = [x for x in rows_pocket if x['split'] == 'train']
    assert not ({x['target'] for x in tr} & val_targets), 'target leak'
    assert not ({x['pdb'] for x in tr} & val_pdbs), 'pdb leak'
    assert not ({x['input_smiles'] for x in tr} & val_smiles), 'input smiles leak'
    assert not ({x['pair'] for x in tr} & val_pairs), 'pair leak'

    for name, rws in (('sft_pocket.jsonl', rows_pocket), ('sft_blind.jsonl', rows_blind)):
        with open(os.path.join(a.out_dir, name), 'w') as fh:
            for x in rws:
                fh.write(json.dumps(x) + '\n')
    print('\nwrote %s  (%d train + %d val rows per arm)'
          % (a.out_dir, len(tr), len(val_pocket)))
    print('leakage re-measured on the written rows: target/pdb/smiles/pair all clean')
    print('distinct papers contributing: %d'
          % len({x.get('pmid') for x in tr}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
