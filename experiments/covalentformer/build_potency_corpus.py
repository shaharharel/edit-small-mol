#!/usr/bin/env python
"""Turn the w4 potency labels into an SFT corpus, by the same rules the 14k was built with.

The headline experiment is "does a potency-driven 21k beat the crystal-derived 14k", and that
comparison is only worth running if both corpora were built the same way. `sft_data.py` built
the 14k and encodes five invariants; every one is reproduced here, and the places where the w4
data forces a difference are named rather than smoothed over.

THE FIVE INVARIANTS, CARRIED OVER

 1. ALPACA FORMAT, HELD FIXED. `sft_data.py` says in capitals not to "fix" this to per-model
    chat templates, because that would confound the template with the model and the row
    comparison would stop being a single-variable read. The instruction string and the
    `### Instruction:` / `### Input:` / `### Response:` skeleton are copied verbatim.
 2. POCKET AND BLIND EMITTED IN ONE PASS, same rows, same ids, same split. If the blind run
    matches the pocket run then the contact table carried no signal, and that is the one
    result this pipeline exists to be able to detect. Building them separately would let a
    reshuffled split confound it, so they are written together and never separately.
 3. SPLIT BY PROTEIN TARGET, seeded. A random row split would put the same target either side
    and the val number would measure memorisation of a pocket rather than generalisation to
    one.
 4. THE MODEL_INPUT / LABEL_ONLY BOUNDARY IS STRUCTURAL. `render_prompt` is handed the target
    and the input block and nothing else -- never the record -- so the analogue's structure is
    not in its scope and a later edit cannot reach it. The analogue is the ANSWER; at
    inference it does not exist.
 5. ASSERT NO LEAK on every row before it is written.

WHERE THE W4 DATA FORCES A DIFFERENCE, AND WHAT IS DONE ABOUT IT

  contact-row schema  w4 writes `el`/`dist_A`; the 14k's renderer expects
                      `element`/`distance_A`, and also renders `polar_partner` columns that
                      w4 packets do not carry. Mapped field by field below. The polar-partner
                      rows are simply absent -- not faked -- so a w4 prompt is a strict subset
                      of a 14k prompt in that one respect, and it is recorded in the manifest.
  the label           the 14k's sentence came from a chair adjudicating several labellers. The
                      w4 label is one labeller's sentence, with 3,001 of 19,976 tasks labelled
                      twice. Where two exist we keep BOTH as separate rows, because discarding
                      one would throw away the only disagreement signal in the corpus, and
                      averaging sentences is not a thing that can be done.
  word_budget         present in T3 packets, absent from all 9,967 T2 packets. T2 labellers
                      therefore overran a budget they were never shown 22.6% of the time
                      against T3's 17.9%. Tagged per row as `word_budget_shown` so the
                      covariate is recoverable rather than silently mixed in.

Usage:
  python experiments/covalentformer/build_potency_corpus.py \
      --pkg ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t2 \
      --pkg ~/Downloads/covalentformer_labelling_task/w4_hit2lead_intent_t3 \
      --stereo ~/Downloads/covalentformer_labelling_task/pocketpair_stereo_1.5k \
      --stereo-train-frac 0.8 --out data/sft_out_potency_21k
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

SEED = 0
VAL_FRACTION = 0.15

# Copied verbatim from sft_data.py -- see invariant 1. Do not adapt per model.
INSTRUCTION = ('You are a medicinal chemist. Given a target, an input ligand and the measured '
               'contacts that ligand makes in the binding site, propose one analogue and give '
               'the design reason for it. Answer with the reason, then a line beginning '
               '"SMILES: " and nothing else.')
ALPACA = '### Instruction:\n%s\n\n### Input:\n%s\n\n### Response:\n'


def alpaca_prompt(input_block):
    return ALPACA % (INSTRUCTION, input_block)


def render_prompt(target, model_input, pocket=True):
    """The user turn. Takes the target and the INPUT block only -- never the record.

    Invariant 4 is enforced by this signature: the analogue is not in scope here, so no future
    edit can leak it without changing the function's arguments, which is a visible change.
    """
    L = ['TARGET: %s' % target,
         'INPUT SMILES: %s' % model_input['input_smiles']]
    if not pocket:
        L += ['', 'No pocket structure is provided.']
        return '\n'.join(L)
    L += ['',
          'MEASURED POCKET CONTACTS of the input ligand, one row per heavy atom '
          '(nearest protein atom within %.1f A):' % (model_input.get('cutoff_A') or 4.0),
          '%-5s %-2s %-15s %-5s %5s %5s | %s'
          % ('atom', 'el', 'faces', 'chain', 'dist', 'ang', 'interaction')]
    no_contact = []
    for a in model_input['atoms']:
        it = a.get('interaction') or ''
        if it.startswith('no contact within') and '[' not in it:
            no_contact.append(a['atom'])
            continue
        d = a.get('distance_A')
        L.append('%-5s %-2s %-15s %-5s %5s %5s | %s'
                 % (a['atom'], a.get('element') or '', a.get('faces') or '',
                    a.get('chain') or '-',
                    ('%.2f' % d) if isinstance(d, (int, float)) else '-',
                    ('%.0f' % a['angle_deg']) if a.get('angle_deg') else '-', it))
    if no_contact:
        L.append('NOTHING WITHIN %.1f A (listed, so the table is complete): %s'
                 % ((model_input.get('cutoff_A') or 4.0), ', '.join(no_contact)))
    # The residue block, in the SAME wording and ordering the literature corpora use, so the two
    # label sources are compared at one pocket representation and not two.
    res = model_input.get('residues') or []
    if res:
        L += ['',
              'POCKET RESIDUES WITHIN %.1f A of any ligand atom, with closest approach:'
              % (model_input.get('cutoff_A') or 5.0),
              ', '.join('%s %.1f' % (r.get('residue'), r.get('closest_A'))
                        for r in res if r.get('closest_A') is not None)]
    return '\n'.join(L)


def render_assistant(sentence, analogue_smiles):
    return '%s\nSMILES: %s' % (sentence.strip(), analogue_smiles)


def model_input_from_packet(p):
    """w4 packet -> the 14k renderer's `model_input`. Field mapping only, nothing invented."""
    atoms = []
    for r in (p.get('pocket_contacts') or []):
        atoms.append({
            'atom': r.get('atom'),
            'element': r.get('el'),
            'faces': r.get('faces'),
            'chain': r.get('chain'),
            'distance_A': r.get('dist_A'),
            'angle_deg': r.get('angle_deg'),
            'interaction': r.get('interaction'),
            # w4 packets carry no polar_partner column; it is ABSENT, not blank, and the
            # manifest records that a w4 prompt lacks those rows.
        })
    # THE CUTOFF AND THE RESIDUE BLOCK TRAVEL WITH THE PACKET. This renderer hardcoded "within
    # 4.0 A" in the prompt text and ignored `pocket_residues`, which was correct for T1-T3 and
    # silently wrong for the v14 packets: the prompt would have CLAIMED 4.0 A over 5.0 A data and
    # dropped the block entirely, so the machine-labelled arm would not have been the same pocket
    # representation as the literature arms -- and the comparison between them is the programme.
    # Old packages carry no `pocket_cutoff_A`, so they still render exactly as before.
    return {'input_smiles': p.get('input_smiles'), 'atoms': atoms,
            'cutoff_A': p.get('pocket_cutoff_A') or 4.0,
            'residues': p.get('pocket_residues') or []}


RES_RE = re.compile(r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|'
                    r'TRP|TYR|VAL)\s?-?\s?(\d{1,4})\b', re.I)

# The contract's cardinal prohibition. A sentence must be one a chemist could have written
# BEFORE the assay result existed, because at inference the model has the input and the pocket
# and nothing else. A corpus whose sentences assert outcomes teaches it to assert outcomes it
# cannot know. Lifted from w4_eval_submissions.py so the corpus and the QA agree.
OUTCOME = [r'\bimprove[sd]?\b', r'\bimprovement\b', r'\bmore potent\b', r'\bless potent\b',
           r'\bmore active\b', r'\bbetter (?:affinity|binding|potency)\b',
           r'\bpotency gain\b', r'\bgains? potency\b', r'\bboosts? (?:potency|affinity)\b',
           r'\b\d+(?:\.\d+)?\s*-?\s*fold\b', r'\bIC50\b', r'\bEC50\b', r'\bKi\b',
           r'\bKd\b', r'\bpIC50\b', r'\bnM\b', r'\b[\u00b5u]M\b', r'\bhigher affinity\b']
OUTCOME_RE = [re.compile(x, re.I) for x in OUTCOME]


def adjudicate(sentence, cited, table_residues):
    """-> (verdict, reason). The w4 rounds had no chair, so the verdict is mechanical.

    `load_rows_jsonl` ASSERTS that excluded rows exist and are the REJECTs with empty
    completions -- that assertion is the guard stopping a rejected label from reaching
    training, and a corpus without any would not load at all. The 14k got its REJECTs from a
    chair adjudicating several labellers. The w4 rounds have one labeller per task and no
    adjudication, so the only rejection signal available is the mechanical one, and two of
    those rules are worth rejecting on rather than merely counting:

      outcome asserted   the contract's central prohibition, measured at 1 label in 11,462
                         and 2 in 11,509. Training on these teaches exactly the failure the
                         contract was written to prevent.
      phantom residue    cites a residue that is not a row of its own packet's table. 29
                         labels. This is R's own measured failure mode -- 27.1% of its
                         sentences name a residue absent from the table -- so a corpus
                         carrying it trains the thing we are trying to fix.

    Everything else the QA flags (a word-budget overrun, a packing row read as chemistry) is
    recorded on the row but does NOT reject: those are style and emphasis, not a wrong claim.
    """
    for rx in OUTCOME_RE:
        m = rx.search(sentence or '')
        if m:
            return 'REJECT', 'outcome_asserted:%s' % m.group(0)
    if table_residues:
        # cited_residues is a list of DICTS -- {'residue': 'GLY91', 'atom': 'CA',
        # 'dist_A': 3.55} -- not a list of strings. Stringifying the dict made every single
        # citation look phantom and rejected 18,536 of 24,381 rows, against the 29 the
        # mechanical QA actually finds. Read the 'residue' key.
        phantom = []
        for c in (cited or []):
            name = c.get('residue') if isinstance(c, dict) else c
            if not name:
                continue
            if re.sub(r'[^A-Z0-9]', '', str(name).upper()) not in table_residues:
                phantom.append(name)
        if phantom:
            return 'REJECT', 'phantom_residue:%s' % ','.join(map(str, phantom[:3]))
    return 'ACCEPT', ''


def table_residue_set(p):
    """Every residue THIS PACKET SHOWS -- the contact table AND the residue block.

    THE NAME IS NOW A LIE AND THE BEHAVIOUR IS THE POINT. Under v15 the contract explicitly
    invites a citation of a residue that appears only in `pocket_residues`, with `atom` null,
    and 15.5% of the round's 20,065 residue mentions are exactly that. Allowing only the table
    would have marked each of those labels `phantom_residue` and pushed roughly a quarter of the
    corpus into the excluded rows -- the SAME mistake, in its third form: v14's rule 1 forbade
    what the round was testing, v14's checker failed the citations it invited, and this function
    would have rejected the labels that resulted. A residue in neither view is still phantom.
    """
    out = set()
    for r in (p.get('pocket_contacts') or []):
        f = (r.get('faces') or '')
        m = RES_RE.search(f)
        if m:
            out.add((m.group(1) + m.group(2)).upper())
    for b in (p.get('pocket_residues') or []):
        nm = re.sub(r'[^A-Z0-9]', '', str(b.get('residue') or '').upper())
        if nm:
            out.add(nm)
    return out


def assert_no_leak(prompt, analogue_smiles, sentence, input_smiles):
    """Invariant 5. The analogue must not be DISCLOSED by the prompt.

    The first version of this tested `analogue_smiles in prompt` and fired 182 times. Every
    one was a false positive, and the reason is instructive: a TRUNCATION edit yields an
    analogue whose SMILES string is a substring of the input's. One real case --

        input     CC(C)NC(=O)c1ccc(F)c2c1CC(...)CO2      isopropylamide
        analogue    NC(=O)c1ccc(F)c2c1CC(...)CO2         primary amide, +0.69 log

    -- is a legitimate single-site edit on 79 tasks. The analogue is not disclosed by that:
    nothing in the prompt says which prefix to drop, and the model cannot read the answer out
    of its own input. Testing for substring-of-the-prompt therefore measures the shape of the
    edit, not a leak.

    What WOULD be a leak is the analogue appearing somewhere the input does not explain -- in
    the contact table, the caveats, or the instruction. So the test is: the analogue must not
    occur in the prompt ANYWHERE OUTSIDE the input-SMILES line.
    """
    if analogue_smiles:
        stripped = prompt.replace(input_smiles or '\x00', '')
        if analogue_smiles in stripped:
            raise AssertionError('analogue SMILES appears in the prompt outside the input line')
    if sentence and len(sentence) > 40 and sentence[:40] in prompt:
        raise AssertionError('the label sentence appears in the prompt')


def load_submissions(pkg):
    """task_id -> [label, ...]. Both labels kept where a task was double-labelled."""
    out = defaultdict(list)
    for f in (Path(pkg) / 'submissions').glob('*.json'):
        try:
            j = json.loads(f.read_text())
        except Exception:
            continue
        items = j if isinstance(j, list) else (j.get('labels') or j.get('tasks') or [j])
        if isinstance(items, dict):
            items = [items]
        for it in items:
            if isinstance(it, dict) and it.get('task_id') and it.get('reasoning'):
                out[it['task_id']].append(it)
    return out


def rows_from_pkg(pkg, source, stereo=False):
    pkg = Path(pkg)
    subs = load_submissions(pkg)
    rows = []
    for pf in sorted((pkg / 'packets').glob('*.json')):
        p = json.loads(pf.read_text())
        mi = model_input_from_packet(p)
        tabres = table_residue_set(p)
        target = p.get('target_name') or p.get('target_chembl_id') or '?'
        for t in (p.get('tasks') or []):
            tid = t.get('task_id')
            an = t.get('analogue_smiles')
            if not (tid and an):
                continue
            for lab in subs.get(tid, []):
                verdict, why = adjudicate(lab['reasoning'], lab.get('cited_residues'), tabres)
                rows.append({
                    'verdict': verdict, 'verdict_reason': why,
                    # train_sft.py keys every example on `pair` and names it in its
                    # over-length error, so the identifier has to be meaningful when a row
                    # fails. The w4 task_id already encodes input__target::analogue, which is
                    # the same information the 14k's "13CV A1DFD->A1DFE" carried.
                    'pair': tid,
                    'task_id': tid, 'source': source, 'is_stereo': stereo,
                    'target': target, 'target_chembl_id': p.get('target_chembl_id'),
                    'input_smiles': p.get('input_smiles'), 'analogue_smiles': an,
                    'sentence': lab['reasoning'],
                    'cited_residues': lab.get('cited_residues') or [],
                    'confidence': lab.get('confidence'),
                    'mechanism': lab.get('mechanism'),
                    'potency_gain_log': t.get('potency_gain_log'),
                    'word_budget_shown': 'word_budget' in t,
                    '_model_input': mi,
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', action='append', required=True)
    ap.add_argument('--stereo')
    ap.add_argument('--stereo-train-frac', type=float, default=0.8)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=SEED)
    a = ap.parse_args()

    rows = []
    for pkg in a.pkg:
        r = rows_from_pkg(pkg, Path(pkg).name)
        print(f'{Path(pkg).name:34} {len(r):6,} rows')
        rows += r
    stereo_rows = []
    if a.stereo:
        stereo_rows = rows_from_pkg(a.stereo, Path(a.stereo).name, stereo=True)
        print(f'{Path(a.stereo).name:34} {len(stereo_rows):6,} rows (stereo)')

    # ---- invariant 3: split by protein target, seeded ----
    rnd = random.Random(a.seed)
    targets = sorted({r['target_chembl_id'] or r['target'] for r in rows})
    rnd.shuffle(targets)
    n_val = max(1, int(round(len(targets) * VAL_FRACTION)))
    val_targets = set(targets[:n_val])

    # stereo is split by TASK, held out as a probe, and never mixed into val-by-target --
    # it is a different question and conflating it would make both unreadable
    rnd2 = random.Random(a.seed + 1)
    st_ids = sorted({r['task_id'] for r in stereo_rows})
    rnd2.shuffle(st_ids)
    n_st_train = int(round(len(st_ids) * a.stereo_train_frac))
    st_train = set(st_ids[:n_st_train])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fh = {k: open(out / f'sft_{k}.jsonl', 'w') for k in ('pocket', 'blind')}
    stats = defaultdict(int)
    rej = defaultdict(int)
    leaks = 0
    for r in rows + stereo_rows:
        if r['is_stereo']:
            split = 'train' if r['task_id'] in st_train else 'stereo_holdout'
        else:
            split = 'val' if (r['target_chembl_id'] or r['target']) in val_targets else 'train'
        if r.get('verdict') == 'REJECT':
            split = 'excluded'
        completion = ('' if r.get('verdict') == 'REJECT'
                      else render_assistant(r['sentence'], r['analogue_smiles']))
        for kind, pocket in (('pocket', True), ('blind', False)):
            prompt = alpaca_prompt(render_prompt(r['target'], r['_model_input'], pocket=pocket))
            try:
                assert_no_leak(prompt, r['analogue_smiles'], r['sentence'],
                               r['input_smiles'])
            except AssertionError as e:
                leaks += 1
                print(f'  LEAK on {r["task_id"]}: {e}')
                continue
            rec = {k: v for k, v in r.items() if not k.startswith('_')}
            rec.update({'split': split, 'prompt': prompt, 'completion': completion,
                        'arm': kind})
            fh[kind].write(json.dumps(rec) + '\n')
        if r.get('verdict') == 'REJECT':
            rej[(r.get('verdict_reason') or '').split(':')[0]] += 1
        stats[split] += 1
        stats['stereo' if r['is_stereo'] else 'potency'] += 1
    for f in fh.values():
        f.close()

    n = sum(stats[k] for k in ('train', 'val', 'stereo_holdout'))
    print(f'\nwrote {out}/sft_pocket.jsonl and sft_blind.jsonl')
    print(f'  rows                {n:,}  (identical in both files, same ids and splits)')
    print(f'  train               {stats["train"]:,}')
    print(f'  val (by target)     {stats["val"]:,}   over {len(val_targets)} held-out targets')
    print(f'  stereo_holdout      {stats["stereo_holdout"]:,}')
    print(f'  excluded (REJECT)   {stats["excluded"]:,}   {dict(rej)}')
    print(f'  potency / stereo    {stats["potency"]:,} / {stats["stereo"]:,}')
    print(f'  leak assertions     {leaks}')
    (out / 'MANIFEST.json').write_text(json.dumps({
        'built_from': a.pkg, 'stereo_from': a.stereo,
        'instruction': INSTRUCTION, 'format': 'alpaca, verbatim from sft_data.py',
        'val_fraction_by_target': VAL_FRACTION, 'seed': a.seed,
        'n_rows': n, 'splits': dict(stats), 'n_val_targets': len(val_targets),
        'stereo_train_frac': a.stereo_train_frac,
        'differences_from_14k': [
            'contact rows mapped el->element, dist_A->distance_A',
            'w4 packets carry no polar_partner columns, so those rows are absent from the prompt',
            'label is one labeller sentence, not a chair adjudication; both kept where double-labelled',
            'word_budget_shown tags the T2/T3 covariate (T2 lacked it on all tasks)',
        ],
    }, indent=2))
    if leaks:
        sys.exit(f'{leaks} leak assertions fired -- not shippable')


if __name__ == '__main__':
    main()
