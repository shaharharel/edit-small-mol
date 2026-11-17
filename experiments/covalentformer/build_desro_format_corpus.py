#!/usr/bin/env python
"""Translate PocketPair into DESRO's native training format (the DESRO-B arm).

WHY A SECOND FORMAT AT ALL. DESRO-A trains DESRO on our corpus in OUR format, which isolates the
base model with data, format and LoRA config held fixed -- that is the clean comparison against
ChemDFM. This file is for the other question: DESRO's own format is a STAGED rationale, and our
forced-prefix result says a staged rationale is where the leverage is (an oracle rationale moves
recovery from 0.188 to 0.703). So it is worth asking whether its native scaffolding helps, even
though the arm confounds base model and format together.

DESRO's format, from `DESRO_code/DESRO/desro/build_train.py`:

    Improve the <prop> of <mol>SMILES</mol>.  Let's think step by step.
    <property_analysis> ... </property_analysis>
    <rule> ... </rule> <rule> ... </rule>
    <modification> So we should keep <fragA>common</fragA>, and modify <fragB>old</fragB>. </modification>
    The optimized fragment is <fragB>new</fragB>

THREE DECISIONS, each of which could be made differently:

  the POCKET goes in <property_analysis>. DESRO has no structural channel at all -- its tasks are
  property optimisation (BBBP, pLogP, QED, ADMET, GDSC) with no protein anywhere -- so there is no
  native slot for a contact table. Putting it in the analysis block is the only placement that
  keeps it inside the reasoning rather than the instruction.

  our RATIONALE becomes one <rule>, not several. DESRO's rules are induced from outcome data across
  many pairs; ours is a single reviewed sentence about one pair. Splitting that sentence on commas
  to manufacture three rules would fabricate a structure the label does not have.

  a `SMILES:` LINE IS APPENDED after DESRO's fragment answer. DESRO emits a FRAGMENT and relies on
  its own toolkit to reassemble the molecule; without a full molecule we cannot score validity,
  Tc-to-input, recovery or anything else in the section-3 panel, and the arm would be unscorable
  against every other arm. The chain is kept verbatim and the molecule added, so the format is
  DESRO's plus one line, and that difference is stated rather than hidden.

Fragment decomposition is by MCS (`rdFMCS`), so `fragA` is the shared core and each side's `fragB`
is what that side has and the other does not. Rows where the MCS is degenerate -- smaller than 40%
of either molecule, or leaving one side with no unique atoms -- are DROPPED rather than coerced,
because a wrong fragA/fragB split teaches the model to move the wrong part of the molecule.
"""
from __future__ import annotations

import argparse
import json
import os
import re

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS

RDLogger.DisableLog('rdApp.*')
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'v6/sft_out_g3g4/sft_pocket.jsonl')
MIN_CORE_FRAC = 0.40

# NO SOLVENT FILTER, AND THE REASON IS WORTH RECORDING.
#
# Representing an empty fragment as `[H]` recovered 1,917 pairs that a degenerate-MCS test had been
# discarding. Inspecting them turned up rows whose changed fragment canonicalises to something that
# LOOKS like a crystallisation additive -- `CN(C)C=O`, `CO`, `CC(=O)O`, `O` -- and a blocklist was
# written against them. That was wrong twice:
#
#   1. A fragment is a SUBSTITUENT, not a free molecule. `CO` is methanol as a molecule and a
#      METHOXY group as a fragment; `CC(=O)O` is acetic acid or a carboxylic acid substituent;
#      `CN(C)C=O` is dimethylformamide or an N,N-dimethylamide. Matching fragment SMILES against
#      solvent SMILES cannot tell these apart, because they are the same string.
#   2. The blocklist also held `C`, `CC` and `c1ccccc1`, i.e. methyl, ethyl and phenyl -- the three
#      most common edits in the entire corpus. It dropped 2,521 pairs, an order of magnitude more
#      than the 222 it was aimed at.
#
# The test that WOULD identify a solvent artefact is whether the fragment is a disconnected
# component of the deposited structure. Checked directly: 0 of the 8,917 rows have a `.` in either
# SMILES, so every structure here is a single connected component and no pair in this corpus is a
# free-solvent artefact. There is nothing to filter. If a future corpus admits multi-component
# ligands, test for the disconnection, never for the fragment string.


FULL_TABLE = False


def _table_block(prompt):
    """The contact-table rows out of the source prompt, header included, nothing else.

    Lifted from the prompt the other arms are shown rather than rebuilt from `table_residues`,
    because the point of D.4 is that this arm sees the SAME evidence; re-deriving it would risk a
    different envelope and make the comparison meaningless again.
    """
    m = re.search(r'^atom\s+el\s+faces.*?$', prompt, re.M)
    if not m:
        return ''
    rows = [m.group(0)]
    # lstrip the newline that m.end() stops before: without it splitlines() yields '' first and
    # the blank-line terminator below fires immediately, returning an empty table silently.
    for line in prompt[m.end():].lstrip('\n').splitlines():
        if not line.strip():
            break
        if line.startswith('###') or line.upper().startswith(('TARGET', 'INPUT SMILES')):
            break
        rows.append(line.rstrip())
    return '\n'.join(rows) if len(rows) > 1 else ''

def pocket_summary(r):
    """The <property_analysis> body: the target, and the residues the TABLE lists.

    `table_residues`, not `reference_residues`. The reference ones are the subset the chemist's
    sentence happens to name, so putting those in the prompt would hand the model the answer's
    own evidence. The table is what the other arms are shown, which is what keeps this comparable.
    """
    res = sorted(r.get('table_residues') or [])
    head = ('The objective is binding affinity against %s (PDB %s).'
            % (r.get('target'), r.get('pdb')))
    if FULL_TABLE:
        # D.4. The residue-list form below carries NO DISTANCES, and that turned out to dominate
        # the arm: the converted prompt came to 333 characters with 8 residue names and zero
        # decimal numbers, against 3,186 characters and 32 distances in the prompt every other arm
        # receives. The model then invented geometry it had never been given -- attribution to a
        # real table row ran 0.061 against 0.978 for our format -- so the "native format" row was
        # measuring format AND the loss of the pocket together, which is not the comparison it
        # claims to be. The slot is free text, so the measured table goes in verbatim and the two
        # effects separate.
        tbl = _table_block(r.get('prompt') or '')
        if tbl:
            return '%s The measured contacts of the input ligand, one row per heavy atom:\n%s' % (
                head, tbl)
        # Fall through rather than silently shipping a tableless row under a --full-table build.
        return head + ' No pocket contact table is available for this structure.'
    if not res:
        return head + ' No pocket residues are tabulated for this structure.'
    return ('%s The ligand contacts %d pocket residues within the tabulated envelope: %s.'
            % (head, len(res), ', '.join(res)))


def _frag_smiles(mol, keep):
    """SMILES of the atoms in `keep`, as a substituent rather than a free molecule.

    An EMPTY set returns `[H]`, and that single line is the whole of fix D.2. The previous
    decomposition treated "this side has no unique atoms" as a degenerate MCS and dropped the pair,
    which is wrong: a pure ADDITION has nothing unique on the input side and a pure DELETION has
    nothing unique on the analogue side, and both are perfectly well-formed edits -- they are, in
    fact, the two most common kinds. DESRO's own format has the same need and the same answer: the
    fragment being replaced is hydrogen. Dropping them taught nothing and cost a third of the
    corpus.
    """
    if not keep:
        return '[H]'
    return Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(keep), canonical=True)


def _n_components(mol, keep):
    """How many disconnected pieces the kept atoms fall into, counting bonds among them only.

    `<fragB>` in DESRO's grammar is ONE fragment with ONE attachment point. When an edit changes two
    separated parts of the molecule at once, the unique atoms are two components and
    MolFragmentToSmiles happily returns them dotted -- `N.FC(F)(F)Oc1ccccc1`, i.e. "replace benzyl
    with ammonia-plus-trifluoromethoxybenzene", which is not an instruction anything can execute.
    Measured on the first 1,200 rows of the unfixed output: 25% of `fragB_old` and 26% of
    `fragB_new` were dotted. Those pairs are real edits, they are just not expressible in this
    grammar, so they are DROPPED with a counted reason rather than written as nonsense.
    """
    if not keep:
        return 0
    seen, comps = set(), 0
    for start in keep:
        if start in seen:
            continue
        comps += 1
        stack = [start]
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            for nb in mol.GetAtomWithIdx(i).GetNeighbors():
                j = nb.GetIdx()
                if j in keep and j not in seen:
                    stack.append(j)
    return comps


def decompose(smi_a, smi_b):
    """(core, input-side unique fragment, analogue-side unique fragment), or a string reason.

    A string return is a drop reason, counted by the caller. The reasons are all cases where naming
    a fragA/fragB split would teach the model to move the wrong part of the molecule.
    """
    a = Chem.MolFromSmiles(smi_a or '')
    b = Chem.MolFromSmiles(smi_b or '')
    if a is None or b is None:
        return 'unparseable SMILES'

    # completeRingsOnly=True, and it is not a detail.
    #
    # With it False the MCS happily bisects an aromatic ring, and then every fragment taken from
    # either side of the split is a partial ring: measured fragments like `cn`, `cnn-c1ccccc1` and
    # `cc(C)c(NC(C)=O)c`, plus cores like `Nc1nncc1C(=O)...` where the pyrazole lost the substituent
    # that fixed its nitrogen's implicit hydrogen. 8% of cores and 10% of fragments did not parse
    # back as SMILES at all. The parse failure is the symptom; the real problem is chemical, because
    # a matched-pair edit replaces whole substituents and never half of a ring, so a split through
    # one teaches the model to move a part of the molecule no chemist would move. Requiring whole
    # rings costs some MCS size and therefore some rows at MIN_CORE_FRAC, which is the right trade.
    # The timeout is 60s and not 10s because a drop for running out of compute is not a reproducible
    # exclusion criterion. At 10s, 460 pairs (3.6%) came out as 'MCS timed out', which would have
    # entered D.3's retention figure alongside the chemical exclusions below and made the corpus
    # depend on how loaded the laptop was. Every other drop reason here is a property of the pair.
    mcs = rdFMCS.FindMCS([a, b], ringMatchesRingOnly=True, completeRingsOnly=True,
                         timeout=60, matchValences=False)
    if mcs.canceled or not mcs.smartsString:
        return 'MCS timed out'
    q = Chem.MolFromSmarts(mcs.smartsString)
    if q is None or q.GetNumAtoms() == 0:
        return 'empty MCS'

    # The core has to be most of both molecules, or it is not a core.
    if q.GetNumAtoms() < MIN_CORE_FRAC * min(a.GetNumAtoms(), b.GetNumAtoms()):
        return 'core under %.0f%% of the smaller molecule' % (100 * MIN_CORE_FRAC)

    ma = a.GetSubstructMatch(q)
    mb = b.GetSubstructMatch(q)
    if not ma or not mb:
        return 'MCS query does not match its own parent'

    uniq_a = set(range(a.GetNumAtoms())) - set(ma)
    uniq_b = set(range(b.GetNumAtoms())) - set(mb)
    # Both sides empty means the two molecules differ only in stereochemistry or not at all; there
    # is no fragment to name, so there is no DESRO-format example to write. The stereoisomer pairs
    # in this corpus land here, which is correct -- DESRO's grammar has no slot for "same atoms,
    # other configuration".
    if not uniq_a and not uniq_b:
        return 'no atom-level difference (stereoisomers or identical)'

    # THE MOLECULES ARE CONNECTED; THE CHANGED REGION NEED NOT BE. uniq_a / uniq_b are the atoms
    # that DIFFER between the two ligands, so this counts the pieces of the EDIT, not the pieces of
    # the molecule -- every ligand here is a single connected species. Two pieces means the pair
    # changes the molecule in two separate places at once, e.g. a ring substituent AND a distal
    # side chain, which is a perfectly good matched pair and simply has no DESRO representation:
    # its chain has one <fragB> slot holding one contiguous fragment.
    #
    # These pairs exist because PocketPair is PDB-derived, not MMP-derived. A pair is two ligands
    # crystallised against the same target, so nothing ever constrained them to a single-point
    # transformation -- unlike an MMP corpus, where one edit per pair is true by construction.
    if _n_components(a, uniq_a) > 1 or _n_components(b, uniq_b) > 1:
        return 'edit changes two or more separate places; DESRO has one fragB slot'

    # THE CORE IS RE-DERIVED FROM THE PARENT, NOT FROM THE MCS QUERY.
    #
    # Chem.MolToSmiles of a mol built by MolFromSmarts emits QUERY syntax -- aromatic `:` bonds on
    # uppercase aliphatic atoms, e.g. `O=C1NC2:C:C:C(Cl):C(F):C:2C2(CCCN(C(=O)C3:C:N:N:C:3)C2)O1`.
    # Measured: 24% of those strings do not parse back as SMILES at all, and the rest have lost
    # their ring aromaticity. Writing that into a <fragA> slot trains the model to emit SMARTS.
    # Taking the same atoms out of the parent molecule instead keeps real aromaticity and valences.
    core = Chem.MolFragmentToSmiles(a, atomsToUse=sorted(ma), canonical=True)
    old, new = _frag_smiles(a, uniq_a), _frag_smiles(b, uniq_b)

    # Belt and braces after the ring fix: every string written into a <fragA>/<fragB> slot has to
    # parse as SMILES on its own, because that is all the model will ever see of it. `[H]` is the
    # deliberate empty-fragment marker and parses fine. A row that still fails here is reported
    # under its own reason rather than written out, so the count is visible instead of inferred.
    for s in (core, old, new):
        if s != '[H]' and Chem.MolFromSmiles(s) is None:
            return 'fragment does not parse as SMILES'
    return core, old, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=SRC)
    ap.add_argument('--out', default=os.path.join(HERE, 'v6/desro_format_corpus.jsonl'))
    ap.add_argument('--curriculum', action='store_true',
                    help="also emit DESRO's 4 chain-splitting variants per pair")
    # WHERE THE CHAIN IS CUT DECIDES WHETHER THE ARM MEANS ANYTHING.
    #
    # chain = [instruction, start, <property_analysis>, <rule>, <modification>, answer]
    #
    # The old default cut at 4, which puts <rule> -- our chemists' reference sentence, the thing
    # every other arm has to GENERATE -- inside the prompt. The model was handed a prose description
    # of the edit and asked to transcribe it. That is precisely the forced-prefix oracle this
    # programme already measured (0.188 free-running vs 0.703 with the sentence given), so no number
    # from a k=4 corpus is comparable to a section-3 row.
    #
    # Cutting at 3 is the honest analogue of our own arm: the pocket is GIVEN, inside
    # <property_analysis> where DESRO's format has room for it, and the rationale and the molecule
    # are both generated. Cutting at 2 would be stricter still, but it would make the model invent
    # the contact table as well, which is the opposite of a pocket-conditioned experiment.
    #
    # k=5 leaks more again (fragA and fragB_old both land in the prompt). It is fine as one rung of
    # a curriculum and unusable as a whole corpus, which is why --curriculum keeps it and the
    # default does not.
    ap.add_argument('--split-at', dest='split_at', type=int, default=3, choices=[2, 3, 4, 5],
                    help='chain index to cut at; 3 = pocket given, rationale+molecule generated')
    ap.add_argument('--full-table', dest='full_table', action='store_true',
                    help='put the MEASURED CONTACT TABLE into <property_analysis> instead of a '
                         'bare residue list (experiment D.4). Without it the converted prompt '
                         'carries zero distances while every other arm gets 32, so the native-'
                         'format row conflates the format swap with losing the pocket: attribution '
                         'to a real table row reads 0.061 against 0.978. With it, the two separate.')
    ap.add_argument('--from-corpus', dest='from_corpus',
                    help='rebuild from an ALREADY BUILT corpus instead of decomposing again. '
                         'The only difference between D.0 and D.4 is the <property_analysis> '
                         'body, while the cost of a build is entirely rdFMCS with a 60s timeout '
                         '(~10 rows/min single-threaded, 24h for 14k). The built corpus carries '
                         'the decomposition (fragA/fragB_old/fragB_new) but its prompt has already '
                         'been rewritten, so the measured table has to come from --src, joined on '
                         '`pair`. Everything outside the one block stays byte-identical, which is '
                         'what makes D.4 a format comparison rather than a second corpus.')
    a = ap.parse_args()
    global FULL_TABLE
    FULL_TABLE = a.full_table
    if FULL_TABLE:
        print('D.4: the contact table goes into <property_analysis>')

    if a.from_corpus:
        src_by_pair = {}
        for line in open(a.src):
            r = json.loads(line)
            src_by_pair[r.get('pair')] = r
        out = open(a.out, 'w')
        n = swapped = no_src = no_block = 0
        for line in open(a.from_corpus):
            r = json.loads(line)
            n += 1
            if r.get('split') == 'excluded':
                out.write(json.dumps(r) + '\n')
                continue
            s = src_by_pair.get(r.get('pair'))
            if s is None:
                no_src += 1
                out.write(json.dumps(r) + '\n')
                continue
            body = pocket_summary(dict(s, table_residues=r.get('table_residues')))
            new, k = re.subn(r'<property_analysis>.*?</property_analysis>',
                             lambda _m: '<property_analysis> %s </property_analysis>' % body,
                             r.get('prompt') or '', count=1, flags=re.S)
            if k:
                r['prompt'] = new
                swapped += 1
            else:
                no_block += 1
            out.write(json.dumps(r) + '\n')
        out.close()
        print('from-corpus: %d rows, %d property_analysis blocks swapped, '
              '%d without a source row, %d without a block -> %s'
              % (n, swapped, no_src, no_block, a.out))
        return

    rows = [json.loads(l) for l in open(a.src)]
    out = open(a.out, 'w')
    kept = dropped = emitted = 0
    why = {}
    for r in rows:
        if r.get('split') == 'excluded':
            # Passed through, not skipped. `load_rows_jsonl` ASSERTS that the excluded rows are
            # present and carry empty completions -- that assertion is the guard stopping a REJECTed
            # label from reaching training, so a corpus without them does not load at all. The row
            # is emitted as-is apart from the format fields, which do not apply to an empty answer.
            rec = dict(r)
            rec['desro_split_at'] = None
            out.write(json.dumps(rec) + '\n')
            emitted += 1
            continue
        dec = decompose(r.get('input_smiles'), r.get('analogue_smiles'))
        if isinstance(dec, str):
            dropped += 1
            why[dec] = why.get(dec, 0) + 1
            continue
        core, old, new = dec
        kept += 1
        instruction = ('Improve binding affinity of <mol>%s</mol>.' % r['input_smiles'])
        start = "Let's think step by step."
        analysis = '<property_analysis> %s </property_analysis>' % pocket_summary(r)
        rule = '<rule> %s </rule>' % (r.get('reference_sentence') or '').strip()
        modification = ('<modification> So we should keep <fragA>%s</fragA>, and modify '
                        '<fragB>%s</fragB>. </modification>' % (core, old))
        ans = ('The optimized fragment is <fragB>%s</fragB>\nSMILES: %s'
               % (new, r['analogue_smiles']))

        chain = [instruction, start, analysis, rule, modification, ans]
        splits = [a.split_at] if not a.curriculum else [2, 3, 4, 5]
        for k in splits:
            # `arm` and `verdict` are carried through because load_rows_jsonl asserts on both:
            # every row's arm must equal the arm being trained, and the excluded rows must be the
            # REJECTs. Dropping them made the corpus unloadable rather than subtly wrong.
            # table_residues, reference_residues and reference_sentence are carried NOT because the
            # DESRO chain uses them -- it does not -- but because eval_sft.score() does, for
            # groundedness and for the multi-reference comparison against the chemists' sentence.
            # Leaving them out made the corpus trainable but unscorable: D.3 trained for four hours
            # and then died on KeyError 'table_residues' at the first eval row, while D.1 scored
            # fine on the same model and the same val pairs. A corpus that cannot be scored is not
            # a finished corpus, so they belong in the whitelist.
            rec = {kk: r[kk] for kk in ('pair', 'target', 'pdb', 'split', 'label_generation',
                                        'arm', 'verdict', 'table_residues', 'reference_residues',
                                        'reference_sentence')
                   if kk in r}
            rec['prompt'] = '\n'.join(chain[:k])
            rec['completion'] = '\n'.join(chain[k:])
            rec['fragA'] = core
            rec['fragB_old'] = old
            rec['fragB_new'] = new
            rec['desro_split_at'] = k
            rec['input_smiles'] = r['input_smiles']
            rec['analogue_smiles'] = r['analogue_smiles']
            # The guard that stops this becoming an oracle arm again. At the default cut the prompt
            # must contain neither the chemists' sentence nor the answer molecule; a future edit to
            # the chain order or to `splits` cannot reintroduce the leak silently. k=4 and k=5 are
            # oracle rungs BY DEFINITION, so the check applies only below them.
            if k <= 3:
                ref = (r.get('reference_sentence') or '').strip()
                assert not ref or ref not in rec['prompt'], \
                    'reference sentence leaked into the prompt at k=%d on %s' % (k, r.get('pair'))
                # Field-wise, NOT a substring test. A naive `analogue in prompt` fires on every
                # homologous-series pair -- 6S9G L1Q->KJ5 shortens propyl to ethyl, so the answer
                # CCc1c(F)... is literally contained in the input CCCc1c(F)..., with nothing
                # leaked: the model cannot read an answer off a prompt that merely contains its
                # characters in order. The leak that matters is the analogue appearing as a
                # COMPLETE tagged value, which is what the chain's own slots would do if the order
                # of `chain` or the value of `splits` ever changed underneath this.
                leaked = [t for t in re.findall(r'<(?:mol|fragA|fragB)>\s*(.*?)\s*</', rec['prompt'])
                          if t == r['analogue_smiles']]
                assert not leaked, \
                    'analogue SMILES leaked into the prompt as a tagged field at k=%d on %s' \
                    % (k, r.get('pair'))
            out.write(json.dumps(rec) + '\n')
            emitted += 1
    out.close()
    print('pairs decomposed : %d' % kept)
    print('pairs dropped    : %d  %s' % (dropped, why))
    print('rows emitted     : %d  (%s)'
          % (emitted, 'curriculum x4' if a.curriculum else 'single split'))
    print('wrote %s' % a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
