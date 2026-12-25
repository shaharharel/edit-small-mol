#!/usr/bin/env python3
"""ONE schema, ONE renderer and ONE QA gate for the combined 4,320-pair design-intent pool.

Jointly owned by `build_intent_crystal_packets.py` (2,101 crystallographic pairs) and
`build_intent_sarlit_packets.py` (2,219 literature pairs). Neither script renders a packet of its
own: both call `render_record` here, so a labeller drawing from the shuffled pool cannot tell which
stream a page came from, and a fix to the page reaches both corpora at once.

WHY THE TWO STREAMS SHARE A RENDERER

The pool is drawn shuffled, so every batch mixes both sources. A labeller who meets two
differently-shaped packets treats them as two different jobs -- and we would then be measuring the
layout rather than the labels. That is the whole reason this module exists rather than two scripts
agreeing to be careful.

The consequence, which is easy to get backwards: a block is never DROPPED because a stream has no
data for it. It is printed with its heading and an explicit statement of the absence. A missing
`paper` block on a crystal pair and a missing analogue table on a literature pair are both
structural facts about that stream, not pair-level information, and hiding them re-splits the
layout the moment a labeller notices the pattern.

COMPOUND B's CRYSTAL DATA IS NOT ON THE PAGE

`analogue_contacts`, `conserved_interactions`, and every caveat carrying a B-side distance or a
B-side residue are stripped from the rendered packet and kept in the manifest. Two reasons:

  * INFERENCE PARITY. The model has compound A's pocket and nothing else. A label written from B's
    crystal is one the model cannot learn to reproduce. The measured consequence: an earlier corpus
    cited B-crystal distances and the trained model then emitted "3.45 Å" in 16 of 40 generated
    rationales as a canned placeholder, against 1 of 40 in the human labels.
  * UNIFORMITY. 1,689 of the 2,219 literature pairs have no deposited B structure at all. Showing
    B contacts where they happen to exist is the two-jobs-behind-one-layout failure again.

The side benefit is the real prize: rule 1b -- "never cite a distance measured in B's crystal", the
most-broken rule we have at 92% of the first 2,000 labels -- stops being something a chair polices
and becomes something the build cannot emit. `assert_no_b_side` enforces it numerically: every
decimal on the page must be a value from A's own atom table.

HOW THE STRIP IS DONE, AND WHY NOT WITH A TEXT FILTER

By deleting the keys from a COPY of the record before `render_v7.render` ever sees it. A filter on
the rendered text would have to be updated every time the renderer gains a caveat, and the failure
mode is silent -- a new B-side caveat would simply start printing. Popping the source keys means a
renderer change cannot reintroduce one.
"""
import copy
import glob
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V6 = os.path.join(ROOT, 'experiments', 'covalentformer', 'v6')
sys.path.insert(0, V6)

# render_v7 doubles as an audit-sample CLI and parses `int(sys.argv[1])` at MODULE level, so a
# plain import from a script with its own argv raises ValueError on the subcommand name.
_ARGV = sys.argv
sys.argv = _ARGV[:1]
import render_v7 as R                                                      # noqa: E402
sys.argv = _ARGV

DIRECTION_BASIS = ('explicit', 'scheme_order', 'potency', 'deposition_date')

# `render_v7.render` emits the two B-side tables last. Everything from this marker on is cut.
#
# WHICH WAY THIS IS MEANT TO CONVERGE, since there are two defensible cuts and we ship one.
# build-sarlit slices between '\n--- MODEL_INPUT:' and '\n--- LABEL_ONLY:' and rebuilds section 5
# by hand; this module slices here and KEEPS render_v7's rendering of EDIT:, the A-side caveat
# flags and site_of_change, rewriting only the two lines that leak. Keeping them means a new
# A-side caveat in render_v7 reaches the page without anyone editing this file, which is the
# property worth having -- the corpus has lost caveats to exactly that kind of drift before.
#
# Their argument against it is correct and worth recording: this marker only exists because
# `sanitise` sets `conserved_interactions = []` and render_v7 still prints a header for an empty
# table. So the cut depends on an empty list continuing to render a heading. If render_v7 ever
# skips empty tables the marker vanishes -- but then `render_record` raises, loudly, on every
# packet (verified by simulation), rather than cutting in the wrong place. A LOUD failure on a
# dependency is acceptable; a silent one would not be. The two-marker slice depends instead on two
# headings that exist unconditionally, which is strictly more robust, and is the direction to take
# at the next full render rather than under live labellers.
CUT_MARKER = '\nconserved_interactions ('

# LABEL_ONLY keys whose rendered caveat carries a B-side measurement, a B-side residue, or a
# cross-crystal join that only means anything if the B tables are on the page. Deleted from a copy
# of the record, so render_v7 never emits them.
#
# Kept deliberately: multi_edit_warning (rule 1d), stereo_note, symmetry_note,
# no_attachment_point_warning, multi_chain_note, terminus_note, room_caveat /
# room_contradicts_edit (rule 7). Every one of those is measured in A's own crystal or derived from
# the two SMILES, so none of them is a B-side fact.
B_SIDE_KEYS = (
    'analogue_contacts',          # B's own contact table
    'conserved_interactions',     # carries B-side distances by definition
    'covalency_mismatch',         # a bond present in one crystal and not the other
    'numbering_note',             # cross-crystal residue numbering
    'residue_numbering_overlap',
    'chain_relabel_note',         # licences "retained" from conserved rows, which are gone
    'numbering_consistent',
    'unlabellable',               # every reason is a cross-crystal join failure
    'unlabellable_reason',
    'analogue_contact_warning',
    'analogue_contacts_complete',
    'analogue_atoms_listed',
    'analogue_polar_caveat',
    'analogue_pdb',               # B's entry code: not a measurement, but it is B's crystal
    '_chain_bijection',
    'symmetry_exchanged_atoms',
    'symmetry_equivalent_atoms',
)

NO_B_LINE = (
    'Compound B\'s crystal data is NOT in this packet, for ANY pair in this corpus -- no analogue\n'
    '  contact table, no conserved-interaction table, no B-side distance and no B-side residue,\n'
    '  whether or not compound B was ever deposited. Every number anywhere in this packet is\n'
    '  measured on compound A, in compound A\'s own crystal. At inference the model has exactly\n'
    '  what you have here, so a reasoning built on a B-side measurement is one the model can only\n'
    '  learn to fabricate (rules 1b and 5).')

PAPER_HEAD = '--- THE PAPER (LABEL_ONLY; the model never sees any of it) ---'
# "not SHOWN for any pair", never "not available for this pair". build-sarlit caught this and is
# right: "not available for this pair" is true of a crystal pair and false of a literature one, so
# a labeller who meets both learns that some pairs have a rationale being withheld -- and will
# start reasoning about which. The whole point of one schema is that the sentence is identical on
# all of them, and identical means identically TRUE.
PAPER_NONE = ('No author rationale is shown for any pair in this corpus. The intent is to be\n'
              '  INFERRED, from the two structures and the pocket.\n'
              '  So `intent_source` can only be `inferred` or `none`, NEVER `stated`, and\n'
              '  `evidence_quote` stays null. An inferred intent, clearly marked, is what this\n'
              '  round is paying for -- it is not a fallback.')

AUDIT_RULE = '=' * 100
AUDIT_WARN = """\
AUDIT ONLY -- NOT EVIDENCE. NOT FOR THE REASONING. RULE 6.
  What happened to the potency. At inference the model has A's pocket and NOTHING ELSE: no assay,
  no IC50, no fold-change. So not one token of this block may appear in the reasoning you write --
  not the number, not the fold-change, not "more potent", not "lost activity", not "held potency".
  Read it to CHECK your reasoning is plausible, then leave it out. Where the pocket evidence and
  this disagree, do not invent a mechanism: write the trade the structure supports and set
  direction_conflict: true. A fold-change in the completion is the same failure as a B-crystal
  distance, wearing a different number."""
AUDIT_NONE = ('   outcome: not shown for any pair in this corpus.\n'
              '            Nothing here tells you what the edit did to the potency, and that is\n'
              '            deliberate, not a gap in the data for this pair. Write the trade the\n'
              '            structure supports; there is no result to reconcile against.')

_DEC = re.compile(r'\d+\.\d+')
_RESTOK = re.compile(r'^([A-Z]{1,3})(-?\d+)\.')


def normalise(smi):
    """Zero every isotope, drop explicit Hs, canonicalise. Run this BEFORE any A-B atom mapping.

    build-sarlit found this and it is a silent-fabrication bug, not a cosmetic one. RDKit reads
    `[2H]` as an explicit heavy atom, so a deuterium label enters the A-B atom map and derails it:
    on `12QH KK-1->KK-7` the mapper reported four piperazine carbons as SUBSTITUTION BOUNDARY when
    the entire difference between the two compounds is d8 labelling. Three of their four failures
    produced a NON-EMPTY site of change where the real edit is nothing at all -- a packet asserting
    an edit that does not exist, which no downstream check would catch because the packet is
    internally consistent. Stripping isotopes took their site-of-change validation from 4 failures
    in 407 to 0 in 405.

    Measured on the crystal stream: 0 of 2,101 pairs carry a non-zero isotope on either side, so
    this is a no-op there today. It is here anyway, because "no deuterated CCD component is in the
    corpus right now" is a property of this selection, not of the pipeline, and the failure is
    invisible when it happens.
    """
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return smi
    for a in m.GetAtoms():
        a.SetIsotope(0)
    return Chem.MolToSmiles(Chem.RemoveHs(m))


def isotope_labelled(*smiles):
    """True if any input carries a non-zero isotope -- i.e. normalise() would change the mapping."""
    from rdkit import Chem
    for smi in smiles:
        m = Chem.MolFromSmiles(smi or '')
        if m is not None and any(a.GetIsotope() for a in m.GetAtoms()):
            return True
    return False


# --------------------------------------------------------------------------------- the record

# A REGRESSION BASELINE FOR `conserved_map`, recorded because nothing else checks it.
#
# There is no ground truth for "this halogen walked meta->para", so the positional-isomer detection
# in `evidence_v4.conserved_map` has no test. What it does have is two independently built streams
# over different ligand populations, and they agree:
#
#     site-atom role      crystal (1,762 pairs)   literature (1,373 pairs)
#     CHANGED                     55.0%                   41.5%
#     ATTACHMENT POINT            23.0%                   39.7%
#     SUBSTITUTION BOUNDARY       16.6%                   12.2%
#     MOVED                        5.4%                    6.6%
#
# The first three differ for a chemical reason -- a paper analogue series GROWS a lead while an MMP
# pair mined from two depositions more often SWAPS a group -- and MOVED, which should not care
# about that, lands within 1.2 points. If a future evidence_v4 change moves either MOVED number
# much, the atom mapping changed and no other check would say so. (Crystal is the 5.4%; literature
# the 6.6%. Written down because neither of us would remember which was whose.)


def to_record(source_key, source, target, pdb_input, ligand_input, input_smiles, analogue_smiles,
              evidence, envelope, direction, paper=None, outcome=None, tanimoto=None,
              mined_key=None, benchmark_leak=None):
    """The one record shape both streams emit into the pool.

    `evidence` is the full evidence_v4 packet. It is carried WHOLE, B side included: the strip is a
    property of the rendered page, not of the data, and the manifest has to keep everything so an
    adjudicator can go back to the B tables that the labeller was not shown.
    """
    mi, lo = evidence['MODEL_INPUT'], evidence['LABEL_ONLY']
    assert lo.get('site_of_change'), \
        'site_of_change is mandatory -- rules 1c/1d/1e are defined against it (%s)' % source_key
    assert direction.get('basis') in DIRECTION_BASIS, \
        'direction.basis must be one of %s, got %r' % (DIRECTION_BASIS, direction.get('basis'))
    return {
        # Assigned by `assign_serials` once the pool is complete and shuffled -- NOT derived from
        # anything about the pair. `source_key` is the corpus id and the join key; see the note on
        # assign_serials for why the two are separate.
        'pair_id': None,
        'source_key': source_key,
        # The id this pair has UPSTREAM, which for a re-oriented crystal pair is not `source_key`:
        # the packet's own id runs earlier->later, and that reversed id exists in no upstream file.
        # Measured before this field existed: 1,012 of 2,063 manifest rows (every re-oriented one)
        # had a source_key that resolved to nothing in the corpus or in crystal_direction.json, so
        # the "stable join key" did not join for half the corpus. `source_key` identifies the
        # PACKET; `mined_key` identifies the row it came from. Both are needed and they are not
        # interchangeable.
        'mined_key': mined_key or source_key,
        'source': source,                      # recorded; never acted on downstream
        # WHY THIS PAIR OVERLAPS THE FROZEN VAL BENCHMARK, on the pools that deliberately ship the
        # overlap (labelling_task_g_leaked_supp). None on the main pool, whose guard DROPS these
        # pairs instead -- so an absent value means "this pool does not ship leaked pairs", never
        # "checked and clean". It is the column training filters on later, and it is MANIFEST-ONLY:
        # render_record never reads it, so it cannot reach a labeller's page. A labeller who could
        # see that a pair overlaps the benchmark is a labeller who treats it differently.
        'benchmark_leak': benchmark_leak,
        'target': target,
        'pdb_input': pdb_input,
        'ligand_input': ligand_input,
        'input_smiles': input_smiles,
        'analogue_smiles': analogue_smiles,
        'tanimoto': tanimoto if tanimoto is not None else evidence.get('tanimoto'),
        'atoms': mi['atoms'],
        # Without these four, render_v7 cannot say why the table is short, and a labeller reading
        # 23 rows for a 31-atom molecule concludes 8 atoms lost their contacts. build-sarlit's
        # point, and it is the same class as "an absence is not a loss": an unexplained gap in the
        # table reads as a measurement.
        'atoms_not_modelled': mi.get('atoms_not_modelled') or [],
        'atoms_dropped_as_clashes': mi.get('atoms_dropped_as_clashes') or [],
        'suspect_residues': mi.get('suspect_residues') or [],
        'clash_note': mi.get('clash_note'),
        'atom_table_coverage': mi.get('input_atoms_listed'),
        'envelope': envelope,
        'site_of_change': lo['site_of_change'],
        'edit_size_note': lo.get('edit_size_note'),
        'direction': direction,
        'paper': paper or {'pmid': None, 'transformation': None, 'author_reason': None,
                           'evidence_quote': None, 'reason_type': None},
        'audit_only': {'outcome': outcome},
        'caveats': {k: v for k, v in lo.items() if k not in ('site_of_change', 'note')},
        '_evidence': evidence,                 # manifest only; never rendered
    }


def assign_serials(pool, seed=7, start=1):
    """Shuffle the COMBINED pool and give each pair a neutral serial. -> the pool, in batch order.

    `pair_id` is `P00001`, `P00002`, ... and encodes nothing. Every id built from source material
    leaks provenance: a crystal pair's natural id is visibly two CCD codes (`7ENS 5BX->JE3`) and a
    literature pair's is visibly two compound labels and a pmid (`9N3O 14->16 [40035511]`). Since
    batches mix the two streams, a labeller could read the source off the id and treat the halves
    as two jobs -- which is the thing one schema exists to prevent.

    THE JOIN KEY IS `source_key`, NOT `pair_id`. This matters and is easy to get wrong. A serial
    depends on the whole pool: if the literature stream's count changes, every serial after the
    first changed row moves. So a label written against `P00123` cannot be re-joined by serial
    after a re-pool -- but it can always be re-joined by `source_key`, which is a property of the
    pair alone and never moves. Any downstream step that keys adjudicated labels by serial will
    silently mis-join them the first time the pool is rebuilt.

    The sort before the shuffle is what makes the shuffle reproducible across two feeding scripts:
    `Random(7).shuffle` is deterministic in the order it is given, and the order two independently
    running builders hand us is not. Sorting on (source, source_key) first pins it. build-sarlit
    asked for this to live here rather than in the callers, which is right -- a caller that forgets
    it produces a pool that looks fine and reshuffles on every run.
    """
    pool = sorted(pool, key=lambda r: (r['source'], r['source_key']))
    random.Random(seed).shuffle(pool)
    for i, r in enumerate(pool, start):
        r['pair_id'] = 'P%05d' % i
    return pool


# --------------------------------------------------------------------------------- the render

def sanitise(rec):
    """A copy of the evidence packet with every B-side field removed, for the renderer only."""
    ev = copy.deepcopy(rec['_evidence'])
    lo = ev['LABEL_ONLY']
    for k in B_SIDE_KEYS:
        lo.pop(k, None)
    # The two tables are rendered from these keys; empty lists keep the cut marker present so the
    # cut below cannot silently stop working.
    lo['analogue_contacts'] = []
    lo['conserved_interactions'] = []
    return ev


def residue_identity_doubt(rec):
    """A-side residue tokens whose identity this packet cannot vouch for. -> ['ILE38', ...]

    THE ONE CROSS-CRYSTAL CAVEAT THAT HAS TO SURVIVE THE B-SIDE STRIP, and it took the lead asking
    the right question to find it. `clean_v7`'s third unlabellable reason is "a residue number
    denotes DIFFERENT residues in the two crystals, so NEITHER SIDE's row for it can be trusted".
    Three of the four reasons are purely about comparing the two structures and become unreachable
    once B is off the page. This one is different: it is *detected* by comparing with B, but what
    it asserts is about compound A's own table -- that A's row naming ILE38 may not be ILE38. A
    labeller reading only A's table would cite that distance with no idea it is in doubt. Measured
    over the built corpus: 39 pairs, 47 residue numbers, 1.2 per pair, and they are ordinary
    citable residues (ILE38, MG302, MN502).

    So the detection may use B and the OUTPUT may not. This function returns A's own tokens, in A's
    own spelling, and the rendered caveat names nothing else -- no B distance, no B residue, no
    hint that a second structure was consulted. That is the general shape of the strip, stated
    once: B-side data is allowed to tell us what to withhold or warn about; it is never allowed to
    reach the page as a measurement.
    """
    lo = (rec.get('_evidence') or {}).get('LABEL_ONLY') or {}
    if not any('denotes DIFFERENT residues' in x
               for x in (lo.get('unlabellable_reason') or [])):
        return []
    inp, ana = {}, {}
    for a in (rec.get('atoms') or []):
        m = _RESTOK.match(str(a.get('faces') or ''))
        if m:
            inp.setdefault(m.group(2), set()).add(m.group(1))
    for c in (lo.get('analogue_contacts') or []):
        m = _RESTOK.match(str(c.get('faces') or ''))
        if m:
            ana.setdefault(m.group(2), set()).add(m.group(1))
    return sorted(''.join(sorted(inp[k])) + k
                  for k in set(inp) & set(ana) if not (inp[k] & ana[k]))


def direction_block(d):
    """Which compound came first, and on what evidence. Printed for every pair in both streams.

    B's crystal ENTRY CODE is deliberately not here even though the record carries it: 1,689
    literature pairs have no B entry, so printing one where it exists is the same layout split the
    B-side strip removes. The two DATES are here -- they are what makes the direction checkable,
    and a deposition date is metadata about an entry, not a measurement inside it.
    """
    # The gap is printed WITHOUT a decimal, deliberately. `assert_no_b_side` requires every decimal
    # on the page to be a value from compound A's atom table, and it caught "1.1 years" on
    # 6HSX GOZ->LXW -- a date gap, not a distance, and harmless in itself. But the whole point of
    # the gate is that there is no number on the page a labeller is not allowed to cite, and a
    # whitelist of benign decimals is how that guarantee erodes one entry at a time. Whole months
    # instead, so the page carries no decimal that is not a measurement on A.
    gap = d.get('days_between')
    if gap is None:
        gap_s = None
    elif gap < 60:
        gap_s = '1 day' if gap == 1 else '%d days' % gap
    else:
        m = int(round(gap / 30.44))
        gap_s = 'about %d month%s' % (m, '' if m == 1 else 's')
    L = ['--- direction: WHICH COMPOUND CAME FIRST. This is EVIDENCE, not a coin flip ---',
         'direction_basis: %s' % d['basis']]
    if d['basis'] == 'deposition_date':
        L += ['the INPUT compound was deposited %s, %s BEFORE the analogue (deposited %s).'
              % (d.get('input_date'), gap_s, d.get('analogue_date')),
              '  Taken from the two entries\' PDB deposition dates, so the edit runs input ->',
              '  analogue and the analogue is the LATER compound. Rule 6: the direction is yours',
              '  to use freely -- it is what makes an intent sentence possible at all.']
        if gap is not None and gap <= 7:
            L += ['  ** THE TWO ENTRIES ARE ONLY %s APART. Structures from one paper go into the'
                  % gap_s,
                  '     PDB in a batch and the order inside a batch is close to arbitrary, so on',
                  '     this pair the direction is the weakest evidence in the corpus. Use it, but',
                  '     do not hang a reasoning on which compound came first being certain.']
    else:
        L += ['A = the compound made first   ->   B = the analogue made from it.',
              '  The paper says so (%s), so this is evidence and not a coin flip.' % d['basis']]
    if d.get('reoriented'):
        L += ['RE-ORIENTED: this pair was mined in the other order and the packet was REBUILT with',
              '  the roles swapped, so the atom table below is the EARLIER compound\'s own crystal',
              '  and site_of_change runs earlier -> later. Nothing here is a relabelling.']
    return L


def paper_block(rec):
    """Section 6. A CONSTANT. It takes `rec` only so the signature matches the other blocks.

    THERE IS DELIBERATELY NO BRANCH ON WHETHER `paper` IS POPULATED. There used to be, and it
    printed `pmid`, `reason_type`, `transformation`, `author_reason` and `evidence_quote` whenever
    they existed -- which is never on the crystal stream and always on the literature one. So the
    crystal build could pass 2,063 packets clean while the module stood ready to print author prose
    on all 1,619 literature packets and a fold-change on 369 of them, the moment anyone passed
    `paper=` the way `to_record`'s signature invites. build-sarlit caught it by calling these
    functions against a real populated record before importing them. The asymmetry is what hid it:
    the same shape as `source_key`, which was correct on the 1,051 forward pairs and silently wrong
    on the 1,012 re-oriented ones.

    Why it is held out at all, since the data does carry it: author prose is B-SIDE information.
    Authors write holding compound B and its potency in hand, so a reasoning written with the hint
    available is one the model cannot reproduce from A's pocket alone -- the same failure as citing
    a B-crystal distance, which is how the trained model learned to emit "3.45 A" as a placeholder.
    `pmid` goes too: it is non-null only on one stream, and a field that is non-null on one
    provenance and null on the other lets a labeller read provenance off the page.

    The manifest keeps every one of these fields. The renderer must be unable to show them, not
    merely decline to.
    """
    return ['', PAPER_HEAD, PAPER_NONE]


def audit_block(rec):
    """Section 7. A CONSTANT, for the same reason as section 6.

    The `else` arm here printed `audit_only.outcome` verbatim under a heading that spends six lines
    forbidding the labeller from using it. Reading an outcome in order to "check plausibility" and
    then not writing it is a discipline we have already measured ourselves failing: 92% of the
    previous round's first 2,000 labels cited a B-crystal distance they were told not to. The
    outcome stays in the manifest, where training can weight or filter on it and no token of it can
    reach a label.
    """
    return ['', AUDIT_RULE, AUDIT_WARN, '', AUDIT_NONE, AUDIT_RULE]


def render_record(rec):
    """The labeller's page. Same sections in the same order for every pair in both streams.

      1  header                                  (pair id, target, tanimoto -- no B entry code)
      2  direction
      3  MODEL_INPUT: A's SMILES + A's atom table (render_v7, untouched)
      4  pocket envelope                          (render_v7, untouched)
      5  THE EDIT: B's SMILES, site_of_change, A-side caveats
      6  THE PAPER                                (or the stated absence)
      7  AUDIT ONLY                               (or the stated absence)
    """
    if not rec.get('pair_id'):
        raise RuntimeError('%s has no pair_id: call assign_serials on the complete pool before '
                           'rendering, or the serial a labeller echoes back will not be the one '
                           'the manifest records.' % rec.get('source_key'))
    ev = sanitise(rec)
    # The envelope is handed to render_v7 through its module global, which it resolves from
    # COVF_ENVELOPE at import time and caches. That is a side channel: it works for ONE caller with
    # one envelope file and breaks the moment two scripts feed one pool, which is exactly what this
    # module is for. Set it per call, from the record, so `render_record(rec)` needs nothing but
    # the record -- build-sarlit's requirement, and it also removes the whole class of bug where a
    # packet renders against another run's envelope.
    R._ENVELOPE = {ev['pair']: rec['envelope']} if rec.get('envelope') else {}
    text = R.render(ev, lean=True)
    if CUT_MARKER not in text:
        raise RuntimeError(
            'render_v7.render() no longer emits %r. The B-side tables are cut there, and without '
            'the marker this would ship compound B\'s measured contacts onto the labeller\'s page '
            '-- the one thing the whole corpus is built to prevent. Fix the marker, then rebuild '
            'EVERY batch: a packet already in a labeller\'s hands is not retroactively fixed by a '
            'source change.' % CUT_MARKER.strip())
    lines = text.split(CUT_MARKER)[0].rstrip().split('\n')

    # --- section 1. render_v7's header names B's crystal ("analogue crystal 7EV3"). Rewritten
    # rather than filtered, so that if the header ever changes shape this raises.
    hdr = next((i for i, x in enumerate(lines) if x.startswith('PAIR ')), None)
    if hdr is None:
        raise RuntimeError('render_v7 emitted no `PAIR ` header line; cannot rebuild section 1.')
    lines[hdr] = 'PAIR %s   target %s   tanimoto %s' % (
        rec['pair_id'], rec['target'],
        ('%.3f' % rec['tanimoto']) if rec.get('tanimoto') is not None else '-')

    # --- section 5 heading, and the status line whose first half is a cross-crystal fact
    for i, x in enumerate(lines):
        if x.startswith('--- LABEL_ONLY:'):
            lines[i] = ('--- THE EDIT: compound B, and which of A\'s atoms it touches '
                        '(the model never sees this) ---')
        elif x.startswith('numbering_consistent:') or x.startswith('room_contradicts_edit:'):
            # DROP THE WHOLE STATUS LINE, both halves. `numbering_consistent` is a cross-crystal
            # fact and goes for that reason. `room_contradicts_edit` goes because it is noise that
            # carries nothing: measured over 1,762 crystal pairs it is False on 1,736 of them, and
            # on the 26 where it is True the same fact is already stated by the
            # `*** ROOM PROBE CONTRADICTS THE EDIT` flag -- on exactly those 26 pairs, verified, so
            # rule 7 stays fully enforceable without this line.
            #
            # It is dropped HERE, in the module, rather than left to a hand edit of the batch
            # files. The lead stripped it from the shipped pool by hand; a renderer that still
            # emits it would silently undo that at the next render, which build-sarlit caught. A
            # decision about what appears on a page belongs in the code that writes pages.
            #
            # For the record their analysis of the premise is right and worth keeping: the probe
            # runs on compound A's own crystal, which BOTH streams have, so it was never a
            # provenance oracle -- it fires 26 crystal / 52 literature on the shipped pages, i.e.
            # it points at the literature stream if anything. The 1,762/0 split that prompted the
            # strip was a record-schema artifact, not a property of the probe.
            lines[i] = None

    # --- section 2 goes above MODEL_INPUT; sections 6 and 7 after everything
    lines = [x for x in lines if x is not None]
    anchor = next((i for i, x in enumerate(lines) if x.startswith('--- MODEL_INPUT')), None)
    if anchor is None:
        raise RuntimeError('render_v7 emitted no `--- MODEL_INPUT` header; there is no anchor for '
                           'the direction block, and a packet whose direction is invisible is this '
                           'round\'s whole failure mode.')
    doubt = residue_identity_doubt(rec)
    tail = []
    if doubt:
        tail = ['', '*** RESIDUE IDENTITY UNVERIFIED -- %s. This deposition\'s numbering for %s '
                    'could not be' % (', '.join(doubt), 'those residues' if len(doubt) > 1
                                      else 'that residue'),
                '    confirmed, so a row above naming %s may not be the residue it says it is. Do '
                'not anchor a' % ('one of them' if len(doubt) > 1 else 'it'),
                '    reasoning on %s. Every other row in the table is unaffected.'
                % ('them' if len(doubt) > 1 else 'it')]
    out = (lines[:anchor] + direction_block(rec['direction']) + ['']
           + lines[anchor:] + tail + ['', NO_B_LINE]
           + paper_block(rec) + audit_block(rec))
    # Popping the B-side keys leaves render_v7's unfired caveat conditionals as blank lines, which
    # stack up where a caveat used to be. Collapse runs of them, as render_v7 does for its own.
    flat = []
    for x in '\n'.join(out).split('\n'):
        if not x.strip() and flat and not flat[-1].strip():
            continue
        flat.append(x)
    return '\n'.join(flat)


# --------------------------------------------------------------------------------- the QA gate

def allowed_decimals(rec):
    """Every decimal a page is allowed to show: values measured on compound A, and nothing else.

    Built from the A-side rows themselves rather than from a list of fields, because the typed
    `interaction` string carries its own numbers -- the `(H cone 0 deg, X-D...A 107 deg)` detail,
    the `[CLOSE 2.71/3.2 uncertain]` vdW disclosure -- and those are A-side measurements too.
    """
    ok = set()

    def add(v, fmts=('%.2f', '%.1f', '%.3f', '%g')):
        if isinstance(v, (int, float)):
            for f in fmts:
                ok.add(f % v)
    for a in rec['atoms']:
        for k in ('distance_A', 'polar_distance_A', 'angle_deg', 'polar_angle_deg',
                  'nearest_water_A', 'open_fraction'):
            add(a.get(k))
        for k in ('interaction', 'polar_interaction', 'faces', 'polar_partner'):
            ok.update(_DEC.findall(str(a.get(k) or '')))
    add(rec.get('tanimoto'))
    env = rec.get('envelope') or {}
    add(env.get('cut_A'))
    for x in (env.get('residues') or []):
        add(x.get('min_dist'))        # banded in the render, but never mind: A-side either way
    # the envelope's band headings, and the 4.0 A table cutoff the legend quotes
    ok.update({'4.5', '6.0', '8.0', '8.01', '4.0', '3.5', '2.2', '1.90'})
    return ok


# Substrings that must never appear on a page. `numbering_consistent` and `room_contradicts_edit`
# are removed by `render_record` rather than rejected here -- the renderer taking them out is
# better than the gate refusing the page -- but they are listed so a regression that puts either
# back FAILS instead of shipping. build-sarlit's belt-and-braces suggestion.
_FORBIDDEN = (
    'analogue_contacts', 'conserved_interactions', 'COVALENCY MISMATCH', 'HETERO PARTNER',
    'NO SHARED RESIDUE NUMBERING', 'CHAINS RELABELLED', 'NO ATOM-LEVEL JOIN',
    'FLAGGED UNLABELLABLE', 'INCOMPLETE TABLE', 'numbering_consistent', 'analogue crystal',
    'room_contradicts_edit',
    'both face', 'input -> analog',
)


def b_side_decimals(rec):
    """Every decimal that appears in this pair's B-side data and NOT among its A-side values.

    build-sarlit's correction, and it is the right primary test: a whitelist of permitted decimals
    has to chase three constant tables that `evidence_v4` interpolates into the A-side interaction
    text -- `VDW` pairwise sums (`[CLOSE 3.12/3.47 uncertain]`), `IDEAL_BOND` lengths
    (`[2.30 vs 1.81 ideal]`), `MIN_COORD` minima -- so it can reject a legal A-side row. An absence
    test cannot: it asks the question we actually care about, which is whether a number measured on
    B reached the page, and it needs no whitelist to do it.

    Subtracting the A-side values matters. A distance that happens to be equal on both sides is an
    A-side number the labeller may cite; flagging it would make the gate fire on its own evidence.
    """
    lo = (rec.get('_evidence') or {}).get('LABEL_ONLY') or {}
    b = set()
    for c in (lo.get('analogue_contacts') or []):
        for k in ('distance_A', 'angle_deg', 'polar_distance_A'):
            if isinstance(c.get(k), (int, float)):
                b.add('%.2f' % c[k])
        b.update(_DEC.findall(str(c.get('interaction') or '')))
    for c in (lo.get('conserved_interactions') or []):
        for k in ('analogue_distance_A', 'input_distance_A'):
            if isinstance(c.get(k), (int, float)):
                b.add('%.2f' % c[k])
        b.update(_DEC.findall(str(c.get('analogue_interaction') or '')))
    a = allowed_decimals(rec)
    return b - a


def assert_no_b_side(text, rec):
    """Raise unless the page is free of compound B's crystal. -> list of checks that passed.

    This is the gate that makes rule 1b structurally impossible rather than chair-policed. Two
    independent tests, because either alone has a hole: the marker test catches a whole table or
    caveat reappearing, and the decimal test catches a single smuggled number -- which is the form
    the failure actually took last time, when 92% of the first 2,000 labels cited a B distance.
    """
    hits = [m for m in _FORBIDDEN if m in text]
    if hits:
        # Two different reasons live in one list, so say which applies rather than calling a
        # status line "compound B's crystal data", which it is not.
        _RENDERER_REMOVED = ('numbering_consistent', 'room_contradicts_edit')
        why = ('a line render_record is supposed to remove reappeared'
               if all(h in _RENDERER_REMOVED for h in hits)
               else 'compound B\'s crystal data is on the page')
        raise RuntimeError('%s: %s (%s). Either way the labeller would write from something the '
                           'model cannot have at inference.'
                           % (rec['pair_id'], why, ', '.join(hits)))
    # a:NAME is the analogue namespace marker; no row on the page may carry it
    if re.search(r'\ba:[A-Z]', text):
        raise RuntimeError('%s: an `a:` analogue-namespace atom is on the page.' % rec['pair_id'])

    # PRIMARY: no decimal that exists only on the B side may appear. Cannot false-positive.
    on_page = set(_DEC.findall(text))
    leaked = sorted(b_side_decimals(rec) & on_page)
    if leaked:
        raise RuntimeError(
            '%s: %d B-side measurement(s) reached the page: %s. These are values measured in '
            'compound B\'s crystal, which the model does not have at inference -- a label citing '
            'one is a label it can only learn to fabricate (rule 1b).'
            % (rec['pair_id'], len(leaked), ', '.join(leaked[:8])))

    # SECONDARY: any decimal we cannot account for at all. Strictly stronger than the primary test
    # -- it would catch a B number that happens to equal no stored B field -- but it depends on a
    # whitelist, so it is the one that can be wrong. It has run clean on 2,063 crystal packets; it
    # stays fatal here and build-sarlit runs it as a report until it has run clean on their stream
    # too, which is the right asymmetry: a gate is only allowed to be fatal where it is proven.
    ok = allowed_decimals(rec)
    unknown = sorted(on_page - ok)
    if unknown and not os.environ.get('INTENT_GATE_SOFT'):
        raise RuntimeError(
            '%s: %d decimal(s) on the page are not values from compound A\'s own atom table: %s. '
            'Every number a labeller can copy must be one they are allowed to cite (rule 1b). Set '
            'INTENT_GATE_SOFT=1 to downgrade this second check to a warning while the whitelist is '
            'still being proven on a new stream.'
            % (rec['pair_id'], len(unknown), ', '.join(unknown[:8])))
    return ['no B-side marker', 'no analogue namespace', 'no B-only decimal on the page',
            'every decimal is an A-side measurement' if not unknown else
            'UNKNOWN DECIMALS (soft): %s' % ', '.join(unknown[:5])]


# --------------------------------------------------------------------------------- batches

def assert_no_heldout(text, rec, min_run=4, min_tok=4, coverage=0.8):
    """Raise if the author prose, the outcome or reason_type reached the page.

    build-sarlit's design, hardened after I tested it badly. Their reasoning for a token-RUN test
    rather than a substring one is right: nobody accidentally prints a whole quote, they print a
    clause, and a substring test passes a clause.

    TWO TESTS, because a run test alone has a hole I found by accident. I probed the gate with a
    hand-retyped clause that happened to drop "H-bond" from the middle, and it did not fire -- the
    copy was nine tokens but the omission split it into two runs of four, and the threshold was
    six. Dropping one word is precisely what a truncating renderer does, so:

      * RUNS, at min_run=4. Four consecutive content words of >=4 characters from an author's
        sentence is a copy, not a coincidence. The page's own prose is fixed boilerplate and its
        tables are residue and atom names, so four-in-a-row from a paper sentence does not arise
        by chance. Verified against all 2,063 crystal pages: zero false positives.
      * COVERAGE, for values of >=8 tokens: if 80% of a held value's tokens appear ANYWHERE on the
        page, raise regardless of order. This is what catches the gap-and-reorder case that defeats
        runs. It needs the length floor because a three-word `transformation` ("add methyl group")
        can legitimately be 100% covered by a page that says nothing of the sort.

    `min_tok=4` drops articles and most units. It also drops "ic" and "50" out of "IC 50", so an
    outcome's assay constant is not itself matchable -- that is fine, because the fold-change words
    around it ("showed", "fold", "improvements", "values") are what carry it, and the decimal gate
    in `assert_no_b_side` independently refuses any number not measured on compound A.

    A no-op on the crystal stream (all `paper` fields null, `outcome` null on all 2,063), exactly
    as `sanitise` is a no-op on the literature stream. That symmetry is the argument for both gates
    running on both streams: a gate that only guards the stream it was written for leaves the other
    one unguarded, which is how the populated `paper_block` branch survived a 2,063-packet clean
    run.
    """
    def toks(v):
        return [t for t in re.findall(r"[A-Za-z0-9']+", str(v or '').lower())
                if len(t) >= min_tok]
    page = toks(text)
    page_set = set(page)
    page_runs = {tuple(page[i:i + min_run]) for i in range(max(0, len(page) - min_run + 1))}
    p = rec.get('paper') or {}
    held = [('paper.' + k, p.get(k)) for k in
            ('author_reason', 'evidence_quote', 'transformation', 'structural_claim')]
    audit = rec.get('audit_only') or {}
    held.append(('audit_only.outcome', audit.get('outcome')))
    # the mined spans, not just the joined field: the extractor stores the sentences it matched
    # separately, and a renderer could ship one of those without ever touching `outcome`.
    for i, sp in enumerate(audit.get('outcome_spans') or []):
        held.append(('audit_only.outcome_spans[%d]' % i,
                     sp.get('text') if isinstance(sp, dict) else sp))
    for name, val in held:
        t = toks(val)
        for i in range(max(0, len(t) - min_run + 1)):
            if tuple(t[i:i + min_run]) in page_runs:
                raise RuntimeError(
                    '%s: a %d-token run of held-out %s is on the page (%r). The model has no '
                    'author prose and no outcome at inference, so a label echoing either is one it '
                    'can only learn to invent.'
                    % (rec['pair_id'], min_run, name, ' '.join(t[i:i + min_run])))
        if len(t) >= 8:
            hit = sum(1 for x in set(t) if x in page_set) / len(set(t))
            if hit >= coverage:
                raise RuntimeError(
                    '%s: %.0f%% of held-out %s appears on the page, which defeats the run test by '
                    'gapping rather than copying. Held-out text must not reach the page in any '
                    'arrangement.' % (rec['pair_id'], 100 * hit, name))
    rt = p.get('reason_type')
    if rt and str(rt) in text:
        raise RuntimeError('%s: reason_type %r is on the page. It is a short enum, so it tells a '
                           'labeller a rationale exists and what flavour it is.'
                           % (rec['pair_id'], rt))
    return ['no held-out token run', 'no gapped coverage', 'no reason_type']


MANIFEST_NAME = 'pair_manifest.json'


def write_batches(recs, out_dir, per, seed=7, title='DESIGN-INTENT CORPUS', dry_run=False):
    """Shuffled with a fixed seed, so a tranche is a random sample of the COMBINED pool.

    Seed 7, as in make_full_batches_g5.py, and load-bearing beyond sampling: rebuilding after a
    renderer fix must leave every batch holding the same pairs, which is what lets an
    already-adjudicated batch keep its labels.

    Provenance is NOT on the page. It is in the returned manifest, keyed by pair_id, because a
    labeller who can see which stream a packet came from is a labeller who treats the two streams
    differently -- which is the thing the single schema exists to prevent.
    """
    os.makedirs(out_dir, exist_ok=True)
    recs = list(recs)
    if not all(r.get('pair_id') for r in recs):
        raise RuntimeError('every record must carry a pair_id before batching: call '
                           'assign_serials(pool) on the COMPLETE pool first. Serials assigned over '
                           'a partial pool move when the rest of it arrives.')
    # Order comes from assign_serials, which sorted and shuffled the whole pool. Re-shuffling here
    # would scramble it away from the serials and make batch membership depend on the caller's
    # list order again -- the bug build-sarlit asked to have fixed in this function.
    # GATE EVERYTHING BEFORE OPENING ANY FILE. build-sarlit kept a `preflight()` wrapper at their
    # call site for exactly this ordering, and it is what caught the populated `paper_block` on
    # 1,619 of 1,619 pages with nothing on disk. That belongs in the module, not in one caller: a
    # leak should cost the pages and not leave a half-written batch file that looks complete. The
    # extra render pass is seconds of string work against a build measured in minutes.
    rendered = {}
    for rec in recs:
        text = render_record(rec)
        assert_no_b_side(text, rec)
        assert_no_heldout(text, rec)
        rendered[rec['pair_id']] = text
    if dry_run:
        return {}, {}

    # CLEAR STALE BATCH FILES. A run that produces fewer batches than the last one leaves the
    # extra files behind, and I did exactly that: a 2,063-pair run, then 1,919, then 1,762, left
    # batch_0019..0021 on disk holding 182 packets that no manifest references -- including pairs
    # the benchmark guard had since removed. That is the same "correct file beside a stale file
    # with a plausible name" hazard that cost the pool its `heldout_join.json`, committed in my own
    # output directory while I was reporting it. A batch directory must describe exactly one run.
    for old_batch in sorted(glob.glob(os.path.join(out_dir, 'batch_*.txt'))):
        os.remove(old_batch)

    manifest, batches = {}, {}
    for b in range((len(recs) + per - 1) // per):
        chunk = recs[b * per:(b + 1) * per]
        name = 'batch_%04d.txt' % (b + 1)
        with open(os.path.join(out_dir, name), 'w') as fh:
            fh.write('%s -- BATCH %d, %d analogue pairs. One reasoning per pair; read '
                     'briefs/REVIEWER.md first.\n'
                     'Every pair here has a KNOWN direction. Compound B\'s crystal data is in no '
                     'packet.\n\n' % (title, b + 1, len(chunk)))
            for rec in chunk:
                fh.write(rendered[rec['pair_id']] + '\n\n')
        batches[name] = [r['pair_id'] for r in chunk]
        for r in chunk:
            # `source_key` is the join key for an adjudicated label, not `pair_id` -- see
            # assign_serials. Provenance lives here and nowhere on the page.
            manifest[r['pair_id']] = {'batch': name, 'source_key': r['source_key'],
                                      'mined_key': r['mined_key'],
                                      'source': r['source'], 'target': r['target'],
                                      'pdb_input': r['pdb_input'], 'ligand_input': r['ligand_input'],
                                      'direction': r['direction']}
            # Only on a pool built to SHIP the benchmark overlap. Absent on every main-pool row.
            if r.get('benchmark_leak'):
                manifest[r['pair_id']]['benchmark_leak'] = r['benchmark_leak']
    # ONE manifest filename for both streams. It used to be the caller's job, and the two callers
    # chose `manifest.json` and `pair_manifest_provisional.json`, which broke build-sarlit's
    # verifier. A shared schema that leaves its own output filenames to callers is not shared.
    with open(os.path.join(out_dir, MANIFEST_NAME), 'w') as fh:
        json.dump({'batches': batches, 'pairs': manifest}, fh, indent=1)
    return batches, manifest
