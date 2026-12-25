#!/usr/bin/env python3
"""Build labelling packets for the DIRECTED crystallographic pairs -- the design-intent round.

    # the 100-pair FORWARD pilot (wanted first)
    python scripts/extraction/build_intent_crystal_packets.py pilot

    # dry run: 20 pairs of each direction, into the scratchpad, nothing in the repo touched
    python scripts/extraction/build_intent_crystal_packets.py build --limit 20 --dry-run

    # the full 2,101-pair run, ONE command, AFTER the evidence_v4 geometry fix lands
    python scripts/extraction/build_intent_crystal_packets.py build

    # just re-assert the role swap on a sample of BACKWARD pairs
    python scripts/extraction/build_intent_crystal_packets.py verify --limit 40

WHY THIS SCRIPT EXISTS

The previous crystal round assigned each pair's direction by coin flip and said so in the brief.
That is why its corpus carries design intent on 0.04% of 7,954 sentences: a labeller who does not
know which compound came first cannot write what the chemist was reaching for, and the brief
correctly forbade them from pretending. Direction has now been recovered from the two entries' PDB
deposition dates, so for 2,101 of the 7,069 pairs the order is EVIDENCE. This script turns those
pairs into packets a labeller can write intent from.

WHAT IT DOES, AND WHAT IT DELIBERATELY DOES NOT

FORWARD pairs (1,051) were already mined in deposition order: the compound in the input slot is
the earlier one, which is exactly what the packet already says. Their evidence is REUSED verbatim
from v7_evidence.jsonl -- not rebuilt. Rebuilding an already-correct packet would mean the pilot's
pairs were rendered from a different code path than the corpus they belong to, and seven times in
this project a fix has landed in a source file and never reached the file a labeller reads.

BACKWARD pairs (1,050) are reversed: the LATER-deposited molecule is sitting in the input slot, so
its own crystal is the one whose contact table is shown and `site_of_change` runs later -> earlier.
The packet is directional in both of those fields, so there is no relabelling that fixes it. These
are REBUILT: the pair row is swapped (pdb <-> analogue_pdb, code, SMILES, and every paired property
list reversed) and run back through `evidence_v4.build`, which reads the earlier compound's mmCIF
and recomputes the atom table, the MCS, the site of change and the conserved join from scratch. The
earlier compound becomes compound A, whose pocket is the only thing the model sees at inference.

SAME_DAY pairs (4,968) are ignored. Two entries deposited on the same day do not establish which
compound was made first, and this round's whole premise is that direction is evidence rather than a
guess. Shipping a same-day pair in an intent batch would reintroduce the coin flip under a new name.

EVERYTHING ELSE IS BORROWED, NOT REIMPLEMENTED

  * `evidence_v4.build`     -- the packet builder. The swap happens in its INPUT row.
  * `clean_v7.py`           -- the pair-level flags and repairs. v7_evidence.jsonl is post-clean, so
                               a freshly built BACKWARD packet that skipped it would be a different
                               kind of object sitting in the same batch file as the FORWARD ones.
                               It is a flat script with hardcoded paths, so it is re-executed here
                               with its three constants retargeted and its logic untouched -- a
                               future fix to a clean rule therefore reaches these packets for free.
  * `build_envelope.envelope_for` -- the 8 A pocket envelope. Rules 1, 1c and 12 all let a labeller
                               name a residue from the envelope, so a packet without one makes the
                               round's central clause ("to reach toward LYS369") unwritable.
  * `render_v7.render`      -- the packet text, byte-for-byte the format g1-g5 were labelled from.

THE ONE THING ADDED TO THE PACKET

A `direction` block, in the record and rendered above MODEL_INPUT: which compound was deposited
first, both dates, the gap, and whether this pair was re-oriented to get there. The labeller has to
be able to see that the direction is measured, otherwise the brief is asking them to trust a field
they cannot check. It also states what is NOT here: these pairs have no potency and no assay
outcome, so the outcome half of REVIEWER.md rule 6 has nothing to bite on, and a labeller must not
infer one. No outcome field is fabricated to fill the gap.
"""
import argparse
import collections
import contextlib
import glob
import io
import glob
import json
import os
import random
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V6 = os.path.join(REPO, 'experiments', 'covalentformer', 'v6')
D = os.path.join(REPO, 'data', 'pdb_mirror')
sys.path.insert(0, V6)

DIRECTION_JSON = ('/private/tmp/claude-501/-Users-shaharharel-Documents-github-edit-small-mol/'
                  'a64ce54a-c2cc-42bc-bc54-bfe1ad41d081/scratchpad/crystal_direction.json')
PAIRS = os.path.join(D, 'v7_pairs.jsonl')
EVIDENCE = os.path.join(D, 'v7_evidence.jsonl')
ENVELOPE = os.path.join(D, 'v7_envelope.json')
CLEAN_V7 = os.path.join(V6, 'clean_v7.py')
DEFAULT_OUT = os.path.join(D, 'intent_crystal')
SCRATCH = os.environ.get(
    'CLAUDE_SCRATCHPAD',
    '/private/tmp/claude-501/-Users-shaharharel-Documents-github-edit-small-mol-experiments-'
    'covalentformer-v6/1cc17820-a338-46fd-9339-f91916f8a5a4/scratchpad')

# gen_ev5's ceiling, kept identical: a +15 heavy-atom change is not one design decision, and the
# bound is symmetric, so a pair inside it forward is inside it backward.
MAX_EDIT = 15
# Paired property lists in a v7_pairs row: [input_value, analogue_value]. Reversing the role
# reverses every one of them, and a missed one shows up as a sign error in `edit_size_note`.
PAIRED = ('heavy', 'clogp', 'tpsa', 'rotb', 'hbd', 'hba')
SEED = 7                      # make_full_batches_g5's seed. Load-bearing: see its docstring.
BENCHMARK_DROP = ('/private/tmp/claude-501/-Users-shaharharel-Documents-github-edit-small-mol/'
                  'a64ce54a-c2cc-42bc-bc54-bfe1ad41d081/scratchpad/benchmark_leak_drop.json')

# THE INVERTED GUARD'S OUTPUT: mined_key -> {'source_key','why','guards'}, filled by `gather`
# under --benchmark-invert and read by `to_record`. Keyed on the MINED id because that is what
# `gather` has in hand; the record stores the pair's own `source_key` alongside it, which for a
# re-oriented pair is the REVERSED id and is the only key a drop list or a label ever joins on.
LEAK = {}

# The shared schema/renderer/QA module, imported lazily: it imports render_v7, which caches the
# envelope file on first use, so it must not load before write_out has pointed COVF_ENVELOPE at
# this run's sidecar.
S = None


# ----------------------------------------------------------------------------- inputs

def load_direction():
    rows = json.load(open(DIRECTION_JSON))
    return {r['pair']: r for r in rows}


def load_pairs():
    """v7_pairs.jsonl, keyed by the pair id evidence_v4 will mint from it."""
    out = {}
    for line in open(PAIRS):
        r = json.loads(line)
        out['%s %s->%s' % (r['pdb'], r['input_code'], r['analogue_code'])] = r
    return out


def load_evidence(want):
    out = {}
    for line in open(EVIDENCE):
        r = json.loads(line)
        if r['pair'] in want:
            out[r['pair']] = r
    return out


def swap_row(p):
    """The same pair, mined the other way round. Every directional field moves; nothing is renamed.

    `pdb` is what build() reads the atom table from and `input_code` is the ligand copy it looks
    for in it, so exchanging those two is what actually re-orients the packet -- the SMILES and the
    property lists follow so that `edit_size_note`, `property_deltas` and the MCS all describe the
    same direction as the table.
    """
    s = dict(p)
    s['pdb'], s['analogue_pdb'] = p['analogue_pdb'], p['pdb']
    s['input_code'], s['analogue_code'] = p['analogue_code'], p['input_code']
    s['input'], s['analogue'] = p['analogue'], p['input']
    for k in PAIRED:
        if isinstance(p.get(k), list) and len(p[k]) == 2:
            s[k] = [p[k][1], p[k][0]]
    s['_mined_pair'] = '%s %s->%s' % (p['pdb'], p['input_code'], p['analogue_code'])
    s['_reoriented'] = True
    return s


def keep_row(p):
    """The same pair in the order it was mined, prepared for the SAME build path as a swap.

    A FORWARD pair's existing packet in `v7_evidence.jsonl` is already correct, so reusing it was
    the right call while `evidence_v4` was fixed. It stopped being the right call the moment the
    H-bond geometry fix went in flight: a reused FORWARD packet carries the typing `v7_evidence`
    was built with, a BACKWARD packet is built live, and the two halves of one corpus would then
    disagree about which rows are hydrogen bonds. Same corpus, two typings is worse than the
    chair/labeller mismatch the gating was protecting against, so both halves go through one code
    path and all 2,101 packets carry whatever evidence_v4 says at run time. `--reuse-forward` keeps
    the fast path for a dry run that does not care.
    """
    s = dict(p)
    s['_mined_pair'] = '%s %s->%s' % (p['pdb'], p['input_code'], p['analogue_code'])
    s['_reoriented'] = False
    return s


def swapped_pair_id(p):
    return '%s %s->%s' % (p['analogue_pdb'], p['analogue_code'], p['input_code'])


# ----------------------------------------------------------------------------- the build

def build_one(p):
    """Build one swapped packet. Returns the record, or {'_err': reason} -- gen_ev5's contract.

    The double build is gen_ev5's reproducibility assertion and it is kept for the same reason: the
    site of change comes out of rdFMCS, which is bounded by a wall-clock timeout, so the same pair
    could once be stored as "all 31 atoms changed" and recompute as "all 31 conserved". A corpus
    whose labels are not reproducible cannot be QA'd.
    """
    from evidence_v4 import build
    if abs(p['heavy'][1] - p['heavy'][0]) > MAX_EDIT:
        return {'_err': 'edit larger than %d heavy atoms' % MAX_EDIT}
    try:
        e = build(p)
    except Exception as ex:                                     # noqa: BLE001
        return {'_err': 'exception: %s' % type(ex).__name__}
    if not e:
        # gen_ev5's wording, because it is the same gate: build() returns None for an unreadable
        # mmCIF, fewer than ten protein atoms within 15 A, or clashes on more than 15% of the
        # ligand's rows. Diagnosed on the first 40: all ten drops were the clash gate, in the
        # earlier compound's crystal, and nothing to do with the swap -- the same gate rejects
        # these entries in the forward direction too.
        return {'_err': 'no usable complex in the earlier compound\'s own crystal (missing cif, '
                        'too few pocket atoms, or pervasive clashes)'}
    if not e['LABEL_ONLY'].get('site_of_change'):
        if e['QA'].get('unmodelled_site_atoms'):
            return {'_err': 'the edited atom is not modelled in the earlier compound\'s crystal'}
        return {'_err': 'no site of change could be located'}
    try:
        e2 = build(p)
        if json.dumps(e, sort_keys=True) != json.dumps(e2, sort_keys=True):
            e['QA']['NOT_REPRODUCIBLE'] = True
    except Exception:                                           # noqa: BLE001
        e['QA']['NOT_REPRODUCIBLE'] = True
    e['QA']['mined_pair'] = p['_mined_pair']
    e['QA']['reoriented'] = p['_reoriented']
    return e


def envelope_one(args):
    pair, pdb, lig3 = args
    import build_envelope as BE
    try:
        return pair, BE.envelope_for(pdb, lig3)
    except Exception as ex:                                     # noqa: BLE001
        return pair, {'error': repr(ex)[:160]}


def apply_clean_v7(records, verbose=False):
    """Run the REAL clean_v7.py over these records, with only its three constants retargeted.

    clean_v7.py is a flat script: no functions, hardcoded SRC/DST, and a MIN_IN floor of 6,000 rows
    that exists to stop a partial rebuild overwriting the live corpus. All three are correct for the
    corpus pass and all three are wrong for a 1,050-pair side build, so they are substituted in the
    source text and the file itself is left alone. Every substitution must match exactly once; if
    clean_v7.py is edited so that one does not, this raises instead of silently skipping the clean
    step, because a batch holding half-cleaned packets is worse than a batch that failed to build.
    """
    if not records:
        return []
    tmp_in = os.path.join(SCRATCH, 'intent_clean_in.jsonl')
    tmp_out = os.path.join(SCRATCH, 'intent_clean_out.jsonl')
    os.makedirs(SCRATCH, exist_ok=True)
    with open(tmp_in, 'w') as f:
        for r in records:
            f.write(json.dumps(r) + '\n')
    src = open(CLEAN_V7).read()
    subs = [("SRC = os.path.join(D, 'v7_evidence.NEW.jsonl')", 'SRC = %r' % tmp_in),
            ("DST = os.path.join(D, 'v7_evidence.jsonl')", 'DST = %r' % tmp_out),
            ('MIN_IN = 6000', 'MIN_IN = 1')]
    for old, new in subs:
        if src.count(old) != 1:
            raise SystemExit(
                'clean_v7.py no longer contains exactly one `%s`. Its constants could not be '
                'retargeted, so these packets would skip the pair-level flags and repairs that '
                'every FORWARD packet in the same batch already carries. Fix this script against '
                'the new clean_v7.py rather than shipping half-cleaned packets.' % old)
        src = src.replace(old, new)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(src, CLEAN_V7 + ' (constants retargeted)', 'exec'),
             {'__name__': 'clean_v7_retargeted', '__file__': CLEAN_V7})
    if verbose:
        print('\n--- clean_v7.py, re-executed over the %d rebuilt packets ---' % len(records))
        print('\n'.join('    ' + x for x in buf.getvalue().strip().splitlines()))
    out = [json.loads(l) for l in open(tmp_out)]
    assert len(out) == len(records), 'clean_v7 dropped a pair: %d in, %d out' % (len(records),
                                                                                len(out))
    return out


# ----------------------------------------------------------------------------- direction block

def direction_block(d, reoriented):
    """The combined pool's `direction` block for one pair. Never an outcome: there is none.

    `basis` is the literature stream's own field vocabulary (explicit / scheme_order / potency)
    extended by one value rather than renamed, so the two streams are one column later and
    `deposition_date` -- the weakest of the four -- is visible as such.
    """
    from datetime import date

    def _d(s):
        y, m, dd = (int(x) for x in s.split('-'))
        return date(y, m, dd)

    if reoriented:
        first_entry, first_date = d['analogue_entry'], d['analogue_date']
        later_entry, later_date = d['input_entry'], d['input_date']
    else:
        first_entry, first_date = d['input_entry'], d['input_date']
        later_entry, later_date = d['analogue_entry'], d['analogue_date']
    return {
        'basis': 'deposition_date',
        'input_first': True,
        'input_date': first_date,
        'analogue_date': later_date,
        'reoriented': bool(reoriented),
        'days_between': (_d(later_date) - _d(first_date)).days,
        # manifest-side provenance. The analogue's entry code is kept here and kept OFF the page:
        # 1,689 literature pairs have no B entry, so printing one where it exists re-splits the
        # layout exactly as a B-side contact table would.
        'input_entry': first_entry,
        'analogue_entry': later_entry,
        'mined_direction': d['direction'],
    }


def to_record(rec, env):
    """One crystal pair in the combined pool's schema (scripts/extraction/intent_packet_schema.py).

    `source` is recorded and never acted on: batches are drawn from the shuffled combined pool, so
    a packet must not be identifiable as crystal or literature from anything a labeller can read.
    `paper` is all-null for every pair here and `audit_only.outcome` is null for every pair here --
    both blocks still PRINT, with the absence stated, because a block that vanishes on one stream
    is how a labeller learns to tell the streams apart.
    """
    return S.to_record(
        source_key=rec['pair'],
        mined_key=rec['QA'].get('mined_pair', rec['pair']),
        source='crystal',
        target=rec['target'],
        pdb_input=rec['pair'][:4],
        ligand_input=rec['pair'].split()[1].split('->')[0],
        input_smiles=rec['MODEL_INPUT']['input_smiles'],
        analogue_smiles=rec['ANSWER']['analogue_smiles'],
        evidence=rec,
        envelope=env,
        direction=rec['direction'],
        paper=None,                 # no paper prose behind a crystal pair: intent is inferred
        outcome=None,               # no assay result exists for any of these 2,101 pairs
        tanimoto=rec.get('tanimoto'),
        # Populated only under --benchmark-invert, where every pair in the pool is one the main
        # build dropped. Manifest-only by intent_packet_schema; never rendered.
        benchmark_leak=LEAK.get(rec['QA'].get('mined_pair', rec['pair'])))


# ----------------------------------------------------------------------------- verification

def verify_swap(new, old, env):
    """Assert a re-oriented packet really is the other orientation, recomputed.

    The failure this is written against is a swap that only renamed the slots: the SMILES exchanged
    while the atom table, the distances and the site of change still describe the later compound's
    crystal. Every check below is therefore about the GEOMETRY and the recomputation, not about the
    two SMILES strings agreeing.

    Returns a list of failure strings; empty means the packet passed.
    """
    bad = []
    o_mi, o_lo = old['MODEL_INPUT'], old['LABEL_ONLY']
    n_mi, n_lo = new['MODEL_INPUT'], new['LABEL_ONLY']

    # 1. the roles are exchanged at all
    if n_mi['input_smiles'] != old['ANSWER']['analogue_smiles']:
        bad.append('input SMILES is not the old analogue SMILES')
    if new['ANSWER']['analogue_smiles'] != o_mi['input_smiles']:
        bad.append('analogue SMILES is not the old input SMILES')
    if new['pair'][:4] != (o_lo.get('analogue_pdb') or ''):
        bad.append('pair id does not start from the old analogue entry')
    if (n_lo.get('analogue_pdb') or '') != old['pair'][:4]:
        bad.append('LABEL_ONLY.analogue_pdb is not the old input entry')
    if new['QA']['heavy_delta'] != -old['QA']['heavy_delta']:
        bad.append('heavy_delta did not flip sign (%s vs %s)'
                   % (new['QA']['heavy_delta'], old['QA']['heavy_delta']))

    # 2. the atom table is the OTHER crystal's, measured -- not the old table relabelled.
    # The old packet's `analogue_contacts` were measured in exactly the crystal the new packet's
    # atom table is measured in, with the same 4.0 A cutoff and the same nearest-protein-atom rule,
    # so on the atoms both tables mention the two must agree to the hundredth of an angstrom. This
    # is the check that cannot be passed by renaming anything.
    newrow = {a['atom']: a for a in n_mi['atoms']}
    agree = disagree = 0
    for c in (o_lo.get('analogue_contacts') or []):
        a = newrow.get(c['atom'])
        if a is None or c.get('distance_A') is None:
            continue
        # `faces` is nulled on an analogue_contacts row whose nearest protein atom is past the
        # 4.0 A cutoff while the distance is kept, so a ligand sitting 8-12 A off the protein (a
        # nucleotide in a cofactor site) has 23 rows with no residue name. Requiring `faces` here
        # skipped every row on such a pair and reported it as "no shared atom", which read as a
        # failed swap when the distances in fact matched to the hundredth. Compare the distance
        # always and the residue only when the old row names one.
        if abs(a['distance_A'] - c['distance_A']) < 0.011 \
                and (not c.get('faces') or a['faces'] == c['faces']):
            agree += 1
        else:
            disagree += 1
    if agree + disagree >= 3 and agree < 0.8 * (agree + disagree):
        bad.append('the new atom table disagrees with the old analogue_contacts on %d of %d shared '
                   'atoms -- it is probably still the other crystal' % (disagree, agree + disagree))
    if agree + disagree == 0 and (o_lo.get('analogue_contacts') or []):
        bad.append('no shared atom between the new atom table and the old analogue_contacts')
    if n_mi['atoms'] and o_mi['atoms']:
        same = sum(1 for a, b in zip(n_mi['atoms'], o_mi['atoms'])
                   if a['atom'] == b['atom'] and abs(a['distance_A'] - b['distance_A']) < 0.001)
        if same == len(n_mi['atoms']) == len(o_mi['atoms']):
            bad.append('the new atom table is identical to the old one row for row: not rebuilt')

    # 3. site_of_change was RECOMPUTED, not relabelled. In the new orientation it is named in the
    # earlier ligand's own CCD namespace, so every site atom must be an atom of the new table (or
    # explicitly disclosed as unmodelled). A site atom that only exists in the old namespace is the
    # signature of a copied field.
    known = set(newrow) | set(n_mi.get('atoms_not_modelled') or []) \
        | set(n_mi.get('atoms_dropped_as_clashes') or [])
    stray = [s['atom'] for s in n_lo['site_of_change'] if s['atom'] not in known]
    if stray:
        bad.append('site_of_change names %s, which is not an atom of the new input molecule'
                   % ', '.join(stray[:4]))
    # a pure addition one way is a removal the other: the roles cannot both be growth
    o_grew = old['QA']['heavy_delta'] > 0
    n_roles = {s['role'].split(' (')[0] for s in n_lo['site_of_change']}
    if o_grew and 'CHANGED' not in n_roles and 'MOVED' not in n_roles:
        bad.append('the forward edit ADDED atoms, so the reverse must delete them, but the new '
                   'site_of_change has no CHANGED or MOVED atom (roles: %s)' % sorted(n_roles))

    # 4. the envelope belongs to the NEW input ligand: every contact-table residue inside the cut
    # must be in it. This is build_envelope.py's own necessary condition, re-asserted per pair
    # because an envelope carried over from the other orientation would pass every check above.
    import build_envelope as BE
    if env and not env.get('error') and env.get('residues'):
        have = {'%s%s' % (x['res'], x['rn']) for x in env['residues']}
        tbl = BE.table_residues(new)
        miss = sorted(k for k, d in tbl.items() if d <= BE.CUT + 0.01 and k not in have)
        if miss:
            bad.append('envelope misses contact-table residue(s) %s: it is not this ligand\'s '
                       'envelope' % ', '.join(miss[:4]))
    return bad


# ----------------------------------------------------------------------------- selection

def parse_pairs_filter(spec):
    if not spec:
        return None
    if os.path.exists(spec):
        return {l.strip() for l in open(spec) if l.strip() and not l.startswith('#')}
    return {x.strip() for x in spec.replace(';', ',').split(',') if x.strip()}


def pilot_select(cands, ev, n, seed=SEED):
    """A stratified FORWARD pilot: spread over targets, then over edit types, then multi-site forced.

    Round-robin over targets comes FIRST because target is the dimension that makes a batch
    uninformative when it collapses -- make_full_batches_g5 shuffles for exactly this reason, and an
    alphabetical slice of this corpus would be one protein. Within a target the pick prefers
    whichever edit type the selection is currently short of, measured against the pool's own
    proportions, so `pure addition` does not quietly take the whole batch (it is the majority class).
    Multi-site pairs are forced to at least three afterwards: they are 19% of the pool but they are
    the pairs rule 1d exists for, and a pilot that happened to draw none would not test it.
    """
    rnd = random.Random(seed)
    pool = sorted(cands)
    rnd.shuffle(pool)
    by_target = collections.defaultdict(list)
    for p in pool:
        by_target[ev[p]['target']].append(p)
    want = collections.Counter(ev[p]['edit_type'] for p in pool)
    tot = sum(want.values())
    order = sorted(by_target, key=lambda t: (-len(by_target[t]), t))
    got, have = [], collections.Counter()
    while len(got) < n:
        progressed = False
        for t in order:
            if len(got) >= n:
                break
            bucket = by_target[t]
            if not bucket:
                continue
            # deficit = how far this edit type is below its share of the pool so far
            def deficit(p):
                k = ev[p]['edit_type']
                return (have[k] + 1) / max(len(got) + 1, 1) - want[k] / tot
            pick = min(bucket, key=deficit)
            bucket.remove(pick)
            got.append(pick)
            have[ev[pick]['edit_type']] += 1
            progressed = True
        if not progressed:
            break

    def multi(p):
        return bool(ev[p]['LABEL_ONLY'].get('multi_edit_warning'))

    # Scaled to the batch: a 5-pair pilot forcing three multi-site edits would be 60% against the
    # pool's 20.7% and would misrepresent the corpus to whoever reads it first.
    need = min(3, max(1, n // 10)) - sum(1 for p in got if multi(p))
    if need > 0:
        spare = [p for p in pool if p not in got and multi(p)]
        # give up pairs from the most over-represented targets, so the spread is what pays for this
        counts = collections.Counter(ev[p]['target'] for p in got)
        droppable = sorted((p for p in got if not multi(p)),
                           key=lambda p: (-counts[ev[p]['target']], p))
        for p in spare[:need]:
            if not droppable:
                break
            got[got.index(droppable.pop(0))] = p
    return got[:n]


# ----------------------------------------------------------------------------- output

def write_out(out_dir, recs, envs, per, label, a):
    """Emit the pool records, the batches, and the manifest that keeps what the page does not.

    Three files, and the split between them is the point:

      pool_records.jsonl  the combined-pool schema, ready to concatenate with the literature
                          stream's. This is the file the two streams merge on.
      batches/pair_manifest.json
                          per pair_id: batch, SOURCE, source_key, mined_key, target, direction.
                          Written by S.write_batches under S.MANIFEST_NAME -- one filename for
                          both streams, next to the batches it describes.
                          packet including compound B's contact tables. Everything stripped from
                          the page lives here, so an adjudicator can see what the labeller could
                          not, and provenance stays off the labeller's page.
      batches/            the rendered pages, through the shared renderer and QA gate.
    """
    os.makedirs(out_dir, exist_ok=True)
    bdir = os.path.join(out_dir, 'batches')
    os.makedirs(bdir, exist_ok=True)
    # A previous version of this caller wrote its own `manifest.json` here. Remove a stale one
    # rather than leave it beside the real manifest: a correct file and an out-of-date file with
    # plausible names in one directory is exactly how the wrong one gets read -- which is the
    # mistake that has just cost the pool its `heldout_join.json`.
    stale = os.path.join(out_dir, 'manifest.json')
    if os.path.exists(stale):
        os.replace(stale, stale + '.superseded_by_batches_pair_manifest')
    env_path = os.path.join(out_dir, 'intent_envelope.json')
    json.dump({r['pair']: envs.get(r['pair']) for r in recs}, open(env_path, 'w'))
    # render_v7 resolves COVF_ENVELOPE at IMPORT time and caches the file on first use, so the
    # sidecar must be on disk and pointed at before the shared module imports the renderer.
    os.environ.setdefault('COVF_ENVELOPE', env_path)
    global S
    if S is None:
        import intent_packet_schema as _S
        S = _S

    pool = [to_record(r, envs.get(r['pair'])) for r in recs]
    # Serials are assigned over THIS pool only. The lead's rule is that they are assigned after the
    # COMBINED pool is shuffled, which cannot happen until the literature stream lands -- so these
    # are provisional and will move. That is safe only because `source_key` is the join key: a
    # label written against P00123 re-joins by its corpus id, not its serial. `--serial-start`
    # exists so the combined cut can be one command later.
    pool = S.assign_serials(pool, seed=SEED, start=a.serial_start)
    batches, manifest = S.write_batches(pool, bdir, per, seed=SEED,
                                        title='DESIGN-INTENT CORPUS (%s)' % label)
    with open(os.path.join(out_dir, 'pool_records.jsonl'), 'w') as f:
        for r in pool:
            f.write(json.dumps({k: v for k, v in r.items() if k != '_evidence'}) + '\n')
    # min/max, not pool[0]/pool[-1]: `assign_serials` returns the pool in SHUFFLED order. It
    # happens that this module assigns serials in that same order, so the ends are the range today
    # -- but build-sarlit hit "P00014..P00007" printing it this way after re-sorting their pool, and
    # a status line that is only accidentally correct is a footgun for the next caller.
    if pool:
        ser = [r['pair_id'] for r in pool]
        print('   serials                   %s .. %s  (provisional: reassigned when the combined '
              'pool is cut; join on source_key)' % (min(ser), max(ser)))
    for pid, m in manifest.items():
        m['evidence_withheld_from_page'] = True
    # the manifest file is written by S.write_batches under S.MANIFEST_NAME -- one name for both
    # streams. This caller used to write its own `manifest.json` beside it.
    with open(os.path.join(out_dir, 'manifest_evidence.jsonl'), 'w') as f:
        for r in pool:
            f.write(json.dumps({'pair_id': r['pair_id'], 'evidence': r['_evidence']}) + '\n')
    tot = sum(os.path.getsize(os.path.join(bdir, n)) for n in batches)
    return batches, tot


def compose_report(recs, ev_old):
    S = collections.Counter()
    for r in recs:
        S['direction:' + r['direction']['mined_direction']] += 1
        S['edit_type:' + r['edit_type']] += 1
        if r['LABEL_ONLY'].get('multi_edit_warning'):
            S['flag:multi-site edit'] += 1
        if r['LABEL_ONLY'].get('unlabellable'):
            S['flag:unlabellable'] += 1
        if r['LABEL_ONLY'].get('covalency_mismatch'):
            S['flag:covalency mismatch'] += 1
        if r['LABEL_ONLY'].get('stereo_note'):
            S['flag:stereo'] += 1
        if any('COVALENT BOND' in (a['interaction'] or '').upper()
               for a in r['MODEL_INPUT']['atoms']):
            S['chem:covalent bond'] += 1
        if any('METAL COORDINATION' in (a['interaction'] or '').upper()
               for a in r['MODEL_INPUT']['atoms']):
            S['chem:metal coordination'] += 1
        if any(s['role'].startswith('MOVED') for s in r['LABEL_ONLY']['site_of_change']):
            S['chem:positional (MOVED site atom)'] += 1
        g = r['direction']['days_between']
        S['gap:<= 7 days (deposition order is a weak proxy)'] += int(g <= 7)
        S['gap:8-90 days'] += int(7 < g <= 90)
        S['gap:> 90 days'] += int(g > 90)
    return S


# ----------------------------------------------------------------------------- commands

def gather(a):
    """Resolve the pair set, build what has to be built, and attach direction + envelope."""
    import multiprocessing as mp

    direc = load_direction()
    keep = {d for d in a.direction.split(',') if d}
    sel = {p: d for p, d in direc.items() if d['direction'] in keep}
    # Half this set is co-deposited: the median gap between the two entries is 8 days and 1,035 of
    # the 2,101 pairs are inside a week. A one-day gap does not establish which compound was made
    # first -- a paper's structures go into the PDB in one batch and the order inside that batch is
    # close to arbitrary -- so on those pairs "direction is evidence" is thinner than the brief's
    # framing implies. Nothing is filtered by default, because the packet prints the gap and a
    # labeller can weigh it; this exists so the decision can be made with one flag rather than a
    # rewrite, and so the thin half can be measured separately from the clear half.
    if a.min_gap_days:
        from datetime import date

        def _gap(d):
            x = [int(v) for v in d['input_date'].split('-')]
            y = [int(v) for v in d['analogue_date'].split('-')]
            return abs((date(*y) - date(*x)).days)

        n0 = len(sel)
        sel = {p: d for p, d in sel.items() if _gap(d) >= a.min_gap_days}
        print('--min-gap-days %d: dropped %s pair(s) whose two entries were deposited within that '
              'window, where deposition order is a weak proxy for synthesis order'
              % (a.min_gap_days, format(n0 - len(sel), ',')))
    # THE BENCHMARK-LEAK GUARD, applied here rather than to the pool afterwards.
    #
    # The corpus overlapped the frozen 262-pair validation benchmark (the val rows of sft_out_g2)
    # three ways -- same target, same PDB entry, or the same input molecule -- and 36 pairs WERE
    # benchmark pairs verbatim, i.e. outright train-on-test. The lead dropped 547 pool-wide (301
    # crystal, 246 literature) on any of the three, which is the standard `build_sarlita_arm.py`
    # already applies against the same benchmark.
    #
    # It belongs in the build for the reason build-sarlit's half demonstrated: their exclusion was
    # applied downstream to a copy of their records taken before the shared schema landed, so the
    # filtered file lost `mined_key` and the manifest lost its B-side evidence -- a guard the build
    # does not apply is a guard someone re-applies by hand against whatever copy is nearest. (The
    # crystal half escaped that: the lead filtered the post-schema records, so `mined_key` and
    # `source_key` survived in `pool_records_nobench.jsonl`, and `manifest_evidence.jsonl` is a
    # superset. Checked, not assumed.)
    #
    # Dropping on TARGET is why the exclusions cluster (Q06187 -92, P28482 -30) and why the dropped
    # set is *less* multi-site and *less* flagged than the kept set: a target-level guard takes
    # every pair on a contaminated target regardless of its difficulty. Nothing selected for hard
    # pairs.
    if a.benchmark_drop and os.path.exists(a.benchmark_drop):
        bl = json.load(open(a.benchmark_drop))
        n0 = len(sel)
        why = collections.Counter()
        # MATCH ON BOTH IDS. The drop list is keyed on the POOL's `source_key`, which for a
        # re-oriented pair is the reversed id -- and `sel` is keyed on the MINED id. Matching on
        # one of them silently under-dropped by exactly 157 pairs (1,919 kept instead of 1,762),
        # every one of them re-oriented. This is the third time the same distinction has bitten
        # something in this pipeline: `source_key` identifies the packet, `mined_key` identifies
        # the row, and any lookup that spans the two must try both.
        for p_, v in list(sel.items()):
            cand = [p_]
            src_key = p_
            if v['direction'] == 'BACKWARD':
                a_, b_ = p_.split(' ', 1)[1].split('->')
                # THE PACKET'S OWN id, which is the reversed one -- and the key the drop list is
                # written against. `p_` is the MINED id. Any lookup spanning the two tries both.
                src_key = '%s %s->%s' % (v['analogue_entry'], b_, a_)
                cand.append(src_key)
            hit = next((bl[c] for c in cand if c in bl), None)
            if a.benchmark_invert:
                # KEEP ONLY WHAT THE GUARD WOULD DROP. The supplementary pool exists because the
                # user wants these labelled anyway and filtered at TRAINING time instead, so the
                # reason has to travel with the pair rather than being implied by which pool it is
                # in -- a pool can be concatenated, a column cannot be lost.
                if hit is None:
                    del sel[p_]
                    continue
                guards = sorted(hit.get('why') or ['unspecified'])
                why['+'.join(guards)] += 1
                LEAK[p_] = {'source_key': src_key, 'why': guards,
                            'guards': guards, 'list': os.path.basename(a.benchmark_drop),
                            'benchmark': 'sft_out_g2 val, 262 pairs'}
                continue
            if hit is None:
                continue
            why['+'.join(sorted(hit.get('why') or ['unspecified']))] += 1
            del sel[p_]
        if a.benchmark_invert:
            print('benchmark-leak guard INVERTED: kept %s of %s selected pairs -- these are '
                  'exactly the pairs the main build drops' % (format(len(sel), ','),
                                                              format(n0, ',')))
        else:
            print('benchmark-leak guard: dropped %s of %s selected pairs (overlap with the frozen '
                  '262-pair val benchmark)' % (format(n0 - len(sel), ','), format(n0, ',')))
        for k, v in why.most_common():
            print('    %-28s %s' % (k, format(v, ',')))
    elif a.benchmark_drop:
        if a.benchmark_invert:
            raise SystemExit(
                'benchmark drop list not found at %s, and --benchmark-invert has nothing to '
                'select WITH: the inverted build is DEFINED as the pairs on that list. Without '
                'it this would silently build the whole corpus into a pool labelled '
                '"benchmark-leaking".' % a.benchmark_drop)
        raise SystemExit(
            'benchmark drop list not found at %s. Refusing to build: without it this corpus '
            'overlaps the frozen validation benchmark on 301 pairs, 36 of them verbatim, and a '
            'train-on-test contamination is invisible in every downstream metric. Pass '
            '--benchmark-drop "" only if you genuinely want the unfiltered set.'
            % a.benchmark_drop)

    filt = parse_pairs_filter(a.pairs)
    if filt is not None:
        unknown = filt - set(direc)
        if unknown:
            print('!! %d pair(s) in --pairs are not in crystal_direction.json: %s'
                  % (len(unknown), ', '.join(sorted(unknown)[:3])))
        sel = {p: d for p, d in sel.items() if p in filt}
    fwd = sorted(p for p, d in sel.items() if d['direction'] == 'FORWARD')
    bwd = sorted(p for p, d in sel.items() if d['direction'] == 'BACKWARD')
    if a.limit:
        fwd, bwd = fwd[:a.limit], bwd[:a.limit]
    print('selected  FORWARD %s   BACKWARD %s   (ignored SAME_DAY %s)'
          % (format(len(fwd), ','), format(len(bwd), ','),
             format(sum(1 for d in direc.values() if d['direction'] == 'SAME_DAY'), ',')))

    pairs = load_pairs()
    ev = load_evidence(set(fwd) | set(bwd))
    missing = [p for p in fwd + bwd if p not in ev]
    drop = collections.Counter()
    for p in missing:
        drop['not in v7_evidence.jsonl'] += 1

    recs, old_of = [], {}
    # ONE code path for both halves, so one corpus cannot end up with two H-bond typings. FORWARD
    # is ordered first because its packets need no role swap and are the half wanted soonest.
    jobs = []
    for p in fwd:
        if p in ev and p in pairs:
            jobs.append(keep_row(pairs[p]) if not a.reuse_forward else None)
    jobs = [j for j in jobs if j is not None]
    for p in bwd:
        if p in ev and p in pairs:
            jobs.append(swap_row(pairs[p]))
    for p in fwd + bwd:
        if p in ev and p not in pairs:
            drop['not in v7_pairs.jsonl (no row to build from)'] += 1

    if a.reuse_forward:
        for p in fwd:
            if p not in ev:
                continue
            r = ev[p]
            r['direction'] = direction_block(direc[p], reoriented=False)
            r['QA']['mined_pair'] = p
            r['QA']['reoriented'] = False
            recs.append(r)

    built = []
    if jobs:
        nf = sum(1 for j in jobs if not j['_reoriented'])
        print('building %s packets through evidence_v4 (%s forward, %s role-swapped; %d workers, '
              'double build)' % (format(len(jobs), ','), format(nf, ','),
                                 format(len(jobs) - nf, ','), a.workers))
        if a.workers > 1:
            with mp.Pool(a.workers) as pool:
                res = list(pool.imap(build_one, jobs, chunksize=4))
        else:
            res = [build_one(j) for j in jobs]
        for j, e in zip(jobs, res):
            if '_err' in e:
                drop[('reoriented: ' if j['_reoriented'] else 'forward: ') + e['_err']] += 1
            else:
                built.append(e)
                if j['_reoriented']:
                    old_of[e['pair']] = ev[j['_mined_pair']]
        built = apply_clean_v7(built, verbose=a.verbose)
        for e in built:
            e['direction'] = direction_block(direc[e['QA']['mined_pair']],
                                             reoriented=e['QA']['reoriented'])
        recs += built

    # pair_id must be unique across the COMBINED 4,320-pair pool, so it must at least be unique
    # here. A re-oriented id is the reverse of the id it came from, which is a shape that can
    # collide in principle -- two pairs mined in opposite directions from the same two entries
    # would land on each other. Measured over all 2,101: 2,101 distinct ids, and none equal to a
    # different pair already in the corpus. Asserted rather than noted, because a collision found
    # after the batches are cut means re-cutting them, and the seed-7 shuffle only preserves
    # already-adjudicated labels while the pair set is unchanged.
    seen = collections.Counter(r['pair'] for r in recs)
    clash = [k for k, v in seen.items() if v > 1]
    if clash:
        raise SystemExit('pair_id collision on %d id(s), e.g. %s. Two pairs would occupy one row '
                         'of the combined pool.' % (len(clash), ', '.join(clash[:3])))

    # envelopes: reuse the corpus one where the input ligand did not move, compute the rest
    print('envelope: reusing v7_envelope.json where the input ligand is unchanged')
    corpus_env = json.load(open(ENVELOPE))
    envs, need = {}, []
    for r in recs:
        e = corpus_env.get(r['pair'])
        if e and not e.get('error') and e.get('residues'):
            envs[r['pair']] = e
        else:
            need.append((r['pair'], r['pair'][:4], r['pair'].split()[1].split('->')[0]))
    if need:
        print('  computing %s envelope(s) the corpus does not have (the re-oriented inputs)'
              % format(len(need), ','))
        if a.workers > 1:
            with mp.Pool(a.workers) as pool:
                for pair, env in pool.imap_unordered(envelope_one, need, chunksize=4):
                    envs[pair] = env
        else:
            for j in need:
                pair, env = envelope_one(j)
                envs[pair] = env
    bad_env = [p for p, e in envs.items() if not e or e.get('error') or not e.get('residues')]
    print('  envelope present for %s / %s packets%s'
          % (format(len(envs) - len(bad_env), ','), format(len(recs), ','),
             ('  (%d empty/error)' % len(bad_env)) if bad_env else ''))
    return recs, envs, old_of, drop, len(fwd) + len(bwd)


def cmd_build(a):
    recs, envs, old_of, drop, n_in = gather(a)
    fails = run_verify(recs, old_of, envs)
    nonrep = sum(1 for r in recs if r['QA'].get('NOT_REPRODUCIBLE'))
    out_dir = a.out_dir or (os.path.join(SCRATCH, 'intent_dryrun') if a.dry_run
                            else os.path.join(DEFAULT_OUT, 'directed_%s' % a.direction.lower()
                                              .replace(',', '_')))
    manifest, tot = write_out(out_dir, recs, envs, a.per, 'directed, intent round', a)
    print('\nkept %s of %s selected pairs' % (format(len(recs), ','), format(n_in, ',')))
    for k, v in drop.most_common():
        print('  dropped  %-62s %s' % (k, format(v, ',')))
    print('  %-71s %s' % ('reconciles to selected',
                          format(len(recs) + sum(drop.values()), ',')))
    print('not reproducible across two builds: %d  (%s)'
          % (nonrep, 'MUST BE ZERO' if nonrep else 'zero, as required'))
    print('\ncomposition')
    for k, v in sorted(compose_report(recs, old_of).items()):
        print('   %-38s %4d  (%4.1f%%)' % (k, v, 100.0 * v / max(len(recs), 1)))
    print('\nwrote %s' % out_dir)
    print('   pool_records.jsonl        %s packets, combined-pool schema' % format(len(recs), ','))
    print('   batches/%-17s pair_id -> batch, source_key, mined_key, target, direction'
          % S.MANIFEST_NAME)
    print('   manifest_evidence.jsonl   the B-side tables withheld from every page')
    print('   intent_envelope.json      %s envelopes' % format(len(envs), ','))
    print('   batches/               %d file(s), %.1f MB total (avg %.0f KB)'
          % (len(manifest), tot / 1e6, tot / max(len(manifest), 1) / 1024))
    return 1 if (fails or nonrep) else 0


def cmd_pilot(a):
    """Pick the pilot pairs from the corpus METADATA, then build only those.

    Selecting after the build meant rebuilding all 1,051 FORWARD packets to keep 5. Nothing the
    stratification reads -- target, edit_type, multi_edit_warning -- depends on the contact
    geometry, so it can be read off `v7_evidence.jsonl` without touching evidence_v4, and the
    chosen pairs then go through exactly the same build path as the full run. Same packets, 200x
    less work, and the selection is stable across an evidence_v4 change rather than silently
    reshuffling with it.
    """
    if a.from_build:
        return pilot_from_build(a)
    a.direction = 'FORWARD'
    a.limit = 0
    direc = load_direction()
    meta = load_evidence({p for p, d in direc.items() if d['direction'] == 'FORWARD'})
    chosen = pilot_select(set(meta), meta, a.n)
    a.pairs = ','.join(chosen)
    recs, envs, old_of, drop, _ = gather(a)
    order = {p: i for i, p in enumerate(chosen)}
    recs.sort(key=lambda r: order.get(r['pair'], 1 << 30))
    out_dir = a.out_dir or (os.path.join(SCRATCH, 'intent_pilot') if a.dry_run
                            else os.path.join(DEFAULT_OUT, 'pilot_forward_%d' % a.n))
    manifest, tot = write_out(out_dir, recs, envs, a.per, 'FORWARD pilot', a)
    comp = compose_report(recs, {})
    tg = collections.Counter(r['target'] for r in recs)
    print('\npilot: %d FORWARD pairs' % len(recs))
    print('   distinct targets                   %d  (max %d pairs from any one: %s)'
          % (len(tg), tg.most_common(1)[0][1], tg.most_common(1)[0][0]))
    for k, v in sorted(comp.items()):
        print('   %-34s %4d  (%4.1f%%)' % (k, v, 100.0 * v / max(len(recs), 1)))
    json.dump({'pairs': [r['pair'] for r in recs],
               'targets': dict(tg),
               'composition': dict(comp),
               'selection': 'round-robin over targets, edit type balanced to the FORWARD pool\'s '
                            'proportions, at least min(3, n//10) multi-site edits forced, seed %d'
                            % SEED},
              open(os.path.join(out_dir, 'pilot_composition.json'), 'w'), indent=1)
    print('\nwrote %s  (%d batch file(s), %.0f KB)' % (out_dir, len(manifest), tot / 1024))
    return 0


def pilot_from_build(a):
    """Cut the pilot OUT of a finished full build, rather than building the 5 pairs again.

    Rebuilding five pairs gives five correct packets, but with serials assigned over a five-pair
    pool -- so the pilot would read P00001..P00005 while the same pairs are P00123, P01044, ... in
    the corpus the labellers get, and the id a reviewer quotes back would point at a different
    pair. Slicing the rendered text out of the batch files makes the pilot literally a subset of
    what ships: same serial, same bytes, nothing re-rendered and nothing that can drift.
    """
    src = a.from_build
    recs = [json.loads(l) for l in open(os.path.join(src, 'pool_records.jsonl'))]
    meta = {}
    for line in open(os.path.join(src, 'manifest_evidence.jsonl')):
        r = json.loads(line)
        meta[r['pair_id']] = r['evidence']
    fwd = {r['pair_id']: meta[r['pair_id']] for r in recs
           if not r['direction']['reoriented']}
    for pid, e in fwd.items():
        e['pair'] = pid                       # pilot_select keys on the record's own id
    chosen = pilot_select(set(fwd), fwd, a.n)
    pages = {}
    for f in sorted(glob.glob(os.path.join(src, 'batches', '*.txt'))):
        head = '=' * 100 + '\nPAIR '
        for blk in open(f).read().split(head)[1:]:
            pid = blk.split('   ')[0].strip()
            if pid in set(chosen):
                pages[pid] = (head + blk).rstrip()
    missing = [p for p in chosen if p not in pages]
    if missing:
        raise SystemExit('could not find %d chosen pair(s) in %s/batches: %s'
                         % (len(missing), src, ', '.join(missing[:3])))
    out_dir = a.out_dir or os.path.join(DEFAULT_OUT, 'pilot_from_build_%d' % a.n)
    os.makedirs(os.path.join(out_dir, 'batches'), exist_ok=True)
    path = os.path.join(out_dir, 'batches', 'batch_0001.txt')
    with open(path, 'w') as fh:
        fh.write('DESIGN-INTENT CORPUS -- PILOT, %d analogue pairs lifted verbatim from the full '
                 'build. One reasoning per pair;\nread briefs/REVIEWER.md first. Every pair here '
                 'has a KNOWN direction. Compound B\'s crystal data is in no packet.\n\n' % len(chosen))
        for pid in chosen:
            fh.write(pages[pid] + '\n\n')
    byid = {r['pair_id']: r for r in recs}
    comp = compose_report([meta[p] for p in chosen], {})
    for p in chosen:
        m = byid[p]
        print('   %s  %-22s %-8s %s -> %s' % (p, m['source_key'], m['target'],
                                              m['direction']['input_date'],
                                              m['direction']['analogue_date']))
    json.dump({'pairs': chosen, 'from_build': src, 'composition': dict(comp),
               'selection': 'lifted verbatim from the full build; round-robin over targets, edit '
                            'type balanced to the FORWARD pool, >=1 multi-site, seed %d' % SEED},
              open(os.path.join(out_dir, 'pilot_composition.json'), 'w'), indent=1)
    print('\nwrote %s  (%.0f KB)' % (path, os.path.getsize(path) / 1024))
    return 0


def run_verify(recs, old_of, envs):
    tested = [r for r in recs if r['pair'] in old_of]
    if not tested:
        return []
    fails = []
    for r in tested:
        bad = verify_swap(r, old_of[r['pair']], envs.get(r['pair']))
        if bad:
            fails.append((r['pair'], bad))
    print('\nswap verification: %d of %d re-oriented packets pass all five checks'
          % (len(tested) - len(fails), len(tested)))
    for pair, bad in fails[:10]:
        print('  !! %s' % pair)
        for b in bad:
            print('       %s' % b)
    if fails:
        print('  *** %d re-oriented packet(s) FAILED. Do not ship them: a packet whose atom table '
              'is the wrong crystal looks exactly like a correct one.' % len(fails))
    return fails


def cmd_verify(a):
    a.direction = 'BACKWARD'
    recs, envs, old_of, drop, n_in = gather(a)
    fails = run_verify(recs, old_of, envs)
    for k, v in drop.most_common():
        print('  dropped  %-62s %s' % (k, format(v, ',')))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p):
        p.add_argument('--limit', type=int, default=0,
                       help='cap the pairs taken from EACH direction (0 = no cap). Dry runs only.')
        p.add_argument('--pairs', default=None,
                       help='restrict to these pair ids: a file with one per line, or a '
                            'comma-separated list')
        p.add_argument('--reuse-forward', action='store_true',
                       help='reuse the FORWARD packets from v7_evidence.jsonl instead of '
                            'rebuilding them. Faster, but the two halves then carry whatever '
                            'typing their respective builds had -- only for a dry run')
        p.add_argument('--benchmark-drop', default=BENCHMARK_DROP,
                       help='JSON of source_key -> {why: [...]} to exclude as overlapping the '
                            'frozen validation benchmark. Default is the agreed list; pass an '
                            'empty string to build the unfiltered set deliberately')
        p.add_argument('--benchmark-invert', action='store_true',
                       help='build ONLY the pairs --benchmark-drop would remove, each carrying '
                            'its leak reason in `benchmark_leak`. This is the supplementary pool '
                            'the main build excludes; it must never be merged into the main one')
        p.add_argument('--min-gap-days', type=int, default=0,
                       help='drop pairs whose two entries were deposited within N days of each '
                            'other (0 = keep all). The median gap is 8 days, so this is the knob '
                            'for "deposition order is not synthesis order on co-deposited pairs"')
        p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 2))
        p.add_argument('--out-dir', default=None)
        p.add_argument('--per', type=int, default=100, help='pairs per batch file')
        p.add_argument('--serial-start', type=int, default=1,
                       help='first pair_id serial. The combined pool numbers from 1 across both '
                            'streams; this exists so one stream can be cut into a reserved range '
                            'if the lead decides against waiting for the other')
        p.add_argument('--dry-run', action='store_true',
                       help='write into the scratchpad instead of the repo data directory')
        p.add_argument('--verbose', action='store_true', help='echo clean_v7.py\'s own counters')

    b = sub.add_parser('build', help='build packets for a direction set')
    common(b)
    b.add_argument('--direction', default='FORWARD,BACKWARD')
    b.set_defaults(fn=cmd_build)

    p = sub.add_parser('pilot', help='stratified FORWARD pilot batch')
    common(p)
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--from-build', default=None,
                   help='lift the pilot verbatim out of a finished build directory, so its '
                        'serials and bytes are the ones that ship')
    p.set_defaults(fn=cmd_pilot)

    v = sub.add_parser('verify', help='rebuild BACKWARD pairs and assert the role swap')
    common(v)
    v.set_defaults(fn=cmd_verify)

    a = ap.parse_args()
    return a.fn(a)


if __name__ == '__main__':
    sys.exit(main())
