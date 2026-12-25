#!/usr/bin/env python3
"""An INDEPENDENT gate on the intent-labelling packets. Adversarial by construction.

    python qa_intent_packets.py --pool DIR [DIR ...]             # gate the COMBINED pool, as ONE
    python qa_intent_packets.py --pool records.jsonl             # ... or one assembled pool file
    python qa_intent_packets.py --selftest                       # prove the leak checks can fire
    python qa_intent_packets.py --crystal DIR --sarlit DIR       # pool fragments, pre-assembly
    python qa_intent_packets.py --report qa_report.json          # machine-readable failures
    python qa_intent_packets.py --only C09 L01 B01               # one check family at a time
    python qa_intent_packets.py --detail 40 --progress           # examples printed; progress lines
    python qa_intent_packets.py --no-render-check --no-mcs       # the fast pass
    python qa_intent_packets.py --why                            # the severity justifications

Exit 0 = nothing FAILed.  Exit 1 = at least one FAIL.  Exit 3 = could not read the inputs.

WHY THIS IS A SEPARATE PROGRAM, AND WHY IT ASSUMES THE BUILDERS ARE WRONG

~4,300 packets go to ~100 labelling agents and become SFT training data. A packet that is subtly
wrong does not produce a visible error: it produces a fluent, confident, false sentence, and the
only reviewer downstream of it is the model. So every check below re-derives its quantity from the
primary data (the SMILES, the mmCIF-derived tables, the CCD, the deposition dates, the manifests)
and compares against what the packet CLAIMS. Nothing here trusts a builder's own QA field, with one
exception -- `QA.NOT_REPRODUCIBLE`, which is trusted because it can only ever accuse.

ONE POOL, NOT TWO CORPORA

The 4,320 pairs are one dataset. Nothing here branches on `source` except to MEASURE whether the
two halves are distinguishable (U01-U03, L04), because the combined pool is only real if a labeller
cannot tell which half a packet came from. The one legitimate asymmetry is a field that is null by
provenance -- `paper` and `audit_only.outcome` on a crystal pair -- and those checks no-op on a
null rather than branching on the stream.

THREE FAMILIES OF CHECK

  C**  the packet describes its own pair       (blocks, SMILES, site of change, direction, ligand)
  U**  the pool is one dataset                 (one page shape, unique non-disclosing ids, mixed
                                                batches)
  L**  no author prose, no rationale, no outcome on the page, and the held-out fields still exist
  B**  no compound-B crystal data on the page  (distance, residue, table name or phrasing)
  T**  the BUILDERS' own gates do what they claim   (adversarial probes of intent_packet_schema)

Three of these are MCS-free on purpose. The site of change comes out of rdFMCS under a wall-clock
timeout, so re-running an MCS and diffing the answer measures the timeout as much as the packet.
C09 instead uses an identity that holds for ANY element-preserving atom mapping:

    elements(CHANGED site atoms)  -  elements(NEW analogue atoms)  ==  formula(A) - formula(B)

both sides as signed per-element counts over heavy atoms. It is exact, it needs no mapping, and it
catches the failure that matters: a `site_of_change` that does not describe the difference between
these two molecules. Rules 1c, 1d and 1e are all defined against that field, so a packet that fails
C09 breaks five rules at once and cannot be labelled at all. Where the stream ships no analogue
atom list, C09 degrades to the one-sided half of the same identity and says so.

THE GATE CARRIES ITS OWN POSITIVE CONTROL

`--selftest` injects one known leak per packet into twelve real packets -- author prose pasted onto
the page, a B-only distance, a B-only residue, a deleted manifest field, a missing section, a
duplicated id -- and asserts every check fires, with one packet left clean. A leak check that
reports zero is indistinguishable from a leak check that cannot fire, and this gate decides whether
labelling starts. Two checks were silently vacuous before this existed (T01/T02 reported clean
while both holes were open, because the probe record died on an unrelated signature change), so the
control is not a formality.

SEVERITY, AND WHY EACH CHECK SITS WHERE IT DOES

FAIL means a labeller reading this packet can write a confidently false sentence, or a number we
would report is invalid. WARN means the packet is labellable but the batch needs a note. The
justification is recorded per check in CHECKS below and printed with --why.
"""
import argparse
import collections
import datetime
import glob
import itertools
import gzip
import json
import os
import re
import shlex
import subprocess
import sys

from rdkit import Chem, RDLogger
from rdkit.Chem import inchi, rdFMCS, rdMolDescriptors

RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
MIRROR = os.path.join(ROOT, 'data', 'pdb_mirror')
V6 = os.path.join(ROOT, 'experiments', 'covalentformer', 'v6')

DEF_CRYSTAL = os.path.join(MIRROR, 'intent_crystal')
DEF_SARLIT = os.path.join(MIRROR, 'intent_sarlit')
BENCHMARK = os.path.join(V6, 'sft_out_g2', 'sft_pocket.jsonl')
V7_EVIDENCE = os.path.join(MIRROR, 'v7_evidence.jsonl')
COMPONENTS = os.path.join(MIRROR, 'components.cif.gz')
CCD_CACHE = os.path.join(MIRROR, 'ccd_smiles.json')
DIRECTION_JSON = ('/private/tmp/claude-501/-Users-shaharharel-Documents-github-edit-small-mol/'
                  'a64ce54a-c2cc-42bc-bc54-bfe1ad41d081/scratchpad/crystal_direction.json')

# The builder's own ceiling (build_intent_crystal_packets.MAX_EDIT). A +15 heavy-atom change is
# not one design decision, so a packet past it is not the single-step edit the brief describes.
MAX_HEAVY_DELTA = 15
MIN_TANIMOTO_WARN = 0.30
# rdFMCS is wall-clock bounded. A short budget makes the C09b bound LOOSER, which is the safe
# direction for a one-sided test, and keeps a 4,300-pair run to minutes instead of hours.
MCS_TIMEOUT_S = 2
NL = chr(10)

AA3 = frozenset('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL '
                'MSE SEC PYL HID HIE HIP ASX GLX'.split())
_RES = re.compile(r'\b([A-Z]{3})\s?(\d{1,5})\b')
_FLOAT = re.compile(r'\d+\.\d+')
# numbers that carry a non-geometric unit, so rule 1b has no opinion about them
_NOT_A_DISTANCE = re.compile(r'\d+\.\d+\s*(?:year|month|week|day|%|fold)', re.I)
_TWO = ('CL', 'BR', 'SE', 'ZN', 'MG', 'MN', 'FE', 'NA', 'SI', 'AS', 'TE', 'CU', 'NI', 'CO', 'LI',
        'BE', 'AL', 'CA', 'CD', 'HG', 'PT', 'PD', 'RU', 'SN', 'SB', 'BA', 'CS', 'RB', 'SR')

# ----------------------------------------------------------------------------- check registry
# id -> (rule it traces to in REVIEWER.md / the task, default severity, why that severity)
CHECKS = {
 'C01': ('brief ask 1 / rules 1,1c,1d,1e', 'FAIL',
         'a missing required block makes the rule unenforceable, not merely harder'),
 'C01b': ('brief ask 1 / REVIEWER.md "a table covering EVERY atom"', 'FAIL',
          'an atom that is in neither the table nor a disclosed omission list has silently '
          'vanished, and site_of_change is computed from the table'),
 'C02': ('brief ask 1 / rules 1, 1c', 'FAIL',
         'rule 1 names residues from the envelope; with no envelope the naming rule has no domain'),
 'C03': ('prior art: check_packet_fresh', 'FAIL',
         'a pair with no rendered block is a pair nobody can label'),
 'J01': ('pool contract: the join must resolve', 'FAIL',
         'the leak checks compare the page against the evidence and the prose the join names; a '
         'pair whose join does not resolve is a pair every one of them silently passes'),
 'J02': ('pool contract: the join must resolve to THIS pair', 'FAIL',
         'evidence joined to the wrong pair is worse than missing evidence: every check that '
         'reads it then compares the page against another molecule and reports a confident '
         'failure, or a confident pass'),
 'C04': ('prior art: check_packet_fresh', 'FAIL',
         'seven times a fix landed in source and never reached the file a labeller read'),
 'C05': ('brief ask 2', 'FAIL', 'an unparseable SMILES cannot be the training target'),
 'C06': ('brief ask 2', 'FAIL', 'identical after canonicalisation = a mis-join, there is no edit'),
 'C07': ('brief ask 3 / LABEL_ONLY.edit_size_note', 'FAIL',
         'edit_size_note is what the labeller reads for the size of the change'),
 'C08': ('brief ask 3 / MAX_EDIT', 'FAIL',
         'past the builder\'s own ceiling the pair is not one design decision'),
 'C08b': ('brief ask 3 / rules 1d, 11', 'WARN',
          'MAX_EDIT bounds the atom COUNT and nothing else, so a ring-opening or a scaffold '
          'rebuild passes it with a delta of -1; the labeller is then asked for one design '
          'decision about a molecule that was redrawn'),
 'C09': ('brief ask 3 / rules 1c, 1d, 1e', 'FAIL',
         'site_of_change is the definition of five rules; wrong here is wrong everywhere'),
 'C09b': ('brief ask 3', 'FAIL',
          'one-sided: an MCS can only ever PROVE atoms conserved, so claiming more changed atoms '
          'than the bound allows is the packet\'s contradiction, not the tool\'s'),
 'C09c': ('builder QA.NOT_REPRODUCIBLE', 'FAIL',
          'a site of change that recomputes differently cannot be QA\'d at all'),
 'C10': ('brief ask 4 / rule 1', 'FAIL',
         'a residue in builder prose that A cannot express is a rule-1 break the packet invited'),
 'C10b': ('brief ask 4 / rule 1', 'FAIL',
          'mined author prose naming an unresolvable residue is the trap rule 1 exists for; the '
          'remedy may be a disclosure line rather than dropping the pair'),
 'C11': ('brief ask 4 / envelope contract', 'FAIL',
         'the envelope claims every residue within 8 A; a table residue missing from it means the '
         'envelope belongs to a different ligand or a different crystal'),
 'C12': ('brief ask 5 / rule 1b', 'FAIL',
         'the most-broken rule in the corpus, and the only defence is that the number is not there'),
 'C12b': ('brief ask 5 / rule 1b', 'WARN',
          'an unexplained number in MODEL_INPUT may be a renderer constant; it is not a known '
          'B-side value, so it is a note rather than a block'),
 'C13': ('brief ask 5 / rule 1b', 'FAIL',
         'an analogue field inside MODEL_INPUT reaches the MODEL at inference, not just a labeller'),
 'C14': ('brief ask 6 / rule 6', 'FAIL',
         'the round exists because direction is evidence; an internally false direction block '
         'makes every intent sentence built on it unfalsifiable'),
 'C15': ('brief ask 6', 'FAIL', 'the packet and the recovered direction must be the same fact'),
 'C16': ('brief ask 6', 'FAIL',
         'a relabelled packet looks exactly like a recomputed one and is false in every atom'),
 'C17': ('brief ask 6 / builder docstring', 'WARN',
         'a 0-1 day gap does not establish which compound was made first, but the packet prints '
         'the gap and a labeller can weigh it'),
 'C18': ('brief ask 7 / rule 6', 'FAIL',
         'rule 6 bars the outcome from the reasoning completely; a visible outcome outside the '
         'audit block teaches the model to emit fold-changes it can only invent'),
 'C19': ('brief ask 7', 'FAIL', 'a reason_type computed and never rendered reaches nobody'),
 # C20 (post-hoc pairs in a separate output set) was SUPERSEDED: post_hoc_explanation pairs now
 # go in the single pool with reason_type recorded. The id is retired rather than reused.
 'U01': ('pool contract: one dataset, one shape', 'FAIL',
         'a labeller who meets two differently-shaped packets treats them as two different jobs, '
         'which is the fragmentation the single pool exists to remove'),
 'U02a': ('pool contract: globally unique ids', 'FAIL',
          'the serial a labeller echoes back must identify exactly one of the 4,320 pairs'),
 'U02b': ('pool contract: the id must not leak provenance', 'FAIL',
          'provenance belongs in the manifest; an id a labeller can decode re-creates the '
          'two-task split from the one field they always read'),
 'U03': ('pool contract: batches mix both sources', 'FAIL',
         'a source-pure batch lets a labeller infer provenance from the batch itself, which '
         'defeats the shuffle no matter how clean each page is'),
 'L01': ('no author prose on the page (lead, confirmed)', 'FAIL',
         'the authors wrote it already holding B and B\'s potency, so a label written with it in '
         'view is one the model can never reproduce from A\'s pocket alone'),
 'L02': ('no rationale or potency language on the page', 'FAIL',
         'a page should carry structural evidence and nothing about WHY or HOW WELL; a field-name '
         'check cannot see rationale that arrived as prose'),
 'L03': ('`transformation` is structural, not a rationale', 'FAIL',
         'the field is meant to describe the edit; rows that carry the aim inside it smuggle the '
         'author\'s hint past every other check'),
 'L04': ('the two sources are indistinguishable to read', 'FAIL',
         'if a labeller can tell which corpus a packet came from, the single pool has not merged '
         'anything'),
 'L05': ('the held-out fields survive IN THE MANIFEST', 'FAIL',
         'they are the held-out validation set: the requirement is that they never reach the '
         'page, not that they are deleted'),
 'B01': ('no B-crystal distance on the page', 'FAIL',
         'the model has only A\'s pocket at inference, so a label informed by B\'s crystal is '
         'unreproducible by construction'),
 'B02': ('every rendered residue resolves A-side', 'FAIL',
         'the mechanical form of brief rule 1, now checkable on the packet instead of only on '
         'the label'),
 'B03': ('no B-side table or phrasing on the page', 'FAIL',
         'the heading or the field name alone tells a labeller a B table exists and invites them '
         'to reason as though they had seen it'),
 'C18b': ('brief ask 7 / rule 6', 'FAIL',
          'the literature stream withholds the outcome and the author prose to a sidecar instead '
          'of fencing them on the page; then the only thing that matters is that not one run of '
          'those tokens reaches the page, and that must be checked by someone other than the '
          'code that did the withholding'),
 'C24c': ('REVIEWER.md: intent_source/evidence_quote/direction_conflict/fate', 'FAIL',
          'four fields the brief REQUIRES a labeller to return are unanswerable from the page as '
          'rendered; a labeller will fill them anyway, and a guessed field is worse than a '
          'missing one because nothing downstream can tell the difference'),
 'C21': ('brief ask 8', 'FAIL',
         'a contact table computed from the wrong ligand is worse than no pair: it is the 29% '
         'wrong-atom failure, upstream of any labeller'),
 'C21b': ('brief ask 8', 'FAIL',
          'the shared CCD SMILES cache is what every ligand identity is decided against'),
 'C22': ('brief ask 9', 'FAIL', 'a duplicate pair id makes the labels unjoinable'),
 'C23': ('brief ask 9', 'FAIL',
         'the same edit labelled twice is paid for twice and weights that edit twice in training'),
 'C25a': ('brief ask 9', 'FAIL', 'the exact benchmark pair in the training corpus'),
 'C25b': ('brief ask 9', 'FAIL', 'the benchmark molecule in the training corpus'),
 'C25c': ('brief ask 9', 'FAIL', 'the benchmark crystal in the training corpus'),
 'C24a': ('REVIEWER.md rule 5 / "What you return"', 'FAIL',
          'the brief makes `fate: retained` join to a conserved_interactions row and the checker '
          'require the join; a page without that table makes the one legal anchor for a '
          'non-pocket aim unsatisfiable'),
 'C24b': ('REVIEWER.md rules 3, 9, 11 + caveat legend', 'FAIL',
          'each pair-level flag exists because a labeller wrote something false without it, and '
          'rule 3 says a covalency mismatch may be the most important thing to say'),
 'T01': ('REVIEWER.md rule 1b', 'FAIL',
         'the shared gate is what makes rule 1b structural rather than chair-policed; a bypass '
         'returns it to chair-policed without anyone noticing'),
 'T02': ('REVIEWER.md rule 6 / paper + audit blocks', 'FAIL',
         'write_batches aborts mid-file, so the literature stream cannot build at all and the '
         'batch file it was writing is left truncated'),
 'T03': ('REVIEWER.md caveat legend', 'FAIL',
         'the brief and the packet must describe the same packet; this is the exact failure '
         'check_packet_fresh was written for, one level up'),
 'T04': ('both builders\' docstrings: "same schema, same renderer, same QA gate"', 'FAIL',
         'the combined pool only works if a labeller cannot tell the two streams apart; two '
         'implementations of the page diverge by construction, and here they already have -- one '
         'gate is a decimal whitelist and the other an absence test'),
 'C25d': ('brief ask 9 / split_stats target_overlap=0', 'FAIL',
          'the g2 split was built with target_overlap 0 on purpose; a shared target restores the '
          'protein-memorisation path the split was drawn to cut'),
}


# ----------------------------------------------------------------------------- small helpers
def canon(smi):
    m = Chem.MolFromSmiles(smi or '')
    return Chem.MolToSmiles(m) if m else None


def skeleton(smi):
    """InChIKey first block: ignores stereochemistry and protonation."""
    m = Chem.MolFromSmiles(smi or '')
    if m is None:
        return None
    try:
        k = inchi.MolToInchiKey(m)
    except Exception:                                           # noqa: BLE001
        return None
    return k.split('-')[0] if k else None


def heavy_formula(smi):
    """Signed per-element heavy-atom counts, as a Counter. H is dropped: no crystal here has one."""
    m = Chem.MolFromSmiles(smi or '')
    if m is None:
        return None
    c = collections.Counter()
    for a in m.GetAtoms():
        if a.GetSymbol() != 'H':
            c[a.GetSymbol().upper()] += 1
    return c


def elem_of_name(name):
    """Element from a CCD atom name. 'CL2'->CL, 'C20'->C, 'N1'->N. CCD names are element-prefixed."""
    n = re.sub(r'[^A-Za-z]', '', str(name)).upper()
    if not n:
        return '?'
    if len(n) >= 2 and n[:2] in _TWO:
        return n[:2]
    return n[0]


def floats_in(obj):
    """Every float-looking token anywhere in a nested structure, as 2-dp strings."""
    out = set()

    def rec(o):
        if isinstance(o, dict):
            for v in o.values():
                rec(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                rec(v)
        elif isinstance(o, bool) or o is None:
            pass
        elif isinstance(o, (int, float)):
            out.add('%.2f' % float(o))
            out.add(('%g' % float(o)))
        elif isinstance(o, str):
            for m in _FLOAT.findall(o):
                out.add('%.2f' % float(m))
                out.add('%g' % float(m))
    rec(obj)
    return out


def residues_in(text):
    """RES+number tokens that are plausibly residues. Ligand atom names are not 3 letters + digits
    in this corpus's namespace, but HETATM labels (ZN302, HEM1) are -- they are kept, because a
    cofactor named in prose still has to resolve somewhere."""
    out = set()
    for res, rn in _RES.findall(text or ''):
        out.add('%s%s' % (res, rn))
    return out


def iso(d):
    try:
        return datetime.date.fromisoformat(str(d)[:10])
    except Exception:                                           # noqa: BLE001
        return None


def deep_get(rec, *paths, default=None):
    for p in paths:
        cur, ok = rec, True
        for k in p.split('.'):
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                ok = False
                break
        if ok and cur not in (None, '', [], {}):
            return cur
    return default


# ----------------------------------------------------------------------------- CCD, parsed right
def build_ccd(components=COMPONENTS):
    """code -> SMILES from the full CCD, with the descriptor loop tokenised rather than regexed.

    This is deliberately NOT the builder's parser. A CCD descriptor row is

        000 SMILES_CANONICAL "OpenEye OEToolkits" 1.7.0 "COC(=O)O"

    -- five CIF values, of which two are quoted and one of those contains a space. Splitting on
    whitespace puts the version in the descriptor column, and the result still looks like a string,
    so nothing downstream notices. shlex honours the quoting.
    """
    rank = {'SMILES_CANONICAL': 3, 'SMILES': 2, 'SMILES_CANNONICAL': 1}
    best, code = {}, None
    with gzip.open(components, 'rt', errors='replace') as fh:
        for line in fh:
            if line.startswith('_chem_comp.id '):
                code = line.split()[1].strip()
            elif code and '_pdbx_chem_comp_descriptor.' not in line and ' SMILES' in line:
                try:
                    t = shlex.split(line.strip())
                except ValueError:
                    continue
                if len(t) < 5 or not t[1].startswith('SMILES'):
                    continue
                r = rank.get(t[1], 0)
                if r and r > best.get(code, (0, None))[0]:
                    best[code] = (r, t[4])
    return {k: v[1] for k, v in best.items()}


# ----------------------------------------------------------------------------- corpus loading
class Corpus(object):
    def __init__(self, kind, root):
        self.kind = kind                      # 'crystal' | 'sarlit'
        self.root = root
        self.packets = []                     # list of dicts
        self.envelope = {}
        self.blocks = {}                      # pair id -> rendered text
        self.files = []
        self.errors = []
        self.base = root
        self.page_serial = {}
        self.joined_evidence = {}
        self.misjoined = {}
        self._serial_bridge = {}
        self._ev_candidates = {}
        self.mined_of = {}
        self.join_report = []
        self.heldout = {}
        self.post_hoc_files = set()

    def load(self):
        if self.root and os.path.isfile(self.root):
            # a single assembled pool file: its sidecars live beside it
            return self._load_files([self.root],
                                    os.path.dirname(os.path.abspath(self.root)) or '.')
        if not self.root or not os.path.isdir(self.root):
            self.errors.append('no such directory: %s' % self.root)
            return self
        pjs = sorted(set(glob.glob(os.path.join(self.root, '**', '*packets*.jsonl'),
                                   recursive=True))
                      | set(glob.glob(os.path.join(self.root, '**', 'pool_records.jsonl'),
                                      recursive=True))
                      | set(glob.glob(os.path.join(self.root, '**', 'records.jsonl'),
                                      recursive=True)))
        side = {}
        for m in glob.glob(os.path.join(self.root, '**', 'manifest_evidence.jsonl'),
                           recursive=True):
            for line in open(m):
                if line.strip():
                    r = json.loads(line)
                    side[r.get('pair_id')] = r.get('evidence')
        for m in glob.glob(os.path.join(self.root, '**', 'manifest_heldout.jsonl'),
                           recursive=True):
            for line in open(m):
                if line.strip():
                    r = json.loads(line)
                    for k in (r.get('pair_id'), r.get('source_key'), r.get('mined_key')):
                        if k:
                            self.heldout[k] = r
        if not pjs:
            self.errors.append('no *packets*.jsonl under %s' % self.root)
            return self
        return self._load_files(pjs, self.root, side)

    def _load_files(self, pjs, base, side=None):
        if side is None:
            side = {}
            for m in glob.glob(os.path.join(base, '**', 'manifest_evidence.jsonl'),
                               recursive=True):
                for line in open(m):
                    if line.strip():
                        r = json.loads(line)
                        side[r.get('pair_id')] = r.get('evidence')
            for m in glob.glob(os.path.join(base, '**', 'manifest_heldout.jsonl'),
                               recursive=True):
                for line in open(m):
                    if line.strip():
                        r = json.loads(line)
                        for k in (r.get('pair_id'), r.get('source_key'), r.get('mined_key')):
                            if k:
                                self.heldout[k] = r
        for p in pjs:
            n0 = len(self.packets)
            for line in open(p):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except ValueError:
                    self.errors.append('%s: unparseable JSONL line' % p)
                    continue
                r['_file'] = os.path.relpath(p, base)
                if r.get('pair_id') in self.mined_of:
                    r.setdefault('mined_key', self.mined_of[r['pair_id']])
                if '_evidence' not in r and r.get('pair_id') in side:
                    self._ev_candidates.setdefault(
                        self.pid(r), []).append(side[r['pair_id']])
                self.packets.append(r)
            self.files.append((os.path.relpath(p, base), len(self.packets) - n0))
        for e in sorted(glob.glob(os.path.join(base, '**', '*envelope*.json'), recursive=True)):
            try:
                self.envelope.update(json.load(open(e)))
            except ValueError:
                self.errors.append('%s: unparseable envelope' % e)
        for b in sorted(glob.glob(os.path.join(base, '**', 'batch_*.txt'), recursive=True)):
            self.blocks.update(split_batch(open(b).read()))
        self._follow_joins(base)
        for r in self.packets:
            mk = self.mined_of.get(r.get('pair_id'))
            if mk and not r.get('mined_key'):
                r['mined_key'] = mk
        self._resolve_evidence()
        # A stream may have minted PAGE serials while its records still carry `pair_id: null`.
        # Its manifest maps serial -> source_key, which is the only thing that lets the rendered
        # page be joined to the record it came from. Without this join the uniformity and symmetry
        # checks silently see one source and pass.
        for m in sorted(glob.glob(os.path.join(base, '**', '*manifest*.json'), recursive=True)):
            try:
                d = json.load(open(m))
            except ValueError:
                continue
            if not isinstance(d, dict):
                continue
            for serial, meta in d.items():
                if not isinstance(meta, dict):
                    continue
                key = meta.get('source_key') or meta.get('mined_key')
                if key and serial in self.blocks and key not in self.blocks:
                    self.blocks[key] = self.blocks[serial]
                    self.page_serial[key] = serial
        self.base = base
        return self

    def _follow_joins(self, base):
        """Resolve the evidence packet and the held-out prose through the pool's join files.

        The ASSEMBLED pool deliberately ships neither: `packets.jsonl` has `_evidence`, `paper`
        and `audit_only` stripped, and `heldout_join.json` names, per pool id, the file and key
        where each actually lives. A gate that does not follow that join still RUNS its leak
        checks -- against nothing -- and reports zero. That is the vacuous-check failure, and on
        this artifact it would hit B01, B02, L01, L03, L05 and C09 at once.
        """
        joins = sorted(glob.glob(os.path.join(base, '**', 'heldout_join.json'), recursive=True)
                       + glob.glob(os.path.join(base, '**', 'pair_join.json'), recursive=True))
        if not joins:
            return
        by_file = collections.defaultdict(dict)      # path -> {key: [pool ids]}
        for j in joins:
            try:
                d = json.load(open(j))
            except ValueError:
                self.errors.append('%s: unparseable join file' % j)
                continue
            if not isinstance(d, dict):
                continue
            for gid, meta in d.items():
                if not isinstance(meta, dict):
                    continue
                # THE KEY IS NEVER A BUILDER SERIAL. `heldout_join.json` records
                # `evidence_key = builder_pair_id` for the crystal half, and that serial moved
                # when the stream was re-cut -- the re-numbered manifest has DIFFERENT pairs under
                # those numbers. Reading the join literally attached the wrong molecule's evidence
                # to 1,501 of 3,135 pool pairs here, which is exactly what FROZEN warns about in
                # capitals. source_key and mined_key do not move, so they are the only keys used;
                # a serial is a last resort when the join offers nothing else.
                # source_key ONLY. `mined_key` is the same pair mined the other way round, and
                # for a re-oriented pair it is string-identical to ANOTHER pair's source_key --
                # the same two entries in the opposite order. Keying on it collided 743 pairs.
                stable = [meta['source_key']] if meta.get('source_key') else (
                    [meta['mined_key']] if meta.get('mined_key') else [])
                # The assembled pool drops `mined_key` from its records, and the recovered
                # direction sidecar plus the pre-swap evidence are both keyed by it -- so without
                # this, C15 and C16 miss every re-oriented pair (855 of them) and report that the
                # direction cannot be cross-checked when in fact it can.
                if meta.get('mined_key'):
                    self.mined_of[gid] = meta['mined_key']
                for fkey, kkey in (('evidence_file', 'evidence_key'),
                                   ('prose_file', 'prose_key'),
                                   ('join_file', 'join_key')):
                    f, k = meta.get(fkey), meta.get(kkey)
                    if not f:
                        continue
                    keys = stable or ([k] if k else [])
                    if not keys:
                        continue
                    path = f if os.path.isabs(f) else os.path.join(ROOT, f)
                    if not os.path.exists(path):
                        alt = os.path.join(base, f)
                        if not os.path.exists(alt):
                            msg = ('a join file is named without a directory and cannot be '
                                   'resolved: %s (heldout_join.json carries full paths; '
                                   'pair_join.json does not)' % f)
                            if msg not in self.errors:
                                self.errors.append(msg)
                            continue
                        path = alt
                    for kk in keys:
                        by_file[path].setdefault(kk, []).append(gid)
        for path, wanted in by_file.items():
            n_ev = n_pr = 0
            d = os.path.dirname(path)
            # Rows of a manifest_evidence.jsonl are keyed ONLY by the builder's serial, and a
            # serial moves whenever that stream is re-cut. So bridge: read the stream's own
            # records file for the CURRENT serial of each stable key, then look that up here.
            # Joining on the serial the pool recorded instead attached another molecule's
            # evidence to 1,501 of 3,135 pairs.
            if d not in self._serial_bridge:
                bridge = {}
                for rf in sorted(glob.glob(os.path.join(d, '*records*.jsonl'))):
                    for line in open(rf):
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        serial, k = row.get('pair_id'), row.get('source_key')
                        if serial and k:
                            bridge.setdefault(serial, set()).add(k)
                self._serial_bridge[d] = bridge
            bridge = self._serial_bridge[d]
            try:
                fh = open(path)
            except OSError as ex:
                self.errors.append('%s: %r' % (path, ex))
                continue
            with fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    keys = {row['source_key']} if row.get('source_key') else set()
                    keys |= bridge.get(row.get('pair_id'), set())
                    gids = {g for k in keys for g in wanted.get(k, [])}
                    if not gids:
                        continue
                    ev = row.get('evidence') or (row if 'MODEL_INPUT' in row else None) \
                        or row.get('_evidence')
                    prose = {k2: row.get(k2) for k2 in
                             ('author_reason', 'evidence_quote', 'outcome', 'transformation',
                              'reason_type', 'outcome_spans', 'pmid')
                             if row.get(k2) is not None}
                    if not prose and isinstance(row.get('paper'), dict):
                        prose = dict(row['paper'])
                        if isinstance(row.get('audit_only'), dict):
                            prose.update(row['audit_only'])
                    for g in gids:
                        if ev is not None:
                            self._ev_candidates.setdefault(g, []).append(ev)
                            n_ev += 1
                        if prose:
                            cur = dict(self.heldout.get(g) or {})
                            cur.update(prose)
                            if g not in self.heldout:
                                n_pr += 1
                            self.heldout[g] = cur
            self.join_report.append((os.path.relpath(path, ROOT), len(wanted), n_ev, n_pr))

        # SECOND PASS, by source_key. A join that keys on the builder's serial breaks the moment
        # that stream is re-cut: 255 of the frozen pool's crystal pairs name serials (P01764+)
        # that the re-numbered manifest no longer has, while every one of them is still present
        # under a NEW serial. source_key is the key that does not move -- which is what FROZEN
        # itself says in capitals -- so resolve the remainder through it.
        unresolved = [r for r in self.packets
                      if self.pid(r) not in self.joined_evidence and '_evidence' not in r]
        if unresolved:
            want = {}
            for r in unresolved:
                for k in (r.get('source_key'), r.get('mined_key')):
                    if k:
                        want.setdefault(k, []).append(self.pid(r))
            dirs = {os.path.dirname(os.path.join(ROOT, f)) for f, _, _, _ in self.join_report}
            dirs |= {os.path.dirname(f) for f in by_file}
            serial_of, n = {}, 0
            for d in dirs:
                for rf in glob.glob(os.path.join(d, '*records*.jsonl')):
                    for line in open(rf):
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        sk = row.get('source_key') or row.get('mined_key')
                        if sk in want:
                            if row.get('_evidence'):
                                for g in set(want[sk]):
                                    self.joined_evidence.setdefault(g, row['_evidence'])
                                    n += 1
                            elif row.get('pair_id'):
                                serial_of[row['pair_id']] = want[sk]
            if serial_of:
                for d in dirs:
                    for mf in glob.glob(os.path.join(d, 'manifest_evidence.jsonl')):
                        for line in open(mf):
                            if not line.strip():
                                continue
                            row = json.loads(line)
                            for g in set(serial_of.get(row.get('pair_id'), [])):
                                if row.get('evidence'):
                                    self.joined_evidence.setdefault(g, row['evidence'])
                                    n += 1
            if n:
                self.join_report.append(('(second pass, by source_key)', len(want), n, 0))
    def _resolve_evidence(self):
        """Attach each pair's evidence packet, with the MOLECULE as the arbiter, not any key.

        Evidence arrives by three routes -- inline `_evidence`, a manifest keyed by the builder's
        serial, and the pool's join files -- and two of those keys move when a stream is re-cut.
        A stream can also ship two generations of its records file whose serial -> source_key maps
        disagree, so one pool pair can have several candidate packets. Canonical identity of BOTH
        compounds picks the right one; a pair with no matching candidate gets none, because
        evidence joined to the wrong pair is worse than missing evidence.
        """
        for r in self.packets:
            g = self.pid(r)
            cands = list(self._ev_candidates.get(g) or [])
            if r.get('_evidence'):
                cands.insert(0, r['_evidence'])
            if not cands:
                continue
            mine, mineb = canon(r.get('input_smiles')), canon(r.get('analogue_smiles'))

            def _ok(e, strict, mine=mine, mineb=mineb):
                a = canon(deep_get(e, 'MODEL_INPUT.input_smiles'))
                if not (mine and a == mine):
                    return False
                if not strict:
                    return True
                b = canon(deep_get(e, 'ANSWER.analogue_smiles', 'LABEL_ONLY.analogue_smiles'))
                return bool(mineb and b == mineb)
            pick = (next((e for e in cands if _ok(e, True)), None)
                    or next((e for e in cands if _ok(e, False)), None))
            if pick is None:
                self.misjoined[g] = (r.get('source_key') or g,
                                     '; '.join(str(deep_get(e, 'pair')) for e in cands[:3]))
                r.pop('_evidence', None)
                self.joined_evidence.pop(g, None)
                continue
            r['_evidence'] = pick
            self.joined_evidence[g] = pick

    def pid(self, r):
        # `pair_id` is null in a stream that has not been assembled into the pool yet -- the
        # shipping serial depends on the whole pool. `source_key` is the join key that never
        # moves, so the gate addresses pairs by it until a serial exists.
        return deep_get(r, 'pair', 'pair_id', 'source_key', 'mined_key',
                        default='<no pair id>')


def adapt(rec, envelope_sidecar):
    """One internal view of a packet, whichever schema it was written in.

    Two shapes are in flight. The pilot wrote evidence_v4 packets directly
    (MODEL_INPUT / ANSWER / LABEL_ONLY / QA). The shared pool schema
    (scripts/extraction/intent_packet_schema.py) flattens that into pair_id / atoms /
    site_of_change / caveats / paper / audit_only and keeps the whole evidence packet in a
    sidecar. The gate normalises rather than branching, so a third shape costs one function and
    not thirty call sites.
    """
    if 'MODEL_INPUT' in rec and 'LABEL_ONLY' in rec:
        v = dict(rec)
        d = dict(v.get('direction') or {})
    else:
        ev = rec.get('_evidence') or {}
        mi = dict(ev.get('MODEL_INPUT') or {})
        mi.setdefault('atoms', rec.get('atoms') or [])
        mi.setdefault('input_smiles', rec.get('input_smiles'))
        # The literature stream has no evidence sidecar and carries these at the record's top
        # level. Missing them made the atom-accounting check (C01b) under-count by exactly the
        # clash-dropped atoms -- 29 false accusations on the first full run.
        for k in ('atoms_not_modelled', 'atoms_dropped_as_clashes', 'suspect_residues',
                  'clash_note', 'input_atoms_listed'):
            if k not in mi and k in rec:
                mi[k] = rec[k]
        lo = dict(rec.get('caveats') or {})
        lo['site_of_change'] = rec.get('site_of_change') or deep_get(ev, 'LABEL_ONLY.'
                                                                         'site_of_change',
                                                                    default=[])
        lo.setdefault('edit_size_note', rec.get('edit_size_note'))
        v = {'pair': rec.get('pair_id'), 'target': rec.get('target'),
             'tanimoto': rec.get('tanimoto'), 'MODEL_INPUT': mi,
             'ANSWER': {'analogue_smiles': rec.get('analogue_smiles')},
             'LABEL_ONLY': lo, 'QA': dict(ev.get('QA') or {}),
             'paper': rec.get('paper'), 'audit_only': rec.get('audit_only'),
             'ligand_code': rec.get('ligand_input'), 'source': rec.get('source'),
             '_file': rec.get('_file'), '_schema': 'pool'}
        d = dict(rec.get('direction') or {})
    # direction: the two shapes name the same three facts differently
    d.setdefault('basis', d.get('source'))
    d.setdefault('source', d.get('basis'))
    if d.get('input_is_earlier') is None and d.get('input_first') is not None:
        d['input_is_earlier'] = d['input_first']
    if d.get('input_first') is None and d.get('input_is_earlier') is not None:
        d['input_first'] = d['input_is_earlier']
    d.setdefault('input_date', d.get('input_deposited'))
    d.setdefault('analogue_date', d.get('analogue_deposited'))
    d.setdefault('input_deposited', d.get('input_date'))
    d.setdefault('analogue_deposited', d.get('analogue_date'))
    v['direction'] = d
    v['envelope'] = rec.get('envelope') or envelope_sidecar
    pid = v.get('pair') or ''
    mined = (rec.get('mined_key') or rec.get('source_key')
             or deep_get(v, 'QA.mined_pair', 'QA.reoriented_from'))
    if not mined and re.match(r'^\S{4}\s+\S+->\S+$', str(pid)):
        mined = pid
    v['_mined_pair'] = mined
    pdbs = set()
    for x in (rec.get('pdb_input'), d.get('input_entry'), d.get('analogue_entry'),
              deep_get(v, 'LABEL_ONLY.analogue_pdb'),
              (str(mined).split()[0] if mined else None),
              (str(pid).split()[0] if re.match(r'^[0-9A-Za-z]{4}\s', str(pid)) else None)):
        if x and re.match(r'^[0-9A-Za-z]{4}$', str(x)):
            pdbs.add(str(x).upper())
    v['_pdbs'] = pdbs
    v['_raw'] = rec
    return v


HDR = re.compile(r'^PAIR (.+?)\s{2,}', re.M)


def split_batch(txt):
    """pair id -> its rendered block. Same block convention as check_packet_fresh_g5."""
    out, hits = {}, list(HDR.finditer(txt))
    rule = '=' * 100
    for i, m in enumerate(hits):
        start = txt.rfind(rule, 0, m.start())
        start = start if start != -1 else m.start()
        end = (txt.rfind(rule, 0, hits[i + 1].start()) if i + 1 < len(hits) else len(txt))
        out[m.group(1).strip()] = txt[start:end].strip('\n')
    return out


def sections(block):
    """direction / model_input / label_only spans of a rendered block."""
    def at(pat, frm=0):
        m = re.search(pat, block[frm:], re.M)
        return (frm + m.start()) if m else None
    d = at(r'^--- direction')
    mi = at(r'^--- MODEL_INPUT')
    lo = at(r'^--- (?:LABEL_ONLY|THE EDIT)')
    n = len(block)
    return {'direction': block[d:mi] if (d is not None and mi is not None) else '',
            'model_input': block[mi:(lo if lo is not None else n)] if mi is not None else '',
            'label_only': block[lo:] if lo is not None else ''}


# ----------------------------------------------------------------------------- A/B value sets
def a_side_values(rec):
    """Every number a labeller is allowed to see as a MEASURED A-side quantity, plus the renderer's
    own constants. Floats are kept as 2-dp AND %g strings because the packet prints both forms."""
    mi = rec.get('MODEL_INPUT') or {}
    vals = floats_in({k: v for k, v in mi.items()})
    env = None
    vals |= {'4.00', '4', '8.00', '8', '3.50', '3.5', '4.50', '4.5', '6.00', '6',
             '0.50', '0.5', '1.90', '1.9', '3.00', '3', '0.01'}
    return vals, env


def b_side_rows(rec):
    """Compound B's measured rows, wherever this schema keeps them.

    Three places are in play and all three are the MANIFEST side, never the page: the evidence
    packet carried inline as `_evidence`, the same packet in a manifest_evidence.jsonl sidecar, and
    `caveats`, which is `LABEL_ONLY` minus site_of_change and therefore still holds both B tables.
    """
    out = {'analogue_contacts': [], 'conserved_interactions': []}
    for src in (deep_get(rec, '_evidence.LABEL_ONLY', default={}) or {},
                rec.get('LABEL_ONLY') or {},
                rec.get('caveats') or {},
                deep_get(rec, '_raw.caveats', default={}) or {}):
        for k in out:
            v = src.get(k)
            if v and not out[k]:
                out[k] = v
    return out


def b_only_numbers(rec, a_vals):
    """Every decimal measured on B that is NOT also a value measured on A, at 2 dp and %g."""
    rows = b_side_rows(rec)
    b = floats_in(rows['analogue_contacts'])
    for row in rows['conserved_interactions']:
        b |= floats_in({k: v for k, v in row.items() if 'input' not in k})
    return b - a_vals


def b_only_residues(rec):
    rows = b_side_rows(rec)
    out = set()
    for r in rows['analogue_contacts']:
        out |= residues_in(str(r.get('faces') or ''))
    for r in rows['conserved_interactions']:
        out |= residues_in(str(r.get('analogue_faces') or ''))
    return out


def b_side_values(rec):
    lo = rec.get('LABEL_ONLY') or {}
    b = floats_in(lo.get('analogue_contacts'))
    for row in (lo.get('conserved_interactions') or []):
        b |= floats_in({k: v for k, v in row.items() if 'input' not in k})
    return b


# ----------------------------------------------------------------------------- the gate
class Gate(object):
    def __init__(self, a):
        self.a = a
        self.rows = collections.OrderedDict()   # check id -> counters
        self.findings = []                      # flat list of dicts
        self.skips = {}
        self.ccd = None
        self._mcs_cache = {}
        self._c24a = {}
        self.direction = None
        self.v7 = None
        self.bench = None

    # -- bookkeeping ------------------------------------------------------
    def row(self, cid):
        if cid not in self.rows:
            self.rows[cid] = collections.Counter()
        return self.rows[cid]

    def ran(self, cid, n=1):
        self.row(cid)['checked'] += n

    def hit(self, cid, corpus, pair, reason, severity=None):
        sev = severity or CHECKS.get(cid, ('', 'FAIL', ''))[1]
        self.row(cid)[sev.lower()] += 1
        self.findings.append({'check': cid, 'severity': sev, 'corpus': corpus,
                              'pair_id': pair, 'reason': reason,
                              'rule': CHECKS.get(cid, ('', '', ''))[0]})

    def skip(self, cid, why):
        self.row(cid)['skipped'] += 1
        self.skips[cid] = why

    def wants(self, cid):
        if not self.a.only:
            return True
        return any(cid == o or cid.startswith(o) for o in self.a.only)

    # -- shared inputs ----------------------------------------------------
    def load_shared(self):
        if os.path.exists(DIRECTION_JSON):
            self.direction = {r['pair']: r for r in json.load(open(DIRECTION_JSON))}
        if os.path.exists(BENCHMARK):
            rows = [json.loads(l) for l in open(BENCHMARK)]
            val = [r for r in rows if r.get('split') == 'val']
            self.bench = {
                'pairs': {r['pair'] for r in val},
                'targets': {r['target'] for r in val if r.get('target')},
                'pdbs': {str(r['pdb']).upper()[:4] for r in val if r.get('pdb')},
                'smiles': {s for r in val for s in (canon(r.get('input_smiles')),
                                                    canon(r.get('analogue_smiles'))) if s},
                'n': len(val)}

    def load_v7(self):
        if self.v7 is None:
            self.v7 = {}
            if os.path.exists(V7_EVIDENCE):
                for line in open(V7_EVIDENCE):
                    r = json.loads(line)
                    self.v7[r['pair']] = r
        return self.v7

    def load_ccd(self):
        if self.ccd is None:
            self.ccd = build_ccd() if os.path.exists(COMPONENTS) else {}
        return self.ccd

    def ccd_cache_sane(self):
        """C21b. The shared `ccd_smiles.json` is what every ligand identity is decided against, so
        a cache whose values do not parse silently collapses the `exact` and `skeleton` tiers onto
        the formula tiers -- and a formula coincidence is exactly the wrong-ligand failure."""
        if not self.wants('C21b'):
            return
        if not os.path.exists(CCD_CACHE):
            self.skip('C21b', 'no %s on disk' % os.path.relpath(CCD_CACHE, ROOT))
            return
        try:
            d = json.load(open(CCD_CACHE))
        except ValueError as ex:
            self.hit('C21b', 'shared', os.path.relpath(CCD_CACHE, ROOT),
                     'unparseable JSON: %r' % ex)
            return
        self.ran('C21b', len(d))
        bad = [k for k, v in d.items() if not isinstance(v, str)
               or Chem.MolFromSmiles(v) is None]
        if not bad:
            return
        ex = [(k, d[k]) for k in bad[:3]]
        mine = self.load_ccd()
        rescued = sum(1 for k in bad if mine.get(k) and Chem.MolFromSmiles(mine[k]) is not None)
        self.hit('C21b', 'shared', os.path.relpath(CCD_CACHE, ROOT),
                 '%d of %d cached CCD SMILES do not parse in RDKit (%.1f%%); an independent parse '
                 'of components.cif.gz recovers %d of them. Examples: %s'
                 % (len(bad), len(d), 100.0 * len(bad) / max(1, len(d)), rescued,
                    '; '.join('%s=%r' % (k, v[:46]) for k, v in ex)))

    # ================================================================= per corpus
    def run_corpus(self, C):
        if C.errors and not C.packets:
            return
        pids = [C.pid(r) for r in C.packets]
        n = len(C.packets)
        for i, r in enumerate(C.packets):
            self.per_pair(C, r)
            if self.a.progress and (i + 1) % 250 == 0:
                print('  %s %d/%d pairs checked' % (C.kind, i + 1, n), flush=True)
        self.corpus_level(C, pids)

    # ---------------------------------------------------------------- per pair
    def per_pair(self, C, raw):
        pid = C.pid(raw)
        rec = adapt(raw, C.envelope.get(pid))
        k = C.kind
        mi = rec.get('MODEL_INPUT') or {}
        lo = rec.get('LABEL_ONLY') or {}
        sa = deep_get(rec, 'MODEL_INPUT.input_smiles', 'input_smiles', 'smiles_a')
        sb = deep_get(rec, 'ANSWER.analogue_smiles', 'LABEL_ONLY.analogue_smiles',
                      'analogue_smiles', 'smiles_b')
        atoms = mi.get('atoms') or []
        soc = lo.get('site_of_change') or deep_get(rec, 'site_of_change', default=[])
        env = rec.get('envelope')
        block = C.blocks.get(pid)

        # ---- C01 required blocks ---------------------------------------
        if self.wants('C01'):
            self.ran('C01')
            need = [('per-atom contact table (MODEL_INPUT.atoms)', atoms),
                    ('input SMILES', sa),
                    ('analogue SMILES', sb),
                    ('target', deep_get(rec, 'target', 'uniprot', 'target_id')),
                    ('site_of_change', soc),
                    ('direction block', deep_get(rec, 'direction', 'DIRECTION'))]
            miss = [n for n, v in need if not v]
            if miss:
                self.hit('C01', k, pid, 'missing or empty: %s' % ', '.join(miss))

        # ---- C01b the atom table accounts for every heavy atom of A ----
        if self.wants('C01b') and atoms:
            self.ran('C01b')
            hA = len((heavy_formula(sa) or {}) and heavy_formula(sa).values()) and \
                sum(heavy_formula(sa).values())
            nm = list(mi.get('atoms_not_modelled') or [])
            cl = list(mi.get('atoms_dropped_as_clashes') or [])
            tot = len(atoms) + len(nm) + len(cl)
            if hA and tot != hA:
                self.hit('C01b', k, pid,
                         'A has %d heavy atoms, but the packet accounts for %d: %d table rows + '
                         '%d not modelled + %d dropped as clashes' % (hA, tot, len(atoms),
                                                                      len(nm), len(cl)))

        # ---- C02 envelope ----------------------------------------------
        if self.wants('C02'):
            self.ran('C02')
            if not env or not env.get('residues'):
                self.hit('C02', k, pid, 'no pocket envelope for this pair')
            elif env.get('error'):
                self.hit('C02', k, pid, 'envelope carries an error: %s' % str(env['error'])[:120])

        # ---- C03 rendered block ----------------------------------------
        if self.wants('C03'):
            self.ran('C03')
            if not block:
                self.hit('C03', k, pid, 'no rendered block in any batch_*.txt')
            else:
                want = [('direction header', r'^--- direction'),
                        ('MODEL_INPUT header', r'^--- MODEL_INPUT'),
                        ('atom table header', r'^atom\s+el\s+faces'),
                        ('pocket envelope', r'pocket envelope'),
                        ('site_of_change', r'site_of_change'),
                        ('analogue SMILES', r'analogue SMILES:|^analogue_smiles'),
                        ('the edit / LABEL_ONLY section',
                         r'^--- (?:LABEL_ONLY|THE EDIT)')]
                gone = [n for n, p in want if not re.search(p, block, re.M)]
                if gone:
                    self.hit('C03', k, pid, 'rendered block lacks: %s' % ', '.join(gone))

        # ---- C05/C06 SMILES --------------------------------------------
        ca, cb = canon(sa), canon(sb)
        if self.wants('C05'):
            self.ran('C05')
            bad = [n for n, v, c in (('input', sa, ca), ('analogue', sb, cb)) if not c]
            if bad:
                self.hit('C05', k, pid, 'RDKit cannot parse the %s SMILES' % '/'.join(bad))
        if self.wants('C06') and ca and cb:
            self.ran('C06')
            if ca == cb:
                self.hit('C06', k, pid, 'the two SMILES are identical after canonicalisation '
                                        '(mis-join: there is no edit) -- %s' % ca[:80])

        fa, fb = heavy_formula(sa), heavy_formula(sb)
        ha = sum(fa.values()) if fa else None
        hb = sum(fb.values()) if fb else None

        # ---- C07 heavy delta -------------------------------------------
        if self.wants('C07') and ha is not None and hb is not None:
            self.ran('C07')
            true_d = hb - ha
            claims = {'LABEL_ONLY.heavy_atoms_added': lo.get('heavy_atoms_added'),
                      'QA.heavy_delta': deep_get(rec, 'QA.heavy_delta')}
            wrong = {n: v for n, v in claims.items() if v is not None and int(v) != true_d}
            note = lo.get('edit_size_note') or ''
            nums = [int(x) for x in re.findall(r'\b(\d+)\b', note)]
            if nums and ha not in nums and len(nums) >= 2:
                wrong['edit_size_note(before-atom-count)'] = note[:70]
            if wrong:
                self.hit('C07', k, pid, 'RDKit heavy delta %+d but %s'
                         % (true_d, '; '.join('%s=%s' % (n, v) for n, v in wrong.items())))

        # ---- C08 single-step-ish ---------------------------------------
        if self.wants('C08') and ha is not None and hb is not None:
            self.ran('C08')
            if abs(hb - ha) > MAX_HEAVY_DELTA:
                self.hit('C08', k, pid, 'heavy-atom delta %+d exceeds the builder\'s own MAX_EDIT '
                                        'of %d' % (hb - ha, MAX_HEAVY_DELTA))
            t = rec.get('tanimoto')
            if isinstance(t, (int, float)) and t < MIN_TANIMOTO_WARN:
                self.hit('C08', k, pid, 'tanimoto %.3f -- not plausibly one design decision'
                         % t, severity='WARN')

        # ---- C08b a small atom delta is not a small edit ---------------
        if self.wants('C08b') and ca and cb and ha and not self.a.no_mcs:
            self.ran('C08b')
            bound = self._mcs_a_only(sa, sb)
            if bound is not None and ha:
                kept = (ha - bound) / float(ha)
                if abs((hb or 0) - ha) <= 3 and kept < 0.70:
                    self.hit('C08b', k, pid,
                             'the heavy-atom delta is only %+d, but at most %.0f%% of A survives '
                             'into B under an element- and bond-order-preserving mapping: this is '
                             'a rebuild wearing a small delta (tanimoto %s)'
                             % ((hb or 0) - ha, 100 * kept,
                                ('%.2f' % rec['tanimoto']) if rec.get('tanimoto') else '-'),
                             severity='WARN')

        # ---- C09 site_of_change really is the diff ---------------------
        if self.wants('C09') and fa and fb and soc:
            self.ran('C09')
            changed = [s for s in soc if str(s.get('role', '')).upper().startswith('CHANGED')]
            moved = [s for s in soc if 'MOVED' in str(s.get('role', '')).upper()]
            unmod = deep_get(rec, 'QA.unmodelled_site_atoms', default=[]) or []
            el_by_name = {a.get('atom'): (a.get('element') or elem_of_name(a.get('atom'))).upper()
                          for a in atoms}
            got = collections.Counter()
            for s in changed:
                n = s.get('atom')
                got[el_by_name.get(n) or elem_of_name(n)] += 1
            for n in unmod:
                got[el_by_name.get(n) or elem_of_name(n)] += 1
            new_b = collections.Counter()
            n_new = 0
            for r2 in (lo.get('analogue_contacts') or []):
                if str(r2.get('status', '')).upper() == 'NEW':
                    n_new += 1
                    new_b[(r2.get('el') or elem_of_name(str(r2.get('atom', '')).lstrip('a:')))
                          .upper()] += 1
            want = collections.Counter({e: fa[e] - fb.get(e, 0) for e in set(fa) | set(fb)})
            want = collections.Counter({e: v for e, v in want.items() if v})
            have = collections.Counter({e: got.get(e, 0) - new_b.get(e, 0)
                                        for e in set(got) | set(new_b)})
            have = collections.Counter({e: v for e, v in have.items() if v})
            one_sided = not (lo.get('analogue_contacts') or [])
            if one_sided:
                # No B atom list: keep only the elements A LOST, where CHANGED must cover the
                # whole loss. An element A gained says nothing without knowing B's NEW atoms.
                want = collections.Counter({e: v for e, v in want.items() if v > 0})
                have = collections.Counter({e: min(got.get(e, 0), want[e]) for e in want})
                have = collections.Counter({e: v for e, v in have.items() if v})
            complete = lo.get('analogue_contacts_complete')
            disclosed = []
            if lo.get('unlabellable'):
                disclosed.append('PAIR FLAGGED UNLABELLABLE')
            if not (lo.get('conserved_interactions') or []) and n_new and \
                    n_new == len(lo.get('analogue_contacts') or []):
                disclosed.append('NO ATOM-LEVEL JOIN (every analogue atom is NEW)')
            if have != want:
                if one_sided:
                    sev = 'FAIL'
                    extra = ('; checked one-sided (this stream ships no analogue atom list, so '
                             'only the atoms A LOSES can be checked, and site_of_change does not '
                             'cover them)')
                elif disclosed:
                    sev = 'WARN'
                    extra = ('; the packet DISCLOSES this as %s, which tells the labeller to '
                             'ignore site_of_change -- so it is a note, not a block'
                             % ' + '.join(disclosed))
                elif moved:
                    sev = 'WARN'
                    extra = ('; %d MOVED site atom(s) -- a relocation is not an element change, so '
                             'the identity is only approximate here' % len(moved))
                elif complete is False:
                    sev = 'WARN'
                    extra = ('; the analogue table is flagged INCOMPLETE, so NEW atoms may be '
                             'under-listed')
                else:
                    sev = 'FAIL'
                    extra = ''
                short = {e: want[e] - have.get(e, 0) for e in set(want) | set(have)
                         if want.get(e, 0) - have.get(e, 0) > 0}
                cand = ''
                if short:
                    named = {s.get('atom') for s in soc}
                    pool = sorted(a.get('atom') for a in atoms
                                  if (a.get('element') or elem_of_name(a.get('atom'))).upper()
                                  in short and a.get('atom') not in named)
                    # The usual cause: the missing atom has no ROW, because it was dropped as a
                    # clash or never modelled -- and site_of_change is computed from the rows. The
                    # packet discloses the drop by name but never says the dropped atom was part
                    # of the edit, and `unmodelled_site_atoms` stays empty because a clash is a
                    # different code path from an unmodelled atom.
                    norow = sorted(a for a in (list(mi.get('atoms_dropped_as_clashes') or [])
                                               + list(mi.get('atoms_not_modelled') or []))
                                   if elem_of_name(a) in short and a not in named)
                    if norow:
                        cand = ('; the %s it is short of has NO ROW in A\'s table: %s was dropped '
                                'as a clash or not modelled, is part of the edit by formula, and '
                                'is in neither site_of_change nor QA.unmodelled_site_atoms, so '
                                'rule 1e forbids anchoring on it'
                                % (self._fmt(collections.Counter(short)), ', '.join(norow[:6])))
                    elif pool:
                        cand = ('; %s A-side atom(s) of the deficient element(s) are in the table '
                                'but not in site_of_change: %s'
                                % (self._fmt(collections.Counter(short)), ', '.join(pool[:12])))
                self.hit('C09', k, pid,
                         'site_of_change does not describe the difference between these two '
                         'SMILES: CHANGED(%s) - NEW(%s) = %s, but formula(A)-formula(B) = %s%s%s'
                         % (self._fmt(got), self._fmt(new_b), self._fmt(have) or '0',
                            self._fmt(want) or '0', cand, extra), severity=sev)

        # ---- C09b MCS upper bound on how many atoms CAN have changed ----
        # One-sided on purpose. Any common substructure RDKit finds is a set of atoms that ARE
        # conserved, so heavy(A) - |MCS| is an UPPER BOUND on the number of A-only atoms. A single-
        # fragment MCS and an MCS timeout both make that bound looser, never tighter, so
        #   claimed CHANGED > bound
        # is a contradiction the packet owns and not an artifact of my tool. The reverse direction
        # (bound far above claimed) is the expected noise of a connected MCS on a mid-molecule edit
        # and is deliberately NOT reported.
        if self.wants('C09b') and ca and cb and soc and not self.a.no_mcs:
            self.ran('C09b')
            bound = self._mcs_a_only(sa, sb)
            if bound is not None:
                claimed = len([s for s in soc
                               if str(s.get('role', '')).upper().startswith('CHANGED')]) \
                          + len(deep_get(rec, 'QA.unmodelled_site_atoms', default=[]) or [])
                if claimed > bound:
                    self.hit('C09b', k, pid,
                             'the packet claims %d CHANGED atoms, but an independent MCS proves at '
                             'least %d of A\'s %d heavy atoms are conserved, so at most %d can '
                             'have changed' % (claimed, (ha or 0) - bound, ha or 0, bound),
                             severity='FAIL')

        # ---- C09c reproducibility --------------------------------------
        if self.wants('C09c'):
            self.ran('C09c')
            if deep_get(rec, 'QA.NOT_REPRODUCIBLE'):
                self.hit('C09c', k, pid, 'the builder flagged QA.NOT_REPRODUCIBLE: the site of '
                                         'change did not recompute to the same answer')

        # ---- residues ---------------------------------------------------
        a_res = set()
        for a in atoms:
            for f in (a.get('faces'), a.get('polar_partner')):
                if f:
                    a_res |= residues_in(str(f).split('.')[0] + ' ')
                    a_res |= residues_in(str(f))
        for r2 in (lo.get('conserved_interactions') or []):
            a_res |= residues_in(str(r2.get('input_faces') or r2.get('faces') or ''))
        env_res = set()
        if env:
            for e in (env.get('residues') or []):
                env_res.add('%s%s' % (e.get('res'), e.get('rn')))
        resolvable = a_res | env_res

        if self.wants('C10') and resolvable:
            self.ran('C10')
            prose = ' '.join(str(lo.get(x) or '') for x in
                             ('multi_chain_note', 'terminus_note', 'symmetry_note',
                              'conserved_caveat', 'analogue_contact_warning',
                              'covalency_mismatch', 'unlabellable_reason', 'site_note'))
            prose += ' ' + ' '.join(str(mi.get(x) or '') for x in ('clash_note',))
            named = {r2 for r2 in residues_in(prose) if r2[:3] in AA3 or r2[:3].isupper()}
            bad = sorted(r2 for r2 in named if r2 not in resolvable)
            if bad:
                self.hit('C10', k, pid, 'builder prose names residue(s) absent from A\'s table and '
                                        'envelope: %s' % ', '.join(bad[:6]))

        if self.wants('C10b') and resolvable:
            self.ran('C10b')
            prose = ' '.join(str(deep_get(rec, p, default='') or '') for p in
                             ('author_reason', 'evidence_quote', 'paper.author_reason',
                              'paper.evidence_quote', 'LABEL_ONLY.author_reason',
                              'LABEL_ONLY.evidence_quote', 'reason_sentence'))
            named = {r2 for r2 in residues_in(prose) if r2[:3] in AA3}
            # Only prose a labeller can actually read matters. Where the stream WITHHOLDS the
            # author sentence to a sidecar, an unresolvable residue inside it is unreachable and
            # reporting it is noise -- the cost of withholding is C24c's, not rule 1's.
            if block:
                onpage = {r2 for r2 in named
                          if re.search(r'\b%s\s?%s\b' % (r2[:3], r2[3:]), block, re.I)}
            else:
                onpage = named
            bad = sorted(r2 for r2 in onpage if r2 not in resolvable)
            if bad:
                self.hit('C10b', k, pid, 'author prose ON THE PAGE names residue(s) the A side '
                                         'cannot express: %s' % ', '.join(bad[:6]))

        if self.wants('C11') and env_res and atoms:
            self.ran('C11')
            cut = float((env or {}).get('cut_A') or 8.0)
            tbl = set()
            for a in atoms:
                for f, d in ((a.get('faces'), a.get('distance_A')),
                             (a.get('polar_partner'), a.get('polar_distance_A'))):
                    if f and isinstance(d, (int, float)) and d <= cut:
                        m = re.match(r'([A-Z]{3})(\d+)', str(f))
                        if m:
                            tbl.add(m.group(1) + m.group(2))
            bad = sorted(tbl - env_res)
            if bad:
                self.hit('C11', k, pid, 'residue(s) in A\'s atom table within the %.1f A cut are '
                                        'absent from the envelope -- the envelope may belong to a '
                                        'different ligand: %s' % (cut, ', '.join(bad[:6])))

        # ---- C12 / C12b rendered B-side leak ---------------------------
        if (self.wants('C12') or self.wants('C12b')) and block:
            self.ran('C12')
            sec = sections(block)
            allowed, _ = a_side_values(rec)
            allowed |= floats_in(rec.get('tanimoto'))
            bvals = b_side_values(rec)
            # A duration is not a geometry. The direction block legitimately prints "2.7 years
            # BEFORE", and flagging it teaches people to ignore this check.
            txt = _NOT_A_DISTANCE.sub(' ', sec['model_input'] + sec['direction'])
            seen = {'%.2f' % float(x) for x in _FLOAT.findall(txt)}
            leak = sorted(x for x in seen - allowed if x in bvals)
            unexplained = sorted(x for x in seen - allowed if x not in bvals)
            if leak:
                self.hit('C12', k, pid, 'number(s) in the A-side text match an analogue-only '
                                        'measured value: %s' % ', '.join(leak[:6]))
            if self.wants('C12b'):
                self.ran('C12b')
                if unexplained:
                    self.hit('C12b', k, pid, 'number(s) in the A-side text trace to no A-side '
                                             'field: %s' % ', '.join(unexplained[:6]),
                             severity='WARN')

        # ---- C13 analogue fields inside MODEL_INPUT --------------------
        if self.wants('C13'):
            self.ran('C13')
            bad = sorted(kk for kk in mi
                         if re.search(r'analog|answer|label_only|outcome|potenc|ic50',
                                      str(kk), re.I))
            if bad:
                self.hit('C13', k, pid, 'MODEL_INPUT carries analogue/outcome key(s): %s'
                         % ', '.join(bad))

        # ---- direction --------------------------------------------------
        d = deep_get(rec, 'direction', 'DIRECTION', default={}) or {}
        if self.wants('C14') and d:
            self.ran('C14')
            why = []
            di, da = iso(d.get('input_deposited')), iso(d.get('analogue_deposited'))
            if d.get('input_is_earlier') is None:
                # The page asserts "deposited BEFORE", so for a deposition-date basis the claim is
                # the date order itself and a missing boolean is not a defect -- a missing or
                # mis-ordered DATE is.
                if str(d.get('basis') or '').startswith('deposition'):
                    if not (di and da):
                        why.append('basis is deposition_date but the two dates are missing or '
                                   'unparseable (%r / %r)'
                                   % (d.get('input_date'), d.get('analogue_date')))
                    elif di > da:
                        why.append('basis is deposition_date and the page says the input was '
                                   'deposited BEFORE the analogue, but %s is AFTER %s' % (di, da))
                elif str(d.get('basis') or '') not in ('explicit', 'scheme_order', 'potency'):
                    why.append('neither input_is_earlier/input_first nor a recognised '
                               'direction basis (%r)' % d.get('basis'))
            if di and da:
                if bool(d.get('input_is_earlier')) and not (di < da):
                    why.append('input_is_earlier=True but input %s is NOT before analogue %s'
                               % (di, da))
                if (d.get('input_is_earlier') is False) and di < da:
                    why.append('input_is_earlier=False but input %s IS before analogue %s'
                               % (di, da))
                gap = d.get('days_between')
                if gap is not None and abs(int(gap)) != abs((da - di).days):
                    why.append('days_between=%s but the two dates are %d days apart'
                               % (gap, abs((da - di).days)))
            elif str(d.get('basis') or '').startswith('deposition'):
                # Only a deposition-date direction NEEDS dates. A paper-stated direction has none
                # and is not worse for it -- the brief calls `explicit` the strongest basis there is.
                why.append('basis is deposition_date but the dates are missing or unparseable '
                           '(%r / %r)' % (d.get('input_deposited'), d.get('analogue_deposited')))
            md = str(d.get('mined_direction') or '').upper()
            if md == 'BACKWARD' and not d.get('reoriented'):
                why.append('mined_direction=BACKWARD but reoriented is false')
            if d.get('input_entry') and re.match(r'^[0-9A-Za-z]{4}\s', pid) \
                    and pid.split()[0].upper() != str(d['input_entry']).upper():
                why.append('pair id entry %s != direction.input_entry %s'
                           % (pid.split()[0], d['input_entry']))
            if why:
                self.hit('C14', k, pid, '; '.join(why))

        # The recovered-direction sidecar describes the CRYSTAL pairs only: it is keyed by mined
        # pair id and its whole content is two deposition dates. A literature pair whose basis is
        # the paper's own text has no row there by construction, and demanding one would report
        # 1,619 defects that are a property of this gate rather than of the corpus.
        if self.wants('C15') and d and self.direction is not None \
                and str(d.get('basis') or '').startswith('deposition'):
            self.ran('C15')
            src = self.direction.get(rec.get('_mined_pair') or '') or self.direction.get(pid)
            if src is None:
                self.hit('C15', k, pid, 'no row in crystal_direction.json for this pair, under '
                                        'its id or its mined id %r -- the recovered direction '
                                        'cannot be cross-checked at all'
                         % rec.get('_mined_pair'))
            else:
                why = []
                exp_in = (src['analogue_entry'] if d.get('reoriented') else src['input_entry'])
                exp_an = (src['input_entry'] if d.get('reoriented') else src['analogue_entry'])
                if str(d.get('input_entry', '')).upper() != str(exp_in).upper():
                    why.append('input_entry %s != sidecar %s' % (d.get('input_entry'), exp_in))
                if str(d.get('analogue_entry', '')).upper() != str(exp_an).upper():
                    why.append('analogue_entry %s != sidecar %s'
                               % (d.get('analogue_entry'), exp_an))
                if bool(d.get('reoriented')) != bool(src.get('reorient_required')):
                    why.append('reoriented=%s but sidecar reorient_required=%s'
                               % (d.get('reoriented'), src.get('reorient_required')))
                if str(src.get('direction')) == 'SAME_DAY' and d.get('input_is_earlier'):
                    why.append('sidecar says SAME_DAY but the packet asserts input_is_earlier')
                if why:
                    self.hit('C15', k, pid, '; '.join(why))

        if self.wants('C16') and d.get('reoriented'):
            self.ran('C16')
            old_id = rec.get('_mined_pair')
            old = self.load_v7().get(old_id) if old_id else None
            if not old:
                self.hit('C16', k, pid, 'reoriented but the pre-swap record %r is not in '
                                        'v7_evidence.jsonl (QA.mined_pair / '
                                        'QA.reoriented_from), so the role swap cannot be '
                                        'verified at all' % old_id)
            else:
                why = []
                o_sa = canon(deep_get(old, 'MODEL_INPUT.input_smiles'))
                o_sb = canon(deep_get(old, 'ANSWER.analogue_smiles',
                                      'LABEL_ONLY.analogue_smiles'))
                if ca != o_sb:
                    why.append('new input SMILES != old analogue SMILES')
                if cb != o_sa:
                    why.append('new analogue SMILES != old input SMILES')
                new_soc = {s.get('atom') for s in soc}
                old_soc = {s.get('atom') for s in
                           (deep_get(old, 'LABEL_ONLY.site_of_change', default=[]) or [])}
                tbl = {a.get('atom') for a in atoms} | set(
                    (mi.get('atoms_not_modelled') or []))
                orphan = sorted(new_soc - tbl)
                if orphan:
                    why.append('site atom(s) %s are in no row of the NEW atom table -- the field '
                               'was relabelled, not recomputed' % ', '.join(orphan[:5]))
                old_tbl = {a.get('atom') for a in
                           (deep_get(old, 'MODEL_INPUT.atoms', default=[]) or [])}
                shared = (len(tbl & old_tbl) / float(len(tbl or {1}))) if tbl else 0.0
                if new_soc and new_soc == old_soc and shared < 0.8:
                    why.append('site_of_change is byte-identical to the pre-swap orientation '
                               '(%s) while the two atom-name namespaces share only %.0f%% of '
                               'their names, so the field looks relabelled rather than recomputed'
                               % (', '.join(sorted(new_soc)[:5]), 100 * shared))
                if why:
                    self.hit('C16', k, pid, '; '.join(why))

        if self.wants('C17') and d:
            self.ran('C17')
            g = d.get('days_between')
            if g is not None and abs(int(g)) <= 1 and d.get('source') and \
                    'deposition' in str(d.get('source')).lower():
                self.hit('C17', k, pid, 'the two entries are %d day(s) apart; co-deposition order '
                                        'does not establish which compound was made first, yet '
                                        'the packet presents the direction as evidence'
                         % abs(int(g)), severity='WARN')

        # ---- one dataset: run these on every packet ----------------------
        self.paper_pair(C, rec, pid, block)
        if self.wants('C24a') or self.wants('C24b'):
            self.contract_conformance(C, rec, pid, block)

    # ---------------------------------------------------------------- brief vs packet
    #
    # REVIEWER.md is the contract. It documents, as present in the packet, fields that the
    # current shared renderer deliberately removes -- and five of its rules are written against
    # those fields. "the brief cited fields the lean render had already cut" is item five on
    # check_packet_fresh's list of seven; this is that failure one level up, between the brief and
    # the renderer rather than between the source and the file.
    CAVEAT_CONTRACT = (
        # evidence key -> (what the page must say, which rule needs it)
        ('covalency_mismatch', 'COVALENCY MISMATCH',
         'rule 3: "the bond\'s ABSENCE on one side may be the single most important thing to say"'),
        ('unlabellable', 'FLAGGED UNLABELLABLE',
         'the brief\'s policy for 9.0% of pairs: write the most defensible sentence and no more'),
        ('symmetry_note', 'SYMMETRY',
         'rule 11 / the legend: a row saying one of them moved may be a relabelling'),
        ('multi_chain_note', 'MULTI-CHAIN POCKET',
         'rule 1: a minority chain may be a second lattice copy'),
        ('terminus_note', 'CHAIN TERMINUS',
         'rule 1c / the envelope trust flags: `~` residues may not be an intent_target'),
        ('stereo_note', 'STEREO',
         'the legend: rows conserved across an inverted centre are the same ATOM, not the same '
         'geometry'),
    )

    def contract_conformance(self, C, rec, pid, block):
        if not block:
            return
        lo = rec.get('LABEL_ONLY') or {}
        if self.wants('C24a'):
            self.ran('C24a')
            cons = lo.get('conserved_interactions') or []
            if cons and 'conserved_interactions' not in block:
                self._c24a[C.root] = self._c24a.get(C.root, 0) + 1

        if self.wants('C24b'):
            self.ran('C24b')
            gone = []
            # When the page carries no analogue table at all, the caveats whose whole subject is
            # that table have nothing left to warn about. The A-side ones still do.
            b_table_on_page = ('analogue_contacts' in block or re.search(r'\ba:[A-Z]', block))
            if lo.get('analogue_contacts_complete') is False and b_table_on_page \
                    and 'INCOMPLETE TABLE' not in block:
                gone.append('INCOMPLETE TABLE (the legend: "absence is NOT evidence")')
            if lo.get('numbering_consistent') is False and b_table_on_page \
                    and 'NO SHARED RESIDUE' not in block:
                gone.append('NO SHARED RESIDUE NUMBERING (the legend: a residue number need not '
                            'mean the same residue on both sides)')
            for key, marker, rule in self.CAVEAT_CONTRACT:
                v = lo.get(key)
                if v in (None, '', False, [], {}):
                    continue
                if marker not in block:
                    gone.append('%s (%s)' % (marker, rule))
            if gone:
                self.hit('C24b', C.kind, pid,
                         'pair-level caveat(s) in the evidence reach no part of the page: %s'
                         % '; '.join(gone[:4]))

    # ================================================================ THE COMBINED POOL
    #
    # Everything below treats the 4,320 pairs as ONE dataset. Nothing here branches on source
    # except to MEASURE whether the two halves are distinguishable -- which is the point: the
    # single pool is only real if a labeller cannot tell which half a packet came from.

    RATIONALE_LANG = re.compile(
        r'designed to|in order to|intended to|aim(?:ed|s)? (?:at|to)|was aimed|rationale'
        r"|we (?:sought|reasoned|hypothesi[sz]ed)|it was hypothesi[sz]ed|attributed to"
        r'|to improve|to increase|to enhance|to boost|to optimi[sz]e|with the goal'
        r'|in an (?:attempt|effort) to|motivated by|the hope (?:was|that)', re.I)
    POTENCY_LANG = re.compile(
        r'\bIC50\b|\bEC50\b|\bKi\b|\bKd\b|\bpIC50\b|\bGI50\b'
        r'|\d\s*-?\s*fold|\bfold[- ](?:more|less|increase|decrease|improvement|loss|drop)'
        r'|more potent|less potent|lost activity|held potency|\bpotenc|selectivity index'
        r'|\d+(?:\.\d+)?\s*(?:nM|uM|µM|pM|mM)\b', re.I)
    B_SIDE_PHRASE = re.compile(
        r"analogue_contacts|conserved_interactions|analogue.{0,3}s crystal|in both crystals"
        r"|\bconserved\b|\ba:[A-Z]|analogue crystal|both face|input -> analog", re.I)

    def pool_checks(self, corpora):
        packs = []
        for C in corpora:
            for raw in C.packets:
                pid = C.pid(raw)
                packs.append({'C': C, 'raw': raw, 'pid': pid,
                              'src': str(raw.get('source') or C.kind),
                              'block': C.blocks.get(pid),
                              'held': C.heldout.get(pid) or {}})
        if not packs:
            return
        rendered = [x for x in packs if x['block']]
        frame = self._constant_frame(rendered)
        if self.wants('J02'):
            self.ran('J02', len(packs))
            for C in {x['C'].root: x['C'] for x in packs}.values():
                mj = getattr(C, 'misjoined', {})
                if mj:
                    ex = list(mj.items())[:3]
                    self.hit('J02', 'pool', '<%d of %d packets>' % (len(mj), len(packs)),
                             'the join resolved to a DIFFERENT molecule for %d pair(s) -- the '
                             'joined evidence packet is not this pair. Examples: %s. Evidence '
                             'discarded for those pairs so nothing downstream reads it; re-key '
                             'the join on source_key'
                             % (len(mj), '; '.join('%s (packet %s) got evidence for %s'
                                                   % (g, v[0], v[1]) for g, v in ex)))
        if self.wants('J01'):
            self.ran('J01', len(packs))
            no_ev = [x['pid'] for x in packs if not x['raw'].get('_evidence')]
            lit = [x for x in packs if str(x['src']).startswith('lit')]
            no_prose = [x['pid'] for x in lit if not x['held']]
            if no_ev:
                self.hit('J01', 'pool', '<%d of %d packets>' % (len(no_ev), len(packs)),
                         'no evidence packet is reachable for %d pair(s) (e.g. %s), so C09, B01 '
                         'and B02 have nothing to compare the page against and pass them in '
                         'silence' % (len(no_ev), ', '.join(no_ev[:5])))
            second = [r for C in {x['C'].root: x['C'] for x in packs}.values()
                      for r in getattr(C, 'join_report', [])
                      if str(r[0]).startswith('(second pass')]
            if second:
                self.hit('J01', 'pool', '<join file>',
                         '%d pair(s) only resolved on a source_key FALLBACK this gate added: the '
                         'join names a builder serial that the re-numbered manifest no longer '
                         'has. FROZEN says the join key must never be a serial, and the crystal '
                         'half of heldout_join.json uses `builder_pair_id` anyway -- re-key it on '
                         'source_key, or the next consumer reads 255 pairs as missing'
                         % second[0][2], severity='WARN')
            if no_prose:
                self.hit('J01', 'pool', '<%d literature packets>' % len(no_prose),
                         'no held-out prose is reachable for %d literature pair(s) (e.g. %s), so '
                         'L01, L03 and L05 pass them in silence'
                         % (len(no_prose), ', '.join(no_prose[:5])))
        self.pool_uniformity(rendered)
        self.pool_ids(packs)
        self.pool_batches(packs, corpora)
        self.pool_leaks(packs, frame)
        self.pool_symmetry(rendered)

    @staticmethod
    def _constant_frame(rendered):
        """Lines that appear in ~every packet: the brief's own boilerplate.

        Needed because the shared renderer's AUDIT ONLY warning itself contains "potency", "IC50"
        and "fold-change" (it is telling the labeller NOT to write them), and the no-B-side
        disclosure names both B tables. A naive scan flags 100% of packets on text that is
        identical everywhere and therefore says nothing about any pair. Constant text cannot leak
        a pair's outcome; only per-pair text can.
        """
        if not rendered:
            return set()
        counts = collections.Counter()
        for x in rendered:
            counts.update({l.rstrip() for l in x['block'].split(NL) if l.strip()})
        cut = max(1, int(0.99 * len(rendered)))
        return {l for l, n in counts.items() if n >= cut}

    def pool_uniformity(self, rendered):
        """U01. The same sections in the same order on every packet -- including the headings that
        are empty by provenance, which must still print with their stated absence."""
        if not self.wants('U01') or not rendered:
            return
        shapes = collections.defaultdict(list)
        for x in rendered:
            heads = []
            for l in x['block'].split(NL):
                t = l.rstrip()
                if t.startswith('PAIR '):
                    heads.append('PAIR')
                elif t.startswith('--- ') or t.startswith('AUDIT ONLY'):
                    heads.append(t)
            shapes[tuple(heads)].append((x['pid'], x['src']))
            self.ran('U01')
        if len(shapes) <= 1:
            return
        modal = max(shapes, key=lambda k: len(shapes[k]))
        for heads, members in sorted(shapes.items(), key=lambda kv: -len(kv[1])):
            if heads == modal:
                continue
            missing = [h for h in modal if h not in heads]
            extra = [h for h in heads if h not in modal]
            srcs = collections.Counter(sv for _, sv in members)
            for pid, _sv in members:
                self.hit('U01', 'pool', pid,
                         'section shape differs from the %d-packet majority: missing %s; extra %s '
                         '(this shape covers %d packets, sources %s)'
                         % (len(shapes[modal]), missing or 'nothing', extra or 'nothing',
                            len(members), dict(srcs)))

    def pool_ids(self, packs):
        """U02a global uniqueness; U02b the id must not decode to a source.

        Checked on the RECORDS and, separately, on the ids printed on the rendered PAGES. The two
        can disagree: a stream can mint page serials while its records still carry `pair_id: null`,
        and then an id collision between the two halves of the pool exists only on the pages --
        which is the only place a labeller ever looks.
        """
        if self.wants('U02a'):
            self.ran('U02a', len(packs))
            for pid, n in collections.Counter(x['pid'] for x in packs).items():
                if n > 1:
                    self.hit('U02a', 'pool', pid,
                             'this pair id is used by %d packets in the combined pool' % n)
            blank = [x for x in packs if x['pid'] in ('<no pair id>', None, '')
                     or not x['raw'].get('pair_id')]
            if blank:
                srcs = collections.Counter(x['src'] for x in blank)
                self.hit('U02a', 'pool', '<%d records>' % len(blank),
                         '%d record(s) carry no pair_id (%s): assign_serials has not run over the '
                         'assembled pool, so the serial a labeller echoes back is not yet the one '
                         'the manifest records' % (len(blank), dict(srcs)))
            # the page ids, which are what a labeller actually handles
            pages = collections.defaultdict(set)
            for x in packs:
                pages[x['C'].root].update()
            for C in {x['C'].root: x['C'] for x in packs}.values():
                pages[C.root] = set(C.blocks)
            roots = [r for r, v in pages.items() if v]
            for i, r1 in enumerate(roots):
                for r2 in roots[i + 1:]:
                    both = pages[r1] & pages[r2]
                    if both:
                        self.hit('U02a', 'pool', '<%d page ids>' % len(both),
                                 '%d serial(s) are printed on pages in BOTH %s and %s (e.g. %s). '
                                 'The two halves are minting the same P##### namespace '
                                 'independently, so one serial names two different pairs'
                                 % (len(both), os.path.basename(r1.rstrip('/')),
                                    os.path.basename(r2.rstrip('/')),
                                    ', '.join(sorted(both)[:5])))
            known = {x['pid'] for x in packs} | {x['raw'].get('pair_id') for x in packs}
            orphan = sorted(set().union(*pages.values()) - known) if pages else []
            if orphan:
                self.hit('U02a', 'pool', '<%d page ids>' % len(orphan),
                         '%d id(s) printed on a page match no record in the pool (e.g. %s), so a '
                         'returned label cannot be joined to its pair'
                         % (len(orphan), ', '.join(orphan[:5])))
        if not self.wants('U02b'):
            return
        self.ran('U02b', len(packs))
        srcs = {x['src'] for x in packs}
        if len(srcs) < 2:
            self.skip('U02b', 'only one source present, so no id can disclose a choice of source')
            return
        serialled = [x for x in packs if x['raw'].get('pair_id')]
        if not serialled:
            self.skip('U02b', 'no record carries a pair_id yet -- U02a owns that, and an id that '
                              'does not exist cannot be tested for what it discloses')
            return
        for x in serialled:
            pid = str(x['raw']['pair_id'])
            if re.search(r'\b(crystal|lit|liter|paper|pdb|sar)\b', pid, re.I) \
                    or re.search(r'\[\d{7,8}\]', pid) \
                    or re.match(r'^[0-9A-Za-z]{4}\s+\S+->\S+', pid):
                self.hit('U02b', 'pool', pid,
                         'the pair id itself names its provenance (a PDB entry, a PMID, or the '
                         'word for its stream), so a labeller reads the source off the one field '
                         'that is on every page')
        cls = collections.defaultdict(collections.Counter)
        for x in serialled:
            cls[re.sub(r'\d+', '#', str(x['raw']['pair_id']))][x['src']] += 1
        if len(cls) > 1:
            for shape, c in sorted(cls.items(), key=lambda kv: -sum(kv[1].values())):
                if len(c) == 1 and sum(c.values()) > 1:
                    self.hit('U02b', 'pool', '<id shape %r>' % shape,
                             'all %d ids of this shape come from one source (%s), so the id shape '
                             'IS the provenance' % (sum(c.values()), list(c)[0]))
        if len({x['src'] for x in serialled}) > 1:
            order = [x['src'] for x in sorted(serialled, key=lambda y: str(y['raw']['pair_id']))]
            runs = [k for k, _ in itertools.groupby(order)]
            if len(runs) <= len({x['src'] for x in serialled}):
                self.hit('U02b', 'pool', '<id ordering>',
                         'sorting the pool by pair id puts each source in one contiguous block '
                         '(%s), so a run of consecutive serials inside a batch discloses the '
                         'source' % ' then '.join(runs))

    def pool_batches(self, packs, corpora):
        """U03. A batch drawn from the shuffled pool must look like the pool."""
        if not self.wants('U03'):
            return
        src_of = {x['pid']: x['src'] for x in packs}
        total = collections.Counter(src_of.values())
        if len(total) < 2:
            self.skip('U03', 'only one source is present, so no batch can be source-segregated')
            return
        n = sum(total.values())
        expect = {k: v / float(n) for k, v in total.items()}
        batches = []
        for C in corpora:
            for b in sorted(glob.glob(os.path.join(getattr(C, 'base', C.root), '**',
                                                       'batch_*.txt'), recursive=True)):
                ids = list(split_batch(open(b).read()))
                if ids:
                    batches.append((os.path.relpath(b, ROOT), ids))
        if not batches:
            self.skip('U03', 'no batch_*.txt anywhere, so batch composition cannot be checked')
            return
        for name, ids in batches:
            self.ran('U03')
            got = collections.Counter(src_of.get(i, '<unknown>') for i in ids)
            share = {k: got[k] / float(len(ids)) for k in total}
            pure = [k for k in total if share[k] in (0.0, 1.0)]
            if pure and len(ids) > 4:
                self.hit('U03', 'pool', name,
                         'source-pure batch: %d pairs, composition %s, against a pool proportion '
                         'of %s' % (len(ids), dict(got),
                                    {k: round(v, 3) for k, v in expect.items()}))
            elif len(ids) > 20 and any(abs(share[k] - expect[k]) > 0.25 for k in total):
                self.hit('U03', 'pool', name,
                         'batch composition %s is far from the pool proportion %s'
                         % ({k: round(share[k], 2) for k in total},
                            {k: round(expect[k], 2) for k in total}), severity='WARN')

    @staticmethod
    def _norm(t):
        return re.sub(r'[^a-z0-9]+', ' ', str(t or '').lower()).strip()

    def pool_leaks(self, packs, frame):
        """L01/L02/L03/L05 (author prose, rationale language) and B01/B02/B03 (B's crystal)."""
        for x in packs:
            pid, held, raw, block = x['pid'], x['held'], x['raw'], x['block']
            rec = adapt(raw, x['C'].envelope.get(pid))
            held_fields = {}
            for k in ('author_reason', 'evidence_quote', 'outcome', 'transformation'):
                held_fields[k] = (self._held(held, k) or deep_get(raw, 'paper.' + k, k)
                                  or deep_get(raw, 'audit_only.' + k))

            if self.wants('L05'):
                self.ran('L05')
                on_record = [k for k in ('author_reason', 'evidence_quote', 'outcome',
                                         'transformation')
                             if deep_get(raw, 'paper.' + k, 'audit_only.' + k, k)]
                gone = [k for k in on_record if not self._held(held, k)]
                if gone:
                    self.hit('L05', 'pool', pid,
                             'field(s) %s are on the record but in no manifest keyed by this id. '
                             'They are the held-out validation set: the requirement is that they '
                             'never reach the page, NOT that they stop existing'
                             % ', '.join(gone))

            if not block:
                continue
            per_pair = [l for l in block.split(NL) if l.strip() and l.rstrip() not in frame]
            body = NL.join(per_pair)
            nbody = self._norm(body)

            if self.wants('L01'):
                self.ran('L01')
                for k in ('author_reason', 'evidence_quote', 'outcome', 'transformation'):
                    v = held_fields[k]
                    if not isinstance(v, str) or not v.strip():
                        continue
                    t = self._norm(v).split()
                    if len(t) >= 8:
                        hit = next((g for g in (' '.join(t[i:i + 8])
                                                for i in range(len(t) - 7)) if g in nbody), None)
                    else:
                        nv = self._norm(v)
                        hit = nv if nv and nv in nbody else None
                    if hit:
                        line = next((l for l in per_pair if hit in self._norm(l)), hit)
                        self.hit('L01', 'pool', pid,
                                 'manifest `%s` reaches the page: %r appears on "%s"'
                                 % (k, hit[:70], line.strip()[:90]))

            if self.wants('L02'):
                self.ran('L02')
                for l in per_pair:
                    for lab, pat in (('rationale', self.RATIONALE_LANG),
                                     ('potency/outcome', self.POTENCY_LANG)):
                        m = pat.search(l)
                        if m:
                            self.hit('L02', 'pool', pid,
                                     '%s language on a PER-PAIR line (not boilerplate): %r in '
                                     '"%s"' % (lab, m.group(0), l.strip()[:100]))

            if self.wants('L03'):
                self.ran('L03')
                tr = held_fields['transformation']
                if isinstance(tr, str) and tr.strip():
                    ntr = self._norm(tr)
                    on_page = bool(ntr[:60]) and ntr[:60] in nbody
                    m = self.RATIONALE_LANG.search(tr) or self.POTENCY_LANG.search(tr)
                    if m and on_page:
                        self.hit('L03', 'pool', pid,
                                 '`transformation` is RENDERED and carries rationale/potency '
                                 'language (%r): %r' % (m.group(0), tr[:90]))
                    elif m:
                        self.hit('L03', 'pool', pid,
                                 '`transformation` carries rationale/potency language (%r); it is '
                                 'manifest-only today, so this is a note, but it must never be '
                                 'promoted onto the page as a structural field: %r'
                                 % (m.group(0), tr[:90]), severity='WARN')

            if self.wants('B01'):
                self.ran('B01')
                a_vals, _ = a_side_values(rec)
                a_vals |= floats_in(rec.get('tanimoto'))
                bonly = b_only_numbers(raw, a_vals) | b_only_numbers(rec, a_vals)
                seen = {'%.2f' % float(v)
                        for v in _FLOAT.findall(_NOT_A_DISTANCE.sub(' ', body))}
                leak = sorted(seen & bonly)
                if leak:
                    line = next((l for l in per_pair
                                 if any(z in l or z.rstrip('0').rstrip('.') in l for z in leak)),
                                '')
                    self.hit('B01', 'pool', pid,
                             'number(s) %s on the page are measured on compound B and are not '
                             'values of A: "%s"' % (', '.join(leak[:5]), line.strip()[:100]))

            if self.wants('B02'):
                self.ran('B02')
                a_res, env_res = self._a_side_residues(rec)
                if a_res or env_res:
                    named = {r2 for r2 in residues_in(body) if r2[:3] in AA3}
                    bad = sorted(named - a_res - env_res)
                    if bad:
                        bonly = b_only_residues(raw) | b_only_residues(rec)
                        also = sorted(set(bad) & bonly)
                        self.hit('B02', 'pool', pid,
                                 'residue(s) %s are named on the page and resolve to neither A\'s '
                                 'atom table nor A\'s envelope%s'
                                 % (', '.join(bad[:6]),
                                    (' -- and %s appear in B\'s contact table'
                                     % ', '.join(also[:4])) if also else ''))

            if self.wants('B03'):
                self.ran('B03')
                for l in per_pair:
                    m = self.B_SIDE_PHRASE.search(l)
                    if m:
                        self.hit('B03', 'pool', pid,
                                 'B-side table name or phrasing on a PER-PAIR line: %r in "%s"'
                                 % (m.group(0), l.strip()[:100]))

    def _a_side_residues(self, rec):
        mi, lo = rec.get('MODEL_INPUT') or {}, rec.get('LABEL_ONLY') or {}
        a_res = set()
        for a in (mi.get('atoms') or []):
            for f in (a.get('faces'), a.get('polar_partner')):
                if f:
                    a_res |= residues_in(str(f))
        for r2 in (lo.get('conserved_interactions') or []):
            a_res |= residues_in(str(r2.get('input_faces') or r2.get('faces') or ''))
        env_res = set()
        for e in ((rec.get('envelope') or {}).get('residues') or []):
            env_res.add('%s%s' % (e.get('res'), e.get('rn')))
        return a_res, env_res

    def pool_symmetry(self, rendered):
        """L04. Strip the ids and ask whether the two sources still read differently.

        Measured on LABELS -- the headings and `field:` prefixes a page uses -- not on a pair's
        own caveat flags, which legitimately vary pair by pair inside one source. A label on
        almost every packet of one source and almost none of the other IS the tell.
        """
        if not self.wants('L04') or not rendered:
            return
        self.ran('L04', len(rendered))
        by_src = collections.defaultdict(list)
        for x in rendered:
            labs = set()
            for l in x['block'].split(NL):
                t = l.strip()
                if not t:
                    continue
                if t.startswith('--- ') or t.startswith('AUDIT ONLY'):
                    labs.add(t.split('(')[0].rstrip())
                m = re.match(r'^([a-z_]{3,30}):', t)
                if m:
                    labs.add(m.group(1) + ':')
                m = re.match(r'^(?:\*\*\*|!!)\s*([A-Z][A-Z \-]{3,40})', t)
                if m:
                    labs.add('FLAG ' + m.group(1).strip())
            by_src[x['src']].append(labs)
        if len(by_src) < 2:
            self.skip('L04', 'only one source is present among the rendered packets')
            return
        srcs = sorted(by_src)
        univ = set()
        for v in by_src.values():
            for L in v:
                univ |= L
        n_tot = sum(len(v) for v in by_src.values())
        # The question is not "is this label balanced" but "does SEEING it tell the labeller where
        # the packet came from". That is a POSTERIOR, and it is one-sided: a flag on 41% of one
        # source and 0% of the other is a certain tell whenever it fires, while a 0.95/0.05
        # frequency rule waves it through. SYMMETRY sat at 844/0 under the frequency rule.
        for lab in sorted(univ):
            cnt = {sv: sum(1 for L in by_src[sv] if lab in L) for sv in srcs}
            support = sum(cnt.values())
            if support < max(5, 0.01 * n_tot):
                continue                      # too rare to be a usable oracle
            top = max(cnt, key=lambda k: cnt[k])
            post = cnt[top] / float(support)
            if post >= 0.98:
                self.hit('L04', 'pool', '<label %s>' % lab[:60],
                         'a labeller who sees this label knows the source: it fires on %d packets '
                         'and %.0f%% of them are %s (%s). Its ABSENCE says nothing, which is why a '
                         'balanced-frequency test misses it -- but its presence is a provenance '
                         'oracle on %.1f%% of the pool'
                         % (support, 100 * post, top, cnt, 100.0 * support / n_tot))

    # ---------------------------------------------------------------- toolchain probes
    def toolchain(self, corpora):
        """Attack the builders' own shared gate with a packet it should refuse, and with one it
        should accept. Both directions matter: a gate with a hole stops enforcing rule 1b, and a
        gate that refuses legitimate text stops the corpus being buildable at all."""
        if not any(self.wants(c) for c in ('T01', 'T02', 'T03', 'T04')):
            return
        schema = os.path.join(HERE, 'intent_packet_schema.py')
        if not os.path.exists(schema):
            for c in ('T01', 'T02', 'T03'):
                self.skip(c, 'no scripts/extraction/intent_packet_schema.py to probe')
            return
        ev = env = probe_rec = None
        for C in corpora:
            for r in C.packets:
                e = r.get('_evidence') or (r if 'MODEL_INPUT' in r else None)
                en = C.envelope.get(C.pid(r)) or r.get('envelope')
                if e and en and 'MODEL_INPUT' not in r:
                    ev, env, probe_rec = e, en, r
                    break
            if probe_rec:
                break
        if probe_rec is None:
            for c in ('T01', 'T02'):
                self.skip(c, 'no full evidence packet + envelope available to build a probe from')
        try:
            sys.path.insert(0, V6)
            sys.path.insert(0, HERE)
            os.environ.setdefault('COVF_ENVELOPE', '')
            import intent_packet_schema as S
        except Exception as ex:                                 # noqa: BLE001
            for c in ('T01', 'T02', 'T03'):
                self.skip(c, 'cannot import intent_packet_schema: %r' % ex)
            return

        if self.wants('T04'):
            self.ran('T04')
            dup = []
            for mod in ('build_intent_crystal_packets', 'build_intent_sarlit_packets'):
                f = os.path.join(HERE, mod + '.py')
                if not os.path.exists(f):
                    continue
                src = open(f).read()
                shares = 'import intent_packet_schema' in src
                own = sorted({n for n in ('to_record', 'render_record', 'assert_no_b_side',
                                          'allowed_decimals', 'write_batches')
                              if re.search(r'^def %s\(' % n, src, re.M)})
                if own and not shares:
                    dup.append('%s defines its own %s and does NOT import '
                               'intent_packet_schema' % (mod, '/'.join(own)))
                elif own:
                    dup.append('%s imports the shared schema but still defines its own %s'
                               % (mod, '/'.join(own)))
            heads = {}
            for mod in ('intent_packet_schema', 'build_intent_crystal_packets',
                        'build_intent_sarlit_packets'):
                f = os.path.join(HERE, mod + '.py')
                if os.path.exists(f):
                    src = open(f).read()
                    heads[mod] = set(re.findall(r"'(--- [^']{0,160})'", src)) | \
                        set(re.findall(r'"(--- [^"]{0,160})"', src))
            a = heads.get('intent_packet_schema', set()) | \
                heads.get('build_intent_crystal_packets', set())
            b = heads.get('build_intent_sarlit_packets', set())
            if a and b:
                only = sorted((a ^ b))
                if only:
                    dup.append('the two renderers emit different section headings, so a labeller '
                               'can tell which stream a packet came from off one line: %s'
                               % '; '.join(repr(x[:60]) for x in only[:4]))
            if dup:
                self.hit('T04', 'toolchain', 'two renderers',
                         'the 4,320-pair pool is rendered by more than one implementation: %s'
                         % '; '.join(dup))

        if self.wants('T03'):
            self.ran('T03')
            forb = set(getattr(S, '_FORBIDDEN', ()))
            documented = {'COVALENCY MISMATCH', 'NO ATOM-LEVEL JOIN', 'INCOMPLETE TABLE',
                          'NO SHARED RESIDUE NUMBERING', 'CHAINS RELABELLED',
                          'HETERO PARTNER', 'FLAGGED UNLABELLABLE', 'conserved_interactions',
                          'analogue_contacts'}
            clash = sorted(forb & documented)
            if clash:
                self.hit('T03', 'toolchain', 'intent_packet_schema.py',
                         'the renderer forbids %d string(s) on the page that REVIEWER.md documents '
                         'as part of the packet and writes rules against: %s. Either the brief is '
                         'wrong about what a labeller can see, or the renderer removes evidence '
                         'the rules need.' % (len(clash), ', '.join(clash)))

        if probe_rec is None:
            for c in ('T01', 'T02'):
                self.skip(c, 'no shipped pool record with its evidence attached to probe from')
            return

        def try_page(paper, outcome):
            """Render a REAL shipped record with its paper/outcome blocks replaced.

            Built by copying a record the builders themselves emitted rather than by calling
            to_record: that constructor's signature has changed three times in the last hour
            (pair_id -> source_key, + mined_key), and a probe that dies on a TypeError is a probe
            that silently exonerates whatever it was meant to attack.
            """
            r = dict(probe_rec)
            r['paper'] = paper or {'pmid': None, 'transformation': None, 'author_reason': None,
                                   'evidence_quote': None, 'reason_type': None}
            r['audit_only'] = {'outcome': outcome}
            try:
                t = S.render_record(r)
                S.assert_no_b_side(t, r)
                return None
            except Exception as ex:                             # noqa: BLE001
                return '%s: %s' % (type(ex).__name__, str(ex)[:180])

        # A CONTROL FIRST. Without it both probes below are silently vacuous: a record the
        # renderer rejects for an unrelated reason (a new to_record assertion, a renamed field)
        # makes the fabricated-distance probe "fail to pass" and the legitimate-text probe "fail
        # for a non-decimal reason", and the gate then reports no finding on either. This run
        # already hit exactly that -- T01 and T02 reported clean while both holes were open.
        control = try_page(None, None)
        if control is not None:
            for c in ('T01', 'T02'):
                self.skip(c, 'the control probe (no paper, no outcome) does not render, so '
                             'neither attack probe means anything: %s' % control)
            return

        if self.wants('T01'):
            # Fabricated B-side distances that the gate's own whitelist and its %.1f rounding let
            # through. Each is a number a labeller can copy straight into a reasoning.
            a_dists = sorted({a.get('distance_A') for a in deep_get(ev, 'MODEL_INPUT.atoms',
                                                                    default=[])
                              if isinstance(a.get('distance_A'), float)})
            probes = [('2.2', 'a hardcoded entry in allowed_decimals'),
                      ('1.90', 'a hardcoded entry in allowed_decimals')]
            if a_dists:
                probes.append(('%.1f' % a_dists[0],
                               'the %%.1f rounding of A\'s own %.2f, which allowed_decimals adds '
                               'as a permitted token' % a_dists[0]))
            for tok, why in probes:
                self.ran('T01')
                err = try_page({'pmid': '0', 'transformation': None, 'reason_type': 'stated',
                                'author_reason': 'the analogue measures %s A in its own crystal'
                                                 % tok, 'evidence_quote': None}, None)
                if err is None:
                    self.hit('T01', 'toolchain', 'intent_packet_schema.assert_no_b_side',
                             'a fabricated B-crystal distance of %s A passes the gate: %s. Rule 1b '
                             'is the most-broken rule in the corpus and this is the only '
                             'mechanical defence against it.' % (tok, why))

        if self.wants('T02'):
            for name, paper, outcome in (
                    ('an audit-only outcome carrying an IC50', None,
                     'IC50 improved from 1.2 uM to 0.08 uM (15-fold)'),
                    ('author prose quoting any distance',
                     {'pmid': '0', 'transformation': None, 'reason_type': 'stated',
                      'author_reason': 'to pick up the 2.95 A hinge hydrogen bond',
                      'evidence_quote': 'a 2.95 A contact'}, None)):
                self.ran('T02')
                err = try_page(paper, outcome)
                if err:
                    self.hit('T02', 'toolchain', 'intent_packet_schema.assert_no_b_side',
                             '%s is REFUSED by the page gate -- %s. The paper and audit blocks are '
                             'rule-6 material, not geometry, and write_batches raises inside an '
                             'open batch file, so the literature stream cannot build and leaves a '
                             'truncated batch behind.' % (name, err))

    def _fmt(self, c):
        return ' '.join('%s%+d' % (e, v) if v < 0 else '%s%d' % (e, v)
                        for e, v in sorted(c.items()) if v) or ''

    def _mcs_a_only(self, sa, sb):
        if (sa, sb) in self._mcs_cache:
            return self._mcs_cache[(sa, sb)]
        v = self._mcs_a_only_uncached(sa, sb)
        self._mcs_cache[(sa, sb)] = v
        return v

    def _mcs_a_only_uncached(self, sa, sb):
        """heavy(A) - |MCS|: an UPPER bound on how many of A's atoms can be absent from B.

        bondCompare is CompareOrderExact and ringMatchesRingOnly is on, both deliberately strict:
        a laxer comparison finds a LARGER common substructure and therefore a TIGHTER bound, and a
        bound that is too tight is a false accusation. CompareAny was tried first and produced two
        of them on the 100-pair pilot (9QNX, 7Y7B), where it matched a single bond to a double one
        and declared an atom conserved that the packet had correctly called CHANGED.
        """
        ma, mb = Chem.MolFromSmiles(sa or ''), Chem.MolFromSmiles(sb or '')
        if ma is None or mb is None:
            return None
        try:
            res = rdFMCS.FindMCS([ma, mb], timeout=MCS_TIMEOUT_S, ringMatchesRingOnly=True,
                                 completeRingsOnly=False,
                                 atomCompare=rdFMCS.AtomCompare.CompareElements,
                                 bondCompare=rdFMCS.BondCompare.CompareOrderExact)
            if res.canceled or not res.smartsString:
                return None
            patt = Chem.MolFromSmarts(res.smartsString)
            m = ma.GetSubstructMatch(patt) if patt is not None else ()
            if not m:
                return None
            return ma.GetNumHeavyAtoms() - len(set(m))
        except Exception:                                       # noqa: BLE001
            return None

    # ---------------------------------------------------------------- sarlit
    HELD_PATHS = (('paper.author_reason', 'author_reason'),
                  ('paper.evidence_quote', 'evidence_quote'),
                  ('audit_only.outcome', 'outcome'),
                  ('paper.reason_type', 'reason_type'),
                  ('paper.transformation', 'transformation'))

    def heldout_leak(self, C, pid, block):
        """C18b. Independent of the builder's own assert_no_heldout: tokenise the withheld text
        and look for any run of 5+ consecutive content tokens on the page. A truncated or
        re-wrapped clause therefore still fails, and a single shared word does not."""
        h = C.heldout.get(pid)
        if not h or not block:
            return
        page = re.sub(r'[^a-z0-9.]+', ' ', block.lower())
        ptok = page.split()
        pset = set(zip(*[ptok[i:] for i in range(5)])) if len(ptok) >= 5 else set()
        for path, label in self.HELD_PATHS:
            v = self._deep_value(h, path) or self._deep_value(h, path.split('.')[-1])
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                v = '%g' % v
            if not isinstance(v, str) or not v.strip():
                continue
            t = re.sub(r'[^a-z0-9.]+', ' ', v.lower()).split()
            if len(t) < 5:
                if v.strip().lower() in page:
                    self.hit('C18b', C.kind, pid,
                             'withheld %s reaches the page verbatim: %r' % (label, v[:70]))
                continue
            runs = [g for g in zip(*[t[i:] for i in range(5)]) if g in pset]
            if runs:
                self.hit('C18b', C.kind, pid,
                         'withheld %s reaches the page: a %d-token run of it appears there '
                         '(%s ...)' % (label, 5, ' '.join(runs[0])))

    def paper_pair(self, C, rec, pid, block):
        if self.wants('C18b'):
            self.ran('C18b')
            self.heldout_leak(C, pid, block)
        out_keys = sorted(self._outcome_keys(rec))
        if self.wants('C18'):
            self.ran('C18')
            if not out_keys:
                pass
            elif not block:
                self.hit('C18', 'sarlit', pid, 'outcome field(s) %s present but no rendered block '
                                               'to check the heading against'
                         % ', '.join(out_keys[:4]))
            else:
                sec = sections(block)
                marker = re.search(r'AUDIT[\s-]*ONLY|NEVER (?:APPEAR|GOES|GO) IN|'
                                   r'DO NOT (?:PUT|WRITE|USE).{0,40}reasoning', block, re.I)
                vals = set()
                for kk in out_keys:
                    v = self._deep_value(rec, kk)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        vals.add('%g' % float(v))
                    elif isinstance(v, str) and v.strip():
                        vals.add(v.strip()[:40])
                where = [v for v in vals if v and v in sec['model_input']]
                if where:
                    self.hit('C18', 'sarlit', pid, 'outcome value(s) %s appear inside the '
                                                   'MODEL_INPUT section' % ', '.join(where[:4]))
                elif not marker:
                    self.hit('C18', 'sarlit', pid, 'outcome field(s) %s are rendered with no '
                                                   'audit-only heading above them'
                             % ', '.join(out_keys[:4]))
                else:
                    before = block[:marker.start()]
                    early = [v for v in vals if v and v in before]
                    if early:
                        self.hit('C18', 'sarlit', pid, 'outcome value(s) %s appear BEFORE the '
                                                       'audit-only heading'
                                 % ', '.join(early[:4]))
    def _outcome_keys(self, rec, prefix=''):
        out = set()
        pat = re.compile(r'outcome|potenc|pic50|ic50|\bki\b|\bkd\b|fold|activity|delta_p',
                         re.I)
        if isinstance(rec, dict):
            for kk, v in rec.items():
                p = (prefix + '.' + kk) if prefix else kk
                if pat.search(str(kk)) and not isinstance(v, (dict, list)) \
                        and v not in (None, '', False):
                    out.add(p)
                elif isinstance(v, dict):
                    out |= self._outcome_keys(v, p)
        return out

    def _deep_value(self, rec, path):
        cur = rec
        for kk in path.split('.'):
            cur = cur.get(kk) if isinstance(cur, dict) else None
        return cur

    # ---------------------------------------------------------------- corpus level
    def corpus_level(self, C, pids):
        k = C.kind
        if self.wants('C22'):
            self.ran('C22', len(pids))
            # Scoped to one OUTPUT RUN. Two pilot directories holding the same pairs is a
            # re-run, not a duplicated corpus, and calling it a FAIL is how a gate gets ignored.
            runs = collections.defaultdict(list)
            for r in C.packets:
                runs[os.path.dirname(r.get('_file') or '')].append(C.pid(r))
            for run, ids in runs.items():
                for p, n in collections.Counter(ids).items():
                    if n > 1:
                        self.hit('C22', k, p, 'pair id appears %d times inside one output run (%s)'
                                 % (n, run or '.'))
            if len(runs) > 1:
                sets = {run: set(ids) for run, ids in runs.items()}
                names = sorted(sets)
                for i, x in enumerate(names):
                    for y in names[i + 1:]:
                        ov = sets[x] & sets[y]
                        if ov:
                            self.hit('C22', k, '<%s + %s>' % (x or '.', y or '.'),
                                     '%d pair id(s) are in both output runs; only one of them can '
                                     'be the corpus that ships, and a labeller given both would '
                                     'label the same pair twice' % len(ov), severity='WARN')
        if self.wants('C19'):
            self.reason_type_visible(C)
        if self.wants('C24a') and self._c24a.get(C.root):
            self.hit('C24a', C.kind, '<corpus %s>' % os.path.basename(C.root.rstrip('/')),
                     'on %d pair(s) the conserved rows exist in the evidence and are not on the '
                     'page, so a labeller cannot supply the `fate: retained` citation REVIEWER.md '
                     'makes mandatory for a non-pocket aim and says the checker joins to a '
                     'conserved row. The B-side strip is now confirmed policy, so the artifact to '
                     'change is REVIEWER.md -- rule 5, the `fate` values and the LABEL_ONLY field '
                     'table -- BEFORE labelling, not after' % self._c24a[C.root])
        if self.wants('C24c'):
            self.brief_answerability(C)
        if self.wants('C15') and not self.rows.get('C15', {}).get('checked'):
            self.skip('C15', 'no pair in this corpus claims a deposition-date direction, and the '
                             'recovered-direction sidecar describes nothing else')
        if self.wants('C21'):
            self._ligand_identity(C)
    def reason_type_visible(self, C):
        """C19, once per corpus. Superseding the retired `post_hoc pairs in their own set` check:
        post-hoc pairs now ship in the single pool, so `reason_type` is the only thing that keeps
        an author's hindsight from being recorded as a pre-registered aim -- and REVIEWER.md's
        whole intent_source branch turns on it ("A sentence that explains a RESULT is not a stated
        intent"). It is required on every pair that HAS author prose behind it.
        """
        self.ran('C19', len(C.packets))
        missing, unrendered, have_prose = [], [], 0
        for r in C.packets:
            pid = C.pid(r)
            held = C.heldout.get(pid) or {}
            prose = (self._held(held, 'author_reason') or self._held(held, 'evidence_quote')
                     or deep_get(r, 'paper.author_reason', 'paper.evidence_quote'))
            if not prose:
                continue        # null by provenance: a crystal pair has no author sentence
            have_prose += 1
            rt = deep_get(r, 'reason_type', 'paper.reason_type') or self._held(held, 'reason_type')
            blk = C.blocks.get(pid) or ''
            if not rt:
                missing.append(pid)
            elif blk and 'reason_type' not in blk and str(rt) not in blk:
                unrendered.append(pid)
        if missing:
            self.hit('C19', C.kind, '<corpus %s>' % os.path.basename(C.root.rstrip('/')),
                     '%d of %d pair(s) with author prose behind them carry no reason_type at all '
                     '(e.g. %s)' % (len(missing), have_prose, ', '.join(missing[:4])))
        if unrendered:
            self.hit('C19', C.kind, '<corpus %s>' % os.path.basename(C.root.rstrip('/')),
                     'reason_type is recorded for %d of %d pair(s) with author prose and rendered '
                     'for none of them. NOTE A CONTRACT CONFLICT: rendering it only where author '
                     'prose exists puts the field on every literature packet and on no crystal '
                     'one, which L04 then fails. Both instructions hold only if the heading prints '
                     'on EVERY packet, with an explicit "none -- no author rationale behind this '
                     'pair" on the crystal side, exactly as the paper and audit headings already '
                     'do.' % (len(unrendered), have_prose))

    def _held(self, held, name):
        """A held-out field, whether the sidecar nests it under `paper`/`audit_only` or not."""
        for path in ('paper.' + name, 'audit_only.' + name, name):
            v = self._deep_value(held, path)
            if v not in (None, '', [], {}):
                return v
        return None

    def brief_answerability(self, C):
        """C24c. For each field REVIEWER.md requires back, is it answerable from the page?

        Reported once per corpus, not once per pair: it is one decision about the brief, and 2,000
        identical findings would bury the rest of this report.
        """
        self.ran('C24c')
        n = len(C.packets)
        pages = C.blocks
        probes = []
        held_prose = sum(1 for r in C.packets
                         if (self._held(C.heldout.get(C.pid(r)) or {}, 'author_reason')
                             or self._held(C.heldout.get(C.pid(r)) or {}, 'evidence_quote'))
                         and 'author_reason' not in (pages.get(C.pid(r)) or ''))
        if held_prose:
            probes.append('`intent_source: stated` and `evidence_quote` are unreachable on %d of '
                          '%d pairs: the author prose exists but is withheld to the held-out '
                          'manifest, and REVIEWER.md tells the labeller to "put their words '
                          'verbatim in evidence_quote"' % (held_prose, n))
        held_out = sum(1 for r in C.packets
                       if self._held(C.heldout.get(C.pid(r)) or {}, 'outcome'))
        on_page = sum(1 for r in C.packets
                      if deep_get(r, 'audit_only.outcome') and pages.get(C.pid(r))
                      and 'AUDIT ONLY' in pages[C.pid(r)])
        if held_out and not on_page:
            probes.append('`direction_conflict` is unsettable on %d pairs that HAVE a measured '
                          'outcome: rule 6 defines it as "the pocket evidence predicts the '
                          'opposite of what the paper measured", and the labeller never sees what '
                          'was measured' % held_out)
        if self._c24a.get(C.root):
            probes.append('`fate: retained` cannot be joined on %d pairs: the conserved rows '
                          'exist in the evidence and are not on the page, and REVIEWER.md says '
                          'the checker requires the join' % self._c24a[C.root])
        if probes:
            self.hit('C24c', C.kind, '<corpus %s>' % os.path.basename(C.root.rstrip('/')),
                     'REVIEWER.md asks for fields this page cannot answer. ' + ' || '.join(probes))

    def _ligand_identity(self, C):
        """Re-derive which CCD component IS compound A, from the CCD and smiles_a, and disagree."""
        rows = []
        for raw in C.packets:
            code = deep_get(raw, 'ligand_code', 'ligand_input', 'LABEL_ONLY.ligand_code',
                            'input_code')
            if not code:
                # Older layouts carried no ligand_code FIELD but spelled the id
                # `<entry> <input_code>-><analogue_code>`; the input code is the ligand copy the
                # atom table was measured on, so the identity is still checkable from it.
                m = re.match(r'^\S+\s+(\S+?)->(\S+)$', C.pid(raw))
                code = m.group(1) if m else None
            if code:
                rows.append((raw, str(code)))
        if not rows:
            self.skip('C21', 'no ligand code in a field or in the pair id -- the independent '
                             're-derivation has nothing to disagree with')
            return
        ccd = self.load_ccd()
        if not ccd:
            self.skip('C21', 'components.cif.gz not present, so the CCD cannot be re-parsed')
            return
        for r, code in rows:
            pid = C.pid(r)
            self.ran('C21')
            sa = deep_get(r, 'MODEL_INPUT.input_smiles', 'input_smiles', 'smiles_a')
            ref = ccd.get(code)
            tier = deep_get(r, 'match', 'ligand_match', 'provenance.ligand_route',
                            'provenance.ligand_crosscheck', 'LABEL_ONLY.ligand_match',
                            default='?')
            if not ref:
                self.hit('C21', C.kind, pid, 'ligand code %s has no SMILES in the CCD' % code)
                continue
            ca, cr = canon(sa), canon(ref)
            if ca and cr and ca == cr:
                continue
            ska, skr = skeleton(sa), skeleton(ref)
            if ska and skr and ska == skr:
                continue
            fa, fr = heavy_formula(sa), heavy_formula(ref)
            same_formula = (fa is not None and fa == fr)
            # A dative-bond or transition-metal SMILES does not canonicalise to the CCD's plain-
            # bond form (an Ir(III) Cp* complex written `[C]->4(C)` against `C1=C(C)`), so a
            # mismatch here is my comparison failing, not the ligand being wrong. Same formula
            # plus a metal is as far as this check can honestly go.
            metal = bool(re.search(r'->|<-|\[(?:Ir|Ru|Pt|Pd|Rh|Os|Re|Au|Ag|Cu|Fe|Co|Ni|Mn|Mo|'
                                   r'W|Zn|Cd|Hg|Sn|Sb|Bi|Ti|V|Cr|Zr|Nb|Ta|Hf)', str(sa) + str(ref)))
            self.hit('C21', C.kind, pid, severity=('WARN' if (metal and same_formula) else 'FAIL'),
                     reason=
                     'ligand %s does not match smiles_a by canonical SMILES or InChIKey '
                     'skeleton (%s%s; builder tier %r). Formula %s. If this is a real mismatch '
                     'the per-atom contact table is another molecule\'s.'
                     % (code, 'same heavy formula' if same_formula
                        else 'formula differs too',
                        ', and it is an organometallic/dative-bond SMILES, which does not '
                        'canonicalise against the CCD form -- probably my comparison, not the '
                        'ligand' if metal else '', tier,
                        self._fmt(fa or collections.Counter())))

    # ---------------------------------------------------------------- cross corpus
    def cross(self, corpora):
        seen_id, seen_pair = {}, {}
        for C in corpora:
            for raw in C.packets:
                r = adapt(raw, C.envelope.get(C.pid(raw)))
                r['_file'] = raw.get('_file')
                pid = C.pid(raw)
                sa = canon(deep_get(r, 'MODEL_INPUT.input_smiles', 'input_smiles', 'smiles_a'))
                sb = canon(deep_get(r, 'ANSWER.analogue_smiles', 'LABEL_ONLY.analogue_smiles',
                                    'analogue_smiles', 'smiles_b'))
                if self.wants('C22'):
                    if pid in seen_id and seen_id[pid] != C.kind:
                        self.hit('C22', '%s+%s' % (seen_id[pid], C.kind), pid,
                                 'the same pair id is in both corpora')
                    seen_id.setdefault(pid, C.kind)
                if self.wants('C23') and sa and sb:
                    self.ran('C23')
                    kk = (sa, sb)
                    run = '%s:%s' % (C.kind, os.path.dirname(r.get('_file') or ''))
                    if kk in seen_pair:
                        prev_run, prev = seen_pair[kk]
                        self.hit('C23', C.kind, pid,
                                 'the same (input, analogue) SMILES pair is already present as %s'
                                 % prev, severity=('FAIL' if prev_run == run else 'WARN'))
                    else:
                        seen_pair[kk] = (run, '%s/%s' % (C.kind, pid))
        if self.bench is None:
            for cid in ('C25a', 'C25b', 'C25c', 'C25d'):
                self.skip(cid, 'frozen benchmark %s not found' % BENCHMARK)
            return
        for C in corpora:
            for raw in C.packets:
                r = adapt(raw, C.envelope.get(C.pid(raw)))
                pid = C.pid(raw)
                sa = canon(deep_get(r, 'MODEL_INPUT.input_smiles', 'input_smiles', 'smiles_a'))
                sb = canon(deep_get(r, 'ANSWER.analogue_smiles', 'LABEL_ONLY.analogue_smiles',
                                    'analogue_smiles', 'smiles_b'))
                tgt = deep_get(r, 'target', 'uniprot', 'target_id')
                pdbs = set(r.get('_pdbs') or ())
                mined = r.get('_mined_pair')
                if self.wants('C25a'):
                    self.ran('C25a')
                    bp = next((x for x in (pid, mined, raw.get('source_key'),
                                           raw.get('mined_key'), raw.get('builder_pair_id'))
                               if x and x in self.bench['pairs']), None)
                    if bp:
                        self.hit('C25a', C.kind, pid, 'this exact pair (%s) is in the frozen '
                                                      '262-pair validation benchmark' % bp)
                if self.wants('C25b'):
                    self.ran('C25b')
                    hits = [s for s in (sa, sb) if s and s in self.bench['smiles']]
                    if hits:
                        self.hit('C25b', C.kind, pid, 'a molecule of this pair is in the frozen '
                                                      'benchmark (%s)'
                                 % ('input' if hits[0] == sa else 'analogue'))
                if self.wants('C25c'):
                    self.ran('C25c')
                    o = sorted(pdbs & self.bench['pdbs'])
                    if o:
                        self.hit('C25c', C.kind, pid, 'PDB entry %s is in the frozen benchmark'
                                 % ', '.join(o))
                if self.wants('C25d'):
                    self.ran('C25d')
                    if tgt and tgt in self.bench['targets']:
                        self.hit('C25d', C.kind, pid, 'target %s is a held-out benchmark target '
                                                      '(the g2 split was drawn with '
                                                      'target_overlap = 0)' % tgt)

    # ---------------------------------------------------------------- freshness
    def freshness(self, corpora):
        if self.a.no_render_check or not self.wants('C04'):
            self.skip('C04', 'disabled with --no-render-check')
            return
        runs = []
        for C in corpora:
            if not C.packets:
                continue
            for b in glob.glob(os.path.join(getattr(C, 'base', C.root), '**', 'batches'),
                               recursive=True):
                runs.append((C.kind, os.path.dirname(b)))
        if not runs:
            self.skip('C04', 'no batches/ directory found, so nothing was rendered to compare')
            return
        notes = []
        for kind, run in sorted(set(runs)):
            cmd = [sys.executable, os.path.abspath(__file__), '--render-check', run]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            except Exception as ex:                             # noqa: BLE001
                notes.append('%s: could not spawn the re-render (%r)' % (run, ex))
                continue
            lines = [l for l in p.stdout.splitlines() if l.startswith('RENDERCHECK')]
            un = [l for l in lines if l.startswith('RENDERCHECK-UNAVAILABLE')]
            if un:
                notes.append('%s: %s' % (os.path.basename(run), un[0][24:160]))
            unver = [l for l in lines if l.startswith('RENDERCHECK UNVERIFIABLE')]
            if unver:
                notes.append('%s: %d of %d pair(s) cannot be re-rendered at all -- %s'
                             % (os.path.basename(run), len(unver), len(lines) - 1,
                                unver[0].split(' ', 3)[-1][:150]))
            for l in lines:
                if not l.startswith('RENDERCHECK STALE') and not l.startswith('RENDERCHECK FRESH'):
                    continue
                parts = l.split(' ', 3)
                self.ran('C04')
                if parts[1] == 'STALE':
                    self.hit('C04', kind, parts[2] + ' ' + (parts[3].split(' ')[0]
                                                            if len(parts) > 3 else ''),
                             'the rendered block does not reproduce from the packet and the live '
                             'renderer: %s' % (parts[3] if len(parts) > 3 else ''))
        covered = self.rows.get('C04', {}).get('checked', 0)
        total = sum(len(C.packets) for C in corpora)
        if covered < total:
            self.hit('C04', 'pool', '<%d of %d packets>' % (total - covered, total),
                     'freshness could not be established for %d of the %d packets in the pool: '
                     'their rendered page cannot be reproduced from the files the stream ships '
                     '(no serial on the record to join the page by, or no evidence sidecar to '
                     're-render from). This is the guard that has caught seven unrendered fixes, '
                     'and it is blind on %.0f%% of the pool'
                     % (total - covered, total, 100.0 * (total - covered) / max(1, total)))
        if notes:
            for n in notes:
                self.hit('C04', 'corpus', n.split(':')[0],
                         'freshness cannot be established: %s' % n.split(': ', 1)[-1])

# ----------------------------------------------------------------------------- render subprocess
def render_check(root):
    """Re-render every packet with the LIVE renderer and diff against the batch file on disk.

    Runs in its own process because render_v7 resolves the envelope sidecar at import time, so one
    interpreter can only ever check one output run. The caller spawns one per run directory.
    """
    C = Corpus('x', root).load()
    envs = sorted(glob.glob(os.path.join(root, '**', '*envelope*.json'), recursive=True))
    if not C.packets or not C.blocks:
        print('RENDERCHECK-UNAVAILABLE %d packets, %d rendered blocks under %s'
              % (len(C.packets), len(C.blocks), root))
        return 0
    if envs:
        os.environ['COVF_ENVELOPE'] = envs[0]
    sys.path.insert(0, V6)
    sys.path.insert(0, HERE)
    # Which renderer owns this run is decided by the records, not by a fixed order: the two
    # streams have two different render_record implementations (see T04), and re-rendering a
    # literature packet with the crystal renderer would report every pair stale for the wrong
    # reason.
    lit = sum(1 for r in C.packets if str(r.get('source') or '').startswith('lit'))
    order = (('build_intent_sarlit_packets', 'render_record'),
             ('intent_packet_schema', 'render_record'),
             ('build_intent_crystal_packets', 'render_packet')) if lit * 2 > len(C.packets) else \
            (('intent_packet_schema', 'render_record'),
             ('build_intent_crystal_packets', 'render_packet'),
             ('build_intent_sarlit_packets', 'render_record'))
    render, kind, tried = None, None, []
    for mod, attr in order:
        try:
            m = __import__(mod)
            render, kind = getattr(m, attr), attr
            break
        except Exception as ex:                                 # noqa: BLE001
            tried.append('%s.%s (%s: %s)' % (mod, attr, type(ex).__name__, str(ex)[:60]))
    if render is None:
        print('RENDERCHECK-UNAVAILABLE no per-packet renderer under any known name: %s'
              % '; '.join(tried))
        return 0
    n = 0
    for r in C.packets:
        pid = C.pid(r)
        have = C.blocks.get(pid)
        if have is None:
            continue
        pool = ('MODEL_INPUT' not in r)
        if (kind == 'render_record') != pool:        # noqa: SIM102
            # render_record eats a POOL record and render_packet eats an evidence packet; feeding
            # one the other's shape produces a diff that says nothing about staleness.
            continue
        n += 1
        try:
            want = render(r).strip('\n')
        except KeyError as ex:
            # The renderer wants an input this corpus does not ship (e.g. the whole evidence
            # packet, kept in a manifest_evidence.jsonl that this stream does not write). That is
            # not a stale page -- it is a page nobody can reproduce, which is strictly worse:
            # the guard that has caught seven unrendered fixes cannot run on it at all.
            print('RENDERCHECK UNVERIFIABLE %s the live renderer needs %s, which is in none of '
                  'this corpus\'s shipped files' % (pid, ex))
            continue
        except Exception as ex:                                 # noqa: BLE001
            print('RENDERCHECK STALE %s the live renderer raised %s: %s'
                  % (pid, type(ex).__name__, str(ex).replace('\n', ' ')[:140]))
            continue
        a, bb = have.strip('\n').split('\n'), want.split('\n')
        if a == bb:
            print('RENDERCHECK FRESH %s -' % pid)
            continue
        j = next((i for i in range(max(len(a), len(bb)))
                  if (a[i] if i < len(a) else None) != (bb[i] if i < len(bb) else None)), 0)
        print('RENDERCHECK STALE %s line %d | on disk: %s | should be: %s | %+d lines'
              % (pid, j + 1, (a[j][:70] if j < len(a) else '<file ends>'),
                 (bb[j][:70] if j < len(bb) else '<block ends>'), len(bb) - len(a)))
    print('RENDERCHECK-DONE %d pairs under %s' % (n, root))
    return 0


# ----------------------------------------------------------------------------- positive control
INJECTIONS = (
    ('L01', 'paste the manifest author_reason onto the page'),
    ('L02', 'add a rationale + fold-change line'),
    ('L03', 'render a transformation that carries a rationale'),
    ('L05', 'delete a held-out field from the manifest, keep it on the record'),
    ('B01', 'quote a distance measured only in B'),
    ('B02', 'name a residue that is in neither A table nor A envelope'),
    ('B03', 'print an analogue_contacts heading'),
    ('U01', 'delete a section heading from one page'),
    ('U02a', 'give two packets the same pair_id'),
    # Four more faults, so the control covers the checks that decide the most pairs rather than
    # only the leak family. Each is built to trip exactly one check.
    ('C06', 'make the analogue SMILES identical to the input'),
    ('C09', 'delete an atom from site_of_change'),
    ('C14', 'reverse the two deposition dates'),
    ('C25a', 'plant a pair that is in the frozen validation benchmark'),
    ('J02', 'point a packet at another molecule\'s evidence'),
)


def _a_benchmark_pair():
    """One row of the frozen validation benchmark, for the leakage control to plant."""
    if not os.path.exists(BENCHMARK):
        return None
    for line in open(BENCHMARK):
        r = json.loads(line)
        if r.get('split') == 'val' and r.get('input_smiles') and r.get('analogue_smiles'):
            return r
    return None


def selftest(roots, keep=False, quiet=False):
    """Inject one known leak per packet into real packets and assert every check fires.

    A leak check that reports zero is indistinguishable from a leak check that cannot fire, and
    this gate decides whether labelling starts. So the gate carries its own positive control:
    twelve real packets, nine injected faults, one left clean. Any injection that does NOT produce
    a finding is a hole in the gate and this exits non-zero.
    """
    import tempfile
    cs = [Corpus('pool', r).load() for r in roots]
    pool = [(C, r) for C in cs for r in C.packets if C.blocks.get(C.pid(r))]
    if len(pool) < len(INJECTIONS) + 1:
        if not quiet:
            print('CONTROLS UNAVAILABLE: need %d rendered packets to inject into, found %d'
                  % (len(INJECTIONS) + 1, len(pool)))
        return 3, ['<no rendered packets to inject into>']
    out = tempfile.mkdtemp(prefix='qa_selftest_')
    os.makedirs(os.path.join(out, 'batches'), exist_ok=True)
    recs, pages, held = [], [], []
    for i, (tag, _desc) in enumerate(INJECTIONS + (('clean', 'nothing injected'),)):
        C, orig = pool[i]
        serial = 'S%05d' % (i + 1)
        r = json.loads(json.dumps({k: v for k, v in orig.items() if k != '_evidence'}))
        r['pair_id'] = serial
        r['envelope'] = C.envelope.get(C.pid(orig)) or orig.get('envelope')
        ev = orig.get('_evidence')
        h = dict(C.heldout.get(C.pid(orig)) or {})
        h['pair_id'] = serial
        lines = re.sub(r'^PAIR \S+', 'PAIR ' + serial, C.blocks[C.pid(orig)],
                       count=1, flags=re.M).split(NL)

        def ins(line, lines=lines):
            k = next((j for j, l in enumerate(lines) if l.startswith('site_of_change')),
                     len(lines) - 1)
            lines.insert(k, line)

        lo = (ev or {}).get('LABEL_ONLY') or r.get('caveats') or {}
        if tag == 'L01':
            ar = (h.get('author_reason')
                  or 'Introduce a hydrogen-bond donor to engage the carbonyl of the hinge here')
            h['author_reason'] = ar
            ins('author_reason: ' + ar)
        elif tag == 'L02':
            ins('note: this analogue was designed to improve potency and gained 12-fold')
        elif tag == 'L03':
            tr = 'Add an amino donor in order to improve the hinge interaction'
            h['transformation'] = tr
            r.setdefault('paper', {})['transformation'] = tr
            ins('transformation: ' + tr)
        elif tag == 'L05':
            r.setdefault('paper', {})['author_reason'] = 'on the record, deleted from the manifest'
            h.pop('author_reason', None)
            h.pop('evidence_quote', None)
        elif tag == 'B01':
            # The injected number must really be a B-side measurement of THIS pair, so find a
            # packet that has a B contact table at all -- the first packet in pool order may be
            # a literature pair with no B crystal, and then the control plants a number that is
            # nobody's measurement and the check correctly stays silent.
            d = None
            for C2, o2 in pool:
                ev2 = o2.get('_evidence')
                lo2 = (ev2 or {}).get('LABEL_ONLY') or o2.get('caveats') or {}
                allowed, _ = a_side_values({'MODEL_INPUT': {'atoms': o2.get('atoms') or []}})
                allowed |= floats_in(o2.get('tanimoto'))
                d = next((x.get('distance_A') for x in (lo2.get('analogue_contacts') or [])
                          if isinstance(x.get('distance_A'), float)
                          and '%.2f' % x['distance_A'] not in allowed), None)
                if d is not None:
                    r = json.loads(json.dumps({k: v for k, v in o2.items()
                                               if k != '_evidence'}))
                    r['pair_id'] = serial
                    r['envelope'] = C2.envelope.get(C2.pid(o2)) or o2.get('envelope')
                    ev = ev2
                    h = dict(C2.heldout.get(C2.pid(o2)) or {})
                    h['pair_id'] = serial
                    lines = re.sub(r'^PAIR \S+', 'PAIR ' + serial, C2.blocks[C2.pid(o2)],
                                   count=1, flags=re.M).split(NL)
                    break
            if d is None:
                print('  B01 control: no packet in this pool has a B contact table to quote '
                      'from; the check cannot be exercised here')
            else:
                k = next((j for j, l in enumerate(lines)
                          if l.startswith('site_of_change')), len(lines) - 1)
                lines.insert(k, 'note: the contact tightens to %.2f A' % d)
        elif tag == 'B02':
            ins('note: the edit redirects toward TRP9999')
        elif tag == 'B03':
            ins('analogue_contacts (12) -- see brief')
        elif tag == 'U01':
            lines = [l for l in lines if not l.startswith('--- THE PAPER')]
        elif tag == 'U02a':
            r['pair_id'] = 'S00001'
            lines = re.sub(r'^PAIR \S+', 'PAIR S00001', NL.join(lines),
                           count=1, flags=re.M).split(NL)
        elif tag == 'C06':
            r['analogue_smiles'] = r['input_smiles']
        elif tag == 'C09':
            soc = [x for x in (r.get('site_of_change') or [])
                   if str(x.get('role', '')).upper().startswith('CHANGED')]
            if soc:
                drop = soc[0]['atom']
                r['site_of_change'] = [x for x in r['site_of_change']
                                       if x.get('atom') != drop]
        elif tag == 'C14':
            d = dict(r.get('direction') or {})
            if d.get('input_date') and d.get('analogue_date'):
                d['input_date'], d['analogue_date'] = d['analogue_date'], d['input_date']
                r['direction'] = d
            else:
                r['direction'] = dict(d, basis='deposition_date', input_date=None,
                                      analogue_date=None)
        elif tag == 'J02':
            other = next((o for _, o in pool if canon(o.get('input_smiles'))
                          != canon(r.get('input_smiles'))), None)
            if other is not None:
                r['input_smiles'] = other['input_smiles']
                r['analogue_smiles'] = other['analogue_smiles']
        elif tag == 'C25a':
            bench = _a_benchmark_pair()
            if bench:
                r['target'], r['pdb_input'] = bench['target'], bench['pdb']
                r['input_smiles'] = bench['input_smiles']
                r['analogue_smiles'] = bench['analogue_smiles']
                r['source_key'] = bench['pair']
        if ev:
            recs.append((r, ev))
        else:
            recs.append((r, None))
        pages.append(NL.join(lines))
        held.append(h)
    with open(os.path.join(out, 'records.jsonl'), 'w') as f:
        for r, _ in recs:
            f.write(json.dumps(r) + NL)
    with open(os.path.join(out, 'manifest_evidence.jsonl'), 'w') as f:
        for r, ev in recs:
            if ev:
                f.write(json.dumps({'pair_id': r['pair_id'], 'evidence': ev}) + NL)
    with open(os.path.join(out, 'manifest_heldout.jsonl'), 'w') as f:
        for h in held:
            f.write(json.dumps(h) + NL)
    json.dump({r['pair_id']: r.get('envelope') for r, _ in recs},
              open(os.path.join(out, 'envelope.json'), 'w'))
    open(os.path.join(out, 'batches', 'batch_0001.txt'), 'w').write(
        'SELFTEST' + NL + NL + (NL + NL).join(pages) + NL)

    want = [t for t, _ in INJECTIONS]
    cmd = [sys.executable, os.path.abspath(__file__), '--pool', out, '--no-mcs',
           '--no-render-check', '--skip-controls', '--detail', '0', '--only'] + want
    p = subprocess.run(cmd, capture_output=True, text=True)
    got = {}
    for line in p.stdout.splitlines():
        m = re.match(r'^([A-Z]\d+[a-z]?)\s+\S.*?\s+(\d+|SKIP)\s+(\d+|\.)\s+(\d+|\.)\s', line)
        if m:
            got[m.group(1)] = 0 if m.group(3) == '.' else int(m.group(3))
    bad = [tag for tag, _ in INJECTIONS if not got.get(tag)]
    if not quiet:
        print('=' * 100)
        print('CONTROLS -- does each check actually fire on an injected fault?')
        print('=' * 100)
        print('temp pool: %s  (%d packets: %d injected + 1 clean)'
              % (out, len(recs), len(INJECTIONS)))
        for tag, desc in INJECTIONS:
            n = got.get(tag)
            print('  %-5s %-6s %-58s %s'
                  % (tag, 'FIRES' if n else 'SILENT', desc,
                     '%s FAIL' % n if n is not None else 'check did not run'))
    if not keep:
        import shutil
        shutil.rmtree(out, ignore_errors=True)
    if bad:
        if not quiet:
            print('\nHOLES IN THE GATE: %s reported nothing on a fault built to trip them. A '
                  'check that cannot fire is worse than no check, because its zero reads as a '
                  'pass.' % ', '.join(bad))
        return 1, bad
    if not quiet:
        print('\nEvery injected fault was caught and the clean packet produced none of them.')
    return 0, []


# ----------------------------------------------------------------------------- reporting
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pool', nargs='*', default=None,
                    help='the assembled combined pool: one or more directories or record files, '
                         'gated as ONE dataset. Preferred over --crystal/--sarlit once '
                         'assign_serials has run over the whole pool.')
    ap.add_argument('--crystal', default=DEF_CRYSTAL,
                    help='a pool FRAGMENT, for use before the pool is assembled; the gate still '
                         'treats the union of the fragments as one dataset')
    ap.add_argument('--sarlit', default=DEF_SARLIT, help='the other pool fragment')
    ap.add_argument('--report', default=None, help='write the JSON report here')
    ap.add_argument('--only', nargs='*', default=None, help='check ids to run')
    ap.add_argument('--detail', type=int, default=8, help='examples printed per check')
    ap.add_argument('--no-render-check', action='store_true')
    ap.add_argument('--no-mcs', action='store_true', help='skip the C09b MCS cross-check')
    ap.add_argument('--why', action='store_true', help='print the severity justifications')
    ap.add_argument('--progress', action='store_true', help='print progress every 250 pairs')
    ap.add_argument('--selftest', action='store_true',
                    help='run ONLY the injected-fault controls and exit')
    ap.add_argument('--skip-controls', action='store_true',
                    help='do not run the controls first. The verdict is then reported as '
                         'UNVERIFIED and can never be a PASS, because an uncontrolled check that '
                         'reports zero is indistinguishable from one that cannot fire.')
    ap.add_argument('--keep-selftest', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--render-check', default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.render_check:
        return render_check(a.render_check)
    if a.selftest:
        return selftest(a.pool or [a.crystal, a.sarlit], keep=a.keep_selftest)[0]

    # ---- CONTROLS FIRST. Not an option: a check that reports zero because it cannot fire buys
    # false confidence, and this gate decides whether labelling starts. T01 and T02 both reported
    # clean on an earlier run while both holes were open, because a probe that died on an
    # unrelated error read as a pass. So the gate is not allowed to say PASS until its own
    # controls have fired on an injected fault.
    control_holes, control_code = None, 0
    if not a.skip_controls:
        control_code, control_holes = selftest(a.pool or [a.crystal, a.sarlit], quiet=True)
        print('controls   %s'
              % ('all %d injected faults caught' % len(INJECTIONS) if not control_holes
                 else 'NOT TRUSTWORTHY -- silent on: %s' % ', '.join(control_holes)))

    g = Gate(a)
    g.load_shared()
    if a.pool:
        corpora = [Corpus('pool', x).load() for x in a.pool]
    else:
        corpora = [Corpus('crystal', a.crystal).load(), Corpus('sarlit', a.sarlit).load()]

    print('=' * 100)
    print('INDEPENDENT GATE ON THE INTENT LABELLING PACKETS')
    print('=' * 100)
    for C in corpora:
        print('%-8s %-62s %s' % (C.kind, C.root,
                                 ('%d packets' % len(C.packets)) if C.packets else 'ABSENT'))
        for f, n in C.files:
            print('           %-58s %4d packets' % (f, n))
        if C.blocks:
            print('           rendered blocks on disk: %d' % len(C.blocks))
        for f, nk, nev, npr in getattr(C, 'join_report', []):
            print('           join -> %-52s %d keys, %d evidence, %d prose'
                  % (f[-52:], nk, nev, npr))
        if C.packets and not C.heldout and not any(r.get('_evidence') for r in C.packets):
            print('           ! NO evidence and NO held-out prose reachable: the B-side and '
                  'author-prose checks have nothing to compare against')
        for e in C.errors:
            print('           ! %s' % e)
    if g.bench:
        print('benchmark  %s  (%d held-out pairs, %d targets, %d PDBs)'
              % (os.path.relpath(BENCHMARK, ROOT), g.bench['n'], len(g.bench['targets']),
                 len(g.bench['pdbs'])))
    else:
        print('benchmark  NOT FOUND -- the leakage checks cannot run')
    print('direction  %s' % ('%d rows' % len(g.direction) if g.direction else 'NOT FOUND'))

    live = [C for C in corpora if C.packets]
    if not live:
        print('\nNo packets anywhere. Nothing to gate.')
        return 3
    g.ccd_cache_sane()
    for C in live:
        g.run_corpus(C)
    g.cross(live)
    g.pool_checks(live)
    g.toolchain(live)
    g.freshness(live)

    # -------------------------------------------------- per-check table
    print('\n' + '=' * 100)
    print('PER-CHECK RESULT')
    print('=' * 100)
    print('%-6s %-42s %7s %6s %6s  %s' % ('check', 'what it asserts', 'checked', 'FAIL', 'WARN',
                                          'traces to'))
    nfail = nwarn = 0
    for cid in sorted(CHECKS, key=lambda x: (x[:3], x)):
        if not g.wants(cid):
            continue
        c = g.rows.get(cid, collections.Counter())
        f, w = c.get('fail', 0), c.get('warn', 0)
        nfail += f
        nwarn += w
        if cid in g.skips:
            print('%-6s %-42s %7s %6s %6s  %s' % (cid, SHORT.get(cid, '')[:42], 'SKIP', '-', '-',
                                                  g.skips[cid][:60]))
            continue
        print('%-6s %-42s %7d %6s %6s  %s'
              % (cid, SHORT.get(cid, '')[:42], c.get('checked', 0),
                 (str(f) if f else '.'), (str(w) if w else '.'),
                 CHECKS[cid][0][:40]))

    # -------------------------------------------------- findings
    by = collections.defaultdict(list)
    for fnd in g.findings:
        by[fnd['check']].append(fnd)
    hard = [c for c in sorted(by) if any(x['severity'] == 'FAIL' for x in by[c])]
    soft = [c for c in sorted(by) if c not in hard]
    for title, group in (('FAIL -- MUST NOT SHIP', hard), ('WARN -- SHIP WITH A NOTE', soft)):
        if not group:
            continue
        print('\n' + '=' * 100)
        print(title)
        print('=' * 100)
        for cid in group:
            items = [x for x in by[cid]]
            nf = sum(1 for x in items if x['severity'] == 'FAIL')
            meta = CHECKS.get(cid, ('(unregistered check)', 'FAIL',
                                    'no registry entry -- the check fired but its rule and '
                                    'severity rationale were never recorded'))
            print('\n%s  %s   (%d FAIL, %d WARN)   [%s]'
                  % (cid, SHORT.get(cid, ''), nf, len(items) - nf, meta[0]))
            print('     why this severity: %s' % meta[2])
            for x in items[:a.detail]:
                print('   %-5s %-28s %s' % (x['severity'], x['pair_id'][:28], x['reason'][:200]))
            if len(items) > a.detail:
                print('   ... %d more (see the JSON report)' % (len(items) - a.detail))

    if a.why:
        print('\n' + '=' * 100)
        print('SEVERITY JUSTIFICATIONS')
        print('=' * 100)
        for cid in sorted(CHECKS):
            print('%-6s %-5s %s' % (cid, CHECKS[cid][1], CHECKS[cid][2]))

    # -------------------------------------------------- JSON report
    rep = {
        'generated': datetime.datetime.now().isoformat(timespec='seconds'),
        'argv': sys.argv[1:],
        'corpora': [{'kind': C.kind, 'root': C.root, 'packets': len(C.packets),
                     'files': [{'file': f, 'packets': n} for f, n in C.files],
                     'rendered_blocks': len(C.blocks), 'errors': C.errors} for C in corpora],
        'benchmark': ({'path': BENCHMARK, 'held_out_pairs': g.bench['n']} if g.bench else None),
        'checks': [{'id': cid, 'asserts': SHORT.get(cid, ''), 'rule': CHECKS[cid][0],
                    'severity': CHECKS[cid][1], 'why_that_severity': CHECKS[cid][2],
                    'checked': g.rows.get(cid, {}).get('checked', 0),
                    'fail': g.rows.get(cid, {}).get('fail', 0),
                    'warn': g.rows.get(cid, {}).get('warn', 0),
                    'skipped_because': g.skips.get(cid)}
                   for cid in sorted(CHECKS) if g.wants(cid)],
        'n_fail': nfail, 'n_warn': nwarn,
        'controls': {'ran': not a.skip_controls, 'n_injected_faults': len(INJECTIONS),
                     'silent_checks': control_holes or [],
                     'trustworthy': (not a.skip_controls) and not control_holes},
        'failures': [x for x in g.findings if x['severity'] == 'FAIL'],
        'warnings': [x for x in g.findings if x['severity'] != 'FAIL'],
    }
    out = a.report or os.path.join(ROOT, 'data', 'pdb_mirror', 'qa_intent_packets_report.json')
    try:
        json.dump(rep, open(out, 'w'), indent=1)
        print('\nJSON report: %s' % out)
    except OSError as ex:
        print('\ncould not write the report: %r' % ex)

    print('\n' + '=' * 100)
    print('VERDICT: %d FAIL, %d WARN across %d packets'
          % (nfail, nwarn, sum(len(C.packets) for C in live)))
    print('=' * 100)
    if a.skip_controls:
        print('UNVERIFIED: --skip-controls was passed, so nothing here establishes that these '
              'checks CAN fire. This result is not a pass, whatever the counts say.')
        return 1 if nfail else 2
    if control_holes:
        print('GATE NOT TRUSTWORTHY: %s reported nothing on a fault built to trip them, so this '
              'run cannot be read as a pass on those checks. Run --selftest for the detail and '
              'fix the gate before trusting any zero above.' % ', '.join(control_holes))
        return 1
    if nfail:
        print('DO NOT SHIP. Every failing pair id and its cause is in the JSON report.')
        return 1
    print('PASS: no FAIL, and every one of the %d controls fired on an injected fault.'
          % len(INJECTIONS))
    return 0


SHORT = {
 'J02': 'the joined evidence is the same molecule',
 'J01': "every pair's evidence and prose are reachable",
 # C20 retired: post-hoc pairs now ship in the single pool with reason_type recorded.
 'U01': 'every packet has the same sections, in order',
 'U02a': 'pair ids are unique across the whole pool',
 'U02b': 'the pair id does not encode its source',
 'U03': 'every batch mixes both sources',
 'L01': 'no manifest author prose on the page',
 'L02': 'no rationale or potency language on the page',
 'L03': '`transformation` carries no rationale',
 'L04': 'the two sources read the same',
 'L05': 'the held-out fields are in the manifest',
 'B01': 'no B-crystal distance on the page',
 'B02': 'every rendered residue resolves A-side',
 'B03': 'no B-side table or phrasing on the page',
 'C18b': 'no withheld text reaches the page',
 'C24c': 'the brief\'s return fields are answerable',
 'T04': 'one renderer and one gate for both streams',
 'C01b': 'every heavy atom of A is listed or disclosed',
 'C08b': 'small by atom count, small by structure too',
 'C24a': 'the page can satisfy a `retained` citation',
 'C24b': 'A-side pair caveats survive onto the page',
 'T01': 'the shared decimal gate cannot be bypassed',
 'T02': 'the shared gate accepts paper + audit text',
 'T03': 'the brief and the renderer agree on the page',
 'C01': 'required blocks present and non-empty',
 'C02': 'pocket envelope exists for the pair',
 'C03': 'the pair has a rendered block, with sections',
 'C04': 'the block reproduces from the live renderer',
 'C05': 'both SMILES parse in RDKit',
 'C06': 'the two SMILES differ after canonicalisation',
 'C07': 'heavy-atom delta matches every claim of it',
 'C08': 'the edit is single-step-ish',
 'C09': 'site_of_change IS the SMILES difference',
 'C09b': 'MCS bound on how many atoms CAN change',
 'C09c': 'the site of change recomputed reproducibly',
 'C10': 'builder prose names only A-side residues',
 'C10b': 'author prose names only A-side residues',
 'C11': 'every A-table residue is in the envelope',
 'C12': 'no B-side distance in the A-side text',
 'C12b': 'every A-side number traces to an A field',
 'C13': 'MODEL_INPUT holds no analogue/outcome key',
 'C14': 'the direction block is internally true',
 'C15': 'the direction matches the recovered sidecar',
 'C16': 'a re-oriented pair really was swapped',
 'C17': 'the deposition gap can bear the claim',
 'C18': 'the outcome sits under an audit-only heading',
 'C19': 'reason_type is visible to the labeller',
 'C21': 'the ligand really is compound A',
 'C21b': 'the shared CCD SMILES cache is sane',
 'C22': 'no pair id appears twice',
 'C23': 'no (input, analogue) pair appears twice',
 'C25a': 'no benchmark pair id in either corpus',
 'C25b': 'no benchmark molecule in either corpus',
 'C25c': 'no benchmark PDB entry in either corpus',
 'C25d': 'no benchmark target in either corpus',
}


if __name__ == '__main__':
    sys.exit(main())
