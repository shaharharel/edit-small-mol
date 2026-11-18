#!/usr/bin/env python3
"""Check one submission before you send it.  Run it every time.

    python check_my_submission.py submissions/<packet_id>__<your_id>.json

Exit code 0 and `OK` means we will accept the file. Anything else prints the exact line to fix.

WHAT THIS CAN AND CANNOT DO. It checks the things a machine can check, which are precisely the
things that silently ruined earlier rounds: a residue that is not in the pocket table you were
given, a number that is not in it either, and a sentence that states the potency outcome. In the previous round 92% of the first 2,000 usable labels cited at least
one number they could not point at, and 24% named a residue absent from the input side -- neither is
visible to a reader skimming a plausible sentence, and both are fatal to the dataset.

It cannot tell you whether your chemistry is right, whether the contact you cited is the one that
actually owns that atom, or whether the design objective you state is plausible. That is the chair's
work and yours. A file this script passes can still be wrong; a file it fails is certainly unusable.

No network, no database, no packages beyond the standard library and RDKit (RDKit only to parse the
analogue SMILES, and the check is skipped with a warning if RDKit is absent).
"""
from __future__ import annotations

import json
import os
import re
import sys

# The field is `reasoning` and the budget is 40-150 words, replacing v11's ONE sentence of 35.
# 35 words buys a claim, not an argument: across 18,119 labels collected under that cap the median
# came in at 27 words and the maximum reached 33, i.e. nobody was constrained -- the cap had already
# shaped what people attempted. What we need from this batch is medicinal-chemistry reasoning about
# A -> B in this pocket, which takes the shape of several sentences: what the input atom is doing
# where it sits, what the edit puts there instead, and why that trade is worth making here.
# The FLOOR is the load-bearing half. A 40-word minimum is what stops a restated diff
# ("replaces methyl with phenyl, more lipophilic") from passing as a reason.
#
# Length is a TARGET of 60-90 words, stated in the contract and not enforced here. The previous
# round made 40 a hard floor and bought padding with it: half its labels ended on a disclaimer about
# the pose, which is the cheapest way to fill a quota. Notes are printed; nothing is refused for
# length.
CONFIDENCE = {'high', 'medium', 'low'}

# Rule 6. The analogue IS more potent and you know it; the reasoning may never say so, because at
# inference the model has no measurement and a corpus of asserted outcomes teaches it to invent them.
BANNED = [
    # NOT a bare \bimprove\b: "improves metabolic stability" is exactly the non-pocket
    # reasoning rule 4 asks for, and the bare form refused it. Only a POTENCY object is banned.
    r'\bimprove[sd]?\s+(?:the\s+)?(?:potency|affinity|activity|binding|IC50|EC50|Ki|Kd)\b',
    r'\bimprovement\s+in\s+(?:potency|affinity|activity|binding)\b',
    r'\bmore potent\b', r'\bless potent\b',
    # A reviewer passed all three of these through the first version of this list.
    r'\bthe better compound\b', r'\bstronger binder\b', r'\bbinds? more strongly\b',
    r'\bpicks? up affinity\b', r'\btighter binder\b', r'\bgains? affinity\b',
    r'\bmore active\b', r'\bbetter (?:affinity|binding|potency)\b', r'\bpotency gain\b',
    r'\bgains? potency\b', r'\bboosts? (?:potency|affinity)\b', r'\boptimi[sz]ed compound\b',
    r'\b\d+(?:\.\d+)?\s*-?\s*fold\b', r'\bIC50\b', r'\bEC50\b', r'\bKi\b', r'\bKd\b',
    r'\bpIC50\b', r'\bnM\b', r'\b[µu]M\b', r'\blog units?\b',
    r'\bmore (?:potently|tightly) bound\b', r'\bhigher affinity\b',
]
BANNED_RE = [(re.compile(p, re.I), p) for p in BANNED]

RES_RE = re.compile(
    r'\b(ALA|ARG|ASN|ASP|CYS|GLN|GLU|GLY|HIS|ILE|LEU|LYS|MET|PHE|PRO|SER|THR|TRP|TYR|VAL)'
    r'\s?-?\s?(\d{1,4})\b', re.I)
NUM_RE = re.compile(r'(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)(?![A-Za-z0-9])')
# CONTRACT rule 6: our atom codes (C19, N3) mean nothing outside the packet. This is a NOTE, not a
# refusal, because "the C2 position of the pyrimidine" is also ordinary chemical nomenclature and a
# gate here would refuse real writing. Tranche 1 contained zero occurrences, so advice suffices.
LIGATOM = re.compile(r'\b(?:C|N|O|S|F|P|B|Si|Cl|Br|I)\d{1,2}\b')
UNCERTAIN = re.compile(r'uncertain|unusually close', re.I)

# Rule 9b. A packing row is proximity; these verbs turn it into chemistry it does not support.
# `contacts?` as a bare word was in this list and was WRONG: "contact" is the table's own
# vocabulary ("the tightest contact in this table", "no contact row here"), so the noun fired rule
# 9b on correct prose and refused it. Only the VERB sense upgrades packing into chemistry.
# Rule 13. The trailing pose caveat. 50.2% of the previous batch ended on one -- 5,772 copies of
# "the cofold does not establish this" -- because the contract warned that the pose is predicted and
# then imposed a word floor, so a disclaimer became the cheapest way to fill the last fifteen words.
# It is true of every task in the batch, which is exactly why it carries no information, and a model
# trained on it learns to append a disclaimer to everything. Hedging INSIDE the argument is still
# wanted; this fires only on a FINAL sentence that is nothing but the caveat.
POSE_CAVEAT = re.compile(
    r'\b(cofold|co-fold|predicted pose|the pose|single[- ]sample|modelled pose)\b', re.I)
# The negation sits on EITHER side of the verb in real labels: "does not establish" but also
# "supports no polar partner", which opened 163 final sentences in the previous batch.
_NEG = r"cannot|can not|does not|doesn't|do not|did not|no|not|neither|without"
# Inflections matter: the real labels say "supports", "shows", "establishes". A bare \bsupport\b
# does not match "supports", which silently let 163 final sentences through.
_VB = (r'establish\w*|confirm\w*|prove[sndg]*|demonstrat\w*|support\w*|resolv\w*|show\w*|'
       r'guarantee\w*|verif\w*|rule out|rules out')
CAVEAT_VERB = re.compile(
    r'(\b(?:%s)\b.{0,40}\b(?:%s)\b)|(\b(?:%s)\b.{0,25}\b(?:%s)\b)'
    % (_NEG, _VB, _VB, _NEG), re.I)


def trailing_caveat(text):
    """True when the LAST sentence is only a disclaimer about the pose."""
    parts = [x.strip() for x in re.split(r'(?<=[.;])\s+', text.strip()) if x.strip()]
    if not parts:
        return False
    last = parts[-1]
    return bool(POSE_CAVEAT.search(last) and CAVEAT_VERB.search(last))


UPGRADE_VERBS = re.compile(
    r'\b(reach(?:es|ing)?|pairs? with|engag(?:es|ing)|hydrogen[- ]bonds? to|h-bonds? to|'
    r'coordinat(?:es|ing)|contacting|(?:makes?|forms?|is in|are in)\s+contact\s+with)\b', re.I)
# A row typed `polar contact, geometry unknown` says in its own text that it CANNOT be called a
# hydrogen bond -- no hydrogen direction was available for either atom. It belongs here with the
# packing rows: you may say two atoms are close and polar, not that they are bonded.
# NO ROW IN THIS CORPUS CAN SUPPORT A HYDROGEN BOND. `angle_deg` is null on all 59,898 rows, so no
# row carries a donor-acceptor geometry; the `polar contact` rows say so in their own text. Every
# row type therefore lives here: a group may sit near or against a residue, never bond to it.
PACKING = ('polar/apolar packing', 'hydrophobic contact', 'polar contact',
           'unusually short polar contact')


def fail(msgs):
    for m in msgs:
        print('FAIL  %s' % m)
    print('\n%d problem(s). Nothing is submitted until this prints OK.' % len(msgs))
    return 1


def main(argv):
    if len(argv) != 2:
        print('usage: python check_my_submission.py submissions/<packet_id>__<your_id>.json')
        return 2
    path = argv[1]
    base = os.path.basename(path)
    here = os.path.dirname(os.path.abspath(__file__))

    if '__' not in base or not base.endswith('.json'):
        return fail(['filename must be submissions/<packet_id>__<your_id>.json, got %r' % base])
    # rpartition, NOT partition: a packet_id is itself <input>__<target> and contains '__', so
    # splitting on the FIRST separator hands back half a packet_id and rejects every valid filename.
    packet_id, _, who = base[:-5].rpartition('__')
    if not re.fullmatch(r'[a-z0-9_-]+', who):
        return fail(['your_id %r must be lowercase letters, digits, hyphens or underscores' % who])

    ppath = os.path.join(here, 'packets', '%s.json' % packet_id)
    if not os.path.exists(ppath):
        return fail(['no packet named %s.json -- check the packet_id in your filename' % packet_id])
    packet = json.load(open(ppath))

    try:
        sub = json.load(open(path))
    except ValueError as e:
        return fail(['the file is not valid JSON: %s' % e])
    if not isinstance(sub, list):
        return fail(['the top level must be a JSON array of label objects, one per task'])

    # what the packet actually supports
    rows = packet['pocket_contacts']
    allowed = {}                     # "LEU91" -> set of (atom, dist) it is printed with
    row_by_res = {}
    # v14: the packet carries TWO projections of one pocket. `pocket_contacts` names one protein
    # ATOM per ligand atom; `pocket_residues` names every RESIDUE within the cutoff with its
    # closest approach. The contract permits citing a residue that appears only in the second, so
    # the checker has to know about it -- without this, rule 1 rejected exactly what the contract
    # had just allowed, which is the worst kind of defect: the packet and the rules disagree and
    # the labeller cannot tell which to believe.
    block = {}                       # "LEU91" -> closest approach in A, from pocket_residues
    for b in (packet.get('pocket_residues') or []):
        r_ = str(b.get('residue', '')).upper().replace('-', '').replace(' ', '')
        if r_:
            try:
                block[r_] = float(b.get('closest_A'))
            except (TypeError, ValueError):
                block[r_] = None
    for r in rows:
        if not r.get('faces'):
            continue
        res, _, atom = r['faces'].partition('.')
        # A row flagged `unusually close` is NOT suppressed any more. It used to be unquotable,
        # which meant that on 19.6% of tasks the one row that explained the edit could not be
        # cited and the labeller had to anchor on a blander one -- most of why an audit found the
        # pocket content decorative. A chemist looking at 2.43 A knows what it means; the contract
        # asks them to say "the pose places" rather than asserting the geometry, and that is a
        # judgement, not something to gate mechanically.
        allowed.setdefault(res.upper(), set()).add((atom, r.get('dist_A')))
        row_by_res.setdefault(res.upper(), []).append(r)
    table_numbers = {round(float(r['dist_A']), 2) for r in rows if r.get('dist_A') is not None}
    table_numbers |= {round(v, 2) for v in block.values() if v is not None}
    # Rule 1b allows a DIFFERENCE the labeller computed from two rows, but only of rows they actually
    # cited, which is where a real comparison would come from. Allowing differences of ANY two rows
    # is not the catastrophe it first looks like -- two distances in 2.5-4.0 A differ by 0-1.5 A, so
    # that set barely overlaps the band a fabricated contact distance falls in, and on 40 packets of
    # this batch it changed the acceptance rate for invented 2.50-4.00 A values not at all (22% both
    # ways). It is narrowed here because a per-task rule is the honest one, not because it was leaky.
    #
    # WHAT THIS GATE CANNOT DO, measured: about 22% of invented distances in 2.50-4.00 A coincide
    # with some genuine row of a 25-row table, and nothing distinguishes a quoted row from a lucky
    # guess. The gate catches fabrication reliably only when the number is also attached to a
    # residue, which is why the residue and the atom+distance pair are checked together below.
    ok_base = table_numbers | {round(x, 1) for x in table_numbers}

    tasks = {t['task_id']: t for t in packet['tasks']}
    msgs, notes, seen = [], [], set()

    for i, lab in enumerate(sub):
        tag = 'item %d' % i
        if not isinstance(lab, dict):
            msgs.append('%s: each item must be an object' % tag)
            continue
        tid = lab.get('task_id')
        tag = 'task %s' % (tid or '(missing task_id)')
        if tid not in tasks:
            msgs.append('%s: not a task_id in this packet' % tag)
            continue
        if tid in seen:
            msgs.append('%s: appears twice' % tag)
        seen.add(tid)

        if 'sentence' in lab and 'reasoning' not in lab:
            msgs.append('%s: the field is `reasoning`, not `sentence`.' % tag)
            continue
        sent = (lab.get('reasoning') or '').strip()
        nw = len(sent.split())
        if not sent:
            msgs.append('%s: reasoning is empty. Write one on every task, including a task you '
                        'think is hopeless -- "the edited atoms have no row that bears on this" '
                        'plus what you think IS going on, is a real answer.' % tag)
        # LENGTH IS A TARGET, NOT A RULE. The previous round made 40 words a hard floor and got
        # padding: half of its labels ended on a disclaimer about the pose, because a disclaimer is
        # the cheapest way to fill the last fifteen words of a quota. A note is printed and nothing
        # is refused.
        elif nw < 35:
            notes.append('%s: %d words. Short -- check you have said WHY, not just what changed.'
                         % (tag, nw))
        elif nw > 140:
            notes.append('%s: %d words. Long -- the argument is probably buried.' % (tag, nw))

        if sent:
            codes = sorted({m for m in LIGATOM.findall(sent)})
            if codes:
                notes.append('%s: %s looks like this packet\'s own atom code. Those are generated '
                             'from element and position and mean nothing outside this file -- '
                             'prefer "the para methyl", "the pyrimidine nitrogen".'
                             % (tag, ', '.join(codes[:3])))

        if sent and trailing_caveat(sent):
            msgs.append('%s: your last sentence is only a caveat about the model. That is true of '
                        'every task in this batch, so it says nothing about this one -- half the '
                        'previous round ended this way. Hedge inside the argument where it carries '
                        'information, then stop.' % tag)

        conf = lab.get('confidence')
        if conf not in CONFIDENCE:
            msgs.append('%s: confidence %r must be high / medium / low' % (tag, conf))

        for rx, pat in BANNED_RE:
            if rx.search(sent):
                msgs.append('%s: rule 3 -- the reasoning states or implies the outcome (%s). You '
                            'know the analogue is more potent; the reasoning must not say so. Give '
                            'the mechanism instead.' % (tag, rx.search(sent).group(0)))
                break

        # every residue named in the reasoning must be in this packet's table
        named = {('%s%s' % (m[0], m[1])).upper().replace('-', '').replace(' ', '')
                 for m in RES_RE.findall(sent)}
        for res in sorted(named):
            if res not in allowed and res not in block:
                msgs.append('%s: rule 1 -- %s is in neither this packet\'s pocket_contacts nor its '
                            'pocket_residues. Do not name a residue the model cannot see.'
                            % (tag, res))

        # every number must be a table value, or a difference of two rows THIS task cites
        cited_d = [float(c['dist_A']) for c in (lab.get('cited_residues') or [])
                   if isinstance(c, dict) and c.get('dist_A') is not None]
        ok_numbers = set(ok_base)
        for x in cited_d:
            for y in cited_d:
                d = round(abs(x - y), 2)
                ok_numbers.add(d)
                ok_numbers.add(round(d, 1))
        # A distance must belong to a row of a residue named in the SAME sentence. Checking it
        # against the whole table let "VAL210 CG2 at 3.57 A" pass because 3.57 is a genuine value --
        # of TYR444's row. Any residue could be given any distance, which is precisely the
        # decorative pocket content the audit found.
        task_numbers = set()
        for k in ('potency_gain_log', 'delta_clogp', 'delta_heavy_atoms', 'delta_lipe'):
            v = tasks[tid].get(k)
            if isinstance(v, (int, float)):
                task_numbers |= {round(abs(float(v)), 2), round(abs(float(v)), 1)}
        for sentence in re.split(r'(?<=[.;])\s+', sent):
            here = {('%s%s' % (m[0], m[1])).upper() for m in RES_RE.findall(sentence)}
            local = set()
            for res in here:
                for atom, dist in allowed.get(res, ()):
                    if dist is not None:
                        local |= {round(float(dist), 2), round(float(dist), 1)}
                # A BLOCK-ONLY residue has no row in the contact table, so `allowed` knows no
                # distance for it and every number quoted beside it read as fabricated. The
                # contract tells the labeller to give that residue's closest approach, so the
                # sentence check has to accept the one number the packet prints for it -- or the
                # rule forbids exactly what the round is asking for, which is how v14 ended up
                # with zero block citations out of 31,175.
                if block.get(res) is not None:
                    local |= {round(float(block[res]), 2), round(float(block[res]), 1)}
            for n in NUM_RE.findall(sentence):
                v = round(float(n), 2)
                if v == float(int(v)) and abs(v) <= 12:
                    continue         # small bare integers (ring sizes, counts) are not distances
                if v in task_numbers:
                    continue         # clogP / heavy-atom movement, given to you in the task
                if here and v in local:
                    continue
                if not here and v in ok_numbers:
                    continue         # a table value quoted without naming its residue
                if here:
                    msgs.append('%s: rule 2 -- %s is not a distance of %s. Quote the row of the '
                                'residue you are naming.' % (tag, n, ' or '.join(sorted(here))))
                else:
                    msgs.append('%s: rule 2 -- %s is not a value in this packet\'s table. Every '
                                'number must be one you can point at.' % (tag, n))

        # rule 9b: packing upgraded into an interaction
        # NEGATED forms are not promotions. "offers it nothing to pair with" and "no partner to
        # hydrogen-bond to" are exactly the honest readings this rule is meant to encourage, and the
        # first version of the rule refused them -- it fired on the worked example. Only an
        # affirmative claim upgrades a packing row.
        for res in sorted(named):
            kinds = {(r.get('interaction') or '') for r in row_by_res.get(res, [])}
            # `all` was wrong: one clean row exempted every row of that residue. A residue is
            # promotable only if it has a row that genuinely supports an interaction, i.e. one that
            # is NOT packing, NOT hydrophobic and NOT geometry-unknown.
            if kinds and not any(not any(k.startswith(p) for p in PACKING) for k in kinds):
                mm = None
                for cand in UPGRADE_VERBS.finditer(sent):
                    before = sent[max(0, cand.start() - 40):cand.start()].lower()
                    if re.search(r'\b(no|not|nothing|never|cannot|without|neither|lacks?|lacking)\b',
                                 before):
                        continue      # a denial of the interaction, not a claim of one
                    mm = cand
                    break
                if mm:
                    msgs.append('%s: rule 4 -- %s appears only in a packing-type row, which '
                                'is proximity, not chemistry. "%s" claims an interaction it does '
                                'not support; say it sits near or against it.'
                                % (tag, res, mm.group(0)))

        cited = lab.get('cited_residues')
        if cited is None:
            msgs.append('%s: cited_residues is required (an empty list is fine if you named none)' % tag)
        elif not isinstance(cited, list):
            msgs.append('%s: cited_residues must be a list' % tag)
        else:
            cited_names = set()
            for c in cited:
                if not isinstance(c, dict) or 'residue' not in c:
                    msgs.append('%s: each cited_residues entry needs residue, atom, dist_A' % tag)
                    continue
                res = str(c['residue']).upper().replace('-', '').replace(' ', '')
                cited_names.add(res)
                pair = (str(c.get('atom')), c.get('dist_A'))
                if res not in allowed and res in block:
                    # cited from the residue block: there is no atom to give, and the only
                    # distance that belongs to it is its closest approach
                    atom_given = str(c.get('atom') or '').strip().lower()
                    d = c.get('dist_A')
                    if atom_given not in ('', 'none', 'null', '-'):
                        msgs.append('%s: %s appears only in pocket_residues, which names no atom. '
                                    'Leave `atom` null rather than giving %s.'
                                    % (tag, res, c.get('atom')))
                    elif d is not None and block[res] is not None \
                            and abs(float(d) - block[res]) > 0.051:
                        msgs.append('%s: %s is in pocket_residues at %.2f A, not %s. Quote its '
                                    'closest approach or leave dist_A null.'
                                    % (tag, res, block[res], d))
                elif res not in allowed:
                    msgs.append('%s: cited residue %s is in neither pocket_contacts nor '
                                'pocket_residues' % (tag, res))
                elif pair not in allowed[res]:
                    opts = ', '.join('%s @ %s' % (x[0], x[1]) for x in sorted(allowed[res]))
                    msgs.append('%s: %s is in the table but not with atom %s at %s. The table has: %s'
                                % (tag, res, pair[0], pair[1], opts))
            missing = named - cited_names
            if missing:
                msgs.append('%s: these residues are in your reasoning but not in cited_residues: %s'
                            % (tag, ', '.join(sorted(missing))))

    unlabelled = set(tasks) - seen
    if unlabelled:
        msgs.append('%d task(s) in this packet have no label: %s'
                    % (len(unlabelled), ', '.join(sorted(unlabelled)[:4]) +
                       (' ...' if len(unlabelled) > 4 else '')))

    for n in notes:
        print('note  %s' % n)
    if msgs:
        return fail(msgs)
    print('OK  %d task(s) checked against packets/%s.json' % (len(seen), packet_id))
    print('    The chemistry is not checked here. A pass is not an accept.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
