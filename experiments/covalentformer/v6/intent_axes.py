#!/usr/bin/env python3
"""Does the sentence state a DESIGN INTENT -- and is that intent specific and grounded?

    python intent_axes.py GEN.jsonl [GEN.jsonl ...]        # one row per arm
    python intent_axes.py --self-test                      # prove the detector can fire both ways

WHY THIS COLUMN EXISTS. Every arm before g_labeled_intent was trained on sentences that DESCRIBE
an edit: which group moved, which residue it sat near, how far. The intent round added the clause
those sentences never had -- what the edit is TRYING TO ACHIEVE ("to pick up the GLU115 carboxylate",
"pre-empting S-oxidation of that sulfur"). The existing table cannot see that difference: a sentence
with no purpose clause at all can score 1.000 on groundedness, validity and attribution, because
every one of those axes asks about the chemistry a sentence names, never about whether it says why.
So the arm trained to state intent and the arm trained not to are indistinguishable in the table
that is supposed to compare them. These three axes are the missing column.

WHAT EACH AXIS IS, AND WHAT IT IS NOT

  intent_stated     The sentence contains an explicit purpose clause: a goal marker (an infinitive
                    of purpose, a purposive gerund, or a modal of expectation) attached to a verb
                    of design intent. "Replacing the nitrogen with carbon SHOULD REMOVE that polar
                    contact" states one; "the nitrogen sits 3.5 A from SER92.CA" does not.

  intent_specific   Of the sentences that state an intent, those whose intent names something
                    CHECKABLE -- a residue, an atom name, a distance, or a named physicochemical
                    property -- rather than a generic aspiration. "to improve potency" is an intent
                    but not a specific one; "to reach the GLU115 carboxylate" is both.

  intent_grounded   Of the intents that name a residue, those whose named residue is a real row of
                    THAT PAIR'S OWN input contact table. This is the intent-clause counterpart of
                    the groundedness column, and it is the only one of the three that can be wrong
                    rather than merely absent.

  THIS IS A PROXY, AND IT IS NECESSARY-NOT-SUFFICIENT. It is lexical: it detects the SHAPE of a
  purpose clause, not whether the purpose is good chemistry. A sentence can state a specific,
  grounded, perfectly useless intent and score 1.000 on all three. Whether an intent is USEFUL is
  a chemist question and is asked as one, in the panel (`intent_is_useful`), exactly as `grounded`
  is kept beside the chemists' `sensible`/`reasoning` rather than standing in for them. Quote these
  three as "does the model do the new thing at all", never as "does it do it well".

  AND IT IS DIRECTIONAL BY CONSTRUCTION. An arm never trained on intent should score near zero on
  intent_stated, which is the point: the floor is the control's score, not 0. A difference here is
  only evidence that the intent training changed the output distribution the way it was meant to.
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# A verb that, in a purpose clause, expresses what the edit is FOR. Deliberately narrow: the
# alternative -- treating any infinitive as purposive -- matches "appears to be", "seems to sit"
# and every other descriptive "to", which would put intent_stated near 1.0 on arms that state none.
GOAL_VERB = (r'(?:gain|pick\s*up|form|make|add|introduce|install|place|position|reach|extend|grow|'
             r'fill|occupy|engage|contact|target|exploit|probe|access|displace|replace|remove|'
             r'break|block|avoid|prevent|escape|pre-?empt|relieve|reduce|lower|decrease|weaken|'
             r'increase|raise|improve|strengthen|boost|enhance|gain|restore|retain|keep|preserve|'
             r'maintain|protect|shield|mask|tune|modulate|shift|rigidify|constrain|lock|free|'
             r'open|close|satisfy|complement|mimic|disrupt|abolish|attenuate|minimise|minimize|'
             r'maximise|maximize|offset|compensate|balance|trade|exchange|swap|probe|test|explore)')

# The three grammatical shapes a stated intent takes in this corpus.
PURPOSE = [
    # infinitive of purpose, incl. "in order to", "so as to", "with the aim of ...ing"
    re.compile(r'\b(?:in\s+order\s+to|so\s+as\s+to|to)\s+(?:also\s+|further\s+|better\s+|then\s+)?'
               + GOAL_VERB + r'\b', re.I),
    # purposive gerund: "targeting the acidic face", "pre-empting S-oxidation"
    re.compile(r'\b' + GOAL_VERB + r'(?:e)?ing\b', re.I),
    # modal of expectation: "should remove", "is expected to pick up", "intended/designed to"
    re.compile(r'\b(?:should|would|will|may|might|could|is\s+expected\s+to|are\s+expected\s+to|'
               r'intended\s+to|designed\s+to|aims?\s+to|aimed\s+at|hoping\s+to|seeks?\s+to|'
               r'in\s+the\s+hope\s+of|with\s+the\s+aim\s+of)\s+(?:also\s+|further\s+|better\s+)?'
               + GOAL_VERB + r'(?:e)?(?:ing)?\b', re.I),
    # "targets X" / "to target X" as a finite verb of intent
    re.compile(r'\btargets?\b', re.I),
]

# A named physicochemical or pharmacological property counts as a checkable object of intent even
# with no residue attached: "raising polarity on the tail" is specific about WHAT it changes.
PROPERTY = re.compile(
    r'\b(?:potency|affinity|selectivity|solubility|permeabilit\w*|polarit\w*|lipophilicit\w*|'
    r'logd|logp|pka|clearance|metabolic\s+stabilit\w*|microsomal|oxidation|dealkylation|'
    r'glucuronidation|half-?life|exposure|hERG|cyp\w*|plasma|efflux|desolvation|strain|'
    r'conformation\w*|rigidit\w*|flexibilit\w*|sterics?|steric\s+clash|clash|occupanc\w*|'
    r'packing|hydrophobic\w*|hydrophilic\w*|h-?bond\w*|hydrogen\s+bond\w*|halogen\s+bond\w*|'
    r'pi-?stack\w*|cation-?pi|salt\s+bridge|electrostatic\w*|dipole|basicit\w*|acidit\w*|'
    r'tpsa|molecular\s+weight|ligand\s+efficiency|reactivit\w*|electrophilicit\w*|'
    r'covalent\s+bond|warhead|vector|growth\s+vector|exit\s+vector|contact)\b', re.I)

RESIDUE = re.compile(r'\b([A-Z]{3})\s*(\d{1,4})\b')
ATOMNAME = re.compile(r'\b[A-Z]{3}\s*\d{1,4}\.([A-Z]{1,3}\d?)\b')
DISTANCE = re.compile(r'\d+\.\d+\s*(?:A|Å|angstrom)', re.I)
SMILES_LINE = re.compile(r'^\s*SMILES\s*:', re.I | re.M)


def prose(text):
    """The sentence only -- never the SMILES line, which carries no intent and can match letters."""
    t = text or ''
    m = SMILES_LINE.search(t)
    if m:
        t = t[:m.start()]
    return t.strip()


def intent_clause(sent):
    """The earliest purpose match and the rest of the sentence after it: the clause to judge.

    Returning a SPAN rather than a boolean is what makes this auditable -- `--dump` prints the
    clause the score was based on, so a wrong rate can be traced to a wrong match instead of
    being taken on faith.
    """
    best = None
    for rx in PURPOSE:
        m = rx.search(sent)
        if m and (best is None or m.start() < best.start()):
            best = m
    if best is None:
        return None
    return sent[best.start():]


def score_sentence(sent, table_residues):
    """-> dict for ONE sentence. `stated` gates the other two, which are None when not stated."""
    s = prose(sent)
    clause = intent_clause(s)
    out = {'stated': clause is not None, 'clause': clause, 'specific': None,
           'grounded': None, 'named': []}
    if clause is None:
        return out
    res = [''.join(t) for t in RESIDUE.findall(clause)]
    out['named'] = sorted(set(res))
    out['specific'] = bool(res or ATOMNAME.search(clause) or DISTANCE.search(clause)
                           or PROPERTY.search(clause))
    if res and table_residues is not None:
        # table_residues MUST be None, never [], when no table is available. An empty set would
        # score every named residue ungrounded and report a confident 0.000 -- which is exactly
        # what the first build of this file did, against rows whose measured groundedness was
        # 0.982. An axis with no evidence reports None and is printed as '-'.
        tbl = {r.upper().replace(' ', '') for r in table_residues}
        out['grounded'] = all(r.upper() in tbl for r in res)
    return out


def table_of(row, field=None):
    """The residues that pair's own input contact table contains -- or None if unknowable.

    `eval_sft.py` writes the full list under `table_residues` on some builds and, on others, only
    its LENGTH as `n_table_residues`. In the second case `grounded_residues` stands in: it is the
    subset of the GENERATED sentence's residues that the evaluator resolved against the real
    table, so a residue the generation names and that is absent from it is, by that column's own
    definition, not in the table. Same join as the groundedness column.

    That substitute is only valid for the generated sentence. `grounded_residues` says nothing
    about residues named by `reference_sentence`, so scoring another field with it would charge
    the reference for residues it was never checked against -- any field but the generation gets
    the real table or nothing.
    """
    if isinstance(row.get('table_residues'), list):
        return row['table_residues']
    if field in (None, 'gen_sentence', 'completion') and isinstance(row.get('grounded_residues'),
                                                                   list):
        return row['grounded_residues']
    return None


def score_arm(path, field=None):
    """`field` reads a different sentence column from the same rows -- `reference_sentence` scores
    the HUMAN g2-era label on exactly the rows the model answered. That is the no-intent floor,
    measured on identical prompts by identical code, and it needs no second model run."""
    n = stated = spec = gr_ok = gr_n = 0
    rows = []
    for line in open(path):
        r = json.loads(line)
        if field:
            sent = r.get(field) or ''
        else:
            sent = r.get('gen_sentence') or r.get('completion') or ''
        sc = score_sentence(sent, table_of(r, field))
        n += 1
        stated += sc['stated']
        if sc['stated']:
            spec += bool(sc['specific'])
            if sc['grounded'] is not None:
                gr_n += 1
                gr_ok += bool(sc['grounded'])
        rows.append((r.get('pair'), sc))
    return {'arm': (os.path.basename(os.path.dirname(path)) + ('/' + field if field else '')),
            'path': path, 'field': field, 'n': n,
            'intent_stated': stated / n if n else None,
            'intent_specific': spec / stated if stated else None,
            'intent_grounded': gr_ok / gr_n if gr_n else None,
            'n_stated': stated, 'n_grounded_measurable': gr_n}, rows


SELF_TEST = [
    # (sentence, table residues, expect stated, expect specific, expect grounded)
    ('Replacing the pyridine nitrogen near SER92.CA at 3.53 A with carbon should remove that '
     'polar contact.', ['SER92', 'CYS95'], True, True, None),
    ('The cyclobutane is expanded to a piperidine whose new ring NH targets the acidic GLU115 '
     'face.', ['GLU115', 'PHE119'], True, True, True),
    ('The cyclobutane is expanded to a piperidine whose new ring NH targets the acidic GLU999 '
     'face.', ['GLU115', 'PHE119'], True, True, False),
    ('The thioether was oxidised to the sulfone, pre-empting S-oxidation of that sulfur.',
     ['CYS38'], True, True, None),
    ('A methyl is added to improve potency.', ['CYS38'], True, True, None),
    ('The nitrogen sits 3.53 A from SER92.CA and the chloroacetamide is unchanged.',
     ['SER92'], False, None, None),
    ('A para-chloro is added to the anilide ring.', ['PHE119'], False, None, None),
    ('The ligand appears to be bound in the same orientation as before.', ['CYS38'],
     False, None, None),
    # No table available. grounded MUST be None, not False: the first build of this file passed
    # [] here and reported a confident intent_grounded 0.000 on rows whose measured groundedness
    # was 0.982. These two cases are the regression test for that.
    ('The ring NH targets the acidic GLU115 face.', None, True, True, None),
    ('A methyl is added to reach GLU115.', [], True, True, False),
]


def self_test():
    """A detector that reports a rate must be shown to report BOTH values on known input.

    Three of these cases are negatives and one is a planted wrong residue. A build where the
    negatives come back `stated` has a lexicon matching ordinary description; a build where the
    planted residue comes back grounded has lost its table join. Either way the rates in the
    report would be meaningless, and this is the only thing that would say so.
    """
    bad = 0
    for sent, tbl, e_st, e_sp, e_gr in SELF_TEST:
        sc = score_sentence(sent, tbl)
        got = (sc['stated'], sc['specific'], sc['grounded'])
        ok = got == (e_st, e_sp, e_gr)
        bad += not ok
        print('  %-7s stated=%-5s specific=%-5s grounded=%-5s  %s'
              % ('OK' if ok else 'FAIL', got[0], got[1], got[2], sent[:72]))
        if not ok:
            print('          expected stated=%s specific=%s grounded=%s' % (e_st, e_sp, e_gr))
    print('\nself-test: %d/%d cases as expected' % (len(SELF_TEST) - bad, len(SELF_TEST)))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gens', nargs='*')
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--dump', type=int, default=0,
                    help='print this many extracted intent clauses per arm, for audit')
    ap.add_argument('--field', default=None,
                    help='score this sentence column instead of the generation, e.g. '
                         'reference_sentence -- the human no-intent floor on the same rows')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    if a.self_test:
        sys.exit(self_test())
    if not a.gens:
        ap.error('give at least one generations.jsonl, or --self-test')

    recs = []
    print('%-26s %-5s %-14s %-16s %-16s' %
          ('arm', 'n', 'intent_stated', 'intent_specific', 'intent_grounded'))
    print('-' * 82)
    for p in a.gens:
        rec, rows = score_arm(p, a.field)
        recs.append(rec)
        f = lambda v: '-' if v is None else '%.3f' % v           # noqa: E731
        print('%-26s %-5d %-14s %-16s %-16s'
              % (rec['arm'], rec['n'], f(rec['intent_stated']), f(rec['intent_specific']),
                 f(rec['intent_grounded'])))
        shown = 0
        for pid, sc in rows:
            if shown >= a.dump:
                break
            if sc['stated']:
                print('    %-22s %s' % (pid, sc['clause'][:110]))
                shown += 1
    print('\nintent_specific and intent_grounded are conditional: specific is OF the stated ones,')
    print('grounded is OF the stated ones that name a residue (n shown in the JSON).')
    if a.out:
        json.dump(recs, open(a.out, 'w'), indent=1)
        print('wrote %s' % a.out)


if __name__ == '__main__':
    main()
