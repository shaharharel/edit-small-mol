#!/usr/bin/env python
"""Repair the one flag combination that makes a record invisible to every filter.

`is_design_intent: false` with `reason_stated: true` is illegal: by the brief's rule 1 a
stated reason makes a sentence a design intent, so the pair puts a record in neither
`is_design_intent AND reason_stated` nor `NOT is_design_intent`. It disappears. A hand audit
found 9 in one paper; `lit_audit_coverage.py` found 13 more across 4 papers nobody had read,
and then 6 papers in the first 24 of the 100-paper run -- those agents started before the
brief forbade it.

Re-extracting is the wrong fix: the resolution is deterministic, so a post-pass is enough
and costs nothing.

  describes a change  -> it is a rationale ABOUT AN EDIT, so `is_design_intent: true`
  describes no change -> it is a protein/mechanism fact or a narrative with no edit
                         attached, so it belongs in `paper.excluded_counts`, not in records

"Describes a change" is decided the same way the brief decides it: a transformation with a
`from` or `to`, or a change verb in the quote. That test is also what separates a real intent
from a pharmacophore summary -- "the key elements for activity were the 2-acetyl, 4-nitro"
names groups and gives reasoning and describes no change, so it is not an intent.

Nothing is deleted. A moved record goes to `paper.repaired_excluded` with the reason, so the
decision stays auditable and reversible.

Usage:
  python scripts/extraction/lit_repair_flags.py --intents data/lit_extract/intents_100
  python scripts/extraction/lit_repair_flags.py --intents ... --apply
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

CHANGE = re.compile(
    r'\b(replac\w*|substitut\w*|introduc\w*|remov\w*|delet\w*|add\w*|append\w*|swap\w*|'
    r'convert\w*|transform\w*|exchang\w*|modif\w*|instead of|in place of|shorten\w*|'
    r'extend\w*|homolog\w*|cycli[sz]\w*|methylat\w*|acetylat\w*|fluorinat\w*|'
    r'truncat\w*|expand\w*|contract\w*|migrat\w*|reduc\w*\s+to|oxidi[sz]\w*\s+to)\b', re.I)
ARROW = re.compile(r'(->|→|–>|=>)')


def describes_change(rec):
    """Promote ONLY when the transformation itself names a side.

    A change verb in the quote is too weak a signal and promotes the wrong things. On the
    first pass it promoted "The exchange of Val at position 523 with a sterically hindered
    Ile residue causes an additional sub-pocket" -- which is the COX-1 versus COX-2 PROTEIN
    sequence difference, not an edit to a compound. One false promotion of a protein fact
    into the design-intent set is worse than a dozen conservative moves, because the moves
    stay in `repaired_excluded` and remain reversible.

    So a populated `transformation.from` or `.to` is required: that field is about the
    molecule by construction. The verb and arrow tests are kept only to annotate, which
    makes a mistaken move easy to spot in the log.
    """
    tr = rec.get('transformation') or {}
    frm, to = (tr.get('from') or '').strip(), (tr.get('to') or '').strip()
    q = rec.get('quote') or ''
    hint = ''
    if ARROW.search(q):
        hint = ', arrow in quote'
    else:
        m = CHANGE.search(q)
        if m:
            hint = f', change verb {m.group(0)!r}'
    if frm and to:
        return True, 'transformation from+to' + hint
    if frm or to:
        return True, 'transformation one side' + hint
    return False, 'transformation empty -- no compound edit named' + hint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--intents', required=True)
    ap.add_argument('--apply', action='store_true', help='write changes (default: dry run)')
    a = ap.parse_args()

    tally = Counter()
    for f in sorted(Path(a.intents).glob('doc_*.json')):
        try:
            d = json.loads(f.read_text())
        except Exception as e:
            print(f'{f.name}: unreadable, skipped -- {e}')
            tally['unreadable'] += 1
            continue
        key = 'records' if 'records' in d else ('intents' if 'intents' in d else None)
        if not key:
            continue
        recs = d[key]
        bad = [r for r in recs
               if r.get('is_design_intent') is False and r.get('reason_stated') is True]
        # The symmetric case: marked a design intent while describing no change at all.
        # This is the entire residual disagreement between two blind extractors on
        # doc_13343 -- one called the ten CoMFA field-region descriptions design intents
        # because a reason is stated (steric/electrostatic favourability), the other called
        # them context because no change is described and no group is named. The change test
        # decides it: a pharmacophore or field-region description is not an intent, however
        # much reasoning it carries. Same class as "the key elements for activity were the
        # 2-acetyl, 4-nitro" -- names groups, gives reasoning, changes nothing.
        overclaimed = [r for r in recs
                       if r.get('is_design_intent') is True
                       and not describes_change(r)[0]
                       and not (r.get('compounds_named') or [])]
        if not bad and not overclaimed:
            continue
        promoted, moved = [], []
        for r in bad:
            ok, why = describes_change(r)
            if ok:
                r['is_design_intent'] = True
                r['repair_note'] = f'promoted: reason stated and {why}'
                promoted.append(r.get('record_id') or r.get('intent_id'))
            else:
                r['repair_note'] = f'moved out of records: {why}'
                moved.append(r)
        if moved:
            keep = [r for r in recs if r not in moved]
            d[key] = keep
            d.setdefault('paper', {}).setdefault('repaired_excluded', []).extend(moved)
        demoted = []
        for r in overclaimed:
            r['is_design_intent'] = False
            r['repair_note'] = ('demoted: marked a design intent but describes no change '
                                'and names no compound')
            demoted.append(r.get('record_id') or r.get('intent_id'))
        print(f'{f.name:22} {len(bad):3d} illegal -> promoted {len(promoted):3d}, '
              f'moved {len(moved):3d} | {len(demoted):3d} over-claimed -> demoted')
        tally['demoted'] += len(demoted)
        tally['files'] += 1
        tally['illegal'] += len(bad)
        tally['promoted'] += len(promoted)
        tally['moved'] += len(moved)
        if a.apply:
            f.write_text(json.dumps(d, indent=1))

    print('-' * 64)
    print(f"{tally['files']} files, {tally['illegal']} illegal records: "
          f"{tally['promoted']} promoted to design intents, "
          f"{tally['moved']} moved to paper.repaired_excluded; "
          f"{tally['demoted']} over-claimed records demoted to is_design_intent=false")
    if not a.apply:
        print('DRY RUN -- nothing written. Re-run with --apply.')


if __name__ == '__main__':
    main()
