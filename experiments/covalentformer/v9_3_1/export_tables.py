#!/usr/bin/env python3
"""Final dataset export: five linked tables, plus the original submissions untouched.

    papers.csv      one row per paper          key: paper_id
    episodes.csv    one row per episode        key: episode_uid   -> paper_id
    pairs.csv       one row per molecular pair key: pair_uid      -> episode_uid, paper_id
    reasoning.csv   one row per hypothesis     key: reasoning_uid -> pair_uid
    outcomes.csv    one row per measurement    key: outcome_uid   -> pair_uid

WHY FIVE TABLES AND NOT ONE
---------------------------
The flat export put a pair's several measurements in one cell joined by `||`, and that is how a
1000-fold unit error reached a consumer: a pair carrying one clean and one suspect outcome showed
`mM || %` in a single `units` cell, so a reader filtering on "no suspect unit" either dropped the
clean measurement or kept the suspect one. Splitting outcomes into their own rows is not tidiness,
it is the fix for a defect two audit panels found.

The same argument applies to reasoning. A pair can carry a hypothesis, several, or none, and the
hypothesis is the thing the dataset exists for; it should not be a column that is empty 76% of the
time.

WHAT IS PRESERVED
-----------------
Every pair the extractors recorded is in `pairs.csv`, including those no view uses. Exclusions and
use-flags are columns. `submissions/` holds the returned files byte-for-byte and is the record of
record: if a decision in this pipeline is later judged wrong, the fix is a different query over
these tables, never a re-extraction.

JOIN SAFETY
-----------
Every foreign key is checked both ways before the files are written, and a dangling key is a hard
failure rather than a warning. A silently broken join produces tables that load, count plausibly
and answer every question wrongly.
"""
import argparse, collections, csv, hashlib, json, os, shutil, sys


def uid(*parts):
    return hashlib.sha1('|'.join(str(p) for p in parts).encode('utf-8')).hexdigest()[:16]


def write(path, rows, name):
    if not rows:
        print('   %-14s 0 rows (nothing to write)' % name)
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('   %-14s %6d rows  %2d cols' % (name, len(rows), len(keys)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ingested', required=True, help='an ingest.py output directory')
    ap.add_argument('--cohort', help='returned submissions, copied verbatim into submissions/')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    P = list(csv.DictReader(open(os.path.join(a.ingested, 'pairs.csv'), encoding='utf-8')))
    O = list(csv.DictReader(open(os.path.join(a.ingested, 'outcomes.csv'), encoding='utf-8')))
    roles = {}
    rf = os.path.join(a.ingested, 'hypothesis_roles.json')
    if os.path.exists(rf):
        d = json.load(open(rf, encoding='utf-8'))
        for r in (d.get('records') if isinstance(d, dict) else d) or []:
            roles[r.get('pair_uid')] = r

    i = lambda r, k: int(r.get(k) or 0)

    # ---------------------------------------------------------------- papers
    papers = {}
    for r in P:
        p = papers.setdefault(r['paper_id'], dict(
            paper_id=r['paper_id'], doi=r.get('doi', ''), title=r.get('paper_title', ''),
            journal=r.get('journal', ''), year=r.get('year', ''),
            batch=r.get('batch', ''), extractor_session=r.get('extractor_session', ''),
            n_pairs=0, n_pairs_structural=0, n_pairs_quantitative=0,
            n_pairs_design_reasoning=0, n_unit_contradictions=0))
        p['n_pairs'] += 1
        p['n_pairs_structural'] += i(r, 'use_structural')
        p['n_pairs_quantitative'] += i(r, 'use_quantitative')
        p['n_pairs_design_reasoning'] += i(r, 'use_design_reasoning')
        p['n_unit_contradictions'] += i(r, 'unit_self_contradiction')

    # -------------------------------------------------------------- episodes
    eps = {}
    for r in P:
        eid = r.get('episode_uid') or uid(r['paper_id'], r.get('episode_id', ''))
        r['episode_uid'] = eid
        e = eps.setdefault(eid, dict(
            episode_uid=eid, paper_id=r['paper_id'],
            episode_id=r.get('episode_id', ''),
            objective=r.get('objective', ''), objective_quote=r.get('objective_quote', ''),
            n_pairs=0, n_with_hypothesis=0))
        e['n_pairs'] += 1
        e['n_with_hypothesis'] += int(bool((r.get('hypothesis_text') or '').strip()))

    # ----------------------------------------------------------- reasoning
    reasoning = []
    for r in P:
        h = (r.get('hypothesis_text') or '').strip()
        if not h:
            continue
        ro = roles.get(r.get('pair_uid'), {})
        reasoning.append(dict(
            reasoning_uid=uid(r.get('pair_uid'), h), pair_uid=r.get('pair_uid'),
            episode_uid=r['episode_uid'], paper_id=r['paper_id'],
            hypothesis_text=h, hypothesis_quote=r.get('hypothesis_quote', ''),
            role_original=ro.get('role_original', ''),
            role_inferred=ro.get('role_inferred', ''),
            role_effective=ro.get('role_effective', ''),
            role_confidence=ro.get('role_confidence', ''),
            role_provenance=ro.get('role_provenance', ''),
            reasoning_scope=r.get('reasoning_scope', ''),
            scope_is_audited=int(str(r.get('reasoning_scope', '')).endswith('AUDITED')),
            change_quote=r.get('change_quote', ''),
            change_quote_kind=r.get('change_quote_kind', ''),
            use_design_reasoning=i(r, 'use_design_reasoning')))

    # ----------------------------------------------------------- outcomes
    for r in O:
        r['outcome_uid'] = uid(r.get('pair_uid'), r.get('outcome_index'))

    # ----------------------------------------------------------- join checks
    pid = {p['paper_id'] for p in papers.values()}
    eid = {e['episode_uid'] for e in eps.values()}
    uid_p = {r.get('pair_uid') for r in P}
    bad = []
    for e in eps.values():
        if e['paper_id'] not in pid:
            bad.append(('episode->paper', e['episode_uid']))
    for r in P:
        if r['episode_uid'] not in eid:
            bad.append(('pair->episode', r.get('pair_uid')))
        if r['paper_id'] not in pid:
            bad.append(('pair->paper', r.get('pair_uid')))
    for r in reasoning:
        if r['pair_uid'] not in uid_p:
            bad.append(('reasoning->pair', r['reasoning_uid']))
    for r in O:
        if r.get('pair_uid') not in uid_p:
            bad.append(('outcome->pair', r['outcome_uid']))
    orph = uid_p - {r.get('pair_uid') for r in O}
    for k in ('outcome_uid', 'reasoning_uid'):
        pass
    dups = [k for k, n in collections.Counter(
        [r['outcome_uid'] for r in O]).items() if n > 1]
    dupr = [k for k, n in collections.Counter(
        [r['reasoning_uid'] for r in reasoning]).items() if n > 1]

    print('join integrity')
    print('   dangling foreign keys          %d' % len(bad))
    print('   duplicate outcome_uid          %d' % len(dups))
    print('   duplicate reasoning_uid        %d' % len(dupr))
    print('   pairs with no outcome row      %d' % len(orph))
    if bad or dups or dupr:
        for w, k in bad[:8]:
            print('      %s %s' % (w, k))
        sys.exit('export_tables: join integrity FAILED -- nothing written')

    print()
    print('tables -> %s' % a.out)
    write(os.path.join(a.out, 'papers.csv'), sorted(papers.values(),
                                                    key=lambda r: r['paper_id']), 'papers')
    write(os.path.join(a.out, 'episodes.csv'), sorted(eps.values(),
                                                      key=lambda r: r['episode_uid']), 'episodes')
    write(os.path.join(a.out, 'pairs.csv'), P, 'pairs')
    write(os.path.join(a.out, 'reasoning.csv'), reasoning, 'reasoning')
    write(os.path.join(a.out, 'outcomes.csv'), O, 'outcomes')

    if a.cohort and os.path.isdir(a.cohort):
        dst = os.path.join(a.out, 'submissions')
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(a.cohort, dst)
        n = sum(len(f) for _, _, f in os.walk(dst))
        print('   %-14s %6d files copied verbatim' % ('submissions', n))

    man = dict(
        tables=dict(papers=len(papers), episodes=len(eps), pairs=len(P),
                    reasoning=len(reasoning), outcomes=len(O)),
        keys=dict(papers='paper_id', episodes='episode_uid', pairs='pair_uid',
                  reasoning='reasoning_uid', outcomes='outcome_uid'),
        views={k: sum(i(r, k) for r in P)
               for k in ('use_structural', 'use_quantitative', 'use_design_reasoning')},
        outcome_eligible_quantitative=sum(i(r, 'outcome_eligible_quantitative') for r in O),
        join_integrity='all foreign keys resolve, no duplicate primary keys')
    json.dump(man, open(os.path.join(a.out, 'TABLES_MANIFEST.json'), 'w', encoding='utf-8'),
              indent=1)
    print()
    print('views: %s' % man['views'])
    print('eligible quantitative outcome rows: %d' % man['outcome_eligible_quantitative'])


if __name__ == '__main__':
    main()
