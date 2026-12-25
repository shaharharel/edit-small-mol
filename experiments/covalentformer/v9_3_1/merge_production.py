#!/usr/bin/env python3
"""Merge per-batch tables into one production dataset: resolve structures, assign roles, dedup.

Run once every batch has been built by `build_tables.py`.

    1 concatenate   every batch's tables, keys checked for collision
    2 structures    resolve compound labels to SMILES from the internal answer key
    3 roles         assign primary / duplicate reading GLOBALLY, across batch boundaries
    4 dedup         structural identity, carrying provenance
    5 eligibility   use-flags and exclusion reasons, nothing deleted

STRUCTURE RESOLUTION IS A JOIN ON LABELS, AND LABELS ARE MESSY
--------------------------------------------------------------
The answer key maps a paper's own compound labels to SMILES. Three things make the join fail in
ways that look like missing data:

  * the key is indexed by BARE ChEMBL doc id ('71505'), the tables by 'doc_71505'
  * a label is written '19, DSM214' in one place and '19' in the other
  * one label can map to several structures, which is not a resolution but an ambiguity

Exact match is tried first, then a normalised form, and a label with multiple candidate structures
is recorded as `ambiguous` rather than silently resolved to the first one. A pair is only
`use_structural` when BOTH endpoints resolve unambiguously.
"""
import argparse, ast, collections, csv, glob, json, os, re, sys

KEYS = dict(readings='reading_uid', papers='paper_id', episodes='episode_uid',
            hypotheses='hypothesis_uid', pair_hypotheses='association_uid',
            pairs='pair_uid', outcomes='outcome_uid')


def load(p):
    return list(csv.DictReader(open(p, encoding='utf-8'))) if os.path.exists(p) else []


def write(p, rows):
    if not rows:
        print('   %-18s 0 rows' % os.path.basename(p))
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(p, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print('   %-18s %7d rows  %2d cols' % (os.path.basename(p), len(rows), len(keys)))


def canon(s):
    if not s:
        return ''
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog('rdApp.*')
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m) if m else s
    except Exception:
        return s


def short(x):
    """A compound label reduced to the token a paper numbers its compounds by."""
    x = re.split(r'[,;/]', (x or '').strip())[0]
    return re.sub(r'\s+', '', x).lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--batch-dirs', nargs='+', required=True)
    ap.add_argument('--answer-key', required=True)
    ap.add_argument('--assignments', help='assignments/ dir from the production draw')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # ------------------------------------------------------------- 1 concatenate
    print('--- concatenate %d batch(es) ---' % len(a.batch_dirs))
    T = {t: [] for t in KEYS}
    for d in a.batch_dirs:
        for t in KEYS:
            T[t] += load(os.path.join(d, '%s.csv' % t))
    for t, k in KEYS.items():
        dup = [x for x, n in collections.Counter(r[k] for r in T[t]).items() if n > 1]
        if dup and t not in ('papers', 'hypotheses'):
            sys.exit('merge: duplicate %s in %s, e.g. %r' % (k, t, dup[0]))
        print('   %-18s %7d rows%s' % (t, len(T[t]),
                                       '  (%d repeated key, merged below)' % len(dup)
                                       if dup else ''))

    # papers and hypotheses legitimately repeat across batches: collapse them
    for t, acc in (('papers', ()), ('hypotheses', ('n_episodes', 'n_pair_associations'))):
        by = {}
        for r in T[t]:
            o = by.get(r[KEYS[t]])
            if o is None:
                by[r[KEYS[t]]] = dict(r)
            else:
                for f in acc:
                    o[f] = str(int(o.get(f) or 0) + int(r.get(f) or 0))
                o['batch'] = ';'.join(sorted(set((o.get('batch', '') + ';'
                                                  + r.get('batch', '')).strip(';').split(';'))))
        T[t] = list(by.values())
        print('   %-18s %7d after collapsing repeats' % (t, len(T[t])))

    # --------------------------------------------------------------- 2 structures
    # USE THE ESTABLISHED MAPPER. An earlier version of this script built its own lookup that
    # lowercased labels and split them on commas. That is not a harmless normalisation: compound
    # labels are CASE-SENSITIVE, and doc_16893 prints both `7l` and `7L` as different compounds
    # with different structures. The production mapper refuses an ambiguous case-collision for
    # exactly that reason; a case-folding lookup silently hands `7L` the molecule belonging to
    # `7l`. Resolution therefore goes through export_review_package.smiles_for() and its index,
    # unchanged, so this merge cannot diverge from what the review package did.
    print('\n--- resolve structures (established mapper) ---')
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import export_review_package as ERP
    keyidx = ERP.answer_key(a.answer_key)
    print('   answer key index spellings: %d' % len(keyidx))

    cache, stat = {}, collections.Counter()

    def resolve(pid, label):
        s = ERP.smiles_for(keyidx, pid, label)
        if not s:
            d = keyidx.get(pid) or keyidx.get(pid.replace('doc_', '')) or {}
            return '', ('paper_not_in_key' if not d else 'label_not_resolved')
        if s not in cache:
            cache[s] = canon(s)
        return cache[s], 'resolved'

    for r in T['pairs']:
        ps, b1 = resolve(r['paper_id'], r['before_label'])
        qs, b2 = resolve(r['paper_id'], r['after_label'])
        r['parent_smiles'], r['product_smiles'] = ps, qs
        r['parent_resolution'], r['product_resolution'] = b1, b2
        ok = bool(ps and qs)
        r['structures_resolved'] = int(ok)
        # a transformation whose two endpoints are the same molecule is a NULL EDIT, not a pair
        r['null_edit'] = int(bool(ps) and ps == qs)
        stat['both' if ok else 'parent_only' if ps else 'product_only' if qs else 'neither'] += 1
        stat['reason_' + b1] += 1
        stat['reason_' + b2] += 1
        stat['null_edit'] += r['null_edit']
    print('   pairs with both endpoints resolved: %d of %d (%.1f%%)'
          % (stat['both'], len(T['pairs']), 100.0 * stat['both'] / max(1, len(T['pairs']))))
    print('   null edits (parent == product): %d' % stat['null_edit'])
    for k in sorted(stat):
        if k.startswith('reason_'):
            print('      %-34s %7d endpoint(s)' % (k[7:], stat[k]))

    # -------------------------------------------------------------------- 3 roles
    # DETERMINISTIC, FROM THE ASSIGNMENT MANIFEST. The primary reading of a duplicated paper is
    # its occurrence in the LOWEST-numbered session that was assigned it. That is fixed before
    # extraction ran, so it cannot depend on which batch happened to arrive first, nor on which
    # reading turned out richer -- choosing the fuller reading would bias every yield statistic
    # upward and make the duplicate comparison measure the selection, not the extractors.
    #
    # FALLBACK, RECORDED: if the manifest primary did not pass the checker and the other reading
    # did, the passing one becomes primary and the substitution is written to
    # PRIMARY_FALLBACKS.json. Nothing is silently promoted.
    print('\n--- assign reading roles from the assignment manifest ---')
    assign = {}
    if a.assignments:
        for fn in sorted(os.listdir(a.assignments)):
            if not fn.endswith('.json'):
                continue
            j = json.load(open(os.path.join(a.assignments, fn), encoding='utf-8'))
            for pap in j.get('papers') or []:
                assign.setdefault(pap, []).append(j.get('session', os.path.splitext(fn)[0]))
        print('   manifest: %d paper(s), %d with more than one session'
              % (len(assign), sum(1 for v in assign.values() if len(v) > 1)))

    def session_of(r):
        """The archive that produced a reading IS its session: extractor_NNN <-> sNNN."""
        arch = os.path.basename(os.path.dirname(r.get('source_file', '') or ''))
        m = re.search(r'(\d+)$', arch or '')
        return 's%03d' % int(m.group(1)) if m else ''

    for r in T['readings']:
        r['session'] = session_of(r)
    rows, fallbacks = T['readings'], []
    by_paper = collections.defaultdict(list)
    for r in rows:
        by_paper[r['paper_id']].append(r)
    for pap, rs in by_paper.items():
        order = assign.get(pap) or []
        rank = {s: i for i, s in enumerate(sorted(order))}
        rs.sort(key=lambda r: (rank.get(r['session'], 99), r['session'], r['reading_uid']))
        chosen = rs[0]
        if (len(rs) > 1 and chosen.get('checker_status') != 'passed'):
            better = [x for x in rs[1:] if x.get('checker_status') == 'passed']
            if better:
                fallbacks.append(dict(paper_id=pap,
                                      manifest_primary_session=chosen['session'],
                                      manifest_primary_status=chosen.get('checker_status'),
                                      used_session=better[0]['session'],
                                      reason='manifest primary did not pass the checker'))
                chosen = better[0]
        for r in rs:
            r['reading_role'] = 'primary' if r is chosen else 'duplicate'
            r['reading_role_basis'] = ('assignment_manifest_lowest_session'
                                       if r is chosen and not any(
                                           f['paper_id'] == pap for f in fallbacks)
                                       else 'fallback_to_passing_duplicate'
                                       if r is chosen else 'not_primary')
    role_of = {r['reading_uid']: r['reading_role'] for r in rows}
    nd = sum(1 for r in rows if r['reading_role'] == 'duplicate')
    print('   %d reading(s), %d paper(s): %d primary, %d duplicate'
          % (len(rows), len(by_paper), len(rows) - nd, nd))
    print('   fallbacks to a passing duplicate: %d' % len(fallbacks))
    json.dump(fallbacks, open(os.path.join(a.out, 'PRIMARY_FALLBACKS.json'), 'w',
                              encoding='utf-8'), indent=1)
    for t in ('episodes', 'pairs', 'outcomes', 'pair_hypotheses'):
        for r in T[t]:
            if r.get('reading_uid') in role_of:
                r['reading_role'] = role_of[r['reading_uid']]

    # ------------------------------------------------------------------- 4 dedup
    print('\n--- structural deduplication ---')
    seen_id, n = {}, collections.Counter()
    for r in sorted(T['pairs'], key=lambda x: (x.get('batch', ''), x['pair_uid'])):
        if r['parent_smiles'] and r['product_smiles']:
            ident = '%s>>%s' % (r['parent_smiles'], r['product_smiles'])
            r['dedup_basis'] = 'structure'
        else:
            ident = '%s|%s>>%s' % (r['paper_id'], short(r['before_label']),
                                   short(r['after_label']))
            r['dedup_basis'] = 'label_within_paper_only'
        r['pair_identity'] = ident
        first = seen_id.get(ident)
        if first is None:
            seen_id[ident] = dict(batch=r.get('batch', ''), pair_uid=r['pair_uid'])
            r['duplicate_status'] = 'first'
            r['first_seen_batch'] = r.get('batch', '')
            r['first_seen_pair_uid'] = r['pair_uid']
        else:
            r['duplicate_status'] = ('dup_in_batch' if first['batch'] == r.get('batch', '')
                                     else 'dup_of_earlier_batch')
            r['first_seen_batch'] = first['batch']
            r['first_seen_pair_uid'] = first['pair_uid']
        n[r['duplicate_status']] += 1
        n[r['dedup_basis']] += 1
    print('   %s' % dict(n))
    print('   distinct transformations: %d' % len(seen_id))

    # -------------------------------------------------------------- 5 eligibility
    print('\n--- eligibility ---')
    oc = collections.defaultdict(lambda: dict(n=0, clean=0))
    for o in T['outcomes']:
        d = oc[o['pair_uid']]
        d['n'] += 1
        if (o['outcome_kind'] == 'numerical_comparison'
                and not int(o.get('unit_suspect') or 0)
                and not int(o.get('value_suspect') or 0)):
            d['clean'] += 1
    ustat = {r['reading_uid']: r.get('checker_status', 'unknown') for r in T['readings']}
    f = collections.Counter()
    for r in T['pairs']:
        d = oc.get(r['pair_uid'], dict(n=0, clean=0))
        r['n_outcomes'] = d['n']
        r['n_outcomes_eligible'] = d['clean']
        r['checker_status'] = ustat.get(r.get('reading_uid'), 'unknown')
        syn = (r.get('relationship_type') or '') == 'synthetic_relationship'
        res = bool(r['structures_resolved'] == 1)
        reasons = []
        if not res:
            reasons.append('structure_unresolved')
        if syn:
            reasons.append('synthetic_precursor')
        if not d['clean']:
            reasons.append('no_eligible_outcome')
        if r['checker_status'] != 'passed':
            reasons.append('checker_' + r['checker_status'])
        if r.get('reading_role') != 'primary':
            reasons.append('duplicate_reading')
        r['exclusion_reasons'] = ';'.join(reasons)
        if int(r.get('null_edit') or 0):
            reasons.append('null_edit')
        r['use_structural'] = int(res and not int(r.get('null_edit') or 0)
                                  and r['checker_status'] == 'passed'
                                  and r.get('reading_role') == 'primary')
        r['use_quantitative'] = int(r['use_structural'] and d['clean'] > 0 and not syn)
        r['use_design_reasoning'] = 0            # filled below from associations
        for k in ('use_structural', 'use_quantitative'):
            f[k] += r[k]
    with_h = {x['pair_uid'] for x in T['pair_hypotheses']}
    for r in T['pairs']:
        r['use_design_reasoning'] = int(r['use_quantitative'] and r['pair_uid'] in with_h)
        f['use_design_reasoning'] += r['use_design_reasoning']
    print('   %s' % dict(f))

    print('\n--- write ---')
    for t in KEYS:
        write(os.path.join(a.out, '%s.csv' % t), T[t])
    json.dump(dict(tables={t: len(T[t]) for t in KEYS},
                   structures=dict(stat), dedup=dict(n), views=dict(f),
                   distinct_transformations=len(seen_id)),
              open(os.path.join(a.out, 'MERGE_MANIFEST.json'), 'w', encoding='utf-8'), indent=1)
    print('\nmerged -> %s' % a.out)


if __name__ == '__main__':
    main()
