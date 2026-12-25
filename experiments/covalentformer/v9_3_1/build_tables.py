#!/usr/bin/env python3
"""Build the linked production tables from the ORIGINAL SUBMISSIONS.

    readings.csv          one row per reading        key: reading_uid
    papers.csv            one row per paper          key: paper_id
    episodes.csv          one row per episode        key: episode_uid
    hypotheses.csv        one row per UNIQUE hypothesis
    pair_hypotheses.csv   pair <-> hypothesis associations
    pairs.csv             one row per molecular pair key: pair_uid
    outcomes.csv          one row per measurement    key: outcome_uid

WHY THIS REPLACES THE PAIR-DERIVED VERSION
------------------------------------------
The first build derived episodes from the pair table, so an episode that recorded no pair simply
did not exist: 621 episodes in the submissions became 489 rows, and the **100 episodes with no
`pair_changes` vanished**. Those are not empty records. An episode with an objective, a hypothesis
and no pair is a design intention the paper states and does not act on in a matched pair -- which
is evidence about the literature, not a gap in the extraction. Deriving a parent table from a child
table loses every parent without children; the submissions are the only safe source.

THREE DISTINCTIONS THE FLAT BUILD CONFLATED
-------------------------------------------
**A unique hypothesis is not a pair-hypothesis association.** One hypothesis stated once in a paper
can attach to thirty pairs. Counting the associations and calling them hypotheses inflates the
dataset's central quantity thirtyfold. `hypotheses.csv` holds each distinct hypothesis once;
`pair_hypotheses.csv` holds the associations. Both counts are real; they answer different
questions, and only the first describes how much reasoning the literature actually supplied.

**SEM is not SD.** This population recorded `sem_before`/`sem_after` (33/29 values) and **no
`reported_sd_*` field at all**. They are kept in separate columns and never pooled: SEM = SD/sqrt(n)
and n is not recorded, so no conversion is possible. A column that merges them silently understates
dispersion by a factor nobody can recover.

**A placeholder is not an outcome.** 226 `pair_changes` carry no outcome at all, and more carry an
outcome record with no value at either endpoint. `outcome_is_placeholder` marks them. They are kept
because their absence is itself a finding -- a pair the extractor identified but could not measure.

DUPLICATE READINGS
------------------
Papers read twice have two submissions. `readings.csv` marks one `primary` and one `duplicate`
(first by sorted path, deterministically). Every other table carries `reading_uid`, so the primary
dataset is one filter away and the duplicate readings stay available for agreement measurement
instead of being averaged, dropped, or silently double-counted.
"""
import argparse, collections, csv, glob, hashlib, json, os, re, sys


def uid(*parts):
    return hashlib.sha1('|'.join('' if p is None else str(p)
                                 for p in parts).encode('utf-8')).hexdigest()[:16]


def norm(s):
    if s is None:
        return ''
    if isinstance(s, (list, tuple)):
        return ' | '.join(norm(x) for x in s if norm(x))
    if isinstance(s, dict):
        return norm(s.get('text') or s.get('quote') or '')
    return re.sub(r'\s+', ' ', str(s)).strip()


def tq(v):
    """Split a {text, quote} field into its claim and its evidence.

    objective, hypothesis and strategy each carry BOTH a paraphrase and the span it came from.
    Flattening them to one string throws the evidence away, and the evidence is what lets a
    reviewer check the claim against the paper. They stay in separate columns.
    """
    if isinstance(v, dict):
        return norm(v.get('text')), norm(v.get('quote'))
    return norm(v), ''


def write(path, rows, name):
    if not rows:
        print('   %-18s 0 rows' % name)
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
    print('   %-18s %6d rows  %2d cols' % (name, len(rows), len(keys)))


def _unused_hyp_text(h):
    """An episode's hypothesis as one comparable string, or '' when the container is empty.

    The container is often present and empty, which is why `hypothesis` cannot be tested for
    truthiness: 522 episodes once counted as hypothesis-bearing because `{}` is a dict. Only a
    non-empty VALUE counts.
    """
    if not isinstance(h, dict):
        return norm(h)
    for k in ('text', 'hypothesis', 'statement', 'claim'):
        if norm(h.get(k)):
            return norm(h[k])
    vals = [norm(v) for v in h.values() if isinstance(v, str) and norm(v)]
    return ' '.join(vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cohort', required=True, help='returned submissions (*__a.json)')
    ap.add_argument('--ingested', help='an ingest.py dir, to join structures and eligibility')
    ap.add_argument('--tasks', help='packet dir, for bibliographic metadata')
    ap.add_argument('--status-csv', help="the run's timing_and_status.csv, for checker status")
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', default='')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(a.cohort, '**', '*__a.json'), recursive=True))
    if not files:
        sys.exit('no submissions under %s' % a.cohort)

    # A reading that exhausted its checker retries still produced a submission. It is INGESTED
    # and marked, never silently mixed into the dataset: 99 of 3,150 production readings carry
    # outstanding checker errors, and a consumer must be able to exclude them by filter rather
    # than discover them by surprise. A zero-error checker result is also not a certificate of
    # scientific completeness -- the run's own README says so -- which is why this column records
    # what the checker found and nothing more.
    status = {}
    if a.status_csv and os.path.exists(a.status_csv):
        tf = lambda v: str(v).strip().lower() == 'true'
        for r in csv.DictReader(open(a.status_csv, encoding='utf-8')):
            k = (r.get('archive'), r.get('paper'))
            status[k] = dict(
                checker_status=('excluded' if tf(r.get('excluded')) else
                                'passed' if tf(r.get('passed')) else
                                'exhausted_retries' if tf(r.get('exhausted')) else 'unknown'),
                checker_errors=r.get('errors', ''), checker_warnings=r.get('warnings', ''),
                attempts=r.get('attempts', ''), first_pass=r.get('first_pass', ''),
                exclusion_reason=r.get('reason', ''),
                operator_interventions=r.get('operator_interventions', ''),
                run_batch=r.get('batch', ''), model=r.get('model', ''))
        print('checker status loaded for %d reading(s)' % len(status))

    tasks_meta = {}
    if a.tasks:
        for tf in glob.glob(os.path.join(a.tasks, '*.json')):
            try:
                t = json.load(open(tf, encoding='utf-8'))
            except Exception:
                continue
            pid = os.path.splitext(os.path.basename(tf))[0]
            m = t.get('paper') if isinstance(t.get('paper'), dict) else t
            tasks_meta[pid] = dict(
                doi=m.get('doi', ''), title=m.get('title', ''),
                journal=m.get('journal', ''), year=m.get('year', ''))
        print('paper metadata loaded for %d packet(s)' % len(tasks_meta))

    # ----------------------------------------------------------------- readings
    by_paper = collections.defaultdict(list)
    for f in files:
        by_paper[os.path.basename(f).split('__')[0]].append(f)
    readings, which = [], {}
    for pid, fs in sorted(by_paper.items()):
        for n, f in enumerate(sorted(fs)):
            # The identity of a reading is its SOURCE FILE, not its index within this batch.
            # Index-based uids collide across batches: the 150 duplicated papers are assigned to
            # different sessions by design, those sessions land in different batches, and both
            # readings then hash to uid(paper, 0). Merging dropped the second as already-present
            # -- silently deleting exactly the duplicate readings that exist to measure agreement.
            rel = os.path.relpath(f, a.cohort)
            ru = uid(pid, a.batch, rel)
            # `reading_role` here is provisional, scoped to this batch. The authoritative role is
            # assigned at merge time across every batch, since this batch cannot know whether an
            # earlier one already holds a reading of the same paper.
            which[f] = (ru, pid, 'primary' if n == 0 else 'duplicate')
            readings.append(dict(
                reading_uid=ru, paper_id=pid,
                reading_role='primary' if n == 0 else 'duplicate',
                reading_role_scope='provisional_within_batch',
                reading_index=n, n_readings_for_paper=len(fs),
                extractor_session=os.path.basename(os.path.dirname(os.path.dirname(f))),
                source_file=os.path.relpath(f, a.cohort), batch=a.batch,
                **status.get((os.path.basename(os.path.dirname(f)), pid),
                             dict(checker_status='unknown'))))

    # ------------------------------------------------- episodes, hypotheses, pairs
    papers, episodes, hypos, assoc, pairs, outs = {}, [], {}, [], [], []
    for f in files:
        ru, pid, role = which[f]
        d = json.load(open(f, encoding='utf-8'))
        # `paper` in a submission is the doc id, not a metadata object: bibliographic fields
        # live in the task packet, which is why --tasks is read for them rather than invented.
        meta = tasks_meta.get(pid, {})
        papers.setdefault(pid, dict(
            paper_id=pid, doi=meta.get('doi', ''), title=norm(meta.get('title')),
            journal=meta.get('journal', ''), year=meta.get('year', ''),
            paper_note=norm(d.get('paper_note')), batch=a.batch))

        for ei, e in enumerate(d.get('episodes') or []):
            eu = uid(ru, e.get('episode_id', ei))
            obj_t, obj_q = tq(e.get('objective'))
            ht, hq = tq(e.get('hypothesis'))
            str_t, str_q = tq(e.get('strategy'))
            pcs = e.get('pair_changes') or []
            episodes.append(dict(
                episode_uid=eu, reading_uid=ru, paper_id=pid, reading_role=role,
                episode_id=e.get('episode_id', ''), episode_index=ei,
                objective=obj_t, objective_quote=obj_q,
                hypothesis_text=ht, hypothesis_quote=hq, has_hypothesis=int(bool(ht)),
                strategy=str_t, strategy_quote=str_q,
                constraints=norm(e.get('constraints')),
                n_constraints=len(e.get('constraints') or []),
                intent_class=e.get('intent_class', ''), basis=e.get('basis', ''),
                decision_type=e.get('decision_type', ''),
                synthesis_status=e.get('synthesis_status', ''),
                hypothesis_role=e.get('hypothesis_role', ''),
                hypothesis_role_quote=norm(e.get('hypothesis_role_quote')),
                no_change_reason=norm(e.get('no_change_reason')),
                episode_note=norm(e.get('note')),
                n_pairs=len(pcs),
                # the whole reason this table is built from submissions
                has_no_pairs=int(not pcs)))

            if ht:
                # one hypothesis, stated once, may attach to many pairs: keep the text once
                hu = uid(pid, ht)
                h = hypos.setdefault(hu, dict(
                    hypothesis_uid=hu, paper_id=pid, hypothesis_text=ht,
                    hypothesis_quote=hq,
                    hypothesis_role=e.get('hypothesis_role', ''),
                    hypothesis_role_quote=norm(e.get('hypothesis_role_quote')),
                    n_episodes=0, n_pair_associations=0,
                    stated_in_episodes=''))
                h['n_episodes'] += 1
                h['stated_in_episodes'] = (h['stated_in_episodes'] + ';' + eu).strip(';')

            for pi, p in enumerate(pcs):
                pu = uid(eu, pi)
                pairs.append(dict(
                    pair_uid=pu, episode_uid=eu, reading_uid=ru, paper_id=pid,
                    reading_role=role, pair_index=pi,
                    before_label=norm(p.get('before')), after_label=norm(p.get('after')),
                    before_inferred=p.get('before_inferred', ''),
                    change_quote=norm(p.get('change_quote')),
                    pair_evidence=p.get('pair_evidence', ''),
                    pair_source=p.get('pair_source', ''),
                    pair_basis=p.get('pair_basis', ''),
                    parent_basis=p.get('parent_basis', ''),
                    direction_basis=p.get('direction_basis', ''),
                    relationship_type=p.get('relationship_type', ''),
                    intent_pair_link=p.get('intent_pair_link', ''),
                    intent_pair_link_quote=norm(p.get('intent_pair_link_quote')),
                    table_ref=norm(p.get('table_ref')),
                    naming_convention=norm(p.get('naming_convention')),
                    mechanism_quote=norm(p.get('mechanism_quote')),
                    comparison_quote=norm(p.get('comparison_quote')),
                    ambiguous=p.get('ambiguous', ''),
                    alternative=norm(p.get('alternative')),
                    unresolved_outcomes=norm(p.get('unresolved_outcomes')),
                    reported_outcomes=norm(p.get('reported_outcomes')),
                    uncompared_outcomes=norm(p.get('uncompared_outcomes')),
                    uncompared_measurements=norm(p.get('uncompared_measurements')),
                    assignment_by_order=p.get('assignment_by_order', ''),
                    order_counts=norm(p.get('order_counts')),
                    order_corroboration=norm(p.get('order_corroboration')),
                    figure_scope=norm(p.get('figure_scope')),
                    interpretation=norm(p.get('interpretation')),
                    pair_note=norm(p.get('note')),
                    n_outcome_records=len(p.get('outcomes') or [])))

                if ht:
                    assoc.append(dict(
                        association_uid=uid(pu, hu), pair_uid=pu,
                        hypothesis_uid=hu, episode_uid=eu, paper_id=pid,
                        reading_uid=ru, reading_role=role))
                    hypos[hu]['n_pair_associations'] += 1

                for oi, o in enumerate(p.get('outcomes') or []):
                    vb, va = norm(o.get('value_before')), norm(o.get('value_after'))
                    outs.append(dict(
                        outcome_uid=uid(pu, oi), pair_uid=pu, episode_uid=eu,
                        paper_id=pid, reading_uid=ru, reading_role=role, outcome_index=oi,
                        endpoint=norm(o.get('endpoint')),
                        value_before=vb, value_after=va,
                        units=norm(o.get('units')),
                        # SEM and SD are different quantities: separate columns, never pooled.
                        # This population recorded no SD field at all, so sd_* is empty by fact.
                        sem_before=norm(o.get('sem_before')),
                        sem_after=norm(o.get('sem_after')),
                        sd_before=norm(o.get('reported_sd_before')),
                        sd_after=norm(o.get('reported_sd_after')),
                        dispersion_kind=('sem' if (o.get('sem_before') or o.get('sem_after'))
                                         else 'sd' if (o.get('reported_sd_before')
                                                       or o.get('reported_sd_after'))
                                         else 'none'),
                        observed_direction=o.get('observed_direction', ''),
                        desired_direction=o.get('desired_direction', ''),
                        objective_met=o.get('objective_met', ''),
                        objective_met_basis=norm(o.get('objective_met_basis')),
                        source=o.get('source', ''),
                        table_id=norm(o.get('table_id')), column=norm(o.get('column')),
                        figure_id=norm(o.get('figure_id')), figure_ref=norm(o.get('figure_ref')),
                        fold_change=norm(o.get('fold_change')),
                        unit_suspect=int(bool(o.get('unit_suspect'))),
                        value_suspect=int(bool(o.get('value_suspect'))),
                        outcome_note=norm(o.get('note')),
                        outcome_kind=('numerical_comparison' if (vb and va) else
                                      'single_endpoint_observation' if (vb or va) else
                                      'no_value_recorded'),
                        outcome_is_placeholder=int(not (vb or va))))

    # a pair with no outcome record at all still needs to be findable as unmeasured
    have = {o['pair_uid'] for o in outs}
    for p in pairs:
        p['has_no_outcome_record'] = int(p['pair_uid'] not in have)

    # ------------------------------------------------------- join eligibility, if given
    if a.ingested:
        f = os.path.join(a.ingested, 'pairs.csv')
        if os.path.exists(f):
            # A label can be written "19, DSM214" in one place and "19" in the other: the
            # compound number plus an internal programme code. An exact-string join left 18
            # pairs unmatched for that reason alone, so a normalised key (the part before the
            # first comma, lowercased) is tried as a fallback. The exact key is tried FIRST, so
            # normalisation can only add matches, never move an existing one.
            def short(x):
                return re.split(r'[,;/]', norm(x))[0].strip().lower()

            key, key2 = {}, {}
            for r in csv.DictReader(open(f, encoding='utf-8')):
                key[(r.get('paper_id'), norm(r.get('parent_label')),
                     norm(r.get('product_label')))] = r
                key2.setdefault((r.get('paper_id'), short(r.get('parent_label')),
                                 short(r.get('product_label'))), r)
            hit = fuzzy = 0
            for p in pairs:
                r = key.get((p['paper_id'], p['before_label'], p['after_label']))
                if not r:
                    r = key2.get((p['paper_id'], short(p['before_label']),
                                  short(p['after_label'])))
                    if r:
                        fuzzy += 1
                if not r:
                    # The pair is in the submission but not in the exporter's output. It is KEPT
                    # -- the submissions are the record of record -- but marked, because a blank
                    # eligibility column would otherwise read as "evaluated and found ineligible"
                    # when in fact nothing evaluated it. 8 pairs in the confirmation cohort.
                    p['eligibility_source'] = 'not_evaluated_absent_from_export'
                    continue
                p['eligibility_source'] = 'exporter'
                hit += 1
                for c in ('parent_smiles', 'product_smiles', 'use_structural',
                          'use_quantitative', 'use_design_reasoning',
                          'excl_structure_unresolved', 'excl_synthetic_precursor',
                          'excl_no_eligible_outcome', 'unit_self_contradiction',
                          'change_quote_kind', 'duplicate_status', 'pair_identity'):
                    p[c] = r.get(c, '')
            print('joined structures/eligibility onto %d of %d pairs (%d via normalised label)'
                  % (hit, len(pairs), fuzzy))

    # ------------------------------------------------------------------ integrity
    ru_ok = {r['reading_uid'] for r in readings}
    eu_ok = {e['episode_uid'] for e in episodes}
    pu_ok = {p['pair_uid'] for p in pairs}
    hu_ok = set(hypos)
    bad = []
    for t, rows, fks in (('episodes', episodes, [('reading_uid', ru_ok)]),
                         ('pairs', pairs, [('reading_uid', ru_ok), ('episode_uid', eu_ok)]),
                         ('pair_hypotheses', assoc, [('pair_uid', pu_ok),
                                                     ('hypothesis_uid', hu_ok),
                                                     ('episode_uid', eu_ok)]),
                         ('outcomes', outs, [('pair_uid', pu_ok), ('episode_uid', eu_ok)])):
        for r in rows:
            for k, ok in fks:
                if r[k] not in ok:
                    bad.append((t, k, r.get(k)))
    for t, rows, k in (('readings', readings, 'reading_uid'),
                       ('episodes', episodes, 'episode_uid'),
                       ('pairs', pairs, 'pair_uid'), ('outcomes', outs, 'outcome_uid'),
                       ('pair_hypotheses', assoc, 'association_uid')):
        d = [x for x, n in collections.Counter(r[k] for r in rows).items() if n > 1]
        if d:
            bad.append((t, 'duplicate ' + k, d[0]))

    print()
    print('join integrity: %d problem(s)' % len(bad))
    for t, k, v in bad[:8]:
        print('   %s.%s = %r' % (t, k, v))
    if bad:
        sys.exit('build_tables: integrity FAILED -- nothing written')

    print()
    print('tables -> %s' % a.out)
    write(os.path.join(a.out, 'readings.csv'), readings, 'readings')
    write(os.path.join(a.out, 'papers.csv'), sorted(papers.values(),
                                                    key=lambda r: r['paper_id']), 'papers')
    write(os.path.join(a.out, 'episodes.csv'), episodes, 'episodes')
    write(os.path.join(a.out, 'hypotheses.csv'), sorted(hypos.values(),
                                                        key=lambda r: r['hypothesis_uid']),
          'hypotheses')
    write(os.path.join(a.out, 'pair_hypotheses.csv'), assoc, 'pair_hypotheses')
    write(os.path.join(a.out, 'pairs.csv'), pairs, 'pairs')
    write(os.path.join(a.out, 'outcomes.csv'), outs, 'outcomes')

    prim = lambda rows: [r for r in rows if r.get('reading_role') == 'primary']
    man = dict(
        batch=a.batch,
        all_readings=dict(readings=len(readings), episodes=len(episodes), pairs=len(pairs),
                          hypotheses=len(hypos), pair_hypotheses=len(assoc),
                          outcomes=len(outs)),
        primary_only=dict(papers=len(papers), episodes=len(prim(episodes)),
                          pairs=len(prim(pairs)), pair_hypotheses=len(prim(assoc)),
                          outcomes=len(prim(outs))),
        episodes_with_no_pairs=sum(e['has_no_pairs'] for e in episodes),
        pairs_with_no_outcome_record=sum(p['has_no_outcome_record'] for p in pairs),
        outcome_placeholders=sum(o['outcome_is_placeholder'] for o in outs),
        dispersion=dict(collections.Counter(o['dispersion_kind'] for o in outs)),
        duplicate_readings=sum(1 for r in readings if r['reading_role'] == 'duplicate'))
    json.dump(man, open(os.path.join(a.out, 'TABLES_MANIFEST.json'), 'w', encoding='utf-8'),
              indent=1)
    print()
    print('episodes with NO pairs (would have been lost): %d' % man['episodes_with_no_pairs'])
    print('pairs with no outcome record:                  %d'
          % man['pairs_with_no_outcome_record'])
    print('outcome placeholders (no value either end):    %d' % man['outcome_placeholders'])
    print('dispersion: %s' % man['dispersion'])
    print('unique hypotheses %d  vs  pair-hypothesis associations %d'
          % (len(hypos), len(assoc)))


if __name__ == '__main__':
    main()
