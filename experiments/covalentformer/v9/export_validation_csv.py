#!/usr/bin/env python3
"""Flatten the four independent validation instruments onto the 100-pair validation sample.

One row per sampled pair. Each instrument scored the SAME 100 pairs with SEPARATE validators that
could not see each other's verdicts, so the columns are independent judgements, not one rubric.

Joint eligibility is recomputed here from the per-instrument verdicts rather than copied, so the
definition is inspectable:
  strict    = no defective reasoning level AND both endpoints VERIFIED AND consistent
              AND not product_revealing
  practical = same, but identity only needs to be NOT CONTRADICTED (an unverifiable endpoint is
              absence of evidence, not evidence of error)
A pair with NO populated reasoning level passes faithfulness VACUOUSLY: the contract permits
recording a molecular comparison with no stated reason (rule 10b), so a null level is correct
behaviour, not an unfaithful one. `carries_reasoning` separates those out, because the primary
learning task needs a rationale.
"""
import csv, json, os, sys

V = 'data/v9_final_validation'
BAD = {'overstated', 'retrospective', 'unsupported', 'contradicted', 'extra_change',
       'wrong_change', 'no_change', 'product_revealing', 'unresolvable'}
LEVELS = ('objective', 'hypothesis', 'strategy', 'constraints')


def load(name):
    p = os.path.join(V, name)
    if not os.path.exists(p): return {}
    d = json.load(open(p))
    return (d.get('verdicts', d) if isinstance(d, dict) else d) or {}


def main(out_csv):
    S = json.load(open(os.path.join(V, 'VALIDATION_SAMPLE.json')))
    F, I, C = load('faithfulness_verdicts.json'), load('identity_verdicts.json'), \
        load('consistency_verdicts.json')
    L = load('leakage_verdicts_v2.json')
    T = json.load(open(os.path.join(V, 'LEAKAGE_TASK_V2.json')))
    lk = {it['pair_uid']: L.get(it['item_id']) for it in T['items'] if L.get(it['item_id'])}
    rows = []
    for s in S['pairs']:
        uid = s['pair_uid']
        f, i, c, l = F.get(uid) or {}, I.get(uid) or {}, C.get(uid) or {}, lk.get(uid) or {}
        r = {'pair_uid': uid, 'paper_id': s.get('paper'), 'quintile': s.get('quintile'),
             'enumeration_class': s.get('enumeration'),
             'publication_type_approx': s.get('publication_type'),
             'p_include': s.get('p_include'), 'weight': s.get('weight')}

        # ---- faithfulness, per level
        # The validator stored objective/hypothesis/strategy under `levels`, but `constraints`
        # as a TOP-LEVEL LIST (one entry per constraint item), because an episode may carry
        # several. Reading only `levels` silently drops all 29 constraint verdicts -- and since
        # constraints carry 8 of the 12 defects in this cohort, that inflated the clean rate from
        # 89/100 to 96/100. Both locations are read here.
        fl = (f.get('levels') or {})
        for L_ in ('objective', 'hypothesis', 'strategy'):
            d = fl.get(L_) or {}
            r['faith_%s_verdict' % L_] = d.get('verdict')
            r['faith_%s_confidence' % L_] = d.get('confidence')
            r['faith_%s_note' % L_] = d.get('note')
            r['faith_%s_quote' % L_] = d.get('quote')
        cons = f.get('constraints')
        cons = cons if isinstance(cons, list) else ([cons] if cons else [])
        cons = [x for x in cons if isinstance(x, dict) and x.get('verdict')]
        j = lambda k: ' || '.join('' if x.get(k) is None else str(x.get(k)) for x in cons)
        r['faith_constraints_verdict'] = j('verdict')
        r['faith_constraints_confidence'] = j('confidence')
        r['faith_constraints_note'] = j('note')
        r['faith_constraints_quote'] = j('quote')
        r['faith_constraints_n_items'] = len(cons)
        fv = [ (fl.get(x) or {}).get('verdict') for x in ('objective', 'hypothesis', 'strategy') ]
        fv += [x.get('verdict') for x in cons]
        fv = [x for x in fv if x]
        r['faith_levels_scored'] = len(fv)
        r['faith_n_defective'] = sum(1 for x in fv if x in BAD)
        r['faith_clean'] = not any(x in BAD for x in fv)
        r['carries_reasoning'] = bool(fv)
        r['faith_null_levels'] = ' || '.join(f.get('null_levels') or [])
        r['faith_omissions'] = ' || '.join(
            x if isinstance(x, str) else json.dumps(x) for x in (f.get('omissions') or []))
        r['faith_coherent'] = f.get('coherent')
        r['faith_coherence_note'] = f.get('coherence_note')
        r['faith_omission_note'] = f.get('omission_note')
        r['faith_carried_from'] = f.get('carried_from')

        # ---- identity, both endpoints
        for side, col in (('before', 'parent'), ('after', 'product')):
            d = (i.get(side) or {})
            r['identity_%s_label' % col] = d.get('label')
            r['identity_%s_verdict' % col] = d.get('verdict')
            r['identity_%s_evidence_type' % col] = d.get('evidence_type')
            r['identity_%s_evidence_tier' % col] = d.get('evidence_tier')
            r['identity_%s_stereo_class' % col] = d.get('stereo_class')
            r['identity_%s_defect' % col] = d.get('defect')
            r['identity_%s_note' % col] = d.get('note')
        iv = [ (i.get(x) or {}).get('verdict') for x in ('before', 'after') ]
        iv = [x for x in iv if x]
        r['identity_both_verified'] = bool(iv) and all(x == 'verified' for x in iv)
        r['identity_any_contradicted'] = any(x == 'contradicted' for x in iv)
        r['identity_any_unverifiable'] = any(x in ('unverifiable', 'source_conflict') for x in iv)

        # ---- consistency
        r['consistency_verdict'] = c.get('verdict')
        r['consistency_flags'] = ' || '.join(c.get('flags') or [])
        r['consistency_computed_difference'] = json.dumps(c.get('computed_difference')) \
            if c.get('computed_difference') is not None else None
        r['consistency_note'] = c.get('note') or c.get('reasoning')
        r['consistency_ok'] = c.get('verdict') in ('consistent', 'consistent_under_alternative')

        # ---- leakage, per level (products were WITHHELD from this validator)
        pl = (l.get('per_level') or {})
        for L_ in LEVELS:
            d = pl.get(L_) or {}
            r['leak_%s_class' % L_] = d.get('classification')
            r['leak_%s_confidence' % L_] = d.get('confidence')
            r['leak_%s_implementations' % L_] = ' || '.join(
                d.get('candidate_implementations') or [])
            r['leak_%s_reason' % L_] = d.get('reason') or d.get('note')
        lv = [ (pl.get(x) or {}).get('classification') for x in LEVELS ]
        lv = [x for x in lv if x]
        r['leak_deepest_class'] = lv[-1] if lv else None
        r['leak_any_product_revealing'] = any(x == 'product_revealing' for x in lv)
        r['leak_n_candidate_sites'] = l.get('n_candidate_sites')
        r['leak_duplicate_group'] = l.get('duplicate_group')
        r['leak_scored'] = bool(lv)

        # ---- joint eligibility, recomputed
        # Coherence is part of eligibility, not a separate note. A pair whose reasoning is
        # faithful to the paper but attached to a DIFFERENT transformation than the one it
        # describes cannot train the task: doc_92947/e22/p3 was scored joint_strict=True while
        # its own validator had recorded coherent=False. An external reviewer caught this.
        ok_f = r['faith_clean'] and (str(f.get('coherent')).lower() != 'false')
        ok_c = bool(c.get('verdict')) and r['consistency_ok']
        ok_l = not r['leak_any_product_revealing']
        r['joint_strict'] = bool(ok_f and r['identity_both_verified'] and ok_c and ok_l)
        r['joint_practical'] = bool(ok_f and bool(iv) and not r['identity_any_contradicted']
                                    and ok_c and ok_l)
        r['joint_strict_with_reasoning'] = bool(r['joint_strict'] and r['carries_reasoning'])
        r['joint_practical_with_reasoning'] = bool(r['joint_practical'] and r['carries_reasoning'])
        rows.append(r)

    cols = list(rows[0].keys())
    with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows: w.writerow(r)
    n = len(rows)
    print('  v9_2_validation_100.csv: %d rows, %d columns' % (n, len(cols)))
    for k in ('faith_clean', 'identity_both_verified', 'consistency_ok',
              'leak_any_product_revealing', 'joint_strict', 'joint_practical',
              'joint_strict_with_reasoning', 'joint_practical_with_reasoning',
              'carries_reasoning'):
        print('     %-34s %3d/%d' % (k, sum(1 for r in rows if r[k]), n))


if __name__ == '__main__':
    main(sys.argv[1])
