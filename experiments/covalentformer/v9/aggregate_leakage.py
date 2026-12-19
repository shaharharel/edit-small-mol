#!/usr/bin/env python3
"""Aggregate progressive-disclosure leakage verdicts into the cumulative-level table.

Validators were free-form, so the per-level list appears under several key names
(`level_verdicts`, `levels`, `ladder`). Rather than assume one shape -- the defect that has
produced several false readings in this campaign -- this walks any list of dicts that carry a
`classification`, and reports how many records and levels it actually found so an undercount
is visible rather than silent.

THE LADDER IS CUMULATIVE. Each rung adds an input: objective, then +hypothesis, then +strategy,
then +constraints. The headline is the classification at the DEEPEST POPULATED rung, chosen by
ladder depth rather than by whichever entry happened to come last in the list. A level nobody
populated is SKIPPED -- it prints `-` and enters no denominator. Scoring an absent level as
`too_vague` would invent the opposite failure (no design signal) out of no observation at all,
and would drag the UNACTIONABLE headline up with it.

NO RECORD IS SILENTLY DROPPED. A record whose ladder cannot be parsed is counted and reported as
unparsed, and a headline over zero judgements raises instead of printing 0.0% leakage -- which is
indistinguishable from a clean cohort.
"""
import json, glob, collections, sys, re

LEVELS = ['objective', 'hypothesis', 'strategy', 'constraints']
CLASSES = ['product_revealing', 'informative_open', 'too_vague']
ALIASES = {'informative_and_open_ended': 'informative_open', 'informative': 'informative_open',
           'open_ended': 'informative_open', 'vague': 'too_vague',
           'revealing': 'product_revealing'}


class NoObservations(ValueError):
    """A rate was asked for over zero judgements. 0/0 is not 0%."""

def find_ladder(rec):
    for k in ('level_verdicts', 'levels', 'ladder', 'stages', 'disclosure'):
        v = rec.get(k)
        if isinstance(v, list) and v and isinstance(v[0], dict):
            return v
        if isinstance(v, dict):
            out = []
            for name, d in v.items():
                if isinstance(d, dict):
                    d = dict(d); d.setdefault('level', name); out.append(d)
            if out: return out
    return []

def level_key(d, i):
    """Which cumulative level is this rung? Prefer the deepest named level revealed."""
    blob = ' '.join(str(d.get(k, '')) for k in ('level', 'revealed', 'stage')).lower()
    hits = [L for L in LEVELS if L in blob]
    if hits:
        return max(hits, key=lambda L: LEVELS.index(L))
    n = re.search(r'\d+', blob)
    idx = (int(n.group()) - 1) if n else i
    return LEVELS[min(max(idx, 0), 3)]

def ladder_table(records):
    """The cumulative-level table for a list of leakage records. Pure; the tests drive this.

    Returns a dict with per-level cells (absent levels simply do not appear), the per-record
    DEEPEST-rung classification, and the count of records whose ladder could not be parsed --
    which is a gap in the measurement, not a clean record.
    """
    cell = collections.Counter(); seen = collections.Counter()
    deepest = collections.Counter(); conf = collections.defaultdict(list)
    nrec = nlev = unparsed = 0
    for r in records or []:
        nrec += 1
        lad = find_ladder(r)
        rungs = []
        for i, d in enumerate(lad):
            c = d.get('classification')
            if not c:
                continue
            c = ALIASES.get(str(c).strip().lower(), str(c).strip().lower())
            L = level_key(d, i)
            cell[(L, c)] += 1; seen[L] += 1; nlev += 1
            rungs.append((L, c))
            try:
                conf[L].append(float(d.get('confidence')))
            except (TypeError, ValueError):
                pass
        if rungs:
            # DEEPEST populated rung by ladder DEPTH, not list order. An absent level is skipped,
            # never scored as too_vague.
            deepest[max(rungs, key=lambda lc: LEVELS.index(lc[0]))[1]] += 1
        else:
            unparsed += 1
    return {'cell': cell, 'seen': seen, 'deepest': deepest, 'conf': conf,
            'n_records': nrec, 'n_levels': nlev, 'n_unparsed': unparsed}


def deepest_rates(tab):
    """product_revealing / too_vague share of records, or a RAISE over zero judgements.

    `100*deepest[c]/max(1, tot)` printed 0.0% PRODUCT LEAKAGE when nothing had been scored at all,
    which reads as a clean cohort and passes the <=10% target vacuously.
    """
    tot = sum(tab['deepest'].values())
    if not tot:
        raise NoObservations(
            'no leakage judgement was parsed from %d records, so there is no leakage rate. 0/0 is '
            'not 0%% product-revealing: an unscored cohort must not pass the <=10%% target '
            'vacuously.' % tab['n_records'])
    return {'n_records_scored': tot, 'n_unparsed': tab['n_unparsed'],
            'product_revealing': tab['deepest']['product_revealing'] / tot,
            'too_vague': tab['deepest']['too_vague'] / tot,
            'informative_open': tab['deepest']['informative_open'] / tot}


def main():
    files = sorted(glob.glob('data/v9_leakage/verdicts/*.json'))
    cell = collections.Counter(); seen = collections.Counter()
    deepest = collections.Counter(); conf = collections.defaultdict(list)
    nrec = 0; nlev = 0; leaks = []; proc = []; contaminated = []; unparsed = 0
    for f in files:
        v = json.load(open(f))
        recs = v.get('verdicts') or v.get('records') or []
        if v.get('procedural_disclosure') or v.get('protocol_note'):
            proc.append((v.get('validator') or f, str(v.get('procedural_disclosure') or v.get('protocol_note'))[:120]))
        for r in recs:
            nrec += 1
            if r.get('contaminated'): contaminated.append(r.get('record_id'))
            if r.get('procedural_note'): proc.append((r.get('record_id'), str(r['procedural_note'])[:120]))
            t = ladder_table([r])
            cell.update(t['cell']); seen.update(t['seen']); deepest.update(t['deepest'])
            for L, xs in t['conf'].items(): conf[L].extend(xs)
            nlev += t['n_levels']; unparsed += t['n_unparsed']
            if r.get('leak_phrase'): leaks.append((r.get('record_id'), str(r['leak_phrase'])[:140]))

    print('=== STRUCTURE-CONDITIONED LEAKAGE (progressive disclosure) ===')
    print('%d validators | %d records | %d level-judgements\n' % (len(files), nrec, nlev))
    hdr = '%-16s %6s %19s %28s %12s' % ('Input', 'n', 'Product-revealing', 'Informative and open-ended', 'Too vague')
    print(hdr); print('-' * len(hdr))
    lab = {'objective':'Objective','hypothesis':'+ Hypothesis','strategy':'+ Strategy','constraints':'+ Constraints'}
    for L in LEVELS:
        n = seen.get(L, 0)
        if not n:
            print('%-16s %6s %19s %28s %12s' % (lab[L], 0, '-', '-', '-')); continue
        pr, io, tv = (cell[(L, c)] for c in CLASSES)
        print('%-16s %6d %12d (%3.0f%%) %21d (%3.0f%%) %6d (%3.0f%%)'
              % (lab[L], n, pr, 100*pr/n, io, 100*io/n, tv, 100*tv/n))
    print()
    for L in LEVELS:
        if conf[L]:
            print('   mean confidence at %-13s %.1f / 10  (n=%d)' % (lab[L], sum(conf[L])/len(conf[L]), len(conf[L])))
    tab = {'deepest': deepest, 'n_records': nrec, 'n_unparsed': unparsed}
    rates = deepest_rates(tab)          # raises rather than printing 0.0% over zero judgements
    tot = rates['n_records_scored']
    print('\nDEEPEST LEVEL REACHED, per record (n=%d; deepest POPULATED rung, absent levels '
          'skipped):' % tot)
    for c in CLASSES:
        print('   %-20s %3d  (%5.1f%%)' % (c, deepest[c], 100*deepest[c]/tot))
    if unparsed:
        print('   %-20s %3d  -- NO ladder parsed; a gap in the measurement, NOT a clean record'
              % ('(unparsed)', unparsed))
    print('\n   >>> PRODUCT LEAKAGE = %.1f%%   [target <=10%%]' % (100*rates['product_revealing']))
    print('   >>> UNACTIONABLE    = %.1f%%   (the opposite failure: no design signal at any depth)'
          % (100*rates['too_vague']))
    if leaks:
        print('\nLEAKING PHRASES:')
        for rid, p in leaks: print('   %-7s %s' % (rid, p))
    if contaminated: print('\nCONTAMINATED (self-disclosed): %s' % ', '.join(map(str, contaminated)))
    if proc:
        print('\nPROCEDURAL DISCLOSURES:')
        for a, b in proc: print('   %-10s %s' % (a, b))
    return 0

if __name__ == '__main__':
    sys.exit(main())
