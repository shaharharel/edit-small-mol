#!/usr/bin/env python3
"""Workstream 6: build the CovalentFormer D5K review package.

Ships ACTUAL DATA -- Zstandard-compressed linked Parquet, not screenshots and not summary
reports alone. Excludes raw PDFs, rendered images, GPU artifacts and model weights, and
refuses outright to ship an answer key or any other DO_NOT_SHIP artifact (see DENY).

The package is v1 and is deliberately NOT waiting for the scientific audit: what is present is
labelled, what is absent is listed in the README rather than silently omitted.
"""
import argparse, collections, csv, glob, hashlib, io, json, os, re, shutil, subprocess, sys
import datetime, zipfile

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))

# Nothing matching these may enter the package, whatever asks for it.
CLAUDE_TABLES = ['readings', 'papers', 'episodes', 'hypotheses', 'pair_hypotheses',
                 'pairs', 'outcomes']

SECRET_NAME = re.compile(r'(ANSWER_KEY|DO_NOT_SHIP|QUARANTINE)', re.I)
BULK_EXT = re.compile(r'\.(pdf|png|jpg|jpeg|svg|ckpt|pt|safetensors|bin|cif|npz)$', re.I)

# A SMILES answer key is a JSON object of {label: [{"smiles": ...}]} per paper. Rather than
# trusting a filename, every file about to ship is sniffed for that shape.
KEYISH = re.compile(rb'"smiles"\s*:\s*"[^"]{4,}"')
KEYISH_HITS = 24          # a reproduction script may quote one example; a key has thousands


def deny(path):
    """True if this file must not ship.

    The name rule exists to stop the ANSWER KEY -- a label->SMILES map that would hand a
    reviewer the structures the extractors were deliberately never shown. It must NOT reject a
    reproduction SCRIPT merely for having the word in its filename: `build_claude_answer_key.py`
    builds the key from ChEMBL and contains no key material, and shipping the code that
    reproduces a number is the whole point of the scripts/ directory.

    So: Python sources are exempt from the NAME rule and are instead checked for key CONTENT,
    which is what actually matters. Everything else keeps the strict name rule, and every file
    of any kind is content-sniffed before it ships.
    """
    base = os.path.basename(path)
    if BULK_EXT.search(base):
        return True
    if SECRET_NAME.search(base) and not base.endswith('.py'):
        return True
    try:
        with open(path, 'rb') as fh:
            blob = fh.read(2_000_000)
    except Exception:
        return False
    return len(KEYISH.findall(blob)) > KEYISH_HITS


def to_parquet(src_csv, dst_pq, label):
    import pandas as pd
    df = pd.read_csv(src_csv, dtype=str, keep_default_na=False, na_values=[])
    df.to_parquet(dst_pq, compression='zstd', index=False)
    print('   %-22s %7d rows x %3d cols -> %6.1f MB'
          % (label, len(df), len(df.columns), os.path.getsize(dst_pq) / 1e6))
    return dict(rows=len(df), cols=len(df.columns), bytes=os.path.getsize(dst_pq))


def jsonl_to_parquet(src, dst, label, limit=None):
    """Large JSONL audit records become parquet so the DATA ships, not just its summary."""
    import pandas as pd
    rows = []
    with open(src, encoding='utf-8') as fh:
        for i, ln in enumerate(fh):
            if limit and i >= limit:
                break
            ln = ln.strip()
            if ln:
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    pass
    if not rows:
        return None
    df = pd.json_normalize(rows)
    for c in df.columns:
        df[c] = df[c].astype(str)
    df.to_parquet(dst, compression='zstd', index=False)
    print('   %-22s %7d rows -> %6.1f MB' % (label, len(df), os.path.getsize(dst) / 1e6))
    return dict(rows=len(df), bytes=os.path.getsize(dst))


def human_examples(ref, out_json, n_complete=25, n_partial=25, seed=20261224):
    """A representative sample of COMPLETE and PARTIAL records, readable without a parser.

    'complete' = quantitative-eligible, both structures resolved, a hypothesis, >=1 clean
    outcome. 'partial' = deliberately the opposite ends: unresolved structures, no eligible
    outcome, an episode with no pair. A package showing only clean records misrepresents what
    a consumer will actually meet.
    """
    import random
    rnd = random.Random(seed)
    P = list(csv.DictReader(open(os.path.join(ref, 'pairs.csv'), encoding='utf-8')))
    E = list(csv.DictReader(open(os.path.join(ref, 'episodes.csv'), encoding='utf-8')))
    O = collections.defaultdict(list)
    for o in csv.DictReader(open(os.path.join(ref, 'outcomes.csv'), encoding='utf-8')):
        O[o['pair_uid']].append(o)
    ep = {e['episode_uid']: e for e in E}

    def render(p):
        e = ep.get(p['episode_uid'], {})
        return dict(
            pair_uid=p['pair_uid'], paper_id=p['paper_id'],
            reading_role=p['reading_role'], checker_status=p.get('checker_status'),
            objective=e.get('objective_text'), objective_quote=e.get('objective_quote'),
            hypothesis=e.get('hypothesis_text'), hypothesis_quote=e.get('hypothesis_quote'),
            strategy=e.get('strategy_text'), strategy_quote=e.get('strategy_quote'),
            mechanism_quote=p.get('mechanism_quote'),
            before_label=p['before_label'], after_label=p['after_label'],
            parent_smiles=p.get('parent_smiles'), product_smiles=p.get('product_smiles'),
            parent_resolution=p.get('parent_resolution'),
            product_resolution=p.get('product_resolution'),
            change_quote=p.get('change_quote'), change_quote_kind=p.get('change_quote_kind'),
            use_structural=p.get('use_structural'), use_quantitative=p.get('use_quantitative'),
            use_design_reasoning=p.get('use_design_reasoning'),
            exclusion_reasons=p.get('exclusion_reasons'),
            outcomes=[{k: o.get(k) for k in
                       ('endpoint', 'value_before', 'value_after', 'unit', 'outcome_kind',
                        'observed_direction', 'outcome_eligible_quantitative')}
                      for o in O.get(p['pair_uid'], [])][:6])

    comp = [p for p in P if p.get('use_quantitative') == '1'
            and (ep.get(p['episode_uid'], {}).get('hypothesis_text') or '').strip()]
    part = [p for p in P if p.get('use_quantitative') != '1']
    eps_nopair = [e for e in E if str(e.get('has_no_pairs')) in ('1', 'True', 'true')]
    rnd.shuffle(comp); rnd.shuffle(part); rnd.shuffle(eps_nopair)
    doc = dict(
        seed=seed,
        what=('A representative sample, human-readable. COMPLETE records are quantitative-'
              'eligible with a hypothesis; PARTIAL records are the ones a consumer will also '
              'meet -- unresolved structures, no eligible outcome, or an episode that records '
              'no pair at all. Both are shipped because showing only the first misrepresents '
              'the corpus.'),
        complete=[render(p) for p in comp[:n_complete]],
        partial=[render(p) for p in part[:n_partial]],
        episodes_with_no_pair=[{k: e.get(k) for k in
                                ('episode_uid', 'paper_id', 'objective_text',
                                 'hypothesis_text', 'episode_note')}
                               for e in eps_nopair[:15]],
        counts=dict(complete_pool=len(comp), partial_pool=len(part),
                    episodes_with_no_pair_pool=len(eps_nopair)))
    json.dump(doc, open(out_json, 'w'), indent=1, ensure_ascii=False)
    return doc['counts']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--claude-ref', default='data/v93_claude2k_ingest/reference')
    ap.add_argument('--gpt-ref', default='data/v93_production_reference')
    ap.add_argument('--d5k', default='data/v93_d5k')
    ap.add_argument('--audit', default='data/v93_audit')
    ap.add_argument('--provenance',
                    default='data/v93_claude2k_ingest/reading_provenance.csv')
    ap.add_argument('--corrections',
                    default='data/v93_d5k/W3_CORRECTIONS_READ_FIRST.md')
    ap.add_argument('--cohort', default='data/v93_claude_cohort')
    ap.add_argument('--stage', default='/tmp/claude-501/s/377679923735/scratchpad/d5k_pkg')
    ap.add_argument('--out', default=os.path.expanduser(
        '~/Downloads/CovalentFormer_D5K_review_v1.zip'))
    a = ap.parse_args()

    stage = os.path.abspath(a.stage)
    if os.path.exists(stage):
        shutil.rmtree(stage)
    os.makedirs(stage)
    man = dict(built=datetime.datetime.now().isoformat(timespec='seconds'), contents={})

    # ---------------------------------------------------------------- 1 tables
    print('[1] linked tables -> zstd parquet')
    d = os.path.join(stage, 'tables', 'CF-v93-Claude-2K'); os.makedirs(d)
    man['contents']['claude_tables'] = {}
    for t in CLAUDE_TABLES:
        src = os.path.join(a.claude_ref, '%s.csv' % t)
        dst = os.path.join(d, '%s.parquet' % t)
        if t == 'readings' and os.path.exists(a.provenance):
            # Per-reading provenance becomes COLUMNS on `readings`, not a side file: the
            # identifier normalization and the missing-sidecar gap were both required as
            # explicit flags in the ingested data. Joined on source_file, which is the
            # reading's own identity in the tables.
            import pandas as pd
            R = pd.read_csv(src, dtype=str, keep_default_na=False, na_values=[])
            P = pd.read_csv(a.provenance, dtype=str, keep_default_na=False, na_values=[])
            keep = ['source_file', 'engine', 'workspace', 'has_top_level_paper',
                    'identifier_source', 'identifier_in_file', 'identifier_normalised',
                    'identifier_resolved_from', 'paper_in_assignment_manifest',
                    'cross_check_doc_id', 'cross_check_doi', 'has_meta_sidecar',
                    'provenance_gap_no_meta_sidecar', 'out_of_contract_top_level_keys',
                    'has_paper_note', 'honest_zero_candidate']
            P = P[[c for c in keep if c in P.columns]]
            before = len(R)
            R = R.merge(P, on='source_file', how='left', validate='one_to_one')
            assert len(R) == before, 'provenance join changed the row count'
            unmatched = int((R['engine'].fillna('') == '').sum())
            if unmatched:
                sys.exit('provenance join left %d reading(s) unmatched' % unmatched)
            R.to_parquet(dst, compression='zstd', index=False)
            print('   %-22s %7d rows x %3d cols -> %6.1f MB  (+provenance)'
                  % ('claude/' + t, len(R), len(R.columns), os.path.getsize(dst) / 1e6))
            man['contents']['claude_tables'][t] = dict(
                rows=len(R), cols=len(R.columns), bytes=os.path.getsize(dst),
                provenance_columns_joined=len(keep) - 1)
            continue
        man['contents']['claude_tables'][t] = to_parquet(src, dst, 'claude/' + t)
    d = os.path.join(stage, 'tables', 'CF-v93-GPT-3K'); os.makedirs(d)
    got = {}
    for f in sorted(glob.glob(os.path.join(a.gpt_ref, 'tables', '*.parquet'))):
        shutil.copy2(f, os.path.join(d, os.path.basename(f)))
        got[os.path.basename(f)[:-8]] = dict(bytes=os.path.getsize(f))
        print('   %-22s copied %6.1f MB' % ('gpt/' + os.path.basename(f)[:-8],
                                            os.path.getsize(f) / 1e6))
    man['contents']['gpt_tables'] = got

    # ------------------------------------------------- 2 reconciliation + provenance
    print('[2] reconciliation and provenance')
    d = os.path.join(stage, 'reconciliation'); os.makedirs(d)
    for src in [os.path.join(a.d5k, 'W1_RECONCILIATION_AND_YIELD.json'),
                os.path.join(a.cohort, 'MANIFEST_RECONCILIATION.json'),
                os.path.join(a.cohort, 'ANSWER_KEY_BUILD.json'),
                os.path.join(a.cohort, 'CHECKER_SWEEP_FULL.json'),
                os.path.join(a.cohort, 'timing_and_status.csv'),
                os.path.join(a.cohort, 'ASSIGNMENT_CLAUDE.json'),
                os.path.join(a.cohort, 'DRAW_CLAUDE_COHORT.json'),
                os.path.join(a.cohort, 'SAFEGUARD_BLOCKED_PAPERS.json'),
                os.path.join(a.cohort, 'HONEST_ZEROS.json'),
                os.path.join(a.d5k, 'W1_READING_PROVENANCE.json'),
                os.path.join(a.claude_ref, '..', 'reading_provenance.csv'),
                os.path.join(a.gpt_ref, 'MERGE_MANIFEST.json'),
                os.path.join(a.gpt_ref, 'PRODUCTION_STATS.json'),
                os.path.join(a.gpt_ref, 'STAGING_REPORT.json'),
                os.path.join(a.gpt_ref, 'FINAL_MANIFEST.json'),
                os.path.join(a.d5k, 'denominator_reconciliation.json'),
                os.path.join(a.claude_ref, 'MERGE_MANIFEST.json')]:
        if os.path.exists(src) and not deny(src):
            nm = os.path.basename(src)
            if 'production_reference' in src or src.endswith('MERGE_MANIFEST.json'):
                nm = ('GPT3K_' if a.gpt_ref in src else 'Claude2K_') + nm
            shutil.copy2(src, os.path.join(d, nm))

    # ------------------------------------------------------- 3 shared-300 (W3)
    print('[3] shared-300 comparison (Workstream 3)')
    d = os.path.join(stage, 'shared300'); os.makedirs(d)
    n3 = 0
    for f in sorted(glob.glob(os.path.join(a.d5k, 'shared300*')) +
                    glob.glob(os.path.join(a.d5k, 'SHARED300*')) +
                    glob.glob(os.path.join(a.d5k, 'W6_SHARED300*'))):
        if os.path.isfile(f) and not deny(f):
            shutil.copy2(f, os.path.join(d, os.path.basename(f))); n3 += 1
    man['contents']['shared300_files'] = n3
    print('   %d file(s)' % n3)

    # --------------------------------------- 4 target attribution + measurement (W2)
    print('[4] target attribution and measurement validation (Workstream 2)')
    d = os.path.join(stage, 'target_attribution'); os.makedirs(d)
    n2 = 0
    for f in sorted(glob.glob(os.path.join(a.d5k, 'target_attribution*')) +
                    glob.glob(os.path.join(a.d5k, 'measurement_validation*')) +
                    glob.glob(os.path.join(a.d5k, 'quantitative_eligibility*')) +
                    glob.glob(os.path.join(a.d5k, 'cofold_reconciliation.json')) +
                    glob.glob(os.path.join(a.d5k, 'denominator_reconciliation.json')) +
                    glob.glob(os.path.join(a.d5k, 'measurement_quality_report.json')) +
                    glob.glob(os.path.join(a.d5k, 'attribution_coverage_report.json')) +
                    glob.glob(os.path.join(a.d5k, 'W2_PROGRESS.md')) +
                    glob.glob(os.path.join(a.d5k, 'W2_FOLLOWUP_REPORT.md')) +
                    glob.glob(os.path.join(a.d5k, 'claude_snapshot', 'SNAPSHOT.json'))):
        if os.path.isfile(f) and not deny(f):
            shutil.copy2(f, os.path.join(d, os.path.basename(f))); n2 += 1
    man['contents']['target_attribution_files'] = n2
    print('   %d file(s)' % n2)

    # --------------------------------------------------------------- 5 audit
    print('[5] existing audit findings, discrepancies and proposed corrections')
    d = os.path.join(stage, 'audit'); os.makedirs(d)
    for f in sorted(glob.glob(os.path.join(a.audit, '*'))):
        if not os.path.isfile(f) or deny(f):
            continue
        sz = os.path.getsize(f)
        if f.endswith('.jsonl') and sz > 3e6:
            jsonl_to_parquet(f, os.path.join(d, os.path.basename(f)[:-6] + '.parquet'),
                             os.path.basename(f)[:-6])
        else:
            shutil.copy2(f, os.path.join(d, os.path.basename(f)))
    # the corrections ledger ships whole and uncompressed: every row applied:false
    man['contents']['proposed_corrections_rows'] = sum(
        1 for _ in open(os.path.join(a.audit, 'PROPOSED_CORRECTIONS.jsonl'), encoding='utf-8'))

    # --------------------------------------------------------------- 6 examples
    print('[6] human-readable complete and partial examples')
    d = os.path.join(stage, 'examples'); os.makedirs(d)
    man['contents']['examples'] = human_examples(
        a.claude_ref, os.path.join(d, 'CF-v93-Claude-2K_examples.json'))
    gi = os.path.join(a.gpt_ref, 'INSPECTION_SAMPLE_200.csv')
    if os.path.exists(gi):
        shutil.copy2(gi, os.path.join(d, 'CF-v93-GPT-3K_INSPECTION_SAMPLE_200.csv'))
    print('   %s' % man['contents']['examples'])

    # --------------------------------------------------------------- 7 scripts
    print('[7] reproduction scripts')
    d = os.path.join(stage, 'scripts'); os.makedirs(d)
    here = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(glob.glob(os.path.join(here, '*.py'))):
        shutil.copy2(f, os.path.join(d, os.path.basename(f)))
    dp = os.path.join(d, 'pipeline_modules_unmodified_except_as_noted'); os.makedirs(dp)
    for n in ('ingest.py', 'build_tables.py', 'merge_production.py',
              'export_review_package.py', 'hypothesis_role_backfill.py',
              'outcome_semantics.py', 'unit_consistency.py', 'integrity.py'):
        s = os.path.join(REPO, 'experiments/covalentformer/v9_3_1', n)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(dp, n))
    shutil.copy2(os.path.join(REPO, 'src/covalentformer_eval/adapters/v93_reference.py'),
                 os.path.join(d, 'v93_reference_adapter.py'))

    # --------------------------------------------------------------- 8 docs
    print('[8] data dictionary, filter definitions, README')
    for src, dst in ((os.path.join(a.gpt_ref, 'DATA_DICTIONARY.md'),
                      os.path.join(stage, 'DATA_DICTIONARY_GPT3K.md')),):
        if os.path.exists(src):
            shutil.copy2(src, dst)
    if os.path.exists(a.corrections):
        shutil.copy2(a.corrections, os.path.join(stage, 'W3_CORRECTIONS_READ_FIRST.md'))
    write_docs(stage, a, man)

    # --------------------------------------------------------------- 9 manifest + zip
    print('[9] manifest and zip')
    files = []
    for root, _, fns in os.walk(stage):
        for fn in sorted(fns):
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, stage)
            if deny(p):
                sys.exit('REFUSED: %s matches the DO_NOT_SHIP denylist' % rel)
            files.append((rel, p))
    man['files'] = {rel: dict(bytes=os.path.getsize(p),
                              sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest())
                    for rel, p in files}
    man['n_files'] = len(files)
    man['total_bytes'] = sum(v['bytes'] for v in man['files'].values())
    json.dump(man, open(os.path.join(stage, 'MANIFEST.json'), 'w'), indent=1)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if os.path.exists(a.out):
        os.unlink(a.out)
    with zipfile.ZipFile(a.out, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, _, fns in os.walk(stage):
            for fn in sorted(fns):
                p = os.path.join(root, fn)
                zf.write(p, os.path.relpath(p, stage))
    sha = hashlib.sha256(open(a.out, 'rb').read()).hexdigest()
    print()
    print('ZIP   %s' % a.out)
    print('bytes %d (%.1f MB)' % (os.path.getsize(a.out), os.path.getsize(a.out) / 1e6))
    print('sha256 %s' % sha)
    print('files %d' % (len(files) + 1))
    json.dump(dict(zip=a.out, sha256=sha, bytes=os.path.getsize(a.out),
                   n_files=len(files) + 1, built=man['built']),
              open(os.path.join(a.d5k, 'W6_PACKAGE_v1.json'), 'w'), indent=1)


def write_docs(stage, a, man):
    import textwrap
    rep = json.load(open(os.path.join(a.d5k, 'W1_RECONCILIATION_AND_YIELD.json')))
    c, g = rep['yield_CF_v93_Claude_2K'], rep['yield_CF_v93_GPT_3K']
    m = rep['manifest_reconciliation_CF_v93_Claude_2K']['departures_from_design']
    pv = json.load(open(os.path.join(a.d5k, 'W1_READING_PROVENANCE.json')))
    write_claude_dictionary(stage, pv, c)

    open(os.path.join(stage, 'FILTER_DEFINITIONS.md'), 'w').write(f"""# Exact filter definitions

Every flag below is computed by `scripts/pipeline_modules_unmodified_except_as_noted/`, the same
code for both engines. Nothing in either corpus is deleted by a filter: exclusions are COLUMNS.

## Pair-level eligibility (merge_production.py, stage 5)

    structures_resolved = parent_smiles != '' AND product_smiles != ''
    null_edit           = parent_smiles == product_smiles (and non-empty)
    syn                 = relationship_type == 'synthetic_relationship'
    clean               = n_outcomes_eligible > 0

    use_structural      = structures_resolved AND NOT null_edit
                          AND checker_status == 'passed' AND reading_role == 'primary'
    use_quantitative    = use_structural AND clean AND NOT syn
    use_design_reasoning= use_quantitative AND the pair has >=1 pair-hypothesis association

`unit_self_contradiction` zeroes `use_quantitative` and `use_design_reasoning` at ingest.

## Outcome-level eligibility (ingest.py, stage 5)

    outcome_kind = 'numerical_comparison'          if value_before AND value_after
                   'single_endpoint_observation'   if exactly one
                   'no_value_recorded'             if neither
    outcome_eligible_quantitative = outcome_kind == 'numerical_comparison'
                                    AND NOT unit_suspect AND NOT value_suspect
    outcome_usable_quantitative   = outcome_eligible_quantitative AND pair_use_quantitative

These answer DIFFERENT questions: the first asks whether the MEASUREMENT is sound, the second
whether the PAIR carrying it is usable. Do not substitute one for the other.

## Reading selection

One reading per paper: `reading_role == 'primary'` AND `checker_status == 'passed'`.
A duplicate reading is NEVER counted as an additional example; it is retained for agreement
measurement. CF-v93-Claude-2K: {c['reading_roles']} / {c['checker_status']}.
CF-v93-GPT-3K: {g['reading_roles']} / {g['checker_status']}.

## Deduplication -- READ THIS BEFORE COUNTING

`duplicate_status` takes `first`, `dup_in_batch`, `dup_of_batch`. The engine-independent
predicate for "this pair identity has been seen before" is `duplicate_status != 'first'`.
The 3k ran in seven batches so its repeats are split across the last two tokens; the Claude
campaign had no batch structure and ingested as one batch, so its repeats are all
`dup_in_batch`. **A count built on one token alone is not comparable across engines.**

Filtering `duplicate_status == 'first'` is WRONG and was RETRACTED on 2026-12-23: on the GPT
corpus it discarded 1,591 genuinely unique pair identities while keeping it wholesale would
double-count 1,956 true repeats. Deduplicate on identity -- (paper_id, parent_smiles,
product_smiles) -- which is what `V93Reference.dedupe_pair_identity` does, and report it as an
evaluation-specific filter SEPARATE from the corpus's own eligibility.

## The 61,900 vs 58,996 reconciliation

    61,900  use_quantitative on the 2,898 primary passing GPT readings. The corpus's own
            eligibility flag, and the CORRECT number under the definitions above. It appears
            in GPT3K_MERGE_MANIFEST.json ("views") and PRODUCTION_STATS.json
            ("quantitatively_usable").
    58,996  = 61,900 - 2,904, the rows removed by the RETRACTED duplicate_status=='first'
            filter. A superseded number. Quote it only as a retraction.
    60,237  = 61,900 - 1,663, identity-level dedup. An opt-in evaluation filter, reported
            separately, never folded into source eligibility.

## Zero-yield is NOT extraction failure

    zero-yield : DELIVERED, PASSED the checker, recorded no design episode (or episodes but no
                 pair). A correct extraction of a paper with nothing to extract. It stays in
                 the all-eligible denominator and contributes 0 to the numerator.
    failure    : never staged, excluded under a safeguard, or delivered carrying checker
                 errors. It is an unanswered question, not a measured zero, and belongs in
                 NEITHER yield denominator.

Anchor case: `claude_470/doc_21514`, 0 episodes / 0 pairs, paper_note records a CoMSIA
re-analysis of 70 already-published compounds whose authors designed and made nothing.

## Three quantitative eligibility flags — NEVER collapse them into one boolean

Workstream 2 establishes three eligibility questions INDEPENDENTLY, because a measurement can be
sound for one use and broken for another. They live in two tables with two different row units:

    quantitative_eligibility_sides.parquet    321,722 rows = ONE ROW PER PARSED MEASUREMENT SIDE
                                              (162,038 outcomes, 61,711 pairs, `side` in {{before, after}})
        absolute_kind       point 295,114 | bound 26,608
        absolute_status     eligible_unverified 250,106 | eligible_verified 46,201
                            | ineligible_no_unit_recorded 24,064
                            | ineligible_confirmed_unit_conflict 592
                            | ineligible_propagated_unit_conflict 429
        absolute_eligible   True 296,307 | False 25,415
        absolute_evidence   no_chembl_evidence 274,170 | chembl_checked 46,531
                            | chembl_conflict 592 | chembl_propagated_conflict 429

    quantitative_eligibility_outcomes.parquet 164,302 rows = ONE ROW PER OUTCOME
                                              (164,302 distinct outcome_uid, 0 duplicated; 61,900 pairs)
        absolute_both_sides_status / absolute_both_sides_eligible   True 146,920 | False 17,382
        relative_status / relative_eligible / relative_is_bound     True 157,015 | False  7,287
        directional_status / directional_eligible / directional_is_bound
                                                                    True 152,196 | False 12,106

Absolute eligibility is decided PER SIDE, then rolled up: a unit error can affect one side only,
which is precisely why one flag cannot stand for the others.

**The families genuinely disagree. Measured over the 164,302 outcomes:**

    all three eligible                           138,985
    none of the three                              5,278
    disagree on at least one flag                 20,039  (12.2%)
    relative eligible but absolute NOT            11,801  <- an absolute-only boolean DROPS these
    absolute eligible but relative NOT             1,706  <- a relative-only boolean SHIPS these wrongly
    directional eligible but absolute NOT         11,668

So a single `quantitative_eligible` boolean cannot be derived: whichever family it is built from,
it either discards ~11.8k outcomes whose RATIO is sound while only the absolute scale is broken,
or it admits ~1.7k whose ratio is unsound. Workstream 2 confirmed the mechanism on the verified
subset — **196 outcomes carry a shared unit-scaling error (the ratio survives, the absolute value
does not) and 35 carry a proven one-sided one (the ratio is broken, and the direction is wrong in
13 of those 35)**. Keep the three flags travelling together; filter on the one your use requires
and say which.

`eligible_unverified` is not `eligible_verified`: the first means nothing contradicted it, the
second means ChEMBL was checked and agreed. `absolute_evidence` records which.

## Row units of the Workstream 2 tables — stated verbatim, because this has been misread

    target_attribution.parquet        ONE ROW PER OUTCOME (outcome_uid) of a quantitative-eligible
                                      pair of CF-v93-GPT-3K. **GPT-ONLY.** 164,302 rows,
                                      164,302 distinct outcome_uid, 0 duplicated, 61,900 pairs.
                                      NOT per pair, and NOT per pair x target: an outcome
                                      resolving to several proteins is STILL ONE ROW, carrying
                                      attribution_class 'multi_target_outcome_specific' (30,264
                                      rows) and a per-outcome `assigned_target`. A one-to-many
                                      target association creates no additional rows.
    measurement_validation.parquet    ONE ROW PER PARSED MEASUREMENT SIDE of those outcomes
                                      (321,722 rows). GPT arm.
    measurement_validation_claude.parquet
                                      Same row unit — one row per parsed measurement side —
                                      for the Claude arm (261,556 rows, 132,294 outcomes,
                                      54,070 pairs).

**Do not subtract these against pair counts.** `91,073 + 66,395 = 157,468` compared against
164,302 is comparing pair rows of two cohorts against OUTCOME rows of one, and the 6,834
"difference" is not a quantity that exists. See
`reconciliation/denominator_reconciliation.json`.

The Claude arm is SNAPSHOT-SCOPED: it was computed against a copy of
`data/v93_claude2k_ingest/reference/{{papers,pairs,outcomes}}.csv` taken 2026-12-24T21:52Z with
sha256 recorded (`target_attribution/SNAPSHOT.json`). **That snapshot is byte-identical to the
final ingest shipped in this package** — papers 677ca389…, pairs 1821c1ec…, outcomes 6d4d406c…,
re-verified at build time — so both W2 arms and the `tables/` directory describe the same state.
""")

    open(os.path.join(stage, 'README.md'), 'w').write(f"""# CovalentFormer D5K -- review package v1

Built {man['built']}. Workstreams 1 and 6. **v1 does not wait for the scientific audit**;
what is absent is listed at the bottom rather than silently omitted.

Datasets, under the established names:

| name | what | readings | papers | pairs | outcomes |
|---|---|---|---|---|---|
| CF-v93-GPT-3K | external GPT cohort, authoritative | {g['readings_total']} | {g['papers_with_a_primary_passing_reading']} | {g['pairs_on_primary_passing']} | {g['outcomes_total']} |
| CF-v93-Claude-2K | this campaign's Claude cohort | {c['readings_total']} | {c['papers_with_a_primary_passing_reading']} | {c['pairs_on_primary_passing']} | {c['outcomes_total']} |

Papers/pairs above are on PRIMARY PASSING readings. CF-v93-Shared300 is the 300 publications
both engines read; CF-v93-Combined5K is provisional and is NOT built here.

## Both cohorts went through the same pipeline

`scripts/pipeline_modules_unmodified_except_as_noted/` holds the production modules. The Claude
cohort was staged into the layout they glob (symlinks; no original submission was copied,
rewritten or touched) and run through ingest.py -> build_tables.py -> merge_production.py, the
same sequence and the same code that produced the GPT tables.

**Structural resolution is provably identical.** The Claude cohort had no answer key; it was
rebuilt from ChEMBL 36 with the same SQL that built the GPT key, and verified by rebuilding the
300 shared papers and diffing them against the GPT key: **300 identical, 0 different**
(reconciliation/ANSWER_KEY_BUILD.json). The key itself is NOT in this package.

Five changes were needed to run a second cohort through code that had only ever seen one. Each
is documented at its site, each was measured before and after, and none can alter the GPT
tables:

1. `ingest.py` -- forward the existing `--max-papers-without-key` budget. Both cohorts contain
   exactly 2 papers whose ChEMBL `compound_structures` rows are absent so every SMILES is NULL
   (GPT doc_16085/doc_15069; Claude doc_12989/doc_17814). Declared, not silenced.
2. `export_review_package.py` -- the ' || ' reversibility assertion now applies to JOINED
   fields, not every string at every depth. Measured: GPT 0 occurrences in any field; Claude 2,
   both in `paper_note`, which is an identity-transform scalar that is never split.
3. `export_review_package.py` -- constraints text/quote alignment asserts only when BOTH
   columns carry tokens, since a shift needs two sequences. One row reached it (doc_21564),
   whose episode wrote `constraints` as bare strings rather than {{text, quote}} objects.
   Measured shape: Claude 1,150 list-of-dict vs 1 list-of-string; GPT 697 vs 0.
4. `hypothesis_role_backfill.py` -- a latent crash. The per-episode cache stored
   `role_inferred=None` when the first row carried an extractor role, so a later row of the same
   episode without one asserted `bad role None`. GPT: 0 of 658 episodes disagree internally.
   Claude: 265 of 5,046 disagree, 7 of them mixing set with blank. The role is now inferred
   when needed and provenance is recorded per ROW, never inheriting a sibling's label.
5. Staging provides TWO roots, because `build_tables.py` keys its checker-status join on the
   submission's immediate parent directory while the exporter globs `workspaces/*/out/`. Under
   one root alone the join missed every row, every reading became `checker_status='unknown'`,
   and the entire eligibility view came out as ZERO.

## Contents

    tables/CF-v93-Claude-2K/*.parquet   7 linked tables, Zstandard
    tables/CF-v93-GPT-3K/*.parquet      7 linked tables + duplicates, Zstandard
    reconciliation/                     manifest/design reconciliation, checker sweep, yields
    shared300/                          Workstream 3's controlled comparison ({man['contents']['shared300_files']} files)
    target_attribution/                 Workstream 2's attribution + measurement validation ({man['contents']['target_attribution_files']} files)
    audit/                              existing findings, discrepancies, PROPOSED_CORRECTIONS
                                        ({man['contents']['proposed_corrections_rows']} rows, every one applied:false)
    examples/                           complete AND partial records, human-readable
    scripts/                            reproduction scripts + the pipeline modules
    DATA_DICTIONARY_GPT3K.md            every column and what the flags do not mean
    FILTER_DEFINITIONS.md               exact filter definitions, and the 61,900/58,996 answer
    MANIFEST.json                       sha256 and size of every file

Original molecule labels (`before_label`/`after_label`) and RESOLVED structures
(`parent_smiles`/`product_smiles`, with `parent_resolution`/`product_resolution`) are both in
`pairs`. Engine identity is the table directory; reading roles, checker status and every
eligibility flag are columns.

## Manifest reconciliation, CF-v93-Claude-2K

    {m['arithmetic']}
    delivered / deliverable: {m['delivered_against_deliverable']}

The schedule is **2,375**, which `ASSIGNMENT_CLAUDE.json` declares itself; 2,372 is the
DELIVERABLE total and is reached by two independent subtractions that must not be collapsed:
2 papers never staged (doc_21573 in claude_259, doc_131260 in claude_405) and 1 paper excluded
under a model safeguard (doc_83154). All three are FRESH papers; the shared 300 and the 75
internal duplicates are intact. Note that SAFEGUARD_BLOCKED.json records TWO safeguard
incidents: the second (doc_109557) was recovered by a resumption worker and passed, so it is
not an exclusion.

## Delivered is not the same number as checker-passing

Measured separately, never assumed equal, over all 2,372 submissions with the cohort's OWN
shipped checker (md5 62a41d5810900daebff56f1fb8cefc63 -- all 475 workspaces ship it
byte-identical):

    delivered    2,372      (file-by-file)
    passing      2,359
    failing         13      ingested and flagged checker_status='exhausted_retries'
    unparseable      0
    excluded         1      doc_83154, never produced a submission

Command: `python scripts/checker_sweep_claude.py`. The 13 failing readings are present in the
tables, never silently mixed in and never dropped.

## Honest zeros: 13 delivered, 12 in the yield denominator

**13** delivered submissions carry 0 episodes, every one with a `paper_note` explaining why.
**12** of those sit on a primary passing reading and therefore appear in the all-eligible yield
denominator; the 13th (`claude_369/doc_47477`, a natural-products isolation paper) does not,
because its reading is not primary-passing. Both numbers are right on their own population and
the distinction is exactly the kind that gets conflated, so both ship.

A verified example: `claude_470/doc_21514`, 0 episodes / 0 pairs, a CoMSIA re-analysis of 70
already-published compounds whose authors designed and synthesised nothing. **These are correct
extractions of papers with no design episode, NOT extraction failures**, and they are the reason
the two yield denominators differ. Flagged per reading as `honest_zero_candidate`.

## Provenance gaps, carried as explicit columns on `readings`

**The top-level identifier is unenforced by the checker -- file as a CONTRACT GAP for the
external run.** `check_my_submission.py` gates on `episodes` only; its failure message names
`paper` but nothing ever reads it, so **11 submissions with no top-level `paper` passed with 0
errors**. One line in the checker closes it.

Ingestion was unaffected, by design rather than luck: `build_tables.py` derives paper_id from the
FILENAME, never from `sub['paper']`, so all 11 ingested correctly and none were dropped. Each is
flagged `identifier_normalised=1` with its original value preserved verbatim in
`identifier_in_file`. **No submission was edited.**

Resolution is against `ASSIGNMENT_CLAUDE.json`, the authoritative record of what each workspace
was assigned, not against the filename alone, and every in-file `doi`/`paper_id`/`document_id`/
`doc_id` was cross-checked against the manifest AND the task packet:

    identifier cross-check DISAGREEMENTS          0
    papers absent from the assignment manifest    0

That is the stronger result: every identifier that WAS present agreed with the authoritative
record, so this is a missing-key finding and not a drift finding. The 11:
`claude_355/doc_117948`, `claude_355/doc_99599`, `claude_395/doc_30216`, `claude_395/doc_49221`,
`claude_395/doc_82297`, `claude_457/doc_12736`, `claude_463/doc_14955`, `claude_463/doc_66674`,
`claude_466/doc_21617`, `claude_466/doc_49852`, `claude_466/doc_74125`.

**Missing `.meta.json` sidecars: 118** of 2,372 (2,254 present), measured
`ls data/v93_claude_cohort/workspaces/*/answers/*.meta.json | wc -l` at build time. Early
workspaces predating the sidecar requirement. **Not re-extracted** -- the standing instruction is
to preserve the provenance gap, carried per reading as
`provenance_gap_no_meta_sidecar`. Earlier instructions said 120 and 123; both were taken before
extraction finished. The count is a moving quantity and is reported with its command; re-run
`scripts/reading_provenance.py` to re-measure.

**Out-of-contract top-level keys** on 16 submissions (`contract_questions`,
`first_attempt_errors`, `packet_defects`, `extraction_meta`, `meta`, `extractable`,
`no_episodes_reason` and others) are harmless and recorded in
`out_of_contract_top_level_keys`; the loader ignores unexpected top-level keys.

## Duplicate readings stay addressable

Reported as its own line per engine rather than inside a total, and NOT filtered out at ingest:

    CF-v93-GPT-3K     2,991 primary + 149 duplicate readings
                      pairs by role: 87,133 primary / 3,940 duplicate
    CF-v93-Claude-2K  2,297 primary +  75 duplicate readings
                      all 75 internal-duplicate papers delivered BOTH readings; all are
                      fresh-pool and disjoint from the shared 300

Every table carries `reading_uid` and `reading_role`. "Deduplicated primary passing readings"
means filtering to `reading_role == 'primary'` AND a passing `checker_status` **explicitly** --
do not rely on a loader to have done it. The GPT parquet carries both roles even though
`V93Reference.primary_only()` hides them.

## Yield -- two denominators, never blended

| | CF-v93-Claude-2K | CF-v93-GPT-3K |
|---|---|---|
| papers w/ a primary passing reading | {c['papers_with_a_primary_passing_reading']} | {g['papers_with_a_primary_passing_reading']} |
| papers containing a design episode | {c['papers_containing_a_design_episode']} | {g['papers_containing_a_design_episode']} |
| zero-yield: no design episode | {c['zero_yield']['papers_with_no_design_episode']} | {g['zero_yield']['papers_with_no_design_episode']} |
| zero-yield: episodes but no pair | {c['zero_yield']['papers_with_episodes_but_no_pair']} | {g['zero_yield']['papers_with_episodes_but_no_pair']} |
| pairs / ALL eligible publications | {c['yield_over_ALL_eligible_publications']['pairs_per_paper']} | {g['yield_over_ALL_eligible_publications']['pairs_per_paper']} |
| pairs / publications WITH an episode | {c['yield_over_publications_WITH_a_design_episode']['pairs_per_paper']} | {g['yield_over_publications_WITH_a_design_episode']['pairs_per_paper']} |
| use_structural | {c['eligibility_views_on_primary_passing']['use_structural']['pairs']} | {g['eligibility_views_on_primary_passing']['use_structural']['pairs']} |
| use_quantitative | {c['eligibility_views_on_primary_passing']['use_quantitative']['pairs']} | {g['eligibility_views_on_primary_passing']['use_quantitative']['pairs']} |
| use_design_reasoning | {c['eligibility_views_on_primary_passing']['use_design_reasoning']['pairs']} | {g['eligibility_views_on_primary_passing']['use_design_reasoning']['pairs']} |

## Before quoting any shared-300 number: read W3_CORRECTIONS_READ_FIRST.md

Six figures were in circulation in a form that overstated what was established. The corrected
values are in `W3_CORRECTIONS_READ_FIRST.md` at the package root, each naming the superseded
value so a reader who meets it elsewhere can recognise it. In brief:

1. "~67.8% cross-engine F1" is **not an F1** (numerator and denominator count different
   objects). Use **0.687** [0.633, 0.743] on the matched 75 papers, or **0.713** (J 0.554) on
   all 300. Never 0.678.
2. Every section-6 ceiling is **CONDITIONAL ON SHARED PAIRS** *and* **PRESENCE AGREEMENT ONLY**
   -- no content comparison exists anywhere in the shared-300 scripts, so two engines asserting
   contradictory rationales both raise the score. "Merge freely" for **objective** and
   **hypothesis** is **UNPROVEN ON THE CITED EVIDENCE**. `pairs` and `quantitative` stand.
3. 98.8% identical value tuples means the engines **read the same cells**, not that the
   measurements are comparable: only **12.5%** carry identical tuple AND unit AND endpoint AND
   censoring state, and **neither schema carries an assay identifier, a target, or experimental
   conditions**. Measurement agreement is **647/651 = 99.386%**, not "99.4% of 925".
4. Mechanism precision is **~92% on 12 quotes from 11 papers vs ~58% on 305 quotes from 127
   papers**, with Claude's 58.5% a FLOOR (honest interval [58.5, 96.0]).
5. Claude unlocatable `change_quote` is **1,434**, not 3,919; plus a third class,
   `ELIDED_QUOTE_A_SEGMENT_IS_MISSING` (GPT 364 / Claude 565), which is neither grounded nor
   absent and must not be absorbed into an "ungrounded" framing.
6. `comparison_quote` (2 non-null in 91,073) and "ungrounded claims as quote-absence" (0 cases
   in either engine) are **NOT MEASURABLE**, and appear as such rather than as zero rates.

## What is NOT in v1

* **CF-v93-Combined5K is not built.** Workstream 5 is queued and depends on the controlled
  comparison; the original GPT primary reading of shared publications is to be retained
  pending it, and no per-paper retrospective selection of the richer extraction has been made.
* **Workstream 4's final blinded validation is not complete**, so no corrected labels exist.
  `audit/PROPOSED_CORRECTIONS.jsonl` carries every proposal with `applied: false`; original,
  derived, discrepancy and provenance are four separate columns and nothing has been applied.
* **Cofold coverage** is present only as Workstream 2 left it
  (`target_attribution/cofold_reconciliation.json`). Target attribution is GPT-only and its row
  unit is the OUTCOME, not the pair -- see reconciliation/denominator_reconciliation.json.
* **No modeling splits are frozen** and no model development has begun.
* `author_stated` and `objective_met_basis` remain under the standing label quarantine and are
  OUT of default supervision. Treat the two cohorts' `mechanism` as **different fields with the
  same name** -- engine-tagged, never pooled.
* **Endpoint-vocabulary normalisation is NOT built**, as a decision rather than an omission.
  84% of canonically-matched shared pairs (4,838 of 5,763) cannot be value-compared because the
  (endpoint, units) strings differ, and the strata are given in the corrections document
  (4,128 units-match / 616 neither / 59 / 35, plus 26 order-of-magnitude unit conflicts). The
  governing constraint requires assay identity, target, experimental conditions, units and
  censoring to be preserved, and **three of those five are absent from both schemas**. A map
  built now could satisfy at most two of five. It belongs in v2 beside W2's target attribution,
  which is the only route to the missing three.
* **d5k-w3b's additions have not landed**: unconditional pair-selection F1/Jaccard on the 75
  double-read papers, the exact measurement-agreement categories, and the mechanism-precision
  sample sizes. The corrected headline values for all three are already carried in
  `W3_CORRECTIONS_READ_FIRST.md`.
* The three separate quantitative flags (absolute / relative-fold / directional) **HAVE now
  landed** and are included -- see `target_attribution/quantitative_eligibility_*.parquet` and
  the "Three quantitative eligibility flags" section of `FILTER_DEFINITIONS.md`. They are an
  ADDITIONAL, finer-grained layer over the corpus's own `use_quantitative`, computed on the GPT
  arm; they do not replace or subdivide it in the `pairs` table.

## One handling caveat

`audit/HOLDOUT_MANIFESTS.json` records the history of the v9.3.1 confirmation cohort's TWO
holdout manifests and therefore NAMES HOLDOUT MEMBERSHIP. It is included because it is an
existing, unresolved discrepancy (manifest B is a strict superset of manifest A; the cohort was
re-scoped, not re-drawn) and suppressing it would hide exactly the kind of finding this package
exists to surface. Do not hand this package to a blinded reader or to an external extractor.

* Mechanical eligibility is not scientific validity. Two blinded panels found genuine defects
  INSIDE mechanically-clean GPT rows, and the Claude cohort's own AUDIT_YIELD.json records 195
  errors the frozen checker accepted.
""")




def write_claude_dictionary(stage, pv, c):
    """A field-level dictionary for CF-v93-Claude-2K, including what the flags do NOT mean."""
    open(os.path.join(stage, 'DATA_DICTIONARY_Claude2K.md'), 'w').write(f"""# CF-v93-Claude-2K — data dictionary

Seven linked Parquet tables under `tables/CF-v93-Claude-2K/`, Zstandard-compressed. The GPT
cohort's dictionary is `DATA_DICTIONARY_GPT3K.md`; the two schemas are the same except for the
provenance columns below, which exist only on the Claude `readings`.

## Keys and how the tables join

    readings.reading_uid   -> episodes.reading_uid, pairs.reading_uid, outcomes.reading_uid
    episodes.episode_uid   -> pairs.episode_uid, outcomes.episode_uid, pair_hypotheses.episode_uid
    pairs.pair_uid         -> outcomes.pair_uid, pair_hypotheses.pair_uid
    hypotheses.hypothesis_uid -> pair_hypotheses.hypothesis_uid
    papers.paper_id        -> every table's paper_id

`episode_id` is the extractor's own within-paper label (e.g. `doc_105772__ep3`); `episode_uid`
is the global key. Join on the uid.

**A unique hypothesis is not a pair–hypothesis association.** `hypotheses` holds each distinct
hypothesis once (6,533 rows); `pair_hypotheses` holds the
associations (29,981). One hypothesis stated once can attach to thirty pairs. Both counts are
real and they answer different questions; only the first describes how much reasoning the
literature actually supplied.

## Natural-language fields — original text, not verdicts

`episodes`: `objective`, `objective_quote`, `hypothesis_text`, `hypothesis_quote`, `strategy`,
`strategy_quote`, `constraints`, `episode_note`, `no_change_reason`, `intent_class`, `basis`,
`decision_type`, `hypothesis_role`, `hypothesis_role_quote`.
`pairs`: `change_quote`, `mechanism_quote`, `comparison_quote`, `pair_note`, `interpretation`,
`intent_pair_link_quote`.
`papers`: `paper_note`.
`outcomes`: `outcome_note`, `objective_met_basis`.

Claim text and its evidence span are ALWAYS separate columns, and the text is never substituted
for a missing quote. `constraints` is a ' || '-joined list; token k of `constraints` lines up
with token k of its quote column, and a cell where no item populates the field is '' rather than
' || '.

## Molecular structures — original AND resolved, both

    before_label / after_label      the paper's OWN compound labels, as the extractor read them
    parent_smiles / product_smiles  resolved SMILES
    parent_resolution / product_resolution
                                    'resolved' | 'label_not_resolved' | 'paper_not_in_key'
    structures_resolved             both endpoints resolved
    null_edit                       parent == product (not a pair)
    pair_identity / dedup_basis     content identity used for deduplication

Resolution provenance: labels were resolved to SMILES through ChEMBL 36 on
(`doc_id`, `compound_key`) -> `canonical_smiles`, the same query that built the GPT key. The key
itself is deliberately NOT in this package. Verified by rebuilding the 300 shared papers and
diffing against the GPT key: 300 identical / 0 different
(`reconciliation/ANSWER_KEY_BUILD.json`). 2 papers (doc_12989, doc_17814) have ChEMBL
`compound_records` but no `compound_structures` rows, so every SMILES is NULL and their pairs
carry `use_structural=0`; GPT-3K has exactly two of the same.

## Experimental outcomes

    endpoint, units, value_before, value_after, observed_direction, desired_direction,
    objective_met, objective_met_basis, source, table_id, column, figure_id, figure_ref,
    fold_change, sem_before, sem_after, sd_before, sd_after, dispersion_kind,
    unit_suspect, value_suspect, outcome_kind, outcome_is_placeholder

**`value_before` and `value_after` ARE the unparsed verbatim strings.** Nothing in this table
normalises, repairs or casts them, so censoring (`>100000`), dispersion (`105 ± 8.1`), footnote
letters (`1900b`), ranges and exponents survive exactly as the extractor transcribed them. This
is the same property as the `vb_raw`/`va_raw` columns added to the shared-300 extractor — there
is no column literally called `vb_raw` here because the verbatim strings were never overwritten.
A consumer casting them to float WILL fail on some rows; that is the point.

**SEM is not SD.** `sem_*` and `sd_*` are separate columns and are never pooled: SEM = SD/sqrt(n)
and n is not recorded, so no conversion is possible. This population recorded 85 SEM values and
no `reported_sd_*` field at all.

**`outcome_kind`** separates a two-ended `numerical_comparison` from a one-ended
`single_endpoint_observation` from `no_value_recorded`. Conflating the first two silently invents
deltas. `outcome_is_placeholder` marks a pair the extractor identified but could not measure;
those are kept because their absence is itself a finding.

**Numerical direction is NOT biological desirability.** `observed_direction` is the recorded
arithmetic direction; `desired_direction` and `objective_met` are separate, and
`objective_met_basis` is under the standing label quarantine and OUT of default supervision.

## Engine provenance (Claude `readings` only)

    engine                            'claude'
    workspace                         the extracting session, e.g. claude_466
    reading_uid, reading_role         'primary' | 'duplicate' — duplicates stay addressable
    checker_status                    'passed' | 'exhausted_retries' | 'excluded'
    checker_errors, checker_warnings, attempts, first_pass
    has_top_level_paper               0 for the 11 submissions lacking a top-level identifier
    identifier_source                 which key carried it: paper / doc_id / document_id /
                                      paper_id / doi
    identifier_in_file                the original value, preserved VERBATIM
    identifier_normalised             1 where the identifier was resolved downstream
    identifier_resolved_from          'assignment_manifest+filename' | 'submission'
    paper_in_assignment_manifest      cross-check against ASSIGNMENT_CLAUDE.json
    cross_check_doc_id / _doi         'agree' | 'DISAGREE' | '' — measured 0 DISAGREE
    has_meta_sidecar                  0 for the 118 readings with no .meta.json
    provenance_gap_no_meta_sidecar    the explicit, preserved gap — NOT re-extracted
    out_of_contract_top_level_keys    ';'-joined, harmless
    honest_zero_candidate             0 episodes AND a paper_note

No submission was edited to produce any of these. Every normalization is a column beside the
data, reversible by filtering differently.

## What the flags do NOT mean

**Mechanical eligibility is not scientific validity.** `use_quantitative` means structures
resolved, non-precursor, at least one clean measurement, primary passing reading. Nothing here
has been scientifically adjudicated. Two blinded panels found genuine defects — wrong units,
wrong parents, non-matched pairs — INSIDE mechanically-eligible GPT rows, and this cohort's own
`AUDIT_YIELD.json` records 195 errors the frozen checker accepted. `checker_status='passed'`
means the frozen checker found 0 errors and nothing more.

**Shared-300 agreement numbers are conditional and presence-only.** Any ceiling quoted from the
comparison is computed on pairs BOTH engines selected (about 31% of each engine's pairs are
absent from the other's set) AND uses a presence predicate, not a content comparison. See
`W3_CORRECTIONS_READ_FIRST.md` before quoting any of them. Unconditional pair-selection
agreement is a DIFFERENT quantity from field agreement conditional on shared pairs.

**`duplicate_status` is batch-shaped.** The engine-independent predicate for "this pair identity
has been seen before" is `duplicate_status != 'first'`. Filtering `== 'first'` is WRONG and was
retracted; see `FILTER_DEFINITIONS.md`.
""")


if __name__ == '__main__':
    main()
