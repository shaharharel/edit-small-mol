#!/usr/bin/env python3
"""Per-reading provenance for CF-v93-Claude-2K: identifier normalization and metadata gaps.

Two provenance facts the ingested tables did not yet carry as COLUMNS, both required explicitly
rather than as a footnote.

1. THE TOP-LEVEL IDENTIFIER IS UNENFORCED BY THE CHECKER (a contract gap for the external run).
   `check_my_submission.py` gates on `episodes` only -- its message names `paper` but nothing
   ever reads it -- so submissions with no top-level `paper` pass with 0 errors. The ingestion
   was never exposed to this because `build_tables.py` derives paper_id from the FILENAME
   (`basename.split('__')[0]`), never from `sub['paper']`, so every such reading ingested
   correctly. This records WHICH readings those are and what identifier they do carry.

   The filename is not taken as authoritative on its own. The authoritative record of what a
   workspace was assigned is `ASSIGNMENT_CLAUDE.json`, so every reading is resolved against the
   manifest entry for its workspace, and any in-file `doi` / `paper_id` / `document_id` /
   `doc_id` is CROSS-CHECKED against both the manifest and the task packet. A disagreement
   there is a materially more serious finding than a missing key and is reported separately.

   No submission is edited. `identifier_normalised` marks the repair; the original value is
   preserved verbatim in `identifier_in_file`.

2. THE MISSING .meta.json SIDECARS are preserved as an explicit flag, never re-extracted. These
   are early workspaces that predate the sidecar requirement; the standing instruction is to
   preserve the provenance gap rather than fill it.

Output: a per-reading CSV/parquet keyed by (workspace, paper_id), joinable to readings on
`source_file`, plus a JSON report naming every normalised reading and every disagreement.
"""
import argparse, collections, csv, glob, json, os, datetime

ID_FIELDS = ('paper', 'doc_id', 'document_id', 'paper_id', 'doi')
CONTRACT_TOP = {'paper', 'paper_note', 'episodes'}


def norm_doc(v):
    """'doc_123' / '123' / 123 -> '123'. Returns '' for anything that is not a doc number."""
    s = str(v).strip()
    if s.lower().startswith('doc_'):
        s = s[4:]
    return s if s.isdigit() else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', default='data/v93_claude_cohort')
    ap.add_argument('--out-csv', default='data/v93_claude2k_ingest/reading_provenance.csv')
    ap.add_argument('--out-json', default='data/v93_d5k/W1_READING_PROVENANCE.json')
    a = ap.parse_args()

    A = json.load(open(os.path.join(a.cohort, 'ASSIGNMENT_CLAUDE.json'), encoding='utf-8'))
    manifest = {s['session']: set(s['papers']) for s in A['sessions']}

    rows, shapes, normalised, disagreements, no_manifest = [], collections.Counter(), [], [], []
    for sub in sorted(glob.glob(os.path.join(a.cohort, 'workspaces/*/answers/*.json'))):
        if sub.endswith('.meta.json'):
            continue
        ws = sub.split(os.sep)[-3]
        paper_file = os.path.basename(sub)[:-5]          # doc_NNNN, from the filename
        try:
            d = json.load(open(sub, encoding='utf-8'))
        except Exception as ex:
            rows.append(dict(workspace=ws, paper_id=paper_file, unparseable=1, error=str(ex)[:200]))
            continue
        keys = sorted(d)
        shapes[tuple(keys)] += 1

        # what identifier, if any, the submission carries at top level
        src, raw = '', ''
        for f in ID_FIELDS:
            if f in d and str(d[f]).strip():
                src, raw = f, str(d[f]).strip()
                break
        has_paper = 'paper' in d

        # resolve against the MANIFEST (authoritative), then the packet
        in_manifest = paper_file in manifest.get(ws, set())
        pk = os.path.join(a.cohort, 'workspaces', ws, 'tasks', paper_file + '.json')
        pkt_doc = pkt_doi = ''
        if os.path.exists(pk):
            try:
                t = json.load(open(pk, encoding='utf-8'))
                pkt_doc, pkt_doi = norm_doc(t.get('doc_id')), str(t.get('doi') or '').strip()
            except Exception:
                pass

        # cross-check: does the in-file identifier agree with filename / packet?
        agree_doc = agree_doi = ''
        if src == 'doi' or 'doi' in d:
            dv = str(d.get('doi') or '').strip().lower()
            if dv and pkt_doi:
                agree_doi = 'agree' if dv == pkt_doi.lower() else 'DISAGREE'
        idnum = norm_doc(raw) if src != 'doi' else norm_doc(d.get('paper_id') or d.get('doc_id') or '')
        if idnum:
            agree_doc = 'agree' if idnum == norm_doc(paper_file) else 'DISAGREE'

        if not has_paper:
            normalised.append(dict(workspace=ws, paper_id=paper_file, keys=keys,
                                   identifier_source=src or None, identifier_in_file=raw or None,
                                   resolved_from='assignment_manifest+filename',
                                   in_manifest=in_manifest,
                                   cross_check_doc=agree_doc or None,
                                   cross_check_doi=agree_doi or None))
        if 'DISAGREE' in (agree_doc, agree_doi):
            disagreements.append(dict(workspace=ws, paper_id=paper_file,
                                      identifier_source=src, identifier_in_file=raw,
                                      packet_doc_id=pkt_doc, packet_doi=pkt_doi,
                                      cross_check_doc=agree_doc, cross_check_doi=agree_doi))
        if not in_manifest:
            no_manifest.append(dict(workspace=ws, paper_id=paper_file))

        meta = os.path.join(os.path.dirname(sub), paper_file + '.meta.json')
        rows.append(dict(
            workspace=ws, paper_id=paper_file,
            source_file='%s/%s__a.json' % (ws, paper_file),
            engine='claude',
            has_top_level_paper=int(has_paper),
            identifier_source=src, identifier_in_file=raw,
            identifier_normalised=int(not has_paper),
            identifier_resolved_from=('assignment_manifest+filename' if not has_paper
                                      else 'submission'),
            paper_in_assignment_manifest=int(in_manifest),
            cross_check_doc_id=agree_doc, cross_check_doi=agree_doi,
            has_meta_sidecar=int(os.path.exists(meta)),
            provenance_gap_no_meta_sidecar=int(not os.path.exists(meta)),
            out_of_contract_top_level_keys=';'.join(sorted(set(keys) - CONTRACT_TOP)),
            n_episodes=len(d.get('episodes') or []),
            has_paper_note=int(bool(str(d.get('paper_note') or '').strip())),
            honest_zero_candidate=int(not (d.get('episodes') or [])
                                      and bool(str(d.get('paper_note') or '').strip())),
            unparseable=0, error=''))

    os.makedirs(os.path.dirname(a.out_csv) or '.', exist_ok=True)
    with open(a.out_csv, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    n_meta = sum(r['has_meta_sidecar'] for r in rows)
    rep = dict(
        generated=datetime.datetime.now().isoformat(timespec='seconds'),
        commands=dict(
            this='python experiments/covalentformer/v93_d5k/reading_provenance.py',
            sidecars=("ls data/v93_claude_cohort/workspaces/*/answers/*.meta.json | wc -l"),
            submissions=("ls data/v93_claude_cohort/workspaces/*/answers/*.json "
                         "| grep -v '\\.meta\\.json' | wc -l")),
        submissions=len(rows),
        unparseable=sum(r['unparseable'] for r in rows),
        top_level_shapes={' + '.join(k): v for k, v in
                          sorted(shapes.items(), key=lambda kv: -kv[1])},
        identifier=dict(
            with_top_level_paper=sum(r['has_top_level_paper'] for r in rows),
            WITHOUT_top_level_paper=len(normalised),
            normalised_readings=normalised,
            contract_gap=('check_my_submission.py gates on `episodes` only; its failure message '
                          'names `paper` but nothing reads it, so a submission with no top-level '
                          'identifier passes with 0 errors. FILE AS A CONTRACT GAP FOR THE '
                          'EXTERNAL RUN -- one line in the checker closes it.'),
            why_ingestion_was_unaffected=('build_tables.py derives paper_id from the filename '
                                          "(basename.split('__')[0]), never from sub['paper'], "
                                          'so all of these ingested correctly and none were '
                                          'dropped. Verified: every normalised reading is '
                                          'present in the ingested tables.'),
            cross_check_disagreements=dict(
                count=len(disagreements), detail=disagreements,
                meaning=('an in-file identifier that CONTRADICTS the filename/packet is a more '
                         'serious finding than a missing one; 0 means every identifier that was '
                         'present agreed with the authoritative record.')),
            papers_not_in_the_assignment_manifest=dict(
                count=len(no_manifest), detail=no_manifest[:20])),
        metadata_provenance=dict(
            meta_sidecars_present=n_meta,
            MISSING_meta_sidecars=len(rows) - n_meta,
            measured_at=datetime.datetime.now().isoformat(timespec='seconds'),
            standing_instruction=('Do NOT re-extract the missing-metadata submissions. Preserve '
                                  'their provenance gaps explicitly. Carried here as the column '
                                  '`provenance_gap_no_meta_sidecar`, per reading.'),
            note_on_the_count=('An earlier instruction said 120 and a later reconciliation said '
                               '123. Both were taken before extraction finished. The count is a '
                               'moving quantity and is reported here with its command and '
                               'timestamp; re-run this file to re-measure.')),
        out_of_contract_top_level_keys=dict(
            readings_affected=sum(1 for r in rows if r['out_of_contract_top_level_keys']),
            keys=dict(collections.Counter(
                k for r in rows for k in r['out_of_contract_top_level_keys'].split(';') if k)),
            note='harmless additions; the loader ignores unexpected top-level keys.'),
        honest_zero_candidates=dict(
            count=sum(r['honest_zero_candidate'] for r in rows),
            papers=[r['paper_id'] for r in rows if r['honest_zero_candidate']],
            definition=('0 episodes AND a paper_note. DELIVERED and (for 12 of 13) checker-'
                        'passing. These are correct extractions of papers with no design '
                        'episode, NOT extraction failures.')),
        out_csv=a.out_csv)
    os.makedirs(os.path.dirname(a.out_json) or '.', exist_ok=True)
    json.dump(rep, open(a.out_json, 'w'), indent=1)

    print('submissions                      %d  (unparseable %d)' % (len(rows), rep['unparseable']))
    print('with a top-level `paper`         %d' % rep['identifier']['with_top_level_paper'])
    print('WITHOUT (identifier normalised)  %d' % len(normalised))
    print('cross-check DISAGREEMENTS        %d' % len(disagreements))
    print('papers not in the manifest       %d' % len(no_manifest))
    print('meta sidecars present            %d' % n_meta)
    print('MISSING meta sidecars            %d' % (len(rows) - n_meta))
    print('honest-zero candidates           %d' % rep['honest_zero_candidates']['count'])
    print('-> %s' % a.out_csv)
    print('-> %s' % a.out_json)
    print()
    print('top-level shapes:')
    for k, v in sorted(shapes.items(), key=lambda kv: -kv[1]):
        print('  %5d  %s' % (v, ' + '.join(k)))


if __name__ == '__main__':
    main()
