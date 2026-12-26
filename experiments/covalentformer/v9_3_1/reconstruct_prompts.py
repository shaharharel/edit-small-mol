#!/usr/bin/env python3
"""Recover the rendered prompt text for a gate-path run, and PROVE it is the prompt that ran.

THE PROBLEM. ``op_infer`` (``cli.py infer``) stores ``prompt_sha256`` and ``prompt_chars`` per
query and no prompt text, and writes no ``raw_log.jsonl``. A hash proves two runs used the same
prompt; it cannot say what the prompt was. M0-Y's 0/46 was diagnosed from file timestamps because
no arm stored its prompt, and a hash would not have rescued it -- the question was what was asked,
not whether it was consistent.

THE OBSERVATION THAT MAKES THIS FREE. The hashed string is ``renderer.render(record, task)``,
which is deterministic in (record, task, tokenizer chat template, pocket_mode). So the prompt can
be re-rendered offline from the panel and checked against the stored hash. This needs the
TOKENIZER only -- no GPU, no 28 GB of weights, no regeneration.

WHY THIS IS BETTER THAN RE-RUNNING ON THE SCORED PATH. A re-run gives prompts whose correspondence
to the scored generations rests on the two runs being identical. Reconstruction gives prompts whose
correspondence is CRYPTOGRAPHIC: if the sha256 matches, this is byte-for-byte the string the model
received. If any query mismatches, the reconstruction is wrong and this REFUSES rather than
shipping a plausible prompt beside a real generation -- which would be worse than no prompt at all.
"""
import argparse
import hashlib
import json
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifact', required=True, help='infer_<ARM>.json from the gate path')
    ap.add_argument('--panel', required=True, help='the queries file that run was given')
    ap.add_argument('--tokenizer', required=True)
    ap.add_argument('--pocket-mode', default='none')
    ap.add_argument('--out', required=True, help='prompts.jsonl to write')
    a = ap.parse_args(argv)

    from sarsmith_model import inference as inf
    from transformers import AutoTokenizer

    doc = json.load(open(a.artifact))
    rows = doc.get('rows') or []
    if not rows:
        print('[REFUSED] artifact has no rows', file=sys.stderr)
        return 4
    task = (doc.get('mode') or doc.get('method_id') or '').strip()
    spec = inf.METHODS.get(doc.get('method_id') or '')
    task = spec.task if spec else task

    recs = json.load(open(a.panel)) if open(a.panel).read(1).strip() == '[' else \
        [json.loads(l) for l in open(a.panel) if l.strip()]
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    renderer = inf.PromptRenderer(tok, pocket_mode=a.pocket_mode)

    # The loader is the one the run used, so the Query objects are built identically.
    queries = inf.load_queries(a.panel) if hasattr(inf, 'load_queries') else None
    by_id = {}
    if queries:
        for q in queries:
            by_id[str(getattr(q, 'query_id', ''))] = q

    matched, mismatched, missing, out_rows = 0, [], [], []
    for r in rows:
        qid = str(r.get('query_id'))
        q = by_id.get(qid)
        if q is None:
            missing.append(qid)
            continue
        # op_infer renders the RECORD, not the Query: `recs = [q.record() for q in _qs]`
        # at cli.py:1405 and `renderer.render(r, spec.task)` at :1582. Rendering the Query
        # itself raises AttributeError on get_field -- which is how I found this.
        text = renderer.render(q.record(), task)
        h = hashlib.sha256(text.encode('utf-8')).hexdigest()
        stored = r.get('prompt_sha256')
        ok = (h == stored)
        if ok:
            matched += 1
        else:
            mismatched.append(qid)
        out_rows.append({'query_id': qid, 'task': task, 'prompt': text,
                         'prompt_sha256_recomputed': h, 'prompt_sha256_stored': stored,
                         'verified': ok, 'prompt_chars': len(text),
                         'prompt_chars_stored': r.get('prompt_chars')})

    print(f'[prompts] rows={len(rows)} verified={matched} '
          f'mismatched={len(mismatched)} unresolved={len(missing)}')
    if mismatched or missing:
        print(f'[REFUSED] {len(mismatched)} hash mismatch(es) {mismatched[:4]}, '
              f'{len(missing)} query_id(s) not resolvable {missing[:4]}. A reconstructed prompt '
              'that does not hash to the stored value is NOT the prompt that ran; shipping it '
              'beside a real generation would be worse than shipping none.', file=sys.stderr)
        return 4
    with open(a.out, 'w') as fh:
        for row in out_rows:
            fh.write(json.dumps(row, sort_keys=True) + '\n')
    print(f'[prompts] wrote {a.out}: {matched}/{len(rows)} prompts, every one hash-verified '
          'byte-for-byte against the string the model received')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
