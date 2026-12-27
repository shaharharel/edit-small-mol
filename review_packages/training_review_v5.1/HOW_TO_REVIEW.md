# SARsmith training review v5.1 — fetchable copy

This directory is the **extracted contents** of `SARsmith_training_review_v5.1.zip`
(zip sha256 `16b5a80b77a01c39…`, 3,903,909 bytes). It is committed so a reviewer can
fetch it with git rather than needing the archive transferred.

    git fetch origin recovery/post-a60c185-v100
    git checkout origin/recovery/post-a60c185-v100 -- review_packages/training_review_v5.1

## Verify before reading

    python3 - <<'PY'
    import json,hashlib,os
    d='review_packages/training_review_v5.1'
    m=json.load(open(os.path.join(d,'MANIFEST.json')))
    ok=sum(hashlib.sha256(open(os.path.join(d,e['dest']),'rb').read()).hexdigest()==e['staged_sha256']
           for e in m['entries'])
    print(ok, 'of', len(m['entries']), 'verified')
    PY

Expected: `136 of 136 verified`.

## Counting rule

160 zip members = 138 files + 22 directory entries. 136 of the 138 files carry manifest
entries; the two that do not are `MANIFEST.json` and `SHA256SUMS`, which cannot appear in
their own verification set — each would have to contain its own hash. **Any other
difference is an evidence gap rather than this convention.** See `COUNTING_RULE` in
`MANIFEST.json`.

## Note on the manifest's key names

Entries are keyed on `dest`, with hashes under `source_sha256` / `staged_sha256` and sizes
under `source_bytes` / `staged_bytes`. A verifier guessing `path`/`sha256`/`bytes` gets a
clean, well-formed "every entry mismatched" from keys that do not exist. Two readers have
already made that mistake on this manifest.
