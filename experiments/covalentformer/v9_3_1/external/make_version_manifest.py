#!/usr/bin/env python3
"""Build the reproducible version manifest for an external extraction round.

An external team cannot reproduce a run from our paths: they do not have our directory layout and
they should not need it. What they need is a list of ARTEFACTS BY CONTENT HASH -- the rules they
worked to, the checker that graded them, the packets they were given, and the materials they were
qualified on -- so that any later disagreement can be settled by asking "which bytes did you have?"
rather than "which version did you mean?".

Every entry is (role, sha256, size, local path at build time). The local path is recorded for OUR
convenience only; the hash is the identity. Roles are stable across rounds; paths are not.

Run:  python3 experiments/covalentformer/v9_3_1/external/make_version_manifest.py
Out:  data/v9_3_1_external/VERSION_MANIFEST.json

Stdlib only, by design: the manifest must be rebuildable by anyone, including the external team, with
no environment to install.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
OUT = os.path.join(REPO, 'data', 'v9_3_1_external', 'VERSION_MANIFEST.json')

# role -> repo-relative path. Roles are the stable names an external team quotes back at us.
SINGLE_FILES = {
    'rules_document':            'experiments/covalentformer/v9_3_1/CONTRACT.md',
    'checker':                   'experiments/covalentformer/v9_3_1/check_my_submission.py',
    'extraction_instructions':   'experiments/covalentformer/v9_3_1/external/EXTRACTION_INSTRUCTIONS.md',
    'vocabulary_reference':      'experiments/covalentformer/v9_3_1/external/VOCABULARY_REFERENCE.md',
    'qualification_exercise':    'experiments/covalentformer/v9_3_1/external/QUALIFICATION_EXERCISE.md',
    'production_estimate':       'experiments/covalentformer/v9_3_1/external/PRODUCTION_ESTIMATE.md',
    'acceptance_criteria':       'experiments/covalentformer/v9_3_1/ACCEPTANCE_CRITERIA.md',
    'audit_sample_manifest':     'data/v9_3_audit200/SAMPLE_MANIFEST.json',
    'audit_consolidated_table':  'data/v9_3_audit200/AUDIT_CONSOLIDATED_200.csv',
    'audit_readings_table':      'data/v9_3_audit200/AUDIT_READINGS_240.csv',
}

# Files that must NEVER be shipped with a packet, listed here so a dispatch script can assert their
# absence by hash as well as by name.
WITHHELD = {
    'qualification_answer_key':  'experiments/covalentformer/v9_3_1/external/QUALIFICATION_ANSWER_KEY.INTERNAL.md',
}

# Directories whose files are hashed individually and rolled up.
PACKET_DIRS = {
    'task_packets_fresh':    'data/v9_3_run/tasks_fresh',
    'task_packets_existing': 'data/v9_3_packets_repaired/tasks',
}


def sha256_file(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            n += len(b)
            h.update(b)
    return h.hexdigest(), n


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def enum_block(contract_path: str) -> dict | None:
    """The contract's machine-readable enum block, hashed on its own.

    This is the half of the contract the checker must agree with, and it is the part most likely to
    change without the surrounding prose changing. Hashing it separately lets an external team see
    that the vocabularies they worked to are the ones we graded against, even if the prose moved.
    """
    try:
        text = open(contract_path, encoding='utf-8').read()
    except OSError:
        return None
    m = re.search(r'<!--\s*ENUMS:BEGIN\s*-->(.*?)<!--\s*ENUMS:END\s*-->', text, re.S)
    if not m:
        return None
    body = m.group(1)
    fields = dict(
        (k.strip(), [v.strip() for v in vals.split('|')])
        for k, vals in re.findall(r'^\s*([a-z_]+):\s*(.+)$', body, re.M)
    )
    return {
        'sha256': sha256_bytes(body.encode('utf-8')),
        'n_fields': len(fields),
        'fields': fields,
    }


def git_describe() -> dict:
    def run(*args):
        try:
            return subprocess.run(args, cwd=REPO, capture_output=True, text=True,
                                  timeout=20).stdout.strip() or None
        except Exception:
            return None
    return {
        'commit': run('git', 'rev-parse', 'HEAD'),
        'branch': run('git', 'rev-parse', '--abbrev-ref', 'HEAD'),
        'dirty': bool(run('git', 'status', '--porcelain')),
        'note': 'Recorded for our traceability only. The content hashes above are the identity; a '
                'commit id is meaningless to a team without this repository.',
    }


def hash_dir(rel: str) -> dict:
    root = os.path.join(REPO, rel)
    if not os.path.isdir(root):
        return {'present': False, 'path': rel}
    entries = []
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name)
        if not os.path.isfile(p) or name.startswith('.'):
            continue
        digest, size = sha256_file(p)
        entries.append({'name': name, 'sha256': digest, 'bytes': size})
    # Roll-up: hash of "name sha256\n" lines, so the set identity is one value and order-independent.
    rollup = sha256_bytes(''.join(f"{e['name']} {e['sha256']}\n" for e in entries).encode('utf-8'))
    return {
        'present': True,
        'path': rel,
        'n_files': len(entries),
        'rollup_sha256': rollup,
        'total_bytes': sum(e['bytes'] for e in entries),
        'files': entries,
    }


def main() -> int:
    manifest: dict = {
        'manifest_version': 1,
        'built_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'purpose': 'Identify, by content hash, every artefact an external extraction round was run '
                   'against, so a run can be reproduced or a disagreement settled without reference '
                   'to our directory layout.',
        'hash': 'sha256',
        'python': sys.version.split()[0],
        'dependencies': 'none beyond the Python standard library (the checker and this script are '
                        'stdlib-only; a packet-rendering step, if used, has its own manifest)',
        'artifacts': {},
        'withheld_from_candidates': {},
        'packet_sets': {},
    }

    missing = []
    for role, rel in SINGLE_FILES.items():
        p = os.path.join(REPO, rel)
        if not os.path.isfile(p):
            missing.append(role)
            manifest['artifacts'][role] = {'present': False, 'path': rel}
            continue
        digest, size = sha256_file(p)
        manifest['artifacts'][role] = {'present': True, 'path': rel, 'sha256': digest, 'bytes': size}

    for role, rel in WITHHELD.items():
        p = os.path.join(REPO, rel)
        if os.path.isfile(p):
            digest, size = sha256_file(p)
            manifest['withheld_from_candidates'][role] = {
                'path': rel, 'sha256': digest, 'bytes': size,
                'rule': 'MUST NOT appear in any candidate packet or external archive. A dispatch '
                        'check should assert this hash is absent from everything it ships.',
            }

    eb = enum_block(os.path.join(REPO, SINGLE_FILES['rules_document']))
    manifest['artifacts']['rules_enum_block'] = eb or {
        'present': False,
        'note': 'The rules document carries no machine-readable enum block. The checker and the '
                'rules can then disagree silently; this has happened before.',
    }

    for role, rel in PACKET_DIRS.items():
        manifest['packet_sets'][role] = hash_dir(rel)

    manifest['git'] = git_describe()
    manifest['missing_roles'] = missing

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, indent=1, sort_keys=False)
        fh.write('\n')

    print(f'wrote {OUT}')
    for role, v in manifest['artifacts'].items():
        if role == 'rules_enum_block' and v.get('sha256'):
            print(f"  {role:28s} {v['sha256'][:16]}  {v['n_fields']} fields")
        elif isinstance(v, dict) and v.get('sha256'):
            print(f"  {role:28s} {v['sha256'][:16]}  {v.get('bytes', 0):>9,d} B")
        else:
            print(f"  {role:28s} MISSING")
    for role, v in manifest['packet_sets'].items():
        if v.get('present'):
            print(f"  {role:28s} {v['rollup_sha256'][:16]}  {v['n_files']} files, "
                  f"{v['total_bytes']:,d} B")
        else:
            print(f"  {role:28s} ABSENT")
    if missing:
        print('MISSING ROLES:', ', '.join(missing), file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
