#!/usr/bin/env python3
"""Offline verification for a SARsmith review archive.

A reviewer runs this against an EXTRACTED archive. It needs no live service, no
network, no GPU and no corpus, and it writes nothing inside the paths it is given --
every output goes to --report, which must be outside them.

    python3 verify_package.py --code CODE_DIR [--evidence EV_DIR] --report /tmp/v.json

What it checks, and why each check exists:

  hashes    Every entry in SHA256SUMS.txt resolves and matches. A package whose
            manifest and bytes disagree cannot be rescored.
  imports   Required modules import from the STAGED tree, and the resolved file path
            of each is printed. This is the check that catches a package passing only
            because the reviewer had the live checkout on PYTHONPATH.
  ids       Every prediction row carries query_id, method, checkpoint_id,
            attempt_index and (for two-stage methods) plan_id.
  slots     Scheduled attempts equal returned plus failed, per query and per method.
            A stream that quietly drops failures scores higher than it earned.
  methods   One checkpoint per method. Two methods sharing a checkpoint is the
            negative control the evaluator is supposed to catch.
  leakage   No held-out program identifier appears in any training-side prompt, and
            no product bytes appear in any prompt field.
  replay    Re-derives Hit@k from the stored stream and compares with the shipped
            report, within the tolerance the package declares.

Exit code 0 only when every check that ran returned OK. Checks that cannot run for
lack of an input are reported as SKIPPED with the reason, and SKIPPED is not OK --
it is counted separately so a reviewer can see what was not verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

HELD_OUT_PROGRAMS = ('FGFR4', 'ZAP70', 'fisogatinib', 'BLU-554', 'BLU554')

#: Statements that qualify a SCORED number and belong to the run rather than to any one
#: table. These are the keys lost when a scorer attached them to the dict its function
#: returned instead of to a file; table-level caveats were never at risk. A scored run
#: must carry at least one of these on disk, in a caveats sidecar or in its manifest --
#: the check is on the statement reaching a reader, not on a filename.
#: Deliberately NARROW. 'k_values' was here and had to be removed: every evaluator
#: report already writes it inside a table's own notes, so an any-of rule was satisfied
#: by the very file whose insufficiency prompted this check -- permanently, for any
#: scored run with a report. 'is_smoke', 'real_inputs' and 'single_stream' went with it
#: as generic enough to collide the same way. A key qualifies only if it names a
#: statement ABOUT the run that no table would carry.
RUN_LEVEL_STATEMENTS = (
    'format_compliance_caveats', 'no_backfill_evidence', 'by_native_status',
    'native_status_note', 'source_stamp_statement', 'READ_ME_FIRST',
)
# Modules a package must be able to import, BY ARCHIVE. An archive is not required to
# contain the others' code: deliverable C ships the baselines and the evaluator and has
# no model package, so demanding sarsmith_model of it reports a defect that is a
# property of this list rather than of the package. Only the entries whose top-level
# package is actually present are required; whatever else the archive ships is imported
# too, so a package is never checked against an empty expectation.
REQUIRED_MODULES = ('sarsmith_model.tasks', 'sarsmith_model.masking',
                    'sarsmith_model.sampling')
# Two schemas exist on purpose. The frozen evaluator contract REFUSES raw output and
# evidence on a scored row (FORBIDDEN_FIELDS), so a scored stream carries method_id /
# checkpoint / product_smiles_raw and no prompt; the model-side stream carries the
# review field names and the prompt, precisely so the leakage check has something to
# scan. A verifier that knows only one of the two reports OK on the other while
# examining nothing, which is how this file first shipped.
FIELD_ALIASES = {
    'query_id':    ('query_id',),
    'method':      ('method', 'method_id'),
    'checkpoint_id': ('checkpoint_id', 'checkpoint'),
    'attempt_index': ('attempt_index',),
    'smiles':      ('smiles', 'product_smiles_raw', 'product_smiles'),
    'prompt':      ('prompt', 'input', 'serialized_input'),
}
PREDICTION_ID_FIELDS = ('query_id', 'method', 'checkpoint_id', 'attempt_index')


def field(row, name):
    """Read a logical field under any of its known spellings."""
    for k in FIELD_ALIASES.get(name, (name,)):
        v = row.get(k)
        if v not in (None, ''):
            return v
    return None


class Report:
    def __init__(self):
        self.checks = []

    def add(self, name, status, detail, **extra):
        self.checks.append(dict(name=name, status=status, detail=detail, **extra))
        print('[%-7s] %-9s %s' % (status, name, detail))

    def ok(self, name, detail, **e):
        self.add(name, 'OK', detail, **e)

    def fail(self, name, detail, **e):
        self.add(name, 'FAIL', detail, **e)

    def skip(self, name, detail, **e):
        self.add(name, 'SKIPPED', detail, **e)

    @property
    def counts(self):
        c = defaultdict(int)
        for ch in self.checks:
            c[ch['status']] += 1
        return dict(c)

    def close(self):
        """Emit MISSING for every roster check that produced no verdict at all.

        SKIPPED and MISSING are different objects and collapsing them is the defect this
        method exists to stop. SKIPPED says "this could not run, and here is why" -- the
        reason is attached and a reviewer can weigh it. MISSING says "no verdict was
        emitted and nobody said why", which is not a statement about the package at all:
        it is a hole in THIS verifier. So MISSING fails, while SKIPPED does not.

        Without this, the number of checks a report contains depends on what the archive
        happens to hold. `_check_stream_of_record` ran only inside the branch where some
        row carried both a method and a checkpoint, and the no-evidence path skipped four
        names but not that one -- so two different archives could both print a clean
        summary while one of them had silently never asked the question. A pass count is
        not a coverage measure when the count moves with the artifact.
        """
        emitted = {ch['name'] for ch in self.checks}
        for name in ROSTER:
            if name not in emitted:
                self.fail(name, 'NO VERDICT WAS EMITTED. Not a finding about the package: '
                                'this check has a path through the verifier that reaches '
                                'neither a result nor a stated reason for skipping, so its '
                                'absence from an earlier report means nothing either way')
        return self.counts


ROSTER = (
    # Every check name this verifier can emit. A name here with no verdict is a FAIL,
    # not a silence: see Report.close. Adding a check means adding its name here, which
    # is the point -- the roster is what makes the denominator independent of the input.
    'hashes', 'json_strict', 'imports', 'ids', 'slots', 'methods',
    'stream_of_record', 'streams_named', 'leakage', 'replay', 'caveats',
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def check_hashes(rep, root):
    man = os.path.join(root, 'SHA256SUMS.txt')
    if not os.path.exists(man):
        return rep.skip('hashes', 'no SHA256SUMS.txt in %s' % root)
    bad, missing, n = [], [], 0
    for line in open(man, encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        want, rel = parts[0], parts[1].lstrip('*').strip()
        p = os.path.join(root, rel)
        n += 1
        if not os.path.exists(p):
            missing.append(rel)
        elif sha256(p) != want:
            bad.append(rel)
    if bad or missing:
        return rep.fail('hashes', '%d listed; %d missing, %d mismatched'
                        % (n, len(missing), len(bad)), missing=missing[:20], mismatched=bad[:20])
    rep.ok('hashes', '%d files listed, all present and matching' % n)


def check_json_strict(rep, roots):
    """Every shipped .json must parse under a STRICT reader, with no bare NaN/Infinity.

    Section 10 requires valid JSON with explicit nulls. Python's own json module is the
    lenient one: it ACCEPTS and EMITS bare NaN, Infinity and -Infinity, none of which are
    legal JSON, so an artifact can round-trip perfectly here and be rejected by the
    reviewer's parser. NaN is the worst value to let through, because it defeats both
    kinds of check at once -- truthy, so it survives `if value:`, and unequal to itself,
    so it fails every equality test including against another NaN.
    """
    def reject(x):
        raise ValueError('bare %s is not legal JSON' % x)

    bad, n = [], 0
    for root in [r for r in roots if r]:
        for dirpath, _d, files in os.walk(root):
            for f in files:
                if not f.endswith('.json'):
                    continue
                p = os.path.join(dirpath, f)
                n += 1
                try:
                    json.load(open(p, encoding='utf-8'), parse_constant=reject)
                except Exception as exc:                           # noqa: BLE001
                    bad.append('%s: %s' % (os.path.relpath(p, root), exc))
    if not n:
        return rep.skip('json_strict', 'no .json files found to check')
    if bad:
        return rep.fail('json_strict', '%d of %d JSON file(s) are not strictly valid'
                        % (len(bad), n), examples=bad[:20])
    rep.ok('json_strict', '%d JSON file(s) parse under a strict reader, no bare '
           'NaN/Infinity' % n)


def check_imports(rep, code_root):
    src = os.path.join(code_root, 'src')
    if not os.path.isdir(src):
        return rep.skip('imports', 'no src/ under %s' % code_root)
    # Front of the path, and the live checkout deliberately NOT added: if a module
    # resolves outside the staged tree the package is not self-contained.
    #
    # src/ ALONE is the strict condition, and it stays the failing one. This repo
    # carries two import spellings -- `from src.models...` alongside `from
    # .predictors...` -- and a package relying on the repo-root spelling cannot import
    # its own module from src/. Widening the path to accept that was the wrong fix: it
    # removed the detection that found a real defect, and "our conftest inserts both"
    # is a claim about the producer's harness, not about the archive a reviewer
    # unpacks. So the archive root is tried only to TELL THE TWO APART -- a module that
    # needs it is reported by name as needing it, rather than as simply broken.
    if src not in sys.path:
        sys.path.insert(0, src)
    resolved, outside, failed = {}, [], {}
    inside = os.path.realpath(code_root)
    present = set()
    for name in sorted(os.listdir(src)):
        if os.path.isfile(os.path.join(src, name, '__init__.py')):
            present.add(name)
    wanted = [m for m in REQUIRED_MODULES if m.split('.')[0] in present]
    wanted += sorted(present - {m.split('.')[0] for m in wanted})
    if not wanted:
        return rep.skip('imports', 'no importable package under %s' % src)
    needs_root = {}
    for mod in wanted:
        try:
            m = __import__(mod, fromlist=['_'])
            f = os.path.realpath(getattr(m, '__file__', '') or '')
            resolved[mod] = f
            if not f.startswith(inside):
                outside.append('%s -> %s' % (mod, f))
        except Exception as exc:                                   # noqa: BLE001
            failed[mod] = '%s: %s' % (type(exc).__name__, exc)
    if failed:
        # Second pass, purely diagnostic: does the archive root rescue it?
        sys.path.insert(0, code_root)
        for mod in sorted(failed):
            # Drop the module AND any cached top-level parent such as `src`: a stale
            # `src` resolved from somewhere else shadows the staged one, and the
            # second pass would then report the archive as broken when the only thing
            # broken is this process's import cache.
            for name in [k for k in sys.modules
                         if k == mod or k.startswith(mod + '.')
                         or k == 'src' or k.startswith('src.')]:
                sys.modules.pop(name, None)
            try:
                m = __import__(mod, fromlist=['_'])
                f = os.path.realpath(getattr(m, '__file__', '') or '')
                if f.startswith(inside):
                    needs_root[mod] = '%s (imports only with the archive ROOT on the '
                    needs_root[mod] = (needs_root[mod] + 'path, i.e. the `from src.x` '
                                       'spelling; resolves to %s)') % (failed[mod], f)
            except Exception:                                      # noqa: BLE001
                pass
        if code_root in sys.path:
            sys.path.remove(code_root)
        for mod, detail in needs_root.items():
            failed[mod] = detail
    for mod, f in resolved.items():
        print('           resolved %s -> %s' % (mod, f))
    if failed or outside:
        return rep.fail('imports', '%d failed to import from src/ (%d of those only '
                        'with the archive root on the path), %d resolved outside the '
                        'staged tree' % (len(failed), len(needs_root), len(outside)),
                        failed=failed, outside=outside,
                        needs_archive_root=sorted(needs_root))
    rep.ok('imports', '%d module(s) import from the staged tree: %s'
           % (len(resolved), ', '.join(sorted(resolved))), resolved=resolved)


def _iter_jsonl(path):
    with open(path, encoding='utf-8') as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if line:
                yield i, json.loads(line)


def find_streams(ev_root):
    out = []
    for dirpath, _dirs, files in os.walk(ev_root):
        for f in files:
            if f == 'predictions.jsonl' or f.endswith('.predictions.jsonl'):
                out.append(os.path.join(dirpath, f))
    return sorted(out)


def check_streams(rep, ev_root):
    streams = find_streams(ev_root)
    if not streams:
        for n in ('ids', 'slots', 'methods', 'streams_named', 'leakage'):
            rep.skip(n, 'no predictions.jsonl found under %s' % ev_root)
        return []
    missing_ids, ckpt_by_method, leaks = defaultdict(list), defaultdict(set), []
    streams_by_method = defaultdict(set)
    sched, returned, failed_slots = defaultdict(int), defaultdict(int), defaultdict(int)
    n_rows = n_prompts = 0
    for s in streams:
        rel = os.path.relpath(s, ev_root)
        for ln, row in _iter_jsonl(s):
            n_rows += 1
            for f in PREDICTION_ID_FIELDS:
                if field(row, f) is None:
                    missing_ids[rel].append('line %d: %s' % (ln, f))
            meth = field(row, 'method')
            ck = field(row, 'checkpoint_id')
            if meth and ck:
                ckpt_by_method[meth].add(ck)
            if meth:
                streams_by_method[meth].add(rel)
            if row.get('stage') in ('M3', 'M3-R', 'M3-M') or row.get('plan_id') is not None:
                if row.get('plan_id') in (None, '') and row.get('status') != 'failed_plan':
                    missing_ids[rel].append('line %d: plan_id' % ln)
            # Reconcile PER QUERY: attempts_scheduled is a per-query budget, so summing
            # it across a query's own rows would compare a budget with a multiple of
            # itself and fail on a correct stream.
            key = (rel, meth, field(row, 'query_id'))
            sched[key] = max(sched[key], int(row.get('attempts_scheduled') or 0))
            if row.get('status') == 'failed' or field(row, 'smiles') is None:
                failed_slots[key] += 1
            else:
                returned[key] += 1
            # Join only the parts that are actually present. ' '.join over three empty
            # strings is '  ' -- truthy -- so the earlier form counted every row as a
            # scanned prompt while scanning nothing. That is the same vacuity this
            # check exists to avoid, one layer down.
            parts = [str(row[k]) for k in FIELD_ALIASES['prompt']
                     if row.get(k) not in (None, '')]
            prompt = ' '.join(parts)
            if prompt:
                n_prompts += 1
                for prog in HELD_OUT_PROGRAMS:
                    if prog.lower() in prompt.lower():
                        leaks.append('%s line %d mentions %s' % (rel, ln, prog))
                # Check EVERY reference, not just a single gold field: a stream that
                # carries only reference_set would otherwise go unchecked, which is the
                # multi-reference case this project actually uses.
                refs = list(row.get('reference_set') or [])
                for k in ('reference_smiles', 'gold_product'):
                    if row.get(k):
                        refs.append(row[k])
                for gold in refs:
                    if gold and str(gold) in prompt:
                        leaks.append('%s line %d: product bytes (%s) in the prompt'
                                     % (rel, ln, gold))

    if missing_ids:
        rep.fail('ids', 'identifier fields missing in %d stream(s)' % len(missing_ids),
                 examples={k: v[:10] for k, v in list(missing_ids.items())[:5]})
    else:
        rep.ok('ids', '%d stream(s), every row carries %s'
               % (len(streams), ', '.join(PREDICTION_ID_FIELDS)))

    bad_slots = {('%s|%s|%s' % k): {'scheduled': sched[k], 'returned': returned[k],
                                    'failed': failed_slots[k]}
                 for k in sched
                 if sched[k] and sched[k] != returned[k] + failed_slots[k]}
    if bad_slots:
        rep.fail('slots', 'scheduled != returned + failed for %d method/query slots'
                 % len(bad_slots), detail_rows=bad_slots)
    elif not any(sched.values()):
        rep.skip('slots', 'no attempts_scheduled field to reconcile against')
    else:
        rep.ok('slots', 'scheduled == returned + failed for all %d method/query slots'
               % len(sched))

    # The CONVERSE direction, and the inference owner's finding rather than mine: every
    # other check here starts from what the package NAMES and asks whether it is present.
    # None asked whether something PRESENT is named. A stream in the archive attributed to
    # no method is invisible to all of them -- a result that ships while the verifier reads
    # complete, which is a finding reported as absent because nobody was shown it. The
    # retracted K=16 package is exactly that object, and it was confirmed out of the
    # archive by hand rather than by a check.
    attributed = {r for v in streams_by_method.values() for r in v}
    found = {os.path.relpath(s_, ev_root) for s_ in streams}
    orphans = sorted(found - attributed)
    if orphans:
        rep.fail('streams_named', '%d stream(s) present in the archive are attributed to '
                 'no method; they ship as results that nothing claims' % len(orphans),
                 examples=orphans[:10])
    else:
        rep.ok('streams_named', 'all %d stream(s) present are attributed to at least one '
               'method' % len(found))

    if not ckpt_by_method:
        rep.skip('methods', 'no row carried both a method and a checkpoint under any '
                            'known spelling (%d rows read); the one-checkpoint-per-method '
                            'rule examined NOTHING' % n_rows)
    else:
        _check_methods(rep, ckpt_by_method, ev_root)
        _check_stream_of_record(rep, streams_by_method, ev_root)

    if not n_prompts:
        # The scored contract deliberately keeps prompts OFF scored rows, so a skip here
        # is a property of predictions.jsonl and not of the package: an arm that ships a
        # raw log DOES carry its prompts. Scanning those is a weaker check -- a raw log
        # has no reference fields, so the product-bytes half cannot be run there -- and
        # the verdict says which half was examined rather than reporting the stronger one.
        raw_n, raw_leaks, raw_files = _scan_raw_log_prompts(ev_root)
        if raw_leaks:
            rep.fail('leakage', '%d raw-log prompt(s) of %d mention a held-out programme'
                     % (len(raw_leaks), raw_n), examples=raw_leaks[:20],
                     source='raw_log.jsonl', raw_log_files=raw_files,
                     product_bytes_half='NOT run: a raw log carries no reference fields')
        elif raw_n:
            rep.ok('leakage', '%d prompt(s) scanned from %d raw log(s), no held-out '
                              'programme identifier; the PRODUCT-BYTES half was not run, '
                              'because a raw log carries no reference fields'
                   % (raw_n, raw_files),
                   scored_rows_read=n_rows, scored_rows_with_a_prompt=0,
                   source='raw_log.jsonl')
        else:
            rep.skip('leakage', 'no row carried a prompt under any known spelling (%d rows '
                                'read) and no raw log carried one either; nothing was '
                                'scanned for held-out programmes or product bytes' % n_rows)
    elif leaks:
        rep.fail('leakage', '%d prompt(s) of %d contain a held-out program or product '
                 'bytes' % (len(leaks), n_prompts), examples=leaks[:20])
    else:
        rep.ok('leakage', '%d prompts scanned, no held-out program identifier or product '
               'bytes' % n_prompts)
    return streams


def _check_methods(rep, ckpt_by_method, ev_root):
    """One checkpoint per method, and sharing between methods only when DECLARED.

    Two methods on one asset is the negative control for a learned arm scored with
    another arm's weights. It is also NORMAL for rule baselines: random_edit and
    frequent_edit legitimately draw on one development vocabulary, and the vocabulary
    is what their checkpoint field names. Failing that would train a reviewer to
    ignore the check, which is worse than not having it.

    So sharing is a FAIL unless the package declares it, in SHARED_ASSETS.json at the
    evidence root: {"<asset>": "<why these methods share it>"}. A reviewer then reads
    the reason instead of a silent pass, and an UNdeclared share still fails.
    """
    shared = {m: sorted(c) for m, c in ckpt_by_method.items() if len(c) > 1}
    if shared:
        return rep.fail('methods', 'a method uses more than one checkpoint', methods=shared)

    inv = defaultdict(list)
    for m, c in ckpt_by_method.items():
        for ck in c:
            inv[ck].append(m)
    dupes = {k: sorted(v) for k, v in inv.items() if len(v) > 1}
    if not dupes:
        return rep.ok('methods', '%d methods, one checkpoint each' % len(ckpt_by_method))

    decl_path = os.path.join(ev_root, 'SHARED_ASSETS.json')
    declared = {}
    if os.path.exists(decl_path):
        try:
            declared = json.load(open(decl_path, encoding='utf-8'),
                                 parse_constant=lambda x: (_ for _ in ()).throw(
                                     ValueError('bare %s is not legal JSON' % x)))
        except Exception as exc:                                   # noqa: BLE001
            return rep.fail('methods', 'SHARED_ASSETS.json is unreadable: %s' % exc)
    undeclared = {k: v for k, v in dupes.items() if not declared.get(k)}
    if undeclared:
        return rep.fail('methods', '%d asset(s) shared by two or more methods with no '
                        'declaration in SHARED_ASSETS.json' % len(undeclared),
                        shared_checkpoints=undeclared,
                        hint='declare intentional sharing (e.g. two rule baselines on one '
                             'development vocabulary) with a reason, or this is an arm '
                             'scored with another arm\'s weights')
    rep.ok('methods', '%d methods, one checkpoint each; %d shared asset(s), all declared'
           % (len(ckpt_by_method), len(dupes)),
           declared_sharing={k: declared[k] for k in dupes})



def _check_stream_of_record(rep, streams_by_method, ev_root):
    """Which STREAM each method's rows came from, when more than one could have supplied them.

    THE GAP THIS FILLS, and why the existing checks could not. Adding a corrected rules stream
    silently repointed random_edit and frequent_edit at it, and the substitution would have
    validated: replay recomputes the same metrics from the substituted rows, hash identity
    preserves sameness by definition, and `_check_methods` passes because the share it sees is the
    DECLARED vocabulary. Its own docstring whitelists that share as normal, with the stated reason
    that failing it would train a reviewer to ignore the check -- so the whitelist written to keep
    that check credible is precisely the hole in it.

    THE AXIS IS WHAT MAKES THIS DIFFERENT, not the strictness. `_check_methods` keys on the ASSET
    a method used, and the asset is legitimately shared and therefore declared. This keys on the
    STREAM the rows arrived in, which is where a substitution lives. A shared vocabulary is
    invisible to this check and an extra stream is invisible to that one, so neither whitelist can
    hole the other. Measured on the shipped packages: random_edit and frequent_edit each have
    2400 rows in BOTH e2e_rules and e2e_rules_saltfix, with identical method_id and checkpoint, so
    nothing on a row distinguishes them.

    A method supplied by exactly one stream is unambiguous and needs no declaration. A method
    supplied by two or more REQUIRES STREAM_OF_RECORD.json at the evidence root --
    {"<method>": "<relative path of the stream of record>"} -- naming the one whose rows are the
    result. Undeclared ambiguity fails; a declaration naming a stream that supplied no rows for
    that method fails, because that is the stale-pointer case.
    """
    # NOTHING TO CHECK IS NOT A CLEAN RESULT, and this check had the defect it exists to catch.
    #
    # With no methods, `ambiguous` is empty and the old code returned OK: "0 method(s), each
    # supplied by exactly one stream" -- a sentence asserting a property of nothing, reading as
    # verified provenance. A package whose rows carry no method at all would have passed the
    # provenance check. Found by applying the baselines owner's rule to my own work hours after
    # writing it: the check must be able to FAIL on the input it is given, and with zero methods
    # no branch here could.
    if not streams_by_method:
        return rep.skip('stream_of_record',
                        'no row carried a method, so NOTHING was examined for stream '
                        'substitution; this is an absent check, not a clean one')
    ambiguous = {m: sorted(v) for m, v in streams_by_method.items() if len(v) > 1}
    if not ambiguous:
        return rep.ok('stream_of_record',
                      '%d method(s), each supplied by exactly one stream'
                      % len(streams_by_method),
                      streams_per_method={m: sorted(v)[0]
                                          for m, v in sorted(streams_by_method.items())})

    decl_path = os.path.join(ev_root, 'STREAM_OF_RECORD.json')
    declared = {}
    if os.path.exists(decl_path):
        try:
            declared = json.load(open(decl_path, encoding='utf-8'),
                                 parse_constant=lambda x: (_ for _ in ()).throw(
                                     ValueError('bare %s is not legal JSON' % x)))
        except Exception as exc:                                   # noqa: BLE001
            return rep.fail('stream_of_record',
                            'STREAM_OF_RECORD.json is unreadable: %s' % exc)
        if not isinstance(declared, dict):
            return rep.fail('stream_of_record',
                            'STREAM_OF_RECORD.json must be an object of method -> stream path')

    undeclared = {m: v for m, v in ambiguous.items() if not declared.get(m)}
    if undeclared and not os.path.exists(decl_path):
        # An absent declaration FILE is not the same accusation as an undeclared
        # METHOD, and this check used to make the second when the first was true.
        # Pointed one level above the evidence root it named frequent_edit and
        # random_edit as undeclared while both were declared, three lines apart, in a
        # file it had not found -- a correct verdict about the wrong question, which
        # is the shape that sent a reader to look for a packaging defect this morning.
        return rep.fail('stream_of_record',
                        'no STREAM_OF_RECORD.json at %s, so the stream of record for '
                        '%d multi-stream method(s) cannot be read; this is a statement '
                        'about the evidence root given, NOT about those methods'
                        % (decl_path, len(undeclared)),
                        ambiguous_methods=undeclared)
    if undeclared:
        return rep.fail('stream_of_record',
                        '%d method(s) have rows in more than one stream and no '
                        'STREAM_OF_RECORD.json entry says which is the result' % len(undeclared),
                        ambiguous_methods=undeclared,
                        hint='a second stream for the same method is how a corrected run '
                             'silently replaces the one of record; replay and hash identity '
                             'cannot see it, because the substituted rows are self-consistent')

    stale = {m: {'declared': declared[m], 'rows_found_in': v}
             for m, v in ambiguous.items()
             if _norm_rel(declared[m]) not in {_norm_rel(x) for x in v}}
    if stale:
        return rep.fail('stream_of_record',
                        '%d declaration(s) name a stream that supplied no rows for that '
                        'method' % len(stale), stale_declarations=stale,
                        hint='the declaration is a pointer and this is the dangling case: it '
                             'reads as authoritative while the rows came from elsewhere')

    rep.ok('stream_of_record',
           '%d method(s); %d supplied by several streams, each with a declared stream of record'
           % (len(streams_by_method), len(ambiguous)),
           declared_stream_of_record={m: declared[m] for m in sorted(ambiguous)},
           superseded={m: sorted(x for x in v if _norm_rel(x) != _norm_rel(declared[m]))
                       for m, v in sorted(ambiguous.items())})


def _norm_rel(p):
    """Compare declared and discovered paths without tripping over a separator or a './'."""
    return os.path.normpath(str(p)).replace(os.sep, '/').lstrip('./')


def _shipped_hit_counts(obj):
    """Pull (method, k) -> hit count out of a shipped report, by WALKING it.

    The previous version substring-matched a label it invented: it looked for
    '"hit@1": 2' in the serialized report, and no report this pipeline writes spells
    hit@ at all -- T2 uses `hit_direct` as a RATE with `n` as the denominator and `k`
    as its own column. So `label in txt` was False for every label, the comparison body
    never ran, and the check reported agreement having compared nothing. Blanking all
    77 genuine hits in a stream still produced OK.

    Walking the structure instead means a report that does not carry the figure is
    detected as "could not locate", which is a different outcome from "they agree" and
    is reported as such.
    """
    found = {}
    empty_denominators = set()
    def walk(o):
        if isinstance(o, dict):
            rows = o.get('rows')
            if isinstance(rows, list):
                for r in rows:
                    if not isinstance(r, dict) or r.get('k') is None:
                        continue
                    meth = r.get('method') or r.get('method_id')
                    rate = r.get('hit_direct', r.get('hit_D'))
                    n = r.get('n')
                    if meth is None or rate is None or not isinstance(n, (int, float)):
                        continue
                    # n == 0 is the consuming side of 'a rate whose denominator is zero'.
                    # rate * 0 == 0 for ANY rate, so a method with no queries would be
                    # recorded as 0 hits and then 'agree' with a recomputed 0 -- vacuous
                    # agreement presented as a verified figure. Counted and named instead.
                    if not n:
                        empty_denominators.add((str(meth), int(r['k'])))
                        continue
                    try:
                        found[(str(meth), int(r['k']))] = int(round(float(rate) * n))
                    except (TypeError, ValueError):
                        continue
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(obj)
    return found, empty_denominators


def _staged_mol_key(code_root):
    """The package's OWN canonicaliser, or None.

    Re-implementing it here would make this verifier disagree with the evaluator for
    reasons that are ours, and a false mismatch teaches a reviewer to ignore the check.
    If the package does not ship one, the comparison is skipped rather than run on raw
    SMILES against canonical keys -- which would recompute a lower Hit@k every time.
    """
    src = os.path.join(code_root, 'src') if code_root else None
    if not src or not os.path.isdir(src):
        return None, 'no src/ in the code root, so no shipped canonicaliser'
    if src not in sys.path:
        sys.path.insert(0, src)
    try:
        from sarsmith_eval.molkey import mol_key           # noqa: PLC0415
    except Exception as exc:                                     # noqa: BLE001
        return None, 'the package ships no importable mol_key (%s)' % exc

    def key(x):
        try:
            k = mol_key(str(x))
        except Exception:                                        # noqa: BLE001
            return None
        return getattr(k, 'key', None) or None
    return key, None


def _manifest_references(stream_path):
    """query_id -> set of reference product keys, read from the sibling manifest.

    The frozen evaluator contract forbids evidence on a scored row, so a compliant
    stream carries NO reference and nothing can be recomputed from it alone. The
    references are in the run's manifest instead. Grouping honours the manifest's own
    reference_paper_key / reference_episode_key / merge_reference_papers rather than
    assuming episode identity, because assuming it would silently widen every
    reference set and turn misses into hits.
    """
    mp = os.path.join(os.path.dirname(stream_path), 'manifest.json')
    if not os.path.isfile(mp):
        return {}, 'no manifest.json beside the stream'
    try:
        man = json.load(open(mp, encoding='utf-8'))
    except Exception as exc:                                     # noqa: BLE001
        return {}, 'manifest.json unreadable: %s' % exc
    rows = man.get('pair_rows') or []
    queries = man.get('queries') or {}
    if not rows or not queries:
        return {}, 'manifest has no pair_rows/queries to join on'
    pkey = man.get('reference_paper_key') or 'paper_id'
    ekey = man.get('reference_episode_key') or 'episode_uid'
    merge = bool(man.get('merge_reference_papers'))
    bucket = defaultdict(set)
    for r in rows:
        prod = r.get('product_key')
        if not prod:
            continue
        gid = (r.get(ekey),) if merge else (r.get(pkey), r.get(ekey))
        bucket[gid].add(str(prod))
    out = {}
    for qid, q in queries.items():
        gid = (q.get(ekey),) if merge else (q.get(pkey), q.get(ekey))
        if bucket.get(gid):
            out[str(qid)] = bucket[gid]
    if not out:
        return {}, 'no query joined to a reference group in manifest.json'
    return out, None


def _scan_raw_log_prompts(ev_root):
    """Prompts that the scored contract keeps off predictions.jsonl, read from raw logs.

    Returns (n_prompts, leaks, n_files). Only the held-out-programme half is possible
    here: a raw log records what was SENT, with no reference field to compare against,
    so product-byte leakage stays unexamined and the caller must say so.
    """
    n_prompts, leaks, files = 0, [], 0
    for dirpath, _dirs, names in os.walk(ev_root):
        for fn in names:
            if not (fn.startswith('raw_log') and fn.endswith('.jsonl')):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, ev_root)
            files += 1
            with open(path, encoding='utf-8', errors='replace') as fh:
                for ln, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:                               # noqa: BLE001
                        continue
                    prompt = row.get('prompt') or ''
                    if not isinstance(prompt, str) or not prompt:
                        continue
                    n_prompts += 1
                    for prog in HELD_OUT_PROGRAMS:
                        if prog.lower() in prompt.lower():
                            leaks.append('%s line %d mentions %s' % (rel, ln, prog))
    return n_prompts, leaks, files


def check_replay(rep, ev_root, streams, code_root=None):
    """Re-derive Hit@k from the stored stream and compare with the shipped report.

    Comparison is on CANONICAL molecule keys. Raw SMILES would make two spellings of
    one molecule unequal, so the verifier would recompute a lower Hit@k than the
    evaluator and fail spuriously -- and a false alarm is the fastest way to teach a
    reviewer to ignore a check.
    """
    reports = []
    for dirpath, _d, files in os.walk(ev_root):
        for f in files:
            if f in ('E2E_SUMMARY.json', 'report.json', 'scores.json'):
                reports.append(os.path.join(dirpath, f))
    if not streams or not reports:
        return rep.skip('replay', 'need both a predictions stream and a shipped report')

    canon, why_no_canon = _staged_mol_key(code_root)
    recomputed, unscorable = {}, []
    for s in streams:
        rel = os.path.relpath(s, ev_root)
        from_manifest, why_no_manifest = _manifest_references(s)
        hits, scored, methods_seen = defaultdict(set), 0, set()
        joined_via_manifest = False
        for _ln, row in _iter_jsonl(s):
            refs = [str(x) for x in (row.get('reference_set') or []) if x]
            for k in ('reference_smiles', 'gold_product', 'reference_molkey'):
                if row.get(k):
                    refs.append(str(row[k]))
            if not refs and from_manifest:
                refs = sorted(from_manifest.get(str(field(row, 'query_id')) or '', ()))
                joined_via_manifest = bool(refs)
            # Prefer a canonical key on both sides; fall back to the raw product only
            # when no canonical form was shipped, and say so in the report.
            got = row.get('molkey') or row.get('product_molkey') or field(row, 'smiles')
            if not refs or got is None:
                continue
            if joined_via_manifest:
                # Manifest references are canonical keys. Comparing a raw product
                # against them would miss every alternate spelling, so without the
                # package's own canonicaliser this stream is left unscored.
                if canon is None:
                    break
                got = canon(got)
                if got is None:
                    continue
            scored += 1
            meth = str(field(row, 'method'))
            methods_seen.add(meth)
            ai = int(row.get('attempt_index') or 0)
            for k in (1, 10, 50):
                if ai < k and str(got) in refs:
                    hits[(meth, k)].add(field(row, 'query_id'))
        if not scored:
            why = why_no_manifest or (why_no_canon if from_manifest else None)
            unscorable.append('%s: 0 rows carried both a product and a reference%s'
                              % (rel, ' (%s)' % why if why else ''))
            continue
        # Enumerate every (method, k) the stream could score, so a method with ZERO
        # hits produces an explicit 0 rather than no entry at all. Without this, a
        # stream whose hits were all removed compares nothing and reports "could not
        # locate" instead of the mismatch it actually is.
        per = {(m, k): len(hits.get((m, k), ())) for m in sorted(methods_seen)
               for k in (1, 10, 50)}
        recomputed[rel] = {'%s|k=%d' % mk: n for mk, n in sorted(per.items())}
        recomputed[rel]['_rows_scored'] = scored
        recomputed[rel]['_references'] = ('manifest join' if joined_via_manifest
                                          else 'carried on the row')
        recomputed.setdefault('_raw', {})[rel] = per

    if not [k for k in recomputed if k != '_raw']:
        return rep.skip('replay', 'nothing could be recomputed from the stream(s) alone: '
                        '%s' % '; '.join(unscorable))

    shipped = {}
    unreadable = []
    empty_denominators = set()
    for rp in reports:
        try:
            got, empty = _shipped_hit_counts(json.load(open(rp, encoding='utf-8')))
            shipped.update(got)
            empty_denominators |= empty
        except Exception as exc:                                   # noqa: BLE001
            unreadable.append('%s: %s' % (os.path.relpath(rp, ev_root), exc))

    mismatches, compared, unlocated = [], 0, []
    for rel, per in recomputed.get('_raw', {}).items():
        for (meth, k), n in sorted(per.items()):
            if (meth, k) in shipped:
                compared += 1
                if shipped[(meth, k)] != n:
                    mismatches.append('%s %s k=%d: recomputed %d, shipped %d'
                                      % (rel, meth, k, n, shipped[(meth, k)]))
            elif (meth, k) in empty_denominators:
                # The shipped row exists but rests on n == 0. rate * 0 == 0 for any
                # rate, so comparing against it is agreement with nothing.
                unlocated.append('%s %s k=%d: shipped row has n=0, not comparable '
                                 '(recomputed %d)' % (rel, meth, k, n))
            else:
                unlocated.append('%s %s k=%d (recomputed %d)' % (rel, meth, k, n))
    recomputed.pop('_raw', None)

    if mismatches:
        return rep.fail('replay', '%d recomputed value(s) disagree with a shipped report'
                        % len(mismatches), examples=mismatches[:20], recomputed=recomputed)
    if not compared:
        # Recomputed something and found nothing to compare it with. That is NOT
        # agreement, and reporting it as agreement is how this check first shipped.
        return rep.fail('replay', 'recomputed Hit@k but could not locate a comparable '
                        'figure in any shipped report; looked for table rows carrying '
                        'method + k + hit_direct/hit_D + n',
                        recomputed=recomputed, unlocated=unlocated[:20],
                        unreadable=unreadable)
    rep.ok('replay', '%d recomputed Hit@k value(s) agree with the shipped reports%s'
           % (compared, '; %d not locatable' % len(unlocated) if unlocated else ''),
           recomputed=recomputed, unlocated=unlocated[:20], unscorable=unscorable)


def check_caveats(rep, ev_root):
    """Every caveat a shipped report relies on must be ON DISK, not in a return value.

    The defect this exists for: a scorer attached its no-backfill evidence, its source
    stamp and -- worst -- its format-compliance caveat to the dict its scoring function
    RETURNED, never to a file. Its own tests read that same dict, so they passed. The
    format-compliance caveat is the sentence standing between "the frozen control scored
    near zero" and "the frozen backbone cannot do the task", and it reached no reviewer.

    A caveat that exists only in a return value is not a caveat, it is a comment. So this
    check never asks whether a caveat was produced; it asks whether a reader opening the
    directory would find one. A report whose tables carry no caveat at all FAILs, because
    every table this pipeline writes qualifies something.
    """
    reports = []
    for dirpath, _dirs, files in os.walk(ev_root):
        for fn in files:
            if fn == 'report.json':
                reports.append(os.path.join(dirpath, fn))
    if not reports:
        return rep.skip('caveats', 'no report.json under the evidence root', reports_read=0)
    bare, checked, tables_seen = [], 0, 0
    for path in sorted(reports):
        try:
            doc = json.load(open(path, encoding='utf-8'))
        except Exception as exc:                                   # noqa: BLE001
            bare.append('%s: unreadable (%s)' % (os.path.relpath(path, ev_root), exc))
            continue
        checked += 1
        tables = doc.get('tables')
        tables = list(tables.values()) if isinstance(tables, dict) else (tables or [])
        carried = 0
        for tab in tables:
            if isinstance(tab, dict):
                tables_seen += 1
                if tab.get('caveats'):
                    carried += 1
        if not carried:
            bare.append('%s: %d table(s), none carrying a caveat on disk'
                        % (os.path.relpath(path, ev_root), len(tables)))
    # A caveats file is NOT simply "the other accepted spelling". The caveats that went
    # missing were RUN-LEVEL -- format compliance, no-backfill evidence, the source stamp --
    # and they live nowhere near a table, which is why counting table caveats passed on a
    # directory with the run-level artifact DELETED. Table caveats were never the half at
    # risk. So: a directory holding a prediction stream beside a report is a scored run, and
    # a scored run must carry its run-level statements ON DISK in that directory. A caveats
    # sidecar and a run manifest both qualify; a filename convention does not.
    scored_dirs, run_level = [], {}
    for dirpath, _dirs, files in os.walk(ev_root):
        # Exact name OR <run_id>.predictions.jsonl, which is how the packaging view spells
        # it: an exact match alone reported 0 scored runs on that layout, skipping the whole
        # requirement while printing a cheerful 'all 0'. The separator must be a DOT, not any
        # prefix -- a bare endswith makes mock_predictions.jsonl in a dry-run directory count
        # as a scored run, which is a false positive in the opposite direction.
        if not any(fn == 'predictions.jsonl' or fn.endswith('.predictions.jsonl')
                   for fn in files):
            continue
        rel = os.path.relpath(dirpath, ev_root)
        scored_dirs.append(rel)
        found = {}
        for fn in sorted(files):
            # The report is excluded by construction: it is the file whose insufficiency
            # prompted this check, so it cannot also be what satisfies it.
            if not fn.endswith('.json') or fn == 'report.json':
                continue
            try:
                txt = open(os.path.join(dirpath, fn), encoding='utf-8').read()
            except Exception:                                      # noqa: BLE001
                continue
            for key in RUN_LEVEL_STATEMENTS:
                if '"%s"' % key in txt:
                    found.setdefault(key, []).append(fn)
        run_level[rel] = found
    naked = sorted(d for d in scored_dirs if not run_level[d])
    sidecars = sum(1 for d, _x, f in os.walk(ev_root) for n in f
                   if n.endswith('caveats.json'))
    if bare or naked:
        return rep.fail('caveats',
                        'reports with no caveat on disk: %d; scored runs with no run-level '
                        'statement on disk: %d' % (len(bare), len(naked)),
                        reports_read=checked, tables_read=tables_seen,
                        sidecar_caveat_files=sidecars, bare=bare[:10],
                        scored_runs_missing_run_level_statements=naked[:10],
                        run_level_statements_looked_for=list(RUN_LEVEL_STATEMENTS))
    return rep.ok('caveats',
                  'every report carries its caveats on disk, and all %d scored run(s) carry '
                  'run-level statements too' % len(scored_dirs),
                  reports_read=checked, tables_read=tables_seen,
                  sidecar_caveat_files=sidecars,
                  run_level_statements_by_run={k: sorted(v) for k, v in run_level.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--code', required=True, help='extracted code archive root')
    ap.add_argument('--evidence', help='extracted run/baseline archive root')
    ap.add_argument('--report', required=True, help='where to write the JSON report '
                                                    '(must be outside --code/--evidence)')
    a = ap.parse_args()
    code = os.path.realpath(a.code)
    ev = os.path.realpath(a.evidence) if a.evidence else None
    out = os.path.realpath(a.report)
    for root in (r for r in (code, ev) if r):
        if out.startswith(root + os.sep):
            sys.exit('refusing to write the report inside %s: a verifier must not modify '
                     'what it verifies' % root)

    rep = Report()
    check_hashes(rep, code)
    if ev:
        check_hashes(rep, ev)
    check_json_strict(rep, [code, ev])
    check_imports(rep, code)
    streams = check_streams(rep, ev) if ev else (
        [rep.skip(n, 'no --evidence given')
         for n in ('ids', 'slots', 'methods', 'stream_of_record', 'streams_named',
                   'leakage')]
        and [])
    (check_replay(rep, ev, streams, code_root=code) if ev
     else rep.skip('replay', 'no --evidence given'))
    (check_caveats(rep, ev) if ev else rep.skip('caveats', 'no --evidence given'))

    counts = rep.close()
    json.dump({'code': code, 'evidence': ev, 'counts': counts, 'checks': rep.checks},
              open(out, 'w', encoding='utf-8'), indent=1, sort_keys=True)
    print('\n%s' % json.dumps(counts, sort_keys=True))
    print('report: %s' % out)
    # SKIPPED is not OK. It is reported separately so a reviewer sees what went
    # unverified, and it does not by itself fail the package.
    sys.exit(1 if counts.get('FAIL') else 0)


if __name__ == '__main__':
    main()
