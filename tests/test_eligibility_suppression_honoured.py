"""Regression guard for the W5 Item-1 defect.

`ingest.py:stage_filter` zeroes `use_quantitative` and `use_design_reasoning` when
`unit_self_contradiction` is set.  `merge_production.py` recomputes both flags from
scratch and never consults that column, so the suppression is silently lost in the
authoritative tables (1,645 Claude pair rows, 791 of them also design-eligible).

Two independent tests, because either alone can pass for the wrong reason:

  1. BEHAVIOURAL - run merge_production's own eligibility rule over a synthetic frame in
     which one pair carries unit_self_contradiction=1 and is otherwise fully eligible.
     If the rule honours the suppression the flags come out 0.
  2. STATIC - every module that ASSIGNS an eligibility flag must reference every known
     suppression flag.  This catches a future stage that recomputes the flags somewhere
     merge_production does not.

Both must keep working if the defect is fixed by honouring the flag; both must fail
while it is unfixed.  Test 1 is marked xfail-free on purpose: it is the statement of
the required behaviour, not a description of the current one.
"""
import ast
import os
import re

import pytest

V931 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'experiments', 'covalentformer', 'v9_3_1')

# Flags set upstream that must suppress downstream eligibility.  Add to this list when a
# new suppression detector is introduced; the static test then enforces it everywhere.
SUPPRESSION_FLAGS = ['unit_self_contradiction']
ELIGIBILITY_FLAGS = ['use_quantitative', 'use_design_reasoning']


def _assigning_modules():
    """Modules that ASSIGN (not merely read) an eligibility flag."""
    out = {}
    for fn in sorted(os.listdir(V931)):
        if not fn.endswith('.py'):
            continue
        src = open(os.path.join(V931, fn)).read()
        assigns = set()
        for flag in ELIGIBILITY_FLAGS:
            # r['use_quantitative'] = ...  or  r.use_quantitative = ...
            if re.search(r"\[['\"]%s['\"]\]\s*=\s*[^=]" % flag, src):
                assigns.add(flag)
        if assigns:
            out[fn] = (src, assigns)
    return out


def test_eligibility_assigners_reference_every_suppression_flag():
    """STATIC: a module that writes an eligibility flag must consult the suppressors."""
    mods = _assigning_modules()
    assert mods, 'found no module assigning an eligibility flag - the scan is broken'
    assert 'ingest.py' in mods, 'ingest.py must be among the assigners (scan sanity check)'
    assert 'merge_production.py' in mods, 'merge_production.py must be among the assigners'

    missing = {}
    for fn, (src, assigns) in mods.items():
        absent = [f for f in SUPPRESSION_FLAGS if f not in src]
        if absent:
            missing[fn] = {'assigns': sorted(assigns), 'does_not_reference': absent}
    assert not missing, (
        'eligibility flags are recomputed without honouring an upstream suppression flag '
        'set earlier in the pipeline: %r' % missing)


def test_merge_production_rule_honours_unit_self_contradiction():
    """BEHAVIOURAL: the merge-stage rule must zero the flags on a contradicting pair.

    Reimplements merge_production.py's eligibility expression by reading it out of the
    source, so the test tracks the real rule rather than a copy that can drift.
    """
    src = open(os.path.join(V931, 'merge_production.py')).read()
    tree = ast.parse(src)

    # Locate the assignment to use_quantitative and recover its right-hand side.
    rhs = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if (isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant)
                    and t.slice.value == 'use_quantitative'):
                rhs = ast.unparse(node.value)
    assert rhs is not None, 'could not locate the use_quantitative assignment'

    # A pair that is eligible on every other axis AND contradicts itself about its units.
    r = {'structures_resolved': 1, 'null_edit': 0, 'checker_status': 'passed',
         'reading_role': 'primary', 'relationship_type': 'design_analogue',
         'unit_self_contradiction': 1, 'use_structural': 1}
    d = {'n': 3, 'clean': 3}
    syn = False
    value = eval(rhs, {}, {'r': r, 'd': d, 'syn': syn, 'int': int, 'bool': bool})

    assert int(value) == 0, (
        'merge_production recomputes use_quantitative as %r for a pair carrying '
        'unit_self_contradiction=1, discarding the zeroing ingest.py applied. '
        'Rule read from source: %s' % (int(value), rhs))
