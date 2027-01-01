"""Retrospective flags for human review. Never edits a submission or checker verdict."""
import re
from decimal import Decimal


def interval(value):
    """Single numeric point or one-sided bound in the outcome's declared units."""
    m = re.fullmatch(r'\s*(<=|>=|<|>|≤|≥)?\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s*',
                     str(value))
    if not m:
        return None
    op, n = m[1], Decimal(m[2])
    if op in ('<', '<=', '≤'):
        return Decimal('-Infinity'), n, False, op != '<'
    if op in ('>', '>=', '≥'):
        return n, Decimal('Infinity'), op != '>', False
    return n, n, True, True


def direction(before, after):
    a, b = interval(before), interval(after)
    if a is None or b is None:
        return 'needs source'
    if a[0] == a[1] == b[0] == b[1]:
        return 'unchanged'
    if a[1] < b[0] or (a[1] == b[0] and not (a[3] and b[2])):
        return 'increase'
    if a[0] > b[1] or (a[0] == b[1] and not (a[2] and b[3])):
        return 'decrease'
    return 'overlapping bounds'


def audit(answer):
    """Return evidence and locations. Caller decides how to review missing context."""
    for i, episode in enumerate(answer['episodes']):
        for j, pair in enumerate(episode.get('pair_changes') or []):
            for k, outcome in enumerate(pair.get('outcomes') or []):
                before, after = outcome.get('value_before'), outcome.get('value_after')
                units = outcome.get('units') or ''
                mixed = re.search(r'\b(before|after)\b|;|\s/\s', str(units), re.I)
                overrides = [outcome.get(key) for key in
                             ('unit_before', 'unit_after', 'units_before', 'units_after')]
                mixed = mixed or any(unit and unit != units for unit in overrides)
                assessed = ('needs source' if mixed or outcome.get('unit_suspect')
                            else direction(before, after))
                recorded = outcome.get('observed_direction')
                if assessed != recorded:
                    yield dict(doc=answer['paper'], episode=i, pair=j, outcome=k,
                               parent=pair['before'], product=pair['after'],
                               endpoint=outcome.get('endpoint'), units=outcome.get('units'),
                               left=before, right=after, recorded=recorded, assessment=assessed)


def reconcile(result, report):
    """Preserve checker output. A coordinator recheck alone cannot establish completion."""
    if result['status'] != 'passed':
        return result
    if not report.parent.is_symlink() and not report.is_symlink() and report.is_file():
        text = report.read_text(errors='replace')
        counts = re.findall(r'(?m)^\s*(\d+) error\(s\), (\d+) warning\(s\)\.', text)
        if len(counts) == 1 and counts[0][0] == '0' and 'Traceback (most recent call last)' not in text:
            return result
    return dict(result, status='incomplete', checker_status='passed',
                reason='No successful worker checker receipt. Possible partial draft.')
