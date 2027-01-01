from sarsmith.extraction.source_review import direction, audit
import pytest


@pytest.mark.parametrize('left,right,expected', [
    ('>368', '>370', 'overlapping bounds'), ('>100', '>100', 'overlapping bounds'),
    ('100', '>100', 'increase'), ('100', '≥100', 'overlapping bounds'),
    ('<0.1', '0.1', 'increase'), ('1', '≤0.2', 'decrease'), ('1e-2', '.01', 'unchanged'),
    ('inactive', '5', 'needs source'), ('1', None, 'needs source'),
])
def test_bounds(left, right, expected):
    assert direction(left, right) == expected


def test_flag_does_not_correct():
    outcome = dict(value_before='>100', value_after='>100', observed_direction='unchanged')
    pair = dict(before='2a', after='2b', outcomes=[outcome])
    item = dict(paper='doc', episodes=[dict(pair_changes=[pair])])
    flag, = audit(item)
    assert flag['assessment'] == 'overlapping bounds'
    assert outcome['observed_direction'] == 'unchanged'


def test_mixed_units():
    outcome = dict(value_before='280', value_after='39', units='nM before; µM after',
                   observed_direction='increase')
    pair = dict(before='12', after='3a', outcomes=[outcome])
    item = dict(paper='doc', episodes=[dict(pair_changes=[pair])])
    flag, = audit(item)
    assert flag['assessment'] == 'needs source'
    outcome.update(units='µM', unit_before='nM')
    assert next(audit(item))['assessment'] == 'needs source'


def test_incomplete_worker_cannot_be_promoted_by_recheck(tmp_path):
    from sarsmith.extraction.source_review import reconcile
    verdict = dict(status='passed', detail='coordinator checker output')
    report = tmp_path/'attempt_1.txt'
    for text in (None, 'Traceback (most recent call last):', '1 error(s), 2 warning(s).'):
        if text:
            report.write_text(text)
        held = reconcile(verdict, report)
        assert held['status'] == 'incomplete' and held['checker_status'] == 'passed'
        assert held['detail'] == verdict['detail']
    report.write_text('WARN\n0 error(s), 1 warning(s).\n')
    assert reconcile(verdict, report) == verdict
