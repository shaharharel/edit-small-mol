"""Both-directions tests for the orphan-heredoc gate's comment and docstring blindness.

Written on the baseline owner's argument, which beat my own reason for accepting the
limitation. I had reasoned that a token rename cannot introduce a quoted block whose
continuation is a heredoc tag, so the false positive was unreachable in practice. Their
point is about cost rather than reachability: **a false positive in a damage report costs
more than a false negative in a style check**, because this gate's whole purpose is
telling someone their file is damaged. A gate that cries debris at an intact file teaches
its reader to stop believing it, which is the asset-whitelist failure in a new place.

And their mechanism is the one that makes it reachable after all: their own blindness had
not bitten either, *until they wrote the comment that bit it* -- written while explaining
the fix, which is exactly when a person reaches for the literal they just removed.
"""
import importlib.util
import os
import subprocess
import sys

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
_GATE = os.path.join(_HERE, 'packaging', 'migration_gate.py')
_spec = importlib.util.spec_from_file_location('migration_gate', _GATE)
mg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mg)


def _scan(tmp_path, body):
    """Run the gate's orphan logic over one throwaway shell file."""
    f = tmp_path / 'probe.sh'
    f.write_text(body, encoding='utf-8')
    mg.REPO = str(tmp_path)
    mg.SNAP = None
    out = {}

    def report(name, status, detail, **extra):
        out['status'] = status
        out['snapshot'] = extra.get('snapshot', [])
        return None

    # The gate enumerates tracked files, so make the throwaway tree a git repo of one.
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=True)
    subprocess.run(['git', 'add', 'probe.sh'], cwd=tmp_path, check=True)
    mg.gate_no_orphan_heredocs(report)
    return out


def test_a_terminator_inside_a_comment_is_not_debris(tmp_path):
    """The direction that costs the most: do not accuse an intact file."""
    body = "#!/bin/bash\npython - <<'PYEOF'\nprint(1)\nPYEOF\n# the stray terminator looks like\n#PYEOF'\n"
    assert _scan(tmp_path, body)['snapshot'] == []


def test_a_terminator_inside_a_heredoc_body_is_not_debris(tmp_path):
    """A Python docstring inside a .sh heredoc is NOT comment-stripped, so this is the
    real exposure rather than the commented case."""
    body = ("#!/bin/bash\npython - <<'PYEOF'\n\"\"\"documenting the fix: a bare\nPYEOF\n"
            "was left behind\"\"\"\nPYEOF\n")
    got = _scan(tmp_path, body)['snapshot']
    assert got == [], 'reported debris inside a heredoc body: %s' % got


def test_a_real_orphan_terminator_is_debris(tmp_path):
    """The control, so neither test above can pass by the gate never firing."""
    body = "#!/bin/bash\npython - <<'PYEOF'\nprint(1)\nPYEOF\nPYEOF'\nprint('orphaned')\n"
    got = _scan(tmp_path, body)['snapshot']
    assert len(got) == 1 and 'PYEOF' in got[0], got
