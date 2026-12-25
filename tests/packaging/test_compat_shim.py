"""Identity tests for the compatibility shim template, on a throwaway two-package fixture.

The order requires the shims to expose the same Python class objects and to be tested for
exception identity. These are the cases that distinguish a correct shim from the obvious
one, which passes two of them and fails the third:

    eager    submodule imported BEFORE the shim loads
    late     submodule imported AFTER  the shim loads
    cold     `from old.sub import X` with no parent import first, the form a saved job uses

The static alias fails on none of those by itself. What it fails on is the STATEMENT FORM:
`import old, old.sub, new.sub` as one statement gives identical classes, and the same
imports written as separate `import ... as ...` statements give DIFFERENT ones. Identical
semantics, different result, at a call site we do not control.

The static version -- sys.modules[old] = new plus a loop over already-imported submodules
-- was measured at False on `late`, meaning a second module object with second copies of
every class, and an `except` across the two spellings that stops catching. That is the
dual-identity bug the migration removes, rebuilt by the shim meant to bridge it.
"""
import os
import subprocess
import sys
import textwrap

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
_TEMPLATE = os.path.join(_HERE, 'packaging', 'shim_template', '_compat_shim.py')


def _fixture(tmp_path):
    """A new package with one eager and one late submodule, plus the instantiated shim."""
    new = tmp_path / 'newpkg'
    (new / 'eager').mkdir(parents=True)
    (new / 'late').mkdir(parents=True)
    (new / '__init__.py').write_text('class Boom(Exception):\n    pass\n', encoding='utf-8')
    (new / 'eager' / '__init__.py').write_text('class E(Exception):\n    pass\n', encoding='utf-8')
    (new / 'late' / '__init__.py').write_text('class L(Exception):\n    pass\n', encoding='utf-8')
    shim = open(_TEMPLATE, encoding='utf-8').read()
    shim = shim.replace('@NEW@', 'newpkg').replace('@OLD@', 'oldpkg')
    (tmp_path / 'oldpkg.py').write_text(shim, encoding='utf-8')
    return tmp_path


def _run(tmp_path, body):
    script = tmp_path / 'probe.py'
    script.write_text(textwrap.dedent(body), encoding='utf-8')
    r = subprocess.run([sys.executable, '-I', str(script)], capture_output=True,
                       text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip().splitlines()


def test_the_shim_preserves_class_identity_on_every_import_shape(tmp_path):
    _fixture(tmp_path)
    out = _run(tmp_path, """
        import sys; sys.path.insert(0, '.')
        import newpkg.eager                    # eager: imported BEFORE the shim
        import oldpkg
        import oldpkg.eager, newpkg.late, oldpkg.late
        print('eager', oldpkg.eager.E is newpkg.eager.E)
        print('late', oldpkg.late.L is newpkg.late.L)
        print('top', oldpkg.Boom is newpkg.Boom)
    """)
    assert out == ['eager True', 'late True', 'top True'], out


def test_a_cold_from_import_is_the_same_class(tmp_path):
    """The form a saved job uses: no parent import, straight at the leaf."""
    _fixture(tmp_path)
    out = _run(tmp_path, """
        import sys; sys.path.insert(0, '.')
        from oldpkg.late import L
        import newpkg.late
        print('cold', L is newpkg.late.L)
        try:
            raise newpkg.late.L('x')
        except L:
            print('caught', True)
    """)
    assert out == ['cold True', 'caught True'], out


def test_a_static_alias_would_fail_the_late_case(tmp_path):
    """The control, so the tests above cannot pass for a trivial reason.

    Builds the OBVIOUS shim beside the real one and asserts it returns a DIFFERENT class
    for a late submodule. If this ever starts passing, the distinction these tests are
    drawing has gone away and they are no longer testing anything.
    """
    p = _fixture(tmp_path)
    (p / 'staticold.py').write_text(
        'import importlib, sys\n'
        '_new = importlib.import_module("newpkg")\n'
        'sys.modules["staticold"] = _new\n'
        'for _n in list(sys.modules):\n'
        '    if _n == "newpkg" or _n.startswith("newpkg."):\n'
        '        sys.modules["staticold" + _n[6:]] = sys.modules[_n]\n',
        encoding='utf-8')
    out = _run(tmp_path, """
        import sys; sys.path.insert(0, '.')
        import staticold
        import staticold.late as a
        import newpkg.late as b
        print('static_late', a.L is b.L)
    """)
    assert out == ['static_late False'], out
