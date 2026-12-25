"""Compatibility shim: a FINDER, not a static alias.

A static `sys.modules[old] = new` plus a loop over already-imported submodules looks
correct and passes an obvious test, but a submodule imported AFTER the shim loads gets
re-executed under the old name and becomes a SECOND module object with second copies of
every class -- which is the dual-identity bug this shim exists to prevent, reproduced by
the shim. Measured: `oldpkg.later is newpkg.later` was False under the static version, with the
submodule imported one line after the shim.

A finder redirects every old name to the new module at import time, however late.
"""
import importlib
import importlib.abc
import sys

# Filled in per package by the migration: ('sarsmith_model', 'sarsmith_model')
# and ('sarsmith_eval', 'sarsmith_eval').
_NEW = 'sarsmith_model'
_OLD = 'covalentformer_model'


class _Redirect(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_module(self, fullname, path=None):      # py2-style, still consulted
        return self if self._mine(fullname) else None

    def find_spec(self, fullname, path=None, target=None):
        if not self._mine(fullname):
            return None
        return importlib.util.spec_from_loader(fullname, self)

    @staticmethod
    def _mine(fullname):
        return fullname == _OLD or fullname.startswith(_OLD + '.')

    def create_module(self, spec):
        return importlib.import_module(_NEW + spec.name[len(_OLD):])

    def exec_module(self, module):
        sys.modules[module.__name__] = module


import importlib.util  # noqa: E402  (after the class, so the loader can use it)
sys.meta_path.insert(0, _Redirect())
sys.modules[_OLD] = importlib.import_module(_NEW)
