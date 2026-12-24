"""Language-model baseline adapters.

Import order matters only in that nothing here loads a model: ``checkpoints`` records provenance,
``decoding`` and ``prompts`` are frozen configuration, ``parsing`` is pure, and ``backends`` loads
weights lazily. Constructing an adapter -- and therefore building and auditing every prompt it
would send -- costs nothing and needs no checkpoint.
"""
from . import adapters, backends, checkpoints, decoding, parsing, prompts  # noqa: F401
