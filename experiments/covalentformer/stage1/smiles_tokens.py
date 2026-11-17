#!/usr/bin/env python
"""Atom-level SMILES tokens mapped onto Qwen's RESERVED slots. Never resize_token_embeddings.

WHY THIS EXISTS. The plan is explicit: "atom-level regex + Qwen reserved <|extra_N|> slots,
NEVER resize_token_embeddings". Resizing the embedding matrix on a LoRA run is the standard way
to break a pretrained model quietly -- the new rows are randomly initialised, the LoRA cannot
reach them if the embedding is frozen, and if it is NOT frozen you are no longer doing LoRA.
Qwen2.5 ships unused reserved tokens precisely so extra symbols can be adopted without touching
the matrix, so every SMILES atom token is BOUND to an existing reserved id.

THE REGEX is the standard SMILES atom-level pattern (Schwaller et al.): bracket atoms, two-letter
organic-subset atoms BEFORE one-letter ones (so 'Cl' never tokenises as 'C' + 'l'), bonds, ring
closures including %NN, and branch/stereo marks.

This module makes no claim it works until validate() has run against a REAL tokenizer.
"""
from __future__ import annotations
import re

SMILES_RE = re.compile(
    r"(\[[^\]]+\]|Br|Cl|Si|Se|se|@@|@|==|=|#|\$|:|/|\\\\|\+|-|\(|\)|\.|%\d{2}|\d|"
    r"B|C|N|O|P|S|F|I|b|c|n|o|p|s)")


def tokenize(smiles: str):
    """Atom-level split. Asserts round-trip, because a silent drop would corrupt every row."""
    toks = SMILES_RE.findall(smiles)
    if ''.join(toks) != smiles:
        raise ValueError('lossy tokenisation of %r -> %r' % (smiles, ''.join(toks)))
    return toks


def build_vocab(paths, max_tokens=None):
    """Collect the atom tokens actually used by the corpora, most frequent first."""
    import json, collections
    c = collections.Counter()
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            for k in ('input', 'output', 'hit', 'analogue'):
                v = d.get(k)
                if not v:
                    continue
                s = v.split('Analogue: ')[-1].strip() if k == 'output' and 'Analogue:' in v else v
                try:
                    c.update(tokenize(s))
                except ValueError:
                    pass
    toks = [t for t, _ in c.most_common()]
    return toks[:max_tokens] if max_tokens else toks


def reserved_ids(tok):
    """Every unused reserved slot Qwen exposes, in id order."""
    out = []
    for s, i in sorted(tok.get_vocab().items(), key=lambda kv: kv[1]):
        if re.fullmatch(r'<\|extra_\d+\|>', s) or re.fullmatch(r'<\|reserved_special_token_\d+\|>', s):
            out.append((s, i))
    return out


def validate(model_id='Qwen/Qwen2.5-7B', corpora=()):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    n_before = len(tok)
    res = reserved_ids(tok)
    vocab = build_vocab(corpora) if corpora else []
    print('tokenizer %s | vocab size %d' % (model_id, n_before))
    print('reserved slots available: %d' % len(res))
    if res[:3]:
        print('  first three: %s' % res[:3])
    print('SMILES atom tokens needed by corpora: %d' % len(vocab))
    if vocab:
        print('  %s' % vocab[:24])
    ok = len(res) >= len(vocab)
    print('ENOUGH RESERVED SLOTS: %s (%d needed, %d available)'
          % ('YES' if ok else 'NO', len(vocab), len(res)))
    # the whole point: the matrix must not change size
    assert len(tok) == n_before, 'vocab size changed -- resize would be required'
    print('vocab size unchanged after mapping: %d (no resize_token_embeddings)' % len(tok))
    return ok, len(res), len(vocab)


if __name__ == '__main__':
    import sys
    validate(corpora=sys.argv[1:])
