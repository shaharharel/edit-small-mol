"""Shared fixtures for the CPU gates.

TWO MODELS, BOTH REAL CODE PATHS, NEITHER PRETENDING TO BE CHEMDFM
  * ``real_tok`` is the ACTUAL pinned ChemDFM-v2.0-14B tokenizer (Qwen2TokenizerFast,
    the model's own ChatML template). Only the tokenizer files are needed locally --
    about 5 MB against 28 GB of weights -- so the tokenizer gates run on CPU without
    an SSH round trip. Fetch command is in RUN_CONFIG.md.
  * ``tiny_model`` is a randomly initialized ``Qwen2ForCausalLM`` with ChemDFM's real
    architecture class and the real vocabulary size, but 2 layers and hidden size 64.
    It exercises the genuine transformers/peft forward, backward, save, reload and
    generate paths at a size that fits a laptop. It is NOT ChemDFM and no result from
    it is ever reported as a learning result -- the learning gates run on the real
    weights on A100-B.
"""
import os

import pytest

_REPO = os.path.join(os.path.dirname(__file__), '..', '..')

# THE DEFAULT PATH IS GITIGNORED, SO THIS FIXTURE SKIPPED ON EVERY FRESH CLONE.
# Measured on this tree: staging the tokenizer moved 64 TESTS FROM SKIPPED TO PASSING,
# including test_a_partial_adapter_restore_is_refused -- the guard against a partial
# restore being a silently different model. A test that skips everywhere is a test nobody
# has, and the skip was in the DEFAULT, so it was invisible rather than merely absent.
#
# Several candidates are searched now, because on a GPU host the backbone directory
# already carries every tokenizer file and no copy is needed at all. The env var is tried
# FIRST but does not veto: if it names a directory that is not populated, discovery falls
# through to the others rather than skipping. (An earlier version of this comment said the
# env var "wins", which is only true when it is populated -- stating a mechanism I had not
# re-read is the documentation-of-the-mechanism trap in miniature.)
# Named explicitly, NOT by list index: the index shifts depending on whether the env var
# is set, so a message built from CANDIDATES[1] tells a laptop user to stage files into
# /mnt/covfout. Caught by reading the rendered message rather than the code.
STAGED_TOKENIZER_DIR = os.path.abspath(
    os.path.join(_REPO, 'data', 'covf_v93_runs', '_tokenizer', 'ChemDFM-v2.0-14B'))

TOKENIZER_CANDIDATES = tuple(
    c for c in (
        os.environ.get('SARSMITH_CHEMDFM_TOKENIZER'),
        STAGED_TOKENIZER_DIR,
        '/mnt/covfout/sarsmith_e1/ckpt/OpenDFM__ChemDFM-v2.0-14B',
        '/mnt/bescratch/_lm_ckpt/OpenDFM__ChemDFM-v2.0-14B',
        '/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B',
    ) if c)

TOKENIZER_DIR = TOKENIZER_CANDIDATES[0]


def _staged_tokenizer():
    for c in TOKENIZER_CANDIDATES:
        if os.path.isfile(os.path.join(c, 'tokenizer_config.json')):
            return os.path.abspath(c)
    return None


@pytest.fixture(scope='session')
def tokenizer_dir():
    d = _staged_tokenizer()
    if d is None:
        # THE SKIP NAMES ITS OWN REMEDY. A skip that only says "not staged" is how 64
        # tests stayed invisible: the reader cannot tell an environmental absence from a
        # test nobody intended to run.
        pytest.skip(
            'pinned ChemDFM tokenizer not found in any of: %s\n'
            'Fix without a download if a host has the backbone:\n'
            '  SARSMITH_CHEMDFM_TOKENIZER=<backbone dir> pytest ...\n'
            'or stage 5 small files (added_tokens.json, merges.txt, '
            'special_tokens_map.json, tokenizer_config.json, vocab.json) into %s'
            % (', '.join(TOKENIZER_CANDIDATES), STAGED_TOKENIZER_DIR))
    return d


@pytest.fixture(scope='session')
def real_tok(tokenizer_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, use_fast=True)
    assert tok.is_fast, 'offset mapping requires the fast tokenizer'
    return tok


@pytest.fixture(scope='session')
def tiny_model_factory(real_tok):
    """Builds a fresh tiny Qwen2 every call, so adapter tests never share state."""
    import torch
    from transformers import AutoConfig, Qwen2Config, Qwen2ForCausalLM

    def _make(seed: int = 0):
        torch.manual_seed(seed)
        cfg = Qwen2Config(vocab_size=len(real_tok), hidden_size=64, intermediate_size=128,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=4096, tie_word_embeddings=True,
                          bos_token_id=real_tok.convert_tokens_to_ids('<|endoftext|>'),
                          eos_token_id=real_tok.eos_token_id,
                          pad_token_id=real_tok.pad_token_id)
        m = Qwen2ForCausalLM(cfg).to(torch.float32)
        m.config.use_cache = False
        return m
    return _make


@pytest.fixture
def tiny_model(tiny_model_factory):
    return tiny_model_factory(0)


def make_record(**kw):
    from sarsmith_model.tasks import Record
    base = dict(parent_smiles='CCOc1ccccc1', objective='improve selectivity over FGFR1',
                hypothesis='the ortho methyl blocks the gatekeeper contact',
                strategy='install a methyl ortho to the aniline nitrogen',
                product='CCOc1ccccc1C', paper_id='paper1', pair_uid='pair1',
                episode_uid='ep1', plan_id='plan1')
    base.update(kw)
    return Record(**base)
