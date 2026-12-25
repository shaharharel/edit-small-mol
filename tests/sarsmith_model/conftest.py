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

TOKENIZER_DIR = os.environ.get(
    'CF_CHEMDFM_TOKENIZER',
    os.path.join(os.path.dirname(__file__), '..', '..',
                 'data', 'covf_v93_runs', '_tokenizer', 'ChemDFM-v2.0-14B'))


@pytest.fixture(scope='session')
def tokenizer_dir():
    d = os.path.abspath(TOKENIZER_DIR)
    if not os.path.isfile(os.path.join(d, 'tokenizer_config.json')):
        pytest.skip('pinned ChemDFM tokenizer not staged at %s; see RUN_CONFIG.md '
                    '"Fetching the tokenizer"' % d)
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
    from covalentformer_model.tasks import Record
    base = dict(parent_smiles='CCOc1ccccc1', objective='improve selectivity over FGFR1',
                hypothesis='the ortho methyl blocks the gatekeeper contact',
                strategy='install a methyl ortho to the aniline nitrogen',
                product='CCOc1ccccc1C', paper_id='paper1', pair_uid='pair1',
                episode_uid='ep1', plan_id='plan1')
    base.update(kw)
    return Record(**base)
