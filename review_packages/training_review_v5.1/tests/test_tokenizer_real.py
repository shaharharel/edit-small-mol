"""Fix 5: the REAL pinned ChemDFM tokenizer, not a character-level stub.

Everything here runs against the tokenizer files copied byte-for-byte from
``/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B``. The four things these
tests exist to establish:

1. The official ChemDFM chat template renders, and nothing in this package has an
   Alpaca path.
2. The per-field span computation in ``masking.encode_example`` is WRONG on this
   tokenizer, and ``collate.encode_example_offsets`` is right. This is asserted, not
   described: ``test_prefix_counting_mis_spans_the_real_tokenizer`` fails if the defect
   ever disappears, which is the only way to notice that masking.py was fixed.
3. Products round-trip exactly through the live encode path, across punctuation, ring
   closures, charges, slash direction, stereochemistry, both mu codepoints, U+2212 and
   tags adjacent to text.
4. The prompt is byte-identical when only held-out information changes.
"""
import pytest

from sarsmith_model import collate, masking, tasks
from sarsmith_model.collate import (STRUCTURE_FIELD, collate_batch,
                                          encode_example_offsets, encode_prompt_only)
from sarsmith_model.tasks import Record

from conftest import make_record

# Values chosen for the specific hazards named in the handoff.
HARD_VALUES = [
    'CC(=O)Nc1ccccc1',                     # punctuation + aromatic ring
    'c1ccc2[nH]ccc2c1',                    # ring closure + bracket atom
    'C1CCC1',                              # ring closure digits
    '[NH3+]CC[O-]',                        # charges
    'C/C=C/C',                             # slash direction
    r'C/C=C\C',                            # backslash direction
    'N[C@@H](C)C(=O)O',                    # stereochemistry @@
    'N[C@H](C)C(=O)O',                     # stereochemistry @
    '[Na+].[Cl-]',                         # salt, dot bond
    'Br[C@H]1CC1',                         # halogen + stereo + ring
    'CC(C)(C)OC(=O)N1CCN(CC1)c1ccccc1',    # long, nested parens
    'C%10CCCCC%10',                        # two-digit ring closure
    'S(=O)(=O)Nc1ccc(F)cc1',               # sulfonamide
    '[2H]C([2H])([2H])O',                  # isotopes
    'reduce k_inact/K_I by ≥2-fold',   # U+2265 and underscore
    'IC50 improved from 3 μM to 40 nM',   # GREEK SMALL LETTER MU U+03BC
    'IC50 improved from 3 µM to 40 nM',   # MICRO SIGN U+00B5
    'delta logD −0.4 versus -0.4',        # U+2212 MINUS SIGN vs ASCII hyphen
    'the group <adjacent> to text',        # tag-like text inside a value
    'ends with a letter N',
    'ends with a digit 1',
    'ends with a paren)',
    'ends with a bracket]',
]


def test_template_is_the_models_own_and_there_is_no_alpaca_path(real_tok):
    assert real_tok.chat_template, 'the pinned tokenizer must carry its own chat template'
    rendered = real_tok.apply_chat_template(
        [{'role': 'system', 'content': 'You are a medicinal chemist.'},
         {'role': 'user', 'content': 'X'}], tokenize=False, add_generation_prompt=True)
    assert rendered.startswith('<|im_start|>system\n')
    assert rendered.endswith('<|im_start|>assistant\n')
    # No Alpaca anywhere in the shipped package.
    import os
    pkg = os.path.dirname(tasks.__file__)
    for fn in os.listdir(pkg):
        if fn.endswith('.py'):
            with open(os.path.join(pkg, fn)) as fh:
                body = fh.read().lower()
            assert '### instruction' not in body, fn
            assert '### response' not in body, fn


def test_special_token_ids_and_eos_disagreement_is_recorded(real_tok):
    """The checkpoint disagrees with itself about EOS. Pin what training uses."""
    assert real_tok.convert_tokens_to_ids('<|im_start|>') == 151644
    assert real_tok.convert_tokens_to_ids('<|im_end|>') == 151645
    assert real_tok.convert_tokens_to_ids('<|endoftext|>') == 151643
    assert real_tok.eos_token_id == 151645, 'ChatML training must append <|im_end|>'
    assert real_tok.pad_token_id == 151643
    assert real_tok.pad_token_id != real_tok.eos_token_id, \
        'pad equal to the trained EOS would mask the stop token out of the loss'


@pytest.mark.parametrize('value', HARD_VALUES)
def test_values_round_trip_exactly_through_the_live_encode_path(real_tok, value):
    masking.assert_round_trip(real_tok, value)
    rec = make_record(product=value, hypothesis=value, strategy=value)
    ex = encode_example_offsets(real_tok, rec, 'M2')
    table = {r['field']: r for r in collate.decoded_span_table(real_tok, ex)
             if r['field'] != STRUCTURE_FIELD}
    for fieldname in ('hypothesis', 'strategy', 'product'):
        got = table[fieldname]['decoded']
        assert value in got, (fieldname, value, got)


def test_mu_codepoints_and_minus_sign_are_not_normalized_together(real_tok):
    """U+03BC and U+00B5 look identical and must stay distinct bytes; same for U+2212."""
    for a, b in (('μM', 'µM'), ('−0.4', '-0.4')):
        ia = real_tok(a, add_special_tokens=False)['input_ids']
        ib = real_tok(b, add_special_tokens=False)['input_ids']
        assert ia != ib, (a, b)
        assert real_tok.decode(ia) == a and real_tok.decode(ib) == b


def _prefix_spans(tok, prompt, completion, char_spans):
    """Exactly the method masking.encode_example uses, isolated for comparison."""
    out = []
    for name, c0, c1 in char_spans:
        pre = len(tok(prompt + completion[:c0], add_special_tokens=False)['input_ids'])
        post = len(tok(prompt + completion[:c1], add_special_tokens=False)['input_ids'])
        out.append((name, pre, post))
    return out


def test_prefix_counting_mis_spans_the_real_tokenizer(real_tok):
    """THE DEFECT, asserted. Qwen2 BPE merges across the tag/value boundary, so
    re-tokenizing growing prefixes reports a value starting one token late -- which
    drops the token carrying the value's first character out of the field loss.

    If masking.py is ever fixed this test fails, which is how we find out.
    """
    bad = []
    for value in HARD_VALUES:
        rec = make_record(product=value)
        ex = encode_example_offsets(real_tok, rec, 'M1')
        completion, char_spans = tasks.render_completion(rec, 'M1')
        pref = _prefix_spans(real_tok, ex['prompt_text'], completion, char_spans)
        offs = [(n, a, b) for n, a, b in ex['field_spans'] if n == 'product']
        if pref != offs:
            bad.append((value, pref, offs))
    assert bad, 'expected prefix-counting to disagree with offset mapping'
    # And the disagreement is specifically that prefix counting starts too late.
    for value, pref, offs in bad:
        assert pref[0][1] >= offs[0][1], (value, pref, offs)


def test_offset_spans_cover_the_value_and_nothing_before_the_tag(real_tok):
    """The offset method's own correctness, independent of the comparison: decoding the
    product span must contain the whole product and must not reach the closing tag's
    field name."""
    for value in HARD_VALUES:
        rec = make_record(product=value)
        ex = encode_example_offsets(real_tok, rec, 'M1')
        name, t0, t1 = [s for s in ex['field_spans'] if s[0] == 'product'][0]
        dec = real_tok.decode(ex['input_ids'][t0:t1], skip_special_tokens=False)
        assert value in dec, (value, dec)
        assert 'product>' not in dec, (value, dec)       # never swallowed the close tag
        assert '<product' not in dec, (value, dec)


def test_every_supervised_token_is_scored_exactly_once(real_tok):
    """Fields claim their tokens, _structure takes the remainder: the union is exactly
    the supervised region and the spans do not overlap."""
    rec = make_record()
    ex = encode_example_offsets(real_tok, rec, 'M2')
    covered = []
    for _n, a, b in ex['field_spans']:
        covered.extend(range(a, b))
    assert len(covered) == len(set(covered)), 'a token is scored twice'
    supervised = [i for i, l in enumerate(ex['labels']) if l != tasks.IGNORE_INDEX]
    assert sorted(covered) == supervised
    assert ex['input_ids'][-1] == real_tok.eos_token_id
    assert supervised[-1] == len(ex['input_ids']) - 1, 'EOS must be supervised'


def test_structure_span_contains_the_tags_and_the_eos(real_tok):
    rec = make_record()
    ex = encode_example_offsets(real_tok, rec, 'M2')
    structure = [r for r in collate.decoded_span_table(real_tok, ex)
                 if r['field'] == STRUCTURE_FIELD]
    joined = ''.join(r['decoded'] for r in structure)
    for tag in ('<hypothesis>', '</hypothesis>', '<strategy>', '</strategy>',
                '<product>', '</product>'):
        assert tag.strip('<>/') in joined, (tag, joined)
    assert '<|im_end|>' in joined


def test_prompt_is_byte_identical_when_only_held_out_information_changes(real_tok):
    """A product, outcome, quote or provenance change must not move a single prompt byte."""
    base = make_record()
    variants = [
        make_record(product='CCOc1ccccc1Br'),
        make_record(product='N[C@@H](C)C(=O)O'),
        make_record(paper_id='paper999', pair_uid='pairZZZ', episode_uid='epQ',
                    plan_id='planQ', engine='gpt'),
        make_record(meta={'outcome': 'IC50 improved 10x', 'quote': 'we observed...'}),
    ]
    ref = encode_prompt_only(real_tok, base, 'M1')
    for v in variants:
        got = encode_prompt_only(real_tok, v, 'M1')
        assert got['prompt_text'] == ref['prompt_text']
        assert got['input_ids'] == ref['input_ids']
    # The hypothesis/strategy ARE inputs to M3-M, so they legitimately change it there,
    # and must NOT be in M1's prompt at all.
    assert base.hypothesis not in ref['prompt_text']
    assert base.strategy not in ref['prompt_text']
    assert base.product not in ref['prompt_text']


def test_m3m_prompt_carries_the_supplied_plan_and_no_product(real_tok):
    rec = make_record()
    p = encode_prompt_only(real_tok, rec, 'M3-M')['prompt_text']
    assert rec.hypothesis in p and rec.strategy in p
    # THE LEAK CHECK, unchanged and still the point: the M3-M prompt supplies the plan and must
    # never contain the answer.
    assert rec.product not in p, "the product VALUE leaked into the M3-M prompt"
    # `'<product>' not in p` used to stand in for the line above. It no longer can: the output
    # contract states the required format and the literal tag is part of that statement. Verified
    # at the time of the change that the VALUE is absent (find() == -1) while only the tag string
    # matches, so this clause was a proxy that the contract made wrong, not a leak it introduced.
    # What must still hold is that no tag in the prompt WRAPS a molecule.
    import re as _re
    assert not _re.search(r'<product>\s*[^<\s][^<]*</product>'.replace(
        '[^<\s][^<]*', _re.escape(rec.product)), p), "a product tag in the prompt wraps the answer"


def test_over_length_example_is_refused_not_truncated(real_tok):
    rec = make_record(product='C' * 400)
    with pytest.raises(ValueError, match='truncating would cut the'):
        encode_example_offsets(real_tok, rec, 'M1', max_len=32)


def test_mixed_length_batch_pads_without_changing_any_row_loss(real_tok, tiny_model):
    """Padding amount must not change a row's loss. Real tokenizer, real forward."""
    import torch
    from sarsmith_model.masking import field_losses

    recs = [make_record(product='CCO'), make_record(product='CC(=O)Nc1ccccc1[NH3+]')]
    exs = [encode_example_offsets(real_tok, r, 'M1') for r in recs]
    model = tiny_model
    model.eval()
    weights = {'product': 1.0, STRUCTURE_FIELD: 1.0}
    alone = []
    for ex in exs:
        b = collate_batch([ex], real_tok.pad_token_id, 'right')
        with torch.no_grad():
            lg = model(input_ids=b['input_ids'], attention_mask=b['attention_mask']).logits
        fl = field_losses(lg.float(), b['labels'], b['field_spans'], weights=weights)
        alone.append(fl['_metrics'])
    b2 = collate_batch(exs, real_tok.pad_token_id, 'right')
    with torch.no_grad():
        lg2 = model(input_ids=b2['input_ids'], attention_mask=b2['attention_mask']).logits
    for i, ex in enumerate(exs):
        fl = field_losses(lg2[i:i + 1].float(), b2['labels'][i:i + 1],
                          [b2['field_spans'][i]], weights=weights)
        for k in ('product', STRUCTURE_FIELD):
            assert abs(fl['_metrics'][k] - alone[i][k]) < 2e-4, (i, k)


def test_no_cross_example_packing(real_tok):
    recs = [make_record(product='CCO'), make_record(product='CCC')]
    exs = [encode_example_offsets(real_tok, r, 'M1') for r in recs]
    b = collate_batch(exs, real_tok.pad_token_id, 'right')
    assert b['input_ids'].shape[0] == 2
    for i, ex in enumerate(exs):
        n = len(ex['input_ids'])
        assert b['input_ids'][i, :n].tolist() == ex['input_ids']
        assert b['attention_mask'][i].tolist() == [1] * n + [0] * (b['input_ids'].shape[1] - n)
        assert set(b['labels'][i, n:].tolist()) <= {tasks.IGNORE_INDEX}


def test_left_padding_shifts_spans_so_they_still_index_the_tensor(real_tok):
    recs = [make_record(product='CCO'), make_record(product='CC(=O)Nc1ccccc1')]
    exs = [encode_example_offsets(real_tok, r, 'M1') for r in recs]
    b = collate_batch(exs, real_tok.pad_token_id, 'left')
    for i, ex in enumerate(exs):
        pad = b['input_ids'].shape[1] - len(ex['input_ids'])
        for (n0, a0, b0), (n1, a1, b1) in zip(ex['field_spans'], b['field_spans'][i]):
            assert n0 == n1 and a1 == a0 + pad and b1 == b0 + pad
        name, t0, t1 = [s for s in b['field_spans'][i] if s[0] == 'product'][0]
        assert recs[i].product in real_tok.decode(b['input_ids'][i, t0:t1])


def test_the_tokenizer_and_template_hash_is_a_recorded_pin(real_tok):
    """The tokenizer/template identity, pinned to measured values rather than relied upon.

    Every gate in this repo has assumed the pinned tokenizer copy is faithful to the real
    14B checkpoint's, and until today none tested it. It got checked only because a
    cross-machine prompt-hash comparison happened to cover it -- luck, not a method.

    These values were measured identically HERE (transformers 4.46.3, the pinned copy) and
    on A100-B (5.9.0, the real checkpoint's own tokenizer), via a 32-prompt aggregate of
    60ec2074...fa4a1124. A tokenizer or template substitution moves chat_template_sha256 or
    rendered_probe_sha256 even when the version string does not, which is the point of
    hashing the render and not just naming the template.
    """
    from sarsmith_model import backbone

    ev = backbone.tokenizer_evidence(real_tok)
    assert ev['template_id'] == 'chemdfm-official-v1', ev['template_id']
    assert ev['chat_template_sha256'] == (
        '44d5f08f3f72b837eaad09f13a54c1f9f4eb58d75240334548b7fd52a5437fa5'), (
            'chat template changed: %s' % ev['chat_template_sha256'])
    assert ev['rendered_probe_sha256'] == (
        '7305118314e0c1cf7251f9b79cc6b9222e9d2d4a5ff501a082e74634385061fa'), (
            'the RENDER changed, which is what reaches the model: %s'
            % ev['rendered_probe_sha256'])
    assert ev['tokenizer_class'] == 'Qwen2TokenizerFast'
    assert ev['is_fast'] is True, (
        'a slow tokenizer has no offsets, so spans would fall back to prefix counting, '
        'which this repo measured wrong on 46 of 76 adversarial values')

    # The EOS disagreement must stay visible: tokenizer says <|im_end|>, the shipped config
    # says <|endoftext|>, and generation passes the trained one explicitly.
    assert ev['im_end_id'] == backbone.IM_END_ID == 151645
    assert ev['endoftext_id'] == backbone.ENDOFTEXT_ID == 151643
    assert ev['im_end_id'] != ev['endoftext_id']

    # No Alpaca path, asserted on the live template rather than on the absence of code.
    assert 'Alpaca' not in (real_tok.chat_template or '')
    assert '### Instruction' not in (real_tok.chat_template or '')
