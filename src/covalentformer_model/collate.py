"""Record -> encoded example -> padded batch, with VERIFIED per-field token spans.

WHY THIS FILE RE-DERIVES SPANS INSTEAD OF USING masking.encode_example
---------------------------------------------------------------------
masking.encode_example locates each supervised field by re-tokenizing growing
prefixes of the completion and counting tokens.  On the real pinned tokenizer
(Qwen2TokenizerFast, ChemDFM-v2.0-14B) that is wrong, because Qwen2 BPE merges
across the tag/value boundary.  Measured on 76 adversarial values, 46 mis-spanned.
Concretely::

    <product>[NH3+]CC[O-]</product>
      -> ['<','product','>[','NH','3','+]','CC','[','O','-',']</','product','>']

The token ``>[`` carries the value's FIRST character.  Prefix-counting reports the
value starting one token later, so the opening token of every product/hypothesis/
strategy is excluded from its field span -- and since ``field_losses`` scores ONLY
field spans, that token receives no gradient at all.  ``]</`` straddles the closing
boundary the same way.  Evidence:
``data/covf_v93_runs/<run_id>/span_method_comparison.json``.

So spans here come from ``return_offsets_mapping=True`` on the FULL sequence, which
reports each token's exact character interval in the text actually tokenized -- no
re-tokenization, no drift.

HOW A BOUNDARY-STRADDLING TOKEN IS ASSIGNED
-------------------------------------------
A token belongs to a field iff its character interval ``[s, e)`` OVERLAPS that
field's VALUE interval ``[a, b)`` by at least one character, i.e. ``s < b and e > a``.
Consequences, all deliberate:

* A token that spans ``>`` and the value's first character IS scored as part of the
  field.  The alternative (fully-contained-only) drops the token that actually
  begins the answer, which is the defect above.
* A token that spans the value's last character and ``<`` of the closing tag is also
  scored as part of the field.  It is then NOT counted again in ``_structure``:
  fields claim tokens first, ``_structure`` takes the remainder, so every completion
  token is scored exactly once.
* Two different FIELDS can never claim the same token: adjacent values are separated
  by at least ``</hypothesis><strategy>`` (20+ characters), far more than any single
  BPE token covers. ``_assert_fields_disjoint`` checks this at encode time instead of
  assuming it.
* Zero-width tokens (``e == s``, e.g. added special tokens, which fast tokenizers
  report as ``(0, 0)``) are never assigned to a field.

``_structure`` -- SEPARATORS AND STOPPING ARE TRAINED ONCE
----------------------------------------------------------
``field_losses`` averages only over the spans it is handed.  Handed field spans
alone, the tags and the appended EOS get no loss, so a trained model would never
emit ``</product>`` and never stop.  The spec requires separators and stopping to be
trained "once using an explicit documented mask".  That mask is the ``_structure``
span set: every supervised completion token (including the final EOS) that no field
claimed, emitted as contiguous runs named ``_structure``.  It enters the weighted
mean as one more present field, weight configurable via ``structure_weight``
(default 1.0 = equal weights, as the spec's initial setting).

PADDING SIDE
------------
Training batches are RIGHT-padded.  Reasons, in order:
  1. Labels stay aligned with ``input_ids`` at the same indices, so a field span
     computed on the unpadded sequence is valid in the padded batch without an
     offset -- left padding would shift every span by a per-row amount.
  2. Real tokens then occupy positions ``0..n-1``, matching the default position_ids
     a causal LM builds, so no custom position_ids are needed.
  3. Trailing pad is fully removed from the objective twice over: ``attention_mask``
     is 0 there and ``labels`` is IGNORE_INDEX there.
Generation batches are LEFT-padded, because a right-padded row's last position is a
pad token and ``generate`` would continue from padding.  ``collate_batch`` takes an
explicit ``padding_side`` and refuses anything else, so the choice is never implicit.

NO CROSS-EXAMPLE PACKING anywhere: one example per row, always.
"""
from typing import Dict, List, Optional, Sequence, Tuple

from .masking import build_messages
from .tasks import IGNORE_INDEX, Record, render_completion

STRUCTURE_FIELD = '_structure'


def _assert_fields_disjoint(field_spans: Sequence[Tuple[str, int, int]]) -> None:
    """No token may be claimed by two different fields. Checked, not assumed."""
    claimed: Dict[int, str] = {}
    for name, t0, t1 in field_spans:
        for t in range(t0, t1):
            if t in claimed and claimed[t] != name:
                raise ValueError(
                    'token %d claimed by both %r and %r. A single BPE token spanning two '
                    'supervised VALUES would make per-field loss ambiguous; adjacent values '
                    'are separated by 20+ characters of tags, so this means the completion '
                    'was serialized without them.' % (t, claimed[t], name))
            claimed[t] = name


def _runs(indices: Sequence[int]) -> List[Tuple[int, int]]:
    """Contiguous [start, stop) runs from a sorted index list."""
    out: List[Tuple[int, int]] = []
    for i in sorted(indices):
        if out and out[-1][1] == i:
            out[-1] = (out[-1][0], i + 1)
        else:
            out.append((i, i + 1))
    return [tuple(r) for r in out]


def encode_example_offsets(tok, rec: Record, task: str, pocket_mode: str = 'none',
                           max_len: Optional[int] = None,
                           add_structure_span: bool = True) -> Dict[str, object]:
    """Tokenize one example; mask every prompt token; locate fields by offset mapping.

    Returns input_ids, labels, field_spans [(name, t0, t1)] over VALUE tokens plus
    ``_structure`` runs, n_prompt_tokens, and the exact texts used (kept so a decoded
    span table can be rebuilt without re-rendering).

    Raises rather than truncating when the example exceeds ``max_len``: clipping would
    cut a target SMILES. The caller logs the exclusion.
    """
    if not getattr(tok, 'is_fast', False):
        raise ValueError(
            'offset mapping requires a fast tokenizer; got %s. Loading the pinned '
            'checkpoint with use_fast=False silently falls back to prefix counting, '
            'which mis-spans 46/76 adversarial values on this vocabulary.'
            % type(tok).__name__)

    messages = build_messages(rec, task, pocket_mode)
    completion, char_spans = render_completion(rec, task)
    prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full_text = prompt_text + completion

    prompt_ids = tok(prompt_text, add_special_tokens=False)['input_ids']
    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
    full_ids, offsets = list(enc['input_ids']), list(enc['offset_mapping'])

    # The boundary assertion, kept from masking.py: a prompt-length mask is only valid
    # if the prompt tokenizes as an exact prefix of prompt+completion.
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(
            'prompt tokenization is not a prefix of prompt+completion: the completion '
            'changed %d prompt token(s) at the boundary, so a prompt-length mask would '
            'leak or clip.'
            % sum(1 for a, b in zip(prompt_ids, full_ids) if a != b))

    eos = tok.eos_token_id
    ids = list(full_ids) + ([eos] if eos is not None else [])
    labels = [IGNORE_INDEX] * len(prompt_ids) + ids[len(prompt_ids):]

    base = len(prompt_text)
    field_spans: List[Tuple[str, int, int]] = []
    claimed: set = set()
    for name, c0, c1 in char_spans:
        a, b = base + c0, base + c1
        idx = [i for i, (s, e) in enumerate(offsets) if e > s and s < b and e > a]
        if not idx:
            raise ValueError('field %r (chars %d:%d) matched no tokens' % (name, a, b))
        if idx != list(range(idx[0], idx[-1] + 1)):
            raise ValueError('field %r mapped to a non-contiguous token set %r' % (name, idx))
        field_spans.append((name, idx[0], idx[-1] + 1))
        claimed.update(idx)
    _assert_fields_disjoint(field_spans)

    if add_structure_span:
        rest = [i for i in range(len(prompt_ids), len(ids)) if i not in claimed]
        field_spans.extend((STRUCTURE_FIELD, t0, t1) for t0, t1 in _runs(rest))

    if max_len is not None and len(ids) > max_len:
        raise ValueError('example is %d tokens against max_len %d; truncating would cut the '
                         'target. Bucket or exclude it, do not clip.' % (len(ids), max_len))

    return {'input_ids': ids, 'labels': labels, 'field_spans': field_spans,
            'n_prompt_tokens': len(prompt_ids), 'task': task, 'pocket_mode': pocket_mode,
            'prompt_text': prompt_text, 'completion_text': completion,
            'offsets': offsets}


def decoded_span_table(tok, example: Dict[str, object]) -> List[dict]:
    """Per-field decoded text, for the "masks with decoded spans" evidence artifact."""
    ids = example['input_ids']
    rows = []
    for name, t0, t1 in example['field_spans']:
        rows.append({'field': name, 'token_start': t0, 'token_end': t1,
                     'n_tokens': t1 - t0,
                     'tokens': tok.convert_ids_to_tokens(ids[t0:t1]),
                     'decoded': tok.decode(ids[t0:t1], skip_special_tokens=False)})
    return rows


def encode_prompt_only(tok, rec: Record, task: str, pocket_mode: str = 'none') -> Dict[str, object]:
    """The inference-side prompt. Byte-identical to the training prompt for the same
    allowed inputs -- held-out product, outcome, quote and provenance never reach it."""
    messages = build_messages(rec, task, pocket_mode)
    prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return {'prompt_text': prompt_text,
            'input_ids': tok(prompt_text, add_special_tokens=False)['input_ids']}


def collate_batch(examples: Sequence[Dict[str, object]], pad_token_id: int,
                  padding_side: str = 'right', device=None) -> Dict[str, object]:
    """Pad a list of encoded examples into one batch. One example per row, no packing.

    padding_side='right' for training (spans stay valid unshifted); 'left' only for
    generation. With 'left' the returned field_spans are shifted by that row's pad
    count so they still index the padded tensor correctly.
    """
    import torch

    if padding_side not in ('right', 'left'):
        raise ValueError("padding_side must be 'right' or 'left', got %r" % padding_side)
    if not examples:
        raise ValueError('empty batch')

    n = max(len(e['input_ids']) for e in examples)
    input_ids, labels, attn, spans = [], [], [], []
    for e in examples:
        row = list(e['input_ids'])
        lab = list(e['labels'])
        pad = n - len(row)
        if padding_side == 'right':
            input_ids.append(row + [pad_token_id] * pad)
            labels.append(lab + [IGNORE_INDEX] * pad)
            attn.append([1] * len(row) + [0] * pad)
            spans.append([(k, a, b) for k, a, b in e['field_spans']])
        else:
            input_ids.append([pad_token_id] * pad + row)
            labels.append([IGNORE_INDEX] * pad + lab)
            attn.append([0] * pad + [1] * len(row))
            spans.append([(k, a + pad, b + pad) for k, a, b in e['field_spans']])

    out = {'input_ids': torch.tensor(input_ids, dtype=torch.long),
           'labels': torch.tensor(labels, dtype=torch.long),
           'attention_mask': torch.tensor(attn, dtype=torch.long),
           'field_spans': spans,
           'tasks': [e['task'] for e in examples],
           'padding_side': padding_side}
    if device is not None:
        for k in ('input_ids', 'labels', 'attention_mask'):
            out[k] = out[k].to(device)
    return out


def length_report(tok, records: Sequence[Record], tasks: Sequence[str],
                  pocket_mode: str = 'none', max_len: Optional[int] = None) -> dict:
    """Actual token lengths before a context size is chosen, plus the exclusion log.

    Reports percentiles and, when max_len is given, every example that would be
    excluded WITH its length -- the length bias the spec asks to be logged, rather
    than a silent truncation.
    """
    lens: List[int] = []
    per_task: Dict[str, List[int]] = {}
    excluded: List[dict] = []
    errors: List[dict] = []
    for i, rec in enumerate(records):
        for task in tasks:
            try:
                ex = encode_example_offsets(tok, rec, task, pocket_mode, max_len=None)
            except Exception as exc:                       # FieldMissing and friends
                errors.append({'row': i, 'task': task, 'error': '%s: %s'
                               % (type(exc).__name__, exc)})
                continue
            L = len(ex['input_ids'])
            lens.append(L)
            per_task.setdefault(task, []).append(L)
            if max_len is not None and L > max_len:
                excluded.append({'row': i, 'task': task, 'n_tokens': L,
                                 'n_prompt_tokens': ex['n_prompt_tokens'],
                                 'pair_uid': rec.pair_uid, 'paper_id': rec.paper_id})
    def pct(xs, q):
        if not xs:
            return None
        s = sorted(xs)
        return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]
    return {'n_examples': len(lens), 'max_len': max_len,
            'percentiles': {str(q): pct(lens, q) for q in (0.5, 0.9, 0.95, 0.99, 1.0)},
            'per_task_max': {k: max(v) for k, v in per_task.items()},
            'per_task_median': {k: pct(v, 0.5) for k, v in per_task.items()},
            'n_excluded': len(excluded), 'excluded': excluded,
            'n_unencodable': len(errors), 'unencodable': errors[:50]}
