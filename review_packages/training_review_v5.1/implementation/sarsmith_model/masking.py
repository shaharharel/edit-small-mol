"""Completion-only loss masks over the pinned model's own chat template.

Everything here exists because of one failure mode: a mask that looks right and is
off by a token teaches the model the prompt instead of the answer, and nothing in a
loss curve shows it. So the boundary is never computed from a template STRING match
-- it is computed by tokenizing the prompt alone and the prompt+completion, then
asserting the first is a prefix of the second. A template that does not satisfy that
is rejected loudly rather than silently mis-masked.
"""
from typing import Dict, List, Optional, Sequence, Tuple

from .tasks import (IGNORE_INDEX, TASK_SPECS, INSTRUCTIONS, OUTPUT_CONTRACT_VERSION, Record,
                    instruction_for, render_completion, render_prompt_body)


def build_messages(rec: Record, task: str, pocket_mode: str = 'none',
                   with_contract: bool = True) -> List[dict]:
    """The prompt. ONE builder for training and for inference, frozen and trained alike.

    `with_contract` states the output format (see tasks.output_contract). It is on by default
    because an arm that is not told the format is being scored on guessing it: a frozen arm
    obeyed "Answer with the product only", emitted a bare SMILES, and 0 of 2,300 attempts parsed.

    It is a parameter rather than a constant ONLY so a pre-contract run can be re-rendered
    exactly as it was issued. Runs made before the contract are preserved, never retrofitted --
    the prompt is part of a run's identity, and changing it changes what the numbers describe.

    The SAME value must be used for both arms of any comparison. The contract is identical for a
    frozen and a trained arm of the same task by construction here, which is what makes a
    rendered-prompt-hash check between them meaningful rather than a formality.
    """
    return [{'role': 'system', 'content': 'You are a medicinal chemist.'},
            {'role': 'user', 'content': instruction_for(task, with_contract=with_contract)
                                        + '\n\n'
                                        + render_prompt_body(rec, task, pocket_mode)}]


def assert_round_trip(tok, text: str) -> None:
    """A SMILES that does not survive encode->decode cannot be a target.

    Checks the punctuation the roadmap names: rings, charges, slash direction and
    stereochemistry. Called on every product before it is supervised.
    """
    ids = tok(text, add_special_tokens=False)['input_ids']
    back = tok.decode(ids, skip_special_tokens=True)
    if back.strip() != text.strip():
        raise ValueError('tokenizer round-trip altered the text.\n  in : %r\n  out: %r' % (text, back))


def encode_example(tok, rec: Record, task: str, pocket_mode: str = 'none',
                   max_len: Optional[int] = None, **kw) -> Dict[str, object]:
    """Tokenize one example and mask every prompt and padding token.

    Returns input_ids, labels, and field_spans giving each supervised field's token
    range, so per-field loss is taken over VALUES and never over the tags.

    ON A FAST TOKENIZER THIS DELEGATES to collate.encode_example_offsets, which locates
    fields by offset mapping over the full sequence. The prefix-counting method below is
    kept ONLY for tokenizers without offsets, and the reason is measured, not stylistic:
    on the pinned ChemDFM vocabulary (Qwen2 BPE) a single token straddles the tag/value
    boundary -- ``<product>[NH3+]...`` tokenizes with a ``>[`` token holding the value's
    FIRST character -- so prefix counting mis-spanned 46 of 76 adversarial values and the
    first token of every product, hypothesis and strategy received ZERO gradient. The
    loss curve looked entirely normal.

    The delegation is a late import rather than a module-level one because collate
    imports from here; there is deliberately only ONE implementation of the correct
    method, not a copy on each side.

    Prefix counting remains correct for a character-level or whitespace tokenizer, where
    no merge can cross a boundary, which is what the CPU suite's stub is.
    """
    if getattr(tok, 'is_fast', False):
        from .collate import encode_example_offsets
        return encode_example_offsets(tok, rec, task, pocket_mode, max_len, **kw)
    if kw:
        raise TypeError('encode_example got %s, which only the offset path accepts; the '
                        'tokenizer given is not fast' % ', '.join(sorted(kw)))
    messages = build_messages(rec, task, pocket_mode)
    completion, char_spans = render_completion(rec, task)

    prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt_text, add_special_tokens=False)['input_ids']
    full_ids = tok(prompt_text + completion, add_special_tokens=False)['input_ids']

    # The boundary assertion. Not a string search for a response template.
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(
            'prompt tokenization is not a prefix of prompt+completion: the completion '
            'changed %d prompt token(s) at the boundary, so a prompt-length mask would '
            'leak or clip. Template/tokenizer pair is unusable for completion-only loss.'
            % sum(1 for a, b in zip(prompt_ids, full_ids) if a != b))

    eos = tok.eos_token_id
    ids = list(full_ids) + ([eos] if eos is not None else [])
    labels = [IGNORE_INDEX] * len(prompt_ids) + ids[len(prompt_ids):]

    # Per-field token spans, located by re-tokenizing growing prefixes of the completion.
    # Linear in field count, not in tokens, and exact rather than estimated.
    field_spans: List[Tuple[str, int, int]] = []
    for name, c0, c1 in char_spans:
        pre = len(tok(prompt_text + completion[:c0], add_special_tokens=False)['input_ids'])
        post = len(tok(prompt_text + completion[:c1], add_special_tokens=False)['input_ids'])
        field_spans.append((name, pre, post))

    if max_len is not None and len(ids) > max_len:
        # NEVER truncate a target. Drop the example and let the caller log it.
        raise ValueError('example is %d tokens against max_len %d; truncating would cut the '
                         'target. Bucket or exclude it, do not clip.' % (len(ids), max_len))

    return {'input_ids': ids, 'labels': labels, 'field_spans': field_spans,
            'n_prompt_tokens': len(prompt_ids), 'task': task, 'pocket_mode': pocket_mode}


def field_losses(logits, labels, field_spans, weights=None, reduction_detached=False):
    """Mean token cross entropy WITHIN each supervised field, then a weighted mean over
    the fields actually present (equal weights initially).

    RETURNS A DIFFERENTIABLE TENSOR under ``_weighted_mean``. The earlier version called
    float() on each field mean, which silently severed the graph: the loss printed fine,
    backward() had nothing to propagate, and no curve would have shown it. Metrics are
    detached copies under ``_metrics``; the tensor is what you call .backward() on.

    Causal shift is applied here ONCE and explicitly: position i predicts token i+1, so a
    label span [t0, t1) is scored from logit positions [t0-1, t1-1).

    field_spans may be per-example -- a list of lists, one per batch row -- or a single
    list applied to row 0. Padding contributes nothing: positions are taken from the
    spans, and IGNORE_INDEX labels inside a span are excluded from that field's mean, so
    a longer example cannot dilute a shorter one.
    """
    import torch
    import torch.nn.functional as F

    if logits.dim() == 2:
        logits = logits.unsqueeze(0)
    if labels.dim() == 1:
        labels = labels.unsqueeze(0)
    B = labels.size(0)
    per_row = field_spans if (field_spans and isinstance(field_spans[0], list)) \
        else [field_spans] + [[]] * (B - 1)

    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:]
    # cross_entropy over the flattened batch; ignore_index keeps padding out of the sum.
    flat = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                           shift_labels.reshape(-1), reduction='none',
                           ignore_index=IGNORE_INDEX).view(shift_labels.shape)
    active = (shift_labels != IGNORE_INDEX)

    sums: Dict[str, object] = {}
    counts: Dict[str, int] = {}
    for b in range(B):
        for name, t0, t1 in per_row[b]:
            lo, hi = max(t0 - 1, 0), max(t1 - 1, 0)
            if hi <= lo:
                continue
            m = active[b, lo:hi]
            if not bool(m.any()):
                continue
            seg = flat[b, lo:hi][m]
            sums[name] = seg.sum() if name not in sums else sums[name] + seg.sum()
            counts[name] = counts.get(name, 0) + int(m.sum())

    if not sums:
        z = logits.sum() * 0.0          # keeps the graph alive with zero value
        return {'_weighted_mean': z, '_metrics': {}}

    means = {k: sums[k] / counts[k] for k in sums}
    w = {k: float(weights.get(k, 1.0)) for k in means} if weights else {k: 1.0 for k in means}
    tot = sum(w.values())
    wm = sum(means[k] * w[k] for k in means) / tot

    out: Dict[str, object] = dict(means)
    out['_weighted_mean'] = wm.detach() if reduction_detached else wm
    out['_metrics'] = {k: float(v.detach()) for k, v in means.items()}
    out['_metrics']['_weighted_mean'] = float(wm.detach())
    out['_token_counts'] = dict(counts)
    return out
