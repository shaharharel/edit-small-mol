"""Completion-only loss masks over the pinned model's own chat template.

Everything here exists because of one failure mode: a mask that looks right and is
off by a token teaches the model the prompt instead of the answer, and nothing in a
loss curve shows it. So the boundary is never computed from a template STRING match
-- it is computed by tokenizing the prompt alone and the prompt+completion, then
asserting the first is a prefix of the second. A template that does not satisfy that
is rejected loudly rather than silently mis-masked.
"""
from typing import Dict, List, Optional, Sequence, Tuple

from .tasks import IGNORE_INDEX, TASK_SPECS, INSTRUCTIONS, Record, render_completion, render_prompt_body


def build_messages(rec: Record, task: str, pocket_mode: str = 'none') -> List[dict]:
    return [{'role': 'system', 'content': 'You are a medicinal chemist.'},
            {'role': 'user', 'content': INSTRUCTIONS[task] + '\n\n' +
                                        render_prompt_body(rec, task, pocket_mode)}]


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
                   max_len: Optional[int] = None) -> Dict[str, object]:
    """Tokenize one example and mask every prompt and padding token.

    Returns input_ids, labels, and field_spans giving each supervised field's token
    range, so per-field loss is taken over VALUES and never over the tags.
    """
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


def field_losses(logits, labels, field_spans) -> Dict[str, float]:
    """Mean token cross entropy WITHIN each supervised field, then a weighted mean over
    the fields actually present (equal weights initially).

    Causal shift is applied here once, explicitly: position i predicts token i+1.
    """
    import torch
    import torch.nn.functional as F
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    flat = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)),
                           shift_labels.view(-1), reduction='none',
                           ignore_index=IGNORE_INDEX).view(shift_labels.shape)
    out = {}
    for name, t0, t1 in field_spans:
        # -1 for the shift: the token at position t is predicted from position t-1.
        seg = flat[..., max(t0 - 1, 0):max(t1 - 1, 0)]
        if seg.numel():
            out[name] = float(seg.mean())
    if out:
        out['_weighted_mean'] = sum(out.values()) / len(out)
    return out
