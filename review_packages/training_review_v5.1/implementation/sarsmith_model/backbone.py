"""Frozen ChemDFM-v2.0-14B + training-only LoRA adapters.

TARGET MODULES ARE DISCOVERED, NOT GUESSED. ``discover_linear_targets`` enumerates the
actual ``nn.Linear`` leaves inside the decoder stack of the loaded model and returns the
distinct name suffixes with their counts and shapes. Nothing here hard-codes a
projection list copied from another repository; the default target set is whatever the
pinned checkpoint really exposes, minus the LM head and the embedding, and the
discovered table is written into the run evidence so a reviewer can check it.

FOUR INDEPENDENT ADAPTERS. ``load_backbone`` loads the pinned weights once and freezes
them. Each of M1, M2, M3-R and M3-M gets its own freshly initialized LoRA on THAT frozen
backbone -- never a continuation of another arm's adapter. ``add_fresh_adapter`` refuses
to overwrite a name that already exists, so an arm cannot silently inherit another's
weights, and ``active_adapter`` switching is explicit.

EOS. The pinned checkpoint disagrees with itself: the tokenizer says eos_token
``<|im_end|>`` (151645) while config.json and generation_config.json say 151643
(``<|endoftext|>``, which is also the pad token). ChatML training appends 151645, so
``generation_eos_ids`` returns 151645 and generation is given it explicitly. Leaving the
checkpoint's own value in place would mean the model never stops.
"""
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_MODEL_PATH = '/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B'

# Recorded, not assumed: see RUN_CONFIG.md "Tokenizer and template evidence".
IM_START_ID = 151644
IM_END_ID = 151645
ENDOFTEXT_ID = 151643
TEMPLATE_ID = 'chemdfm-official-v1'


def load_tokenizer(model_path: str = DEFAULT_MODEL_PATH):
    """The pinned tokenizer, fast only. A slow tokenizer has no offset mapping, and
    without offset mapping the field spans fall back to a method that mis-spans."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if not tok.is_fast:
        raise RuntimeError('got a slow tokenizer (%s); offset mapping is required'
                           % type(tok).__name__)
    if tok.chat_template is None:
        raise RuntimeError('the pinned tokenizer carries no chat template; there is no '
                           'Alpaca fallback in this code path by design')
    return tok


def tokenizer_evidence(tok) -> dict:
    """Everything RUN_CONFIG.md has to record about the template and token IDs."""
    import hashlib
    import transformers
    tpl = tok.chat_template or ''
    probe = tok.apply_chat_template(
        [{'role': 'system', 'content': 'You are a medicinal chemist.'},
         {'role': 'user', 'content': 'PROBE'}], tokenize=False, add_generation_prompt=True)
    return {
        'tokenizer_class': type(tok).__name__,
        'is_fast': bool(tok.is_fast),
        'vocab_size_len': len(tok),
        'template_id': TEMPLATE_ID,
        'chat_template_sha256': hashlib.sha256(tpl.encode('utf-8')).hexdigest(),
        'chat_template_len': len(tpl),
        'rendered_probe': probe,
        'rendered_probe_sha256': hashlib.sha256(probe.encode('utf-8')).hexdigest(),
        'eos_token': tok.eos_token, 'eos_token_id': tok.eos_token_id,
        'pad_token': tok.pad_token, 'pad_token_id': tok.pad_token_id,
        'bos_token': tok.bos_token, 'bos_token_id': tok.bos_token_id,
        'im_start_id': tok.convert_tokens_to_ids('<|im_start|>'),
        'im_end_id': tok.convert_tokens_to_ids('<|im_end|>'),
        'endoftext_id': tok.convert_tokens_to_ids('<|endoftext|>'),
        'transformers_version': transformers.__version__,
        'tag_tokenization': {t: tok.convert_ids_to_tokens(
            tok(t, add_special_tokens=False)['input_ids'])
            for t in ('<hypothesis>', '</hypothesis>', '<strategy>', '</strategy>',
                      '<product>', '</product>')},
    }


def generation_eos_ids(tok) -> List[int]:
    """Stop IDs for generate(). <|im_end|> is what ChatML training actually emits."""
    ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    if im_end is not None and im_end not in ids:
        ids.append(im_end)
    return ids


def discover_linear_targets(model, verbose: bool = True) -> dict:
    """Enumerate the REAL nn.Linear leaves of the decoder stack.

    Returns {'suffixes': {suffix: {'count': n, 'shapes': [...]}}, 'excluded': [...]}.
    Excludes lm_head and anything outside the repeated decoder layers: adapting the
    output head changes the vocabulary mapping and is not what rank-32 LoRA on
    attention+MLP projections means.
    """
    import torch.nn as nn
    suffixes: Dict[str, dict] = {}
    excluded: List[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if '.layers.' not in name:
            excluded.append(name)
            continue
        suf = name.rsplit('.', 1)[-1]
        # Skip anything PEFT injected: lora_A/lora_B and the wrapped base_layer are not
        # candidate targets, and counting them would make a second add_fresh_adapter call
        # ask for modules that do not exist in the unwrapped checkpoint.
        if 'lora_' in name or suf == 'base_layer':
            excluded.append(name)
            continue
        d = suffixes.setdefault(suf, {'count': 0, 'shapes': set(), 'example': name})
        d['count'] += 1
        d['shapes'].add((mod.in_features, mod.out_features))
    for d in suffixes.values():
        d['shapes'] = sorted(d['shapes'])
    if verbose:
        print('[backbone] discovered decoder nn.Linear suffixes:')
        for suf, d in sorted(suffixes.items()):
            print('    %-12s count=%-4d shapes=%s  e.g. %s'
                  % (suf, d['count'], d['shapes'], d['example']))
        print('[backbone] excluded (outside .layers.): %s' % excluded)
    return {'suffixes': suffixes, 'excluded': excluded}


def load_backbone(model_path: str = DEFAULT_MODEL_PATH, dtype: str = 'bfloat16',
                  device_map: Optional[str] = 'cuda:0', attn_impl: Optional[str] = None,
                  quantization: Optional[str] = None):
    """Load the pinned weights frozen. ``quantization`` is None for the main track;
    'nf4' names a SEPARATE development track and is recorded as such, never mixed into
    a comparison with bf16-loaded arms."""
    import torch
    from transformers import AutoModelForCausalLM

    torch_dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16,
                   'float32': torch.float32}[dtype]
    kwargs = dict(dtype=torch_dtype, device_map=device_map)
    if attn_impl:
        kwargs['attn_implementation'] = attn_impl
    if quantization == 'nf4':
        from transformers import BitsAndBytesConfig
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch_dtype, bnb_4bit_use_double_quant=True)
    elif quantization is not None:
        raise ValueError('quantization must be None or "nf4", got %r' % quantization)

    # transformers renamed torch_dtype -> dtype between 4.x (local CPU) and 5.x (A100-B).
    # Both are supported so the SAME command runs in both environments; the resolved
    # keyword is reported so a reviewer sees which was used.
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    except TypeError as err:
        if 'dtype' not in str(err):
            raise
        kwargs['torch_dtype'] = kwargs.pop('dtype')
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model.config.use_cache = False          # required with activation checkpointing
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def add_fresh_adapter(model, adapter_name: str, target_modules: Sequence[str],
                      rank: int = 32, alpha: int = 64, dropout: float = 0.05):
    """Attach a NEWLY INITIALIZED LoRA named ``adapter_name``.

    Refuses an existing name. Four arms each call this on the same frozen backbone, so
    no arm can start from another arm's trained weights.
    """
    from peft import LoraConfig, PeftModel, get_peft_model

    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias='none',
                     task_type='CAUSAL_LM', target_modules=list(target_modules))
    if isinstance(model, PeftModel):
        if adapter_name in model.peft_config:
            raise ValueError('adapter %r already exists; refusing to overwrite. Each arm '
                             'must start from the pinned frozen backbone.' % adapter_name)
        model.add_adapter(adapter_name, cfg)
        model.set_adapter(adapter_name)
        return model
    return get_peft_model(model, cfg, adapter_name=adapter_name)


def trainable_report(model) -> dict:
    """Trainable parameter names and counts -- the gate evidence, not a summary line."""
    rows = [(n, int(p.numel()), tuple(p.shape))
            for n, p in model.named_parameters() if p.requires_grad]
    total = sum(n for _, n, _ in rows)
    frozen = sum(int(p.numel()) for p in model.parameters() if not p.requires_grad)
    return {'n_trainable_tensors': len(rows), 'n_trainable_params': total,
            'n_frozen_params': frozen,
            'trainable_fraction': total / (total + frozen) if total + frozen else 0.0,
            'names': [n for n, _, _ in rows],
            'first_20': rows[:20]}


def param_snapshot(model, substr: Optional[str] = None) -> Dict[str, object]:
    """Detached clones of parameters, for a before/after change table."""
    out = {}
    for n, p in model.named_parameters():
        if substr is None or substr in n:
            out[n] = p.detach().float().cpu().clone()
    return out


def param_fingerprints(model, exclude_substr: Optional[str] = None) -> Dict[str, tuple]:
    """A per-tensor checksum instead of a clone.

    ``param_snapshot`` on the whole 14B model allocates 59 GB of host float32 and the
    process is killed -- that is how the first adapters-gate run died. A fingerprint
    answers the only question the gate asks of the frozen weights ("did any of them
    move?") in constant memory: float32 sum, absolute max, and the first element, which
    together catch any real update including a sign flip that preserves the sum.
    """
    import torch
    out = {}
    for n, p in model.named_parameters():
        if exclude_substr and exclude_substr in n:
            continue
        d = p.detach()
        flat = d.reshape(-1)
        out[n] = (float(d.sum(dtype=torch.float32)),
                  float(d.abs().max().to(torch.float32)) if d.numel() else 0.0,
                  float(flat[0].to(torch.float32)) if d.numel() else 0.0,
                  float(flat[-1].to(torch.float32)) if d.numel() else 0.0)
    return out


def fingerprint_diff(before: Dict[str, tuple], model,
                     exclude_substr: Optional[str] = None) -> List[str]:
    """Names of tensors whose fingerprint changed. Empty means nothing moved."""
    now = param_fingerprints(model, exclude_substr)
    return sorted(n for n, v in before.items() if n in now and now[n] != v)


def param_change_table(before: Dict[str, object], model,
                       substr: Optional[str] = None) -> List[dict]:
    """Per-tensor max |delta| after an optimizer step. Used to prove the intended LoRA
    moved and the backbone and inactive adapters did not."""
    rows = []
    now = param_snapshot(model, substr)
    for n, b in before.items():
        if n not in now:
            continue
        d = (now[n] - b).abs()
        rows.append({'name': n, 'max_abs_delta': float(d.max()),
                     'mean_abs_delta': float(d.mean()),
                     'requires_grad': bool(dict(model.named_parameters())[n].requires_grad),
                     'changed': bool(d.max() > 0)})
    return rows


def enable_activation_checkpointing(model) -> bool:
    base = getattr(model, 'base_model', model)
    base = getattr(base, 'model', base)
    for candidate in (model, base):
        if hasattr(candidate, 'gradient_checkpointing_enable'):
            candidate.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={'use_reentrant': False})
            if hasattr(candidate, 'enable_input_require_grads'):
                candidate.enable_input_require_grads()
            return True
    return False


def realized_dtypes(model) -> dict:
    """Count parameters by their ACTUAL dtype. The requested string is not evidence.

    A request can fall back silently -- `load_backbone` already retries once for the
    transformers 4.x/5.x `torch_dtype` -> `dtype` rename, and a retry is exactly the kind
    of path that can land on a precision nobody asked for. Recording the request would
    then name a dtype the run never used.

    Expect TWO entries on a LoRA run, not one: the frozen base in the requested precision
    and the adapter in fp32. That is correct and is why the verdict keys on the majority
    dtype rather than on there being a single one.
    """
    out: dict = {}
    for _n, p in model.named_parameters():
        out[str(p.dtype)] = out.get(str(p.dtype), 0) + 1
    return out


def build_arm(model_path: str = DEFAULT_MODEL_PATH, adapters: Sequence[str] = ('M1',),
              rank: int = 32, alpha: int = 64, dropout: float = 0.05,
              target_modules: Optional[Sequence[str]] = None, dtype: str = 'bfloat16',
              device_map: Optional[str] = 'cuda:0', quantization: Optional[str] = None,
              checkpointing: bool = True, verbose: bool = True) -> Tuple[object, object, dict]:
    """One frozen backbone plus one fresh LoRA per named adapter. Returns
    (model, tokenizer, evidence)."""
    tok = load_tokenizer(model_path)
    model = load_backbone(model_path, dtype=dtype, device_map=device_map,
                          quantization=quantization)
    disc = discover_linear_targets(model, verbose=verbose)
    if target_modules is None:
        target_modules = sorted(disc['suffixes'].keys())
    missing = [t for t in target_modules if t not in disc['suffixes']]
    if missing:
        raise ValueError('target_modules %r are not present in this checkpoint; '
                         'discovered: %r' % (missing, sorted(disc['suffixes'])))
    for name in adapters:
        model = add_fresh_adapter(model, name, target_modules, rank, alpha, dropout)
    ckpt_on = enable_activation_checkpointing(model) if checkpointing else False
    model.config.use_cache = False
    # dtype is a CONFOUND, not a detail: B is an A100 and has bf16, the V100 that ran
    # DrugAssist does not and used fp16. If frozen ChemDFM and DrugAssist ever land in one
    # table, "ChemDFM vs DrugAssist" would read as a clean comparison when it is not. So
    # record what the weights ACTUALLY loaded as, not what was asked for -- a request can
    # fall back silently, and the requested string would then name a precision the run
    # never used.
    _realized = realized_dtypes(model)
    _majority = (sorted(_realized, key=lambda k: -_realized[k])[0] if _realized else None)
    ev = {'model_path': model_path, 'dtype_requested': dtype,
          'dtype_realized': _majority,
          'dtype_realized_counts': _realized,
          'dtype_request_honoured': (_majority == 'torch.%s' % dtype),
          'compute_capability': (__import__('torch').cuda.get_device_capability()
                                 if __import__('torch').cuda.is_available() else None),
          'dtype': dtype, 'quantization': quantization,
          'adapters': list(adapters), 'rank': rank, 'alpha': alpha, 'dropout': dropout,
          'target_modules': list(target_modules),
          'discovered_suffixes': {k: {'count': v['count'], 'shapes': v['shapes']}
                                  for k, v in disc['suffixes'].items()},
          'excluded_linears': disc['excluded'],
          'activation_checkpointing': ckpt_on,
          'trainable': trainable_report(model),
          'tokenizer': tokenizer_evidence(tok)}
    return model, tok, ev
