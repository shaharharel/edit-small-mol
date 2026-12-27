"""Resumable trainer state: adapter, optimizer, scheduler, scaler, RNG, step, consumed
examples, sampler cursor, data fingerprint and template ID.

A resume that restores weights but not the sampler cursor silently re-presents the
examples already seen and skips others; a resume that restores the cursor against a
different dataset samples the wrong rows entirely. So the dataset fingerprint and the
template ID are stored next to the cursor and checked on load -- ``GroupedSampler``
refuses a mismatch, and ``load_trainer_state`` surfaces that refusal rather than
swallowing it.

RNG. Python, NumPy and torch CPU/CUDA generator states are all captured. Dropout draws
and the sampler's permutations both consume randomness, so a resume that restores only
torch's CPU generator diverges at the first dropout-bearing forward pass.

LAYOUT (one directory per step)::

    <run_dir>/step_000123/
        adapter/                 peft save_pretrained (safetensors)
        trainer_state.pt         optimizer / scheduler / scaler / RNG  (torch.load)
        meta.json                step, fingerprints, consumed IDs, sampler state

``meta.json`` is plain JSON with explicit nulls so a reviewer can read the run without
unpickling anything. ``trainer_state.pt`` is the only pickled file and is loaded with
``weights_only=False`` by necessity (optimizer state); it is never read from an
untrusted source.
"""
import hashlib
import json
import os
from typing import Dict, List, Optional


def _rng_states() -> dict:
    import random as _random
    import torch
    st = {'python': _random.getstate(),
          'torch_cpu': torch.get_rng_state()}
    try:
        import numpy as _np
        st['numpy'] = _np.random.get_state()
    except Exception:
        st['numpy'] = None
    if torch.cuda.is_available():
        st['torch_cuda'] = torch.cuda.get_rng_state_all()
    else:
        st['torch_cuda'] = None
    return st


def _restore_rng(st: dict) -> List[str]:
    import random as _random
    import torch
    restored = []
    if st.get('python') is not None:
        _random.setstate(tuple(st['python']) if isinstance(st['python'], list) else st['python'])
        restored.append('python')
    if st.get('torch_cpu') is not None:
        torch.set_rng_state(st['torch_cpu'].to('cpu', torch.uint8)
                            if hasattr(st['torch_cpu'], 'to') else st['torch_cpu'])
        restored.append('torch_cpu')
    if st.get('numpy') is not None:
        try:
            import numpy as _np
            _np.random.set_state(st['numpy'])
            restored.append('numpy')
        except Exception:
            pass
    if st.get('torch_cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st['torch_cuda'])
        restored.append('torch_cuda')
    return restored


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def save_trainer_state(out_dir: str, model, optimizer, scheduler, step: int,
                       adapter_name: str, consumed_example_ids: List[str],
                       sampler_state: Optional[dict], data_fingerprint: str,
                       template_id: str, config: dict, scaler=None,
                       extra: Optional[dict] = None) -> dict:
    """Write one resumable checkpoint. Returns a manifest with SHA256 of each file."""
    import torch

    os.makedirs(out_dir, exist_ok=True)
    adapter_dir = os.path.join(out_dir, 'adapter')
    model.save_pretrained(adapter_dir, selected_adapters=[adapter_name]) \
        if 'selected_adapters' in model.save_pretrained.__code__.co_varnames \
        else model.save_pretrained(adapter_dir)

    state_path = os.path.join(out_dir, 'trainer_state.pt')
    torch.save({'optimizer': optimizer.state_dict() if optimizer is not None else None,
                'scheduler': scheduler.state_dict() if scheduler is not None else None,
                'scaler': scaler.state_dict() if scaler is not None else None,
                'rng': _rng_states()}, state_path)

    meta = {'format': 'sarsmith.trainer/1',
            'step': int(step),
            'adapter_name': adapter_name,
            'template_id': template_id,
            'data_fingerprint': data_fingerprint,
            'sampler_state': sampler_state,
            'n_consumed': len(consumed_example_ids),
            'consumed_example_ids': list(consumed_example_ids),
            'config': config,
            'extra': extra if extra is not None else None}
    meta_path = os.path.join(out_dir, 'meta.json')
    with open(meta_path, 'w') as fh:
        json.dump(meta, fh, indent=2, sort_keys=True, default=str)

    manifest = {'dir': out_dir, 'step': int(step),
                'files': {}}
    for root, _dirs, files in os.walk(out_dir):
        for f in sorted(files):
            p = os.path.join(root, f)
            manifest['files'][os.path.relpath(p, out_dir)] = {
                'sha256': sha256_file(p), 'bytes': os.path.getsize(p)}
    with open(os.path.join(out_dir, 'MANIFEST.json'), 'w') as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    return manifest


def load_adapter_weights(ckpt_dir: str, model, adapter_name: str, *,
                         expect_template_id: Optional[str] = None) -> dict:
    """Load ONLY the adapter weights. No optimizer, no scheduler, no example stream.

    WHY THIS EXISTS, AND WHY IT IS NOT A SECOND LOADING POLICY. ``op_infer`` was calling
    ``load_trainer_state`` as a pure weight loader -- optimizer, scheduler, scaler and sampler all
    None, and only ``info['step']`` used. Three things in that function are resume-only and a
    best-checkpoint snapshot carries none of them:

      * the kind guard refuses ``resumable: false``, which every best snapshot declares;
      * ``trainer_state.pt`` is opened unconditionally, and a snapshot is adapter-only;
      * ``meta['consumed_example_ids']`` is read with a hard subscript.

    So generation from any best checkpoint was impossible, and gating only the kind guard would
    have passed it into the next two failures. The weights, the directory navigation and the key
    mapping are IDENTICAL for both uses, so this is an extraction and ``load_trainer_state`` calls
    it: one loading policy, two entry points. A freshly written second loader would be the thing
    ``PeftAdapterBackend.from_arm`` exists to forbid -- the scored run and the training gates
    running different models under one name.

    ``ckpt_dir`` is the CHECKPOINT directory, not the PEFT subdirectory: meta.json is read here
    and ``adapter/<meta.adapter_name>`` is navigated to from it.
    """
    import torch
    from safetensors.torch import load_file

    with open(os.path.join(ckpt_dir, 'meta.json')) as fh:
        meta = json.load(fh)
    if meta.get('format') != 'sarsmith.trainer/1':
        raise ValueError('unrecognized trainer state format %r' % meta.get('format'))
    if expect_template_id is not None and meta['template_id'] != expect_template_id:
        raise ValueError('refusing to load: template changed (%r -> %r)'
                         % (meta['template_id'], expect_template_id))

    adapter_dir = os.path.join(ckpt_dir, 'adapter')
    sub = os.path.join(adapter_dir, meta['adapter_name'])
    src = sub if os.path.isdir(sub) else adapter_dir
    wpath = os.path.join(src, 'adapter_model.safetensors')
    sd = load_file(wpath)
    # peft writes keys as base_model.model...lora_A.weight (no adapter name);
    # the live module carries .lora_A.<adapter_name>.weight. Map by position in the name.
    live = dict(model.named_parameters())
    mapped, missed = 0, []
    for k, v in sd.items():
        cand = k
        for tag in ('lora_A', 'lora_B', 'lora_embedding_A', 'lora_embedding_B'):
            cand = cand.replace('%s.weight' % tag, '%s.%s.weight' % (tag, adapter_name))
        if not cand.startswith('base_model.'):
            cand = 'base_model.model.' + cand
        if cand in live:
            with torch.no_grad():
                live[cand].copy_(v.to(live[cand].dtype).to(live[cand].device))
            mapped += 1
        else:
            missed.append(k)
    if missed:
        raise ValueError('could not place %d adapter tensors, e.g. %r (mapped %d). '
                         'A partial adapter restore is a silently different model.'
                         % (len(missed), missed[:3], mapped))

    return {'step': meta['step'], 'meta': meta, 'n_adapter_tensors': mapped}


def load_trainer_state(ckpt_dir: str, model, adapter_name: str, optimizer=None,
                       scheduler=None, scaler=None, sampler=None,
                       expect_template_id: Optional[str] = None,
                       restore_rng: bool = True) -> dict:
    """Restore a checkpoint into a FRESHLY BUILT model/optimizer in a new process.

    Loads the adapter weights in place (the adapter must already exist with the same
    config), then optimizer/scheduler/scaler/RNG, then the sampler cursor. Raises on a
    template or dataset mismatch instead of resuming onto different data.
    """
    # A SNAPSHOT IS NOT A RESUME SOURCE, and this refuses rather than documents.
    # Best-checkpoint snapshots are adapter-only: no optimizer, no scheduler, no
    # consumed list. Resuming from one restores the weights and silently restarts the
    # optimizer moments, the LR schedule and the example stream from zero -- a run that
    # looks like a continuation and is not. The kind is read from the checkpoint's own
    # declaration; a checkpoint written before this existed has no declaration and is
    # treated as resumable, which is what it was.
    _kind_path = os.path.join(ckpt_dir, 'CHECKPOINT_KIND.json')
    if os.path.exists(_kind_path):
        with open(_kind_path) as _fh:
            _k = json.load(_fh)
        if not _k.get('resumable', True):
            raise ValueError(
                'refusing to resume from %r: it declares kind=%r, which is an '
                'inference snapshot carrying no optimizer, scheduler or consumed-example '
                'state. Resuming would restart all three from zero while reporting a '
                'continuation. Use a kind="resumable" checkpoint.'
                % (ckpt_dir, _k.get('kind')))

    w = load_adapter_weights(ckpt_dir, model, adapter_name,
                             expect_template_id=expect_template_id)
    meta, mapped = w['meta'], w['n_adapter_tensors']

    import torch

    st = torch.load(os.path.join(ckpt_dir, 'trainer_state.pt'), map_location='cpu',
                    weights_only=False)
    if optimizer is not None and st.get('optimizer') is not None:
        optimizer.load_state_dict(st['optimizer'])
    if scheduler is not None and st.get('scheduler') is not None:
        scheduler.load_state_dict(st['scheduler'])
    if scaler is not None and st.get('scaler') is not None:
        scaler.load_state_dict(st['scaler'])
    rng_restored = _restore_rng(st['rng']) if (restore_rng and st.get('rng')) else []

    sampler_restored = False
    if sampler is not None and meta.get('sampler_state'):
        sampler.load_state_dict(meta['sampler_state'], strict=True)
        sampler_restored = True

    return {'step': meta['step'], 'meta': meta, 'n_adapter_tensors': mapped,
            'rng_restored': rng_restored, 'sampler_restored': sampler_restored,
            'consumed_example_ids': meta.get('consumed_example_ids')}
