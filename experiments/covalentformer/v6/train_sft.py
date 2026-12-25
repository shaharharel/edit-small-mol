#!/usr/bin/env python3
"""LoRA SFT for one cell of the 2x2 pocket-dependence matrix, one seed per invocation.

    python train_sft.py --model smiley --arm pocket --seed 0 --out sft_runs/smiley_pocket_s0

                              pocket-aware prompt   pocket-blind prompt
      SmileyLlama-1.1               run 1                 run 2
      Llama-3.1-8B-Instruct         run 3                 run 4

Rows isolate what the ChEMBL SFT+DPO pretraining buys. Columns isolate whether the pocket
contributes anything at all, which is the primary question and the only one that can invalidate the
whole experiment: if the blind column matches the pocket column, the contact table carried no signal
and nothing has been demonstrated. Every hyperparameter below is shared by all four cells, which is
why they live in one `CFG` dict that is dumped verbatim into each run directory -- an ablation whose
halves were trained under hyperparameters that drifted apart proves nothing about the thing ablated.

Both checkpoints are ordinary merged full weights. SmileyLlama 1.1 is NOT an adapter, so this is
plain LoRA on a checkpoint, never PEFT-on-PEFT.

ALPACA FORMAT FOR ALL FOUR CELLS -- see sft_data.py. Not per-model chat templates: that would
confound template with checkpoint and make the row comparison unreadable.

WHY THE LOSS IS MASKED, AND WHY BY HAND
---------------------------------------
Loss is taken on the response only. The prompt is a long contact table -- measured with this
tokenizer the pocket arm's prompt runs a median of ~960 tokens against ~100 for the answer -- so an
unmasked objective would spend ~90% of its gradient teaching the model to regenerate a table it will
always be given, and the sentence we actually want would be a rounding error.

trl 1.14.2 IS installed, so the hand-written mask is a choice, not a workaround. It tokenises the
prompt, tokenises the completion with `add_special_tokens=False`, concatenates, appends the pinned
EOS, and masks the prompt span to -100. Because the full sequence is BUILT from the prompt ids
rather than re-tokenised from concatenated text, the prompt is a prefix by construction -- there is
no tokeniser-boundary drift to assert around, which is the failure mode a response-template string
match is exposed to. `n_label_tokens` is logged per run so the mask is checkable from outside.

THREE CHECKPOINT DIFFERENCES THAT ARE PINNED HERE, NOT INHERITED
----------------------------------------------------------------
The two checkpoints share a vocabulary exactly (vocab_size 128256, identical vocab dicts, identical
ids for the same SMILES), so one data pipeline and one tokenizer setup is safe. But three config
fields differ, and leaving any of them to its default would make the rows incomparable:

1. `pad_token` is None on base Llama and `<|finetune_right_pad_id|>` (128004) on SmileyLlama. It is
   pinned to 128004 in BOTH arms -- the id exists in both vocabularies. Letting it fall back to
   eos-as-pad would mask padding as end-of-sequence and corrupt the loss in a way that is very hard
   to see from the curves.
2. `eos_token_id` is the list [128001, 128008, 128009] on base and the scalar 128009 on SmileyLlama.
   Pinned to 128009 in both, so training appends the same terminator and generation stops the same
   way; otherwise the generation metrics would be comparing stopping behaviour, not models.
3. `rope_scaling` factor is 8.0 on base and 1.0 (identity) on SmileyLlama, so SmileyLlama's usable
   context is 8192 whatever its config advertises. Nothing here approaches that -- the longest
   sequence in either arm is ~2.1k tokens -- but it means the two checkpoints are not drop-in
   identical, and the row comparison is honestly "chemistry-tuned checkpoint as published" vs
   "plain instruct", not a perfectly controlled single-variable contrast. It belongs in the caveats.

EARLY STOPPING ON VAL, AND WHAT THE RESULTING NUMBER IS
-------------------------------------------------------
Up to 10 epochs, early stop on val loss with patience 2, best checkpoint kept. On 731 training
examples expect it to stop at 1-3 epochs; the stopping epoch is reported per arm.

Because the stopping epoch and the checkpoint are both selected on val, every val number from this
run is a MODEL-SELECTION SCORE, NOT A HELD-OUT TEST SCORE, and is optimistically biased by an
unknown amount. This probe is deliberately two-way (train/val only); the clean train/val/test
discipline begins with the 7k run. Selecting a stopping epoch on the very metric one then reports
would bias all four cells by amounts that need not be equal, which is why test is not used here.

PREEMPTION
----------
The VM is preemptible. `save_strategy="epoch"` plus `--resume auto` restarts from the last completed
epoch rather than from scratch, and `run_state.json` records the epochs that finished, so a resumed
run reports where it stopped instead of quietly appearing to have run straight through.
"""
import argparse
import json
import re
import os
import sys
import time

import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sft_data import load_rows_jsonl  # noqa: E402

# Local snapshots. Both were fetched by the gpu-setup agent; nothing here downloads anything.
# The base arm uses the UNGATED MIRROR NousResearch/Meta-Llama-3.1-8B-Instruct, because
# meta-llama/Llama-3.1-8B-Instruct is gated and the box has no HF token. Shard sizes are
# byte-identical to the official repo. The SmileyLlama repo shipped no safetensors index; gpu-setup
# synthesized one into that snapshot, so a missing-index error there means the snapshot was
# replaced, NOT that anything needs re-downloading.
HUB = os.path.expanduser('~/.cache/huggingface/hub')
MODELS = {
    'smiley': os.path.join(HUB, 'models--THGLab--Llama-3.1-8B-SmileyLlama-1.1',
                           'snapshots', '6179dd73b34f055e76ba09d6748baf6a80dcec55'),
    'base': os.path.join(HUB, 'models--NousResearch--Meta-Llama-3.1-8B-Instruct',
                         'snapshots', 'd10aef7999a2b5ba950ab3974312feeedbfe0b77'),
    # The arm every section-3 ChemDFM row was trained from. It was passed in ad hoc for those runs
    # and so was never written down here, which meant the sarlitA arm could not be trained with one
    # command on a fresh machine. Pinned to the snapshot, like the other two.
    'chemdfm': os.path.join(HUB, 'models--OpenDFM--ChemDFM-v2.0-14B',
                            'snapshots', 'b3b1d2143bb3e307e6b6dae794f6e9b0a83a45ef'),
    # DESRO, the only strong competitor in this family whose weights are both released and
    # commercially usable (DrugR's are not actually released; GeLLM3O is CC BY-NC). It is NOT in
    # the HF hub cache -- it arrived as an archive and lives wherever it was extracted -- so the
    # path is an env var with the box-A default rather than a pinned snapshot hash. Keeping the
    # default here instead of requiring the variable means a run on a differently laid-out machine
    # fails on a missing directory, which is loud, rather than silently picking another model.
    #
    # Config read from the extracted checkpoint: LlamaForCausalLM, 32 layers, hidden 4096,
    # vocab_size 130304, max_position_embeddings 8192 -- an 8B Llama. Its special ids are NOT the
    # Llama-3.1 ones; see the SPECIAL_IDS entry, which was resolved from its tokenizer.
    # `check_special_ids` re-verifies at load and stops the run on a mismatch.
    #
    # The honest caveat for the paper: DESRO is 8B and ChemDFM-v2.0 is 14B, so "our adapter on
    # DESRO vs our adapter on ChemDFM" is confounded with base size. The clean comparison is each
    # base against ITSELF with and without our adapter.
    'desro': os.environ.get('DESRO_PATH', '/mnt/aigpu/desro_extract/checkpoint'),
}

# Llama-3 defaults. These are correct for smiley and base and WRONG for ChemDFM, which is built on
# Qwen: its vocabulary is 151643 tokens and id 128009 is not <|eot_id|> there but the ordinary token
# 'ナル'. Because an ordinary token is not special, `skip_special_tokens=True` cannot strip it, so
# every ChemDFM generation ended `SMILES: <smiles>ナル`, the SMILES failed to parse, and the eval
# reported format_compliance 0.000 for a model that was in fact emitting a well-formed SMILES line
# on all 262 rows. Re-scoring with the token removed gave validity 0.966. Resolve per model instead
# of pinning one vocabulary's ids and asserting they hold for every arm.
SPECIAL_IDS = {
    'smiley':  (128004, 128009),    # <|finetune_right_pad_id|>, <|eot_id|>
    'base':    (128004, 128009),
    'chemdfm': (151643, 151645),    # <|endoftext|>, <|im_end|>
    # DESRO. Verified against its own tokenizer rather than assumed from the Llama family, and the
    # assumption would have been wrong twice over:
    #   * its EOS is <|end_of_text|> = 128001, NOT <|eot_id|> = 128009. Its generation_config
    #     agrees (eos_token_id 128001). Pinning 128009 would have trained and generated to
    #     completion while the model never learned to stop where we score it -- the same silent
    #     class of failure as the ChemDFM 'ナル' corruption described above.
    #   * it defines NO pad token, and <|finetune_right_pad_id|> does not exist in its vocabulary
    #     (its specials are Llama-3.0-style). `convert_ids_to_tokens(128004)` there returns
    #     <|reserved_special_token_2|>, a real token the model never emits, which is what a pad
    #     must be. EOS must NOT be reused as pad here: pads are masked out of the labels, so
    #     pad == eos would mask the genuine end-of-sequence and the model would not learn to stop.
    # Note also that the checkpoint's config declares vocab_size 130304 while the tokenizer holds
    # 128256 -- the embedding matrix is padded past the vocabulary. Harmless as long as nothing
    # emits an id at or above 128256, which nothing can, since the tokenizer cannot produce one.
    'desro':   (128004, 128001),    # <|reserved_special_token_2|>, <|end_of_text|>
}

PAD_ID, EOS_ID = SPECIAL_IDS['smiley']


def set_special_ids(model_name):
    """Point PAD_ID/EOS_ID at the vocabulary of the model actually being run."""
    global PAD_ID, EOS_ID
    PAD_ID, EOS_ID = SPECIAL_IDS[model_name]
    return PAD_ID, EOS_ID


def check_special_ids(tok, model_name):
    """Fail loudly if the pinned ids are not the tokenizer's own specials.

    The bug this guards against was silent: training and generation both ran to completion and
    only the scored output was wrong. A mismatch must therefore stop the run, not warn.
    """
    want_pad, want_eos = SPECIAL_IDS[model_name]
    for what, pinned, actual in (('eos', want_eos, tok.eos_token_id),
                                 ('pad', want_pad, tok.pad_token_id)):
        if actual is not None and pinned != actual:
            raise ValueError(
                '%s id %d pinned for %r but its tokenizer reports %d (%r). Pinning one '
                'vocabulary\'s ids across models is what produced the ChemDFM "ナル" corruption.'
                % (what, pinned, model_name, actual, tok.convert_ids_to_tokens(actual)))

CFG = dict(
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                    'gate_proj', 'up_proj', 'down_proj'],
    lr=1e-4,
    lr_scheduler='cosine',
    warmup_ratio=0.03,
    max_epochs=10,
    early_stopping_patience=2,
    per_device_batch=1,
    grad_accum=8,
    # Re-measured on the 1,714-usable g1 set rather than inherited: pocket full-sequence p95/p99/max
    # = 1500/1652/2128, blind max 503. 2304 clears the longest sequence with ~8% margin and stays
    # far under SmileyLlama's effective 8192 (its rope_scaling factor is 1.0, the identity).
    # This is a REFUSAL THRESHOLD, not a padding target -- the collator pads to each batch's own
    # longest sequence -- so a tighter value costs nothing and AlpacaSFT raises rather than
    # truncating, because truncating cuts into the contact table and would delete pocket evidence
    # from exactly the arm the ablation is meant to favour.
    max_length=2304,
    bf16=True,
    gradient_checkpointing=True,
)


SMILES_MARK = '\nSMILES:'


class AlpacaSFT(Dataset):
    """Alpaca rows -> (input_ids, labels) with the prompt span masked to -100.

    ALSO carries, per token, WHICH SEGMENT it belongs to (1 = the design rationale, 2 = the
    molecule, 0 = masked prompt) and, per row, the number of training rows that share its
    rationale. Both are inert unless a weighting flag is set, and neither changes the ids.

    WHY THE SEGMENT HAS TO BE KNOWN AT ALL. The completion is two different kinds of target
    welded together and they are learned at completely different rates -- one rationale in the
    literature corpus is attached to a mean of 7.73 rows (the author's analogue series under one
    stated reason), so by epoch 0.25 the model has seen each unique rationale 1.93 times while
    having seen each molecule once. A single scalar loss cannot show that, and a single gradient
    weight cannot fix it.
    """

    def __init__(self, rows, tok, max_length, multiplicity=None, is_val=False):

        self.is_val = is_val
        self.ex = []
        self.n_label_tokens = 0
        for r in rows:
            p_ids = list(tok(r['prompt'], add_special_tokens=True)['input_ids'])
            c_ids = list(tok(r['completion'], add_special_tokens=False)['input_ids']) + [EOS_ID]
            ids = p_ids + c_ids
            if len(ids) > max_length:
                # Loud, not silent: truncating cuts into the contact table and would delete pocket
                # evidence from exactly the arm this ablation is meant to favour.
                raise ValueError(
                    'pair %s is %d tokens, over max_length=%d. Raise max_length; do not truncate.'
                    % (r['pair'], len(ids), max_length))
            self.n_label_tokens += len(c_ids)
            # The boundary is taken by tokenising the rationale PREFIX, not by searching the token
            # stream for the marker: the marker's tokenisation depends on the character before it,
            # so a token-level search lands a token or two out on some rows.
            comp = r['completion']
            cut = comp.find(SMILES_MARK)
            n_reason = (len(tok(comp[:cut], add_special_tokens=False)['input_ids'])
                        if cut >= 0 else len(c_ids))
            # A row carrying `bridge_char_start` has a computed structural sentence between the
            # author's rationale and the SMILES line. It becomes segment 3, weighted 1.0, because
            # it is unique per row and must not be scaled by the rationale's multiplicity.
            bs = r.get('bridge_char_start')
            if bs and cut >= 0 and 0 < bs < cut:
                n_intent = len(tok(comp[:bs], add_special_tokens=False)['input_ids'])
                n_intent = min(n_intent, n_reason)
                seg = ([0] * len(p_ids) + [1] * n_intent + [3] * (n_reason - n_intent)
                       + [2] * (len(c_ids) - n_reason))
            else:
                seg = ([0] * len(p_ids) + [1] * n_reason + [2] * (len(c_ids) - n_reason))
            # --- SITE auxiliary ---------------------------------------------------------------
            # Segment 4 = the `SITE: <motif>\n` prefix. Segment 5 = the tokens inside the
            # rationale that spell that motif. Both are carved by TOKENISING PREFIXES, never by
            # searching the token stream: a motif's tokenisation depends on the preceding
            # character, so a token-level search lands a token or two out on some rows.
            site_txt = (r.get('site_aux') or '').strip()
            if comp.startswith('SITE:'):
                nl = comp.find('\n')
                if nl > 0:
                    n_site = len(tok(comp[:nl + 1], add_special_tokens=False)['input_ids'])
                    for j in range(len(p_ids), min(len(p_ids) + n_site, len(seg))):
                        seg[j] = 4
                    if site_txt:
                        body = comp[nl + 1:]
                        base = len(p_ids) + n_site
                        for mot in [w.strip() for w in site_txt.split(',') if w.strip()]:
                            for m in re.finditer(r'\b' + re.escape(mot) + r's?\b', body, re.I):
                                a0 = len(tok(body[:m.start()], add_special_tokens=False)['input_ids'])
                                a1 = len(tok(body[:m.end()], add_special_tokens=False)['input_ids'])
                                for j in range(base + a0, min(base + a1, len(seg))):
                                    if seg[j] == 1:
                                        seg[j] = 5
            k = (multiplicity or {}).get(r.get('sentence'), 1)
            # A per-row rationale weight, used by --reason-weight row. `is_val` forces it to 1.0:
            # masking the measurement instead of the supervision would make this arm's eval_loss
            # a different functional from every other arm's.
            rw = 1.0 if self.is_val else float(r.get('reason_w', 1.0))
            self.ex.append({'input_ids': ids,
                            'labels': [-100] * len(p_ids) + c_ids,
                            'seg': seg, 'k': k, 'rw': rw, 'pair': r['pair'],
                            'gid': r.get('mref_gid', r['pair']),
                            'is_recorded': bool(r.get('mref_is_recorded', True))})

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        e = self.ex[i]
        return {'input_ids': e['input_ids'], 'labels': e['labels'],
                'seg': e['seg'], 'k': e['k'], 'rw': e.get('rw', 1.0),
                'gid': e.get('gid'), 'is_recorded': e.get('is_recorded', True)}


class GroupedSFT(Dataset):
    """One item = one multi-reference group, so min-over-references sees all of them at once."""

    def __init__(self, base, max_refs=4):
        self.base = base
        self.groups = []
        by = {}
        for i, e in enumerate(base.ex):
            by.setdefault(e.get('gid'), []).append(i)
        for gid, idxs in by.items():
            # keep the recorded reference first, then alternatives, then cap
            idxs = sorted(idxs, key=lambda i: 0 if base.ex[i].get('is_recorded') else 1)
            self.groups.append(idxs[:max_refs])
        self.n_label_tokens = base.n_label_tokens

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        return [self.base[j] for j in self.groups[i]]


def collate(batch, pad_id=None):
    # Read PAD_ID at call time. A default argument would bind the Llama value at import, before
    # set_special_ids() has had a chance to switch vocabularies.
    pad_id = PAD_ID if pad_id is None else pad_id
    # GroupedSFT yields a LIST per item; flatten so a group's references share one forward pass
    flat = []
    for b in batch:
        flat.extend(b) if isinstance(b, list) else flat.append(b)
    batch = flat
    n = max(len(b['input_ids']) for b in batch)
    ids, lab, att, seg, kk, rww = [], [], [], [], [], []
    for b in batch:
        k = n - len(b['input_ids'])
        ids.append(b['input_ids'] + [pad_id] * k)
        lab.append(b['labels'] + [-100] * k)
        seg.append(b.get('seg', [0] * len(b['input_ids'])) + [0] * k)
        rww.append(float(b.get('rw', 1.0)))
        kk.append(float(b.get('k', 1)))
        att.append([1] * len(b['input_ids']) + [0] * k)
    # group ids are mapped to contiguous ints so compute_loss can scatter-reduce over them
    gids = [b.get('gid') for b in batch]
    uniq = {g: i for i, g in enumerate(dict.fromkeys(gids))}
    return {'input_ids': torch.tensor(ids), 'labels': torch.tensor(lab),
            'attention_mask': torch.tensor(att), 'seg': torch.tensor(seg),
            'rw': torch.tensor(rww),
            'k': torch.tensor(kk),
            'gid': torch.tensor([uniq[g] for g in gids]),
            'is_recorded': torch.tensor([1.0 if b.get('is_recorded', True) else 0.0
                                         for b in batch])}


def build_tokenizer(model_path, model_name=None):
    """One tokenizer setup for all four arms, with pad and eos pinned rather than inherited.

    `model_name` is optional only so existing callers keep working; pass it, because it is what
    lets the pinned ids be checked against the vocabulary they are being applied to.
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    if model_name is not None:
        # Before the pins overwrite them -- afterwards the check compares the pins with themselves.
        check_special_ids(tok, model_name)
    tok.pad_token = tok.convert_ids_to_tokens(PAD_ID)
    tok.pad_token_id = PAD_ID
    tok.eos_token = tok.convert_ids_to_tokens(EOS_ID)
    tok.eos_token_id = EOS_ID
    assert tok.pad_token_id != tok.eos_token_id, 'pad must not alias eos'
    return tok


def load_model(model_path, bf16=True, device_map=None):
    from transformers import AutoModelForCausalLM
    kw = dict(attn_implementation='sdpa')
    if device_map:
        kw['device_map'] = device_map
    dt = torch.bfloat16 if bf16 else None
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dt, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dt, **kw)
    # Pin padding/termination identically across checkpoints.
    model.config.pad_token_id = PAD_ID
    model.config.eos_token_id = EOS_ID
    if getattr(model, 'generation_config', None) is not None:
        model.generation_config.pad_token_id = PAD_ID
        model.generation_config.eos_token_id = EOS_ID
    return model


def usable_checkpoints(out_dir):
    """Return (usable, discarded) checkpoint dirs, quarantining any that are corrupt.

    A preemption can kill the process midway through writing a checkpoint. That is not a
    hypothetical: the 2026-10-12 preemption landed inside the write of `checkpoint-92`, leaving a
    truncated `adapter_model.safetensors`, and because `--resume auto` trusted any directory whose
    name began with `checkpoint-`, the resume died with

        SafetensorError: Error while deserializing header: incomplete metadata

    94 seconds in -- and would have died identically on every future attempt, so the cell could
    never make progress again. A half-written checkpoint is worse than no checkpoint: it silently
    converts a recoverable interruption into a permanently stuck run.

    Every shard header is therefore opened before the checkpoint is trusted. Reading the header is
    cheap (no tensor data is materialised) and it is exactly the step that failed. A bad checkpoint
    is renamed to `<name>.corrupt` rather than deleted, so the evidence survives for inspection,
    and is reported in train_config.json instead of vanishing.
    """
    if not os.path.isdir(out_dir):
        return [], []
    good, bad = [], []
    for d in sorted(os.listdir(out_dir)):
        if not d.startswith('checkpoint-'):
            continue
        path = os.path.join(out_dir, d)
        shards = [f for f in os.listdir(path) if f.endswith('.safetensors')]
        # trainer_state.json is as load-bearing as the weights: Trainer reads global_step from
        # it, so a checkpoint without one cannot be resumed from at all. A full disk produces
        # exactly that shape -- B filled to 340G/340G at step 1995 and the write died AFTER the
        # adapter and BEFORE trainer_state.json, leaving a directory whose safetensors header
        # opens cleanly and which would therefore have been trusted, then failed on resume.
        if not shards or not os.path.isfile(os.path.join(path, 'trainer_state.json')):
            bad.append(d)
        else:
            try:
                from safetensors import safe_open
                for f in shards:
                    with safe_open(os.path.join(path, f), framework='pt') as fh:
                        fh.keys()
                good.append(d)
            except Exception as e:
                print('[checkpoint] discarding %s as unreadable: %s' % (d, e))
                bad.append(d)
    for d in bad:
        os.rename(os.path.join(out_dir, d), os.path.join(out_dir, d + '.corrupt'))
    return good, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=sorted(MODELS), required=True)
    ap.add_argument('--arm', choices=['pocket', 'blind'], required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data-dir', default='sft_out')
    ap.add_argument('--out', required=True)
    ap.add_argument('--resume', default='auto', choices=['auto', 'no'])
    ap.add_argument('--init-adapter', dest='init_adapter', default='',
                    help='continue training an EXISTING LoRA adapter instead of creating a fresh '
                         'one. This is what M4 is: M3, then fine-tuned on M2 data -- two training '
                         'runs in sequence on one adapter, which is a different model from either '
                         'corpus trained alone and cannot be had by concatenating the corpora. '
                         'The adapter brings its own rank, alpha and target modules, so --lora-r '
                         'does not apply and the loaded values are printed instead.')
    ap.add_argument('--epochs', type=int, default=None,
                    help='override CFG max_epochs. With --select keep_all this bounds the run '
                         'directly, since nothing stops it early: at 8,348 rows an epoch is ~2h, '
                         'so 10 epochs is a 21-hour run to produce ten checkpoints of which the '
                         'last few are deep into memorisation (train_loss hit 0.278 by epoch 10 '
                         'on the 656-row arm).')
    ap.add_argument('--select', default='val_loss',
                    choices=['val_loss', 'keep_all', 'smiles_loss'],
                    help='val_loss = early-stop on eval_loss and keep the best checkpoint (the '
                         'default every published arm was trained with). keep_all = run all '
                         'epochs, keep every epoch checkpoint, select nothing. Use keep_all on '
                         'low-data arms: on sarlitA, eval_loss was LOWEST at epoch 1 (1.909) and '
                         'that checkpoint produced one collapsed template with 45%% of its claims '
                         'correct, while epoch 3 had a worse eval_loss (2.128) and 77%% correct. '
                         'Early stopping with patience 2 therefore selected the worst checkpoint '
                         'the run produced, and the number it selected on never showed it.')
    # The 2304 ceiling in CFG was MEASURED on the Llama vocabulary that smiley and base share.
    # ChemDFM-v2.0-14B is a different tokenizer, so the same prompts come out longer -- the g2
    # benchmark's longest val pair is 2412 ChemDFM tokens against 2304 Llama ones. That is a
    # property of the tokeniser, not a hyperparameter being drifted, and the alternative the code
    # already refuses is truncating the contact table. Overridden per model, never silently.
    ap.add_argument('--max-length', dest='max_length', type=int, default=None,
                    help='override CFG max_length (required for a non-Llama vocabulary)')
    ap.add_argument('--patience', type=int, default=None,
                    help='early-stopping patience in EVALUATIONS, not epochs. With the default '
                         'per-epoch cadence the two are the same thing; with --eval-every 0.25 a '
                         'patience of 4 means one epoch of no improvement. Counted in evaluations '
                         'because that is what EarlyStoppingCallback counts, and reading it as '
                         'epochs is how a run gets stopped four times sooner than intended.')
    ap.add_argument('--val-limit', dest='val_limit', type=int, default=0,
                    help='evaluate on at most this many val rows (0 = all). MODEL SELECTION '
                         'ONLY: it makes a frequent eval affordable so a run on a machine that '
                         'is being preempted every ~30 minutes can checkpoint often enough to '
                         'make progress at all. A subsampled val loss is NOT comparable with '
                         'another arm scored on the full split, and run_state records the '
                         'number used so that cannot be forgotten.')
    ap.add_argument('--eval-every', dest='eval_every', type=float, default=1.0,
                    help='evaluate and checkpoint every N epochs; 0.25 gives four readings per '
                         'epoch. Below 1.0 the trainer switches to step-based strategies, with '
                         'save_steps == eval_steps because load_best_model_at_end requires the '
                         'save points to be a superset of the eval points.')
    # ---- the literature-corpus arms. Each one answers a measured defect; defaults are OFF so
    # every earlier run reproduces from this same script.
    ap.add_argument('--mref', action='store_true',
                    help='multi-reference loss: score each row against the BEST of its input\'s '
                         'valid rationales instead of the one it recorded. Requires a corpus '
                         'built with mref_gid / mref_is_recorded fields.')
    ap.add_argument('--mref-max-refs', dest='mref_max_refs', type=int, default=4,
                    help='cap references per group (default 4). A v6 group can hold 18, and 18 '
                         'sequences of 2816 tokens in one forward OOMs a 40GB A100 on a 14B '
                         'model. The recorded reference is always kept first.')
    ap.add_argument('--mref-tau', dest='mref_tau', type=float, default=0.0,
                    help='0 = hard min over references (default). >0 = soft-min at this '
                         'temperature, which keeps gradient on every reference and is less prone '
                         'to collapsing onto one easy one.')
    ap.add_argument('--site-weight', dest='site_weight', type=float, default=1.0,
                    help='loss weight on the SITE: prefix tokens (segment 4). >1 optimises the '
                         'predicted site of change harder than the rest of the completion.')
    ap.add_argument('--site-echo-weight', dest='site_echo_weight', type=float, default=1.0,
                    help='loss weight on the rationale tokens that SPELL the predicted site '
                         '(segment 5). >1 penalises a rationale that ignores its own site.')
    ap.add_argument('--reason-weight', dest='reason_weight', choices=['none', 'inv_k', 'row'],
                    default='none',
                    help='inv_k scales a row\'s RATIONALE tokens by 1/k, k = how many training '
                         'rows share that rationale. The literature corpus has k = 7.73 on average '
                         '(6,674 rows, 2,391 distinct rationales, max 60) because one design '
                         'episode is attached to every pair in the author\'s series, so by epoch '
                         '0.25 the model has seen each unique rationale 1.93 times and each '
                         'molecule once. This equalises the text gradient WITHOUT discarding the '
                         'molecules, which is what dropping the duplicate rows does.')
    ap.add_argument('--smiles-weight', dest='smiles_weight', type=float, default=1.0,
                    help='scale the MOLECULE tokens. The normaliser is the weight sum, so this '
                         'changes the gradient\'s balance and not the step size.')
    ap.add_argument('--eval-every-steps', dest='eval_every_steps', type=int, default=0,
                    help='evaluate every N OPTIMIZER steps, overriding --eval-every. The '
                         'literature runs report their best checkpoint at the FIRST evaluation '
                         '(step 201 of a 242-step warmup), so the minimum they name is censored: '
                         'it is somewhere in (0, 201] and a 201-step grid cannot tell 60 from 200.')
    ap.add_argument('--lr', type=float, default=None, help='override CFG lr (default 1e-4)')
    ap.add_argument('--grad-accum', dest='grad_accum', type=int, default=None,
                    help='override CFG grad_accum (default 8, i.e. an effective batch of 8). '
                         'Every literature arm so far stops between 0.70 and 1.02 epochs, and an '
                         'effective batch of 8 at lr 1e-4 is an aggressive setting for a target '
                         'whose prose is largely unpredictable: the model fits the style, starts '
                         'memorising, and val loss turns. A larger batch gives a smoother gradient '
                         'and fewer, better-estimated steps per epoch.')
    ap.add_argument('--lora-r', dest='lora_r', type=int, default=None,
                    help='override LoRA rank; lora_alpha follows at 2r so the alpha/r ratio, '
                         'which is the effective scale, is held fixed')
    ap.add_argument('--save-total-limit', dest='save_total_limit', type=int, default=0,
                    help='keep at most N checkpoints, and save the MODEL ONLY -- no optimizer '
                         'state. A sub-epoch eval grid makes this mandatory rather than thrifty: '
                         'at 25-step evals a LoRA checkpoint with its Adam state is 800 MB, so one '
                         '805-step arm writes 25 GB and six arms write 150 GB. Model-only is '
                         '~140 MB. The cost is that --resume auto restarts an interrupted arm from '
                         'scratch instead of mid-epoch, which for an 805-step arm is cheaper than '
                         'the disk. The eval CURVE is unaffected: log_history accumulates in '
                         'whichever checkpoint survives.')
    ap.add_argument('--lr-scheduler', dest='lr_scheduler', default=None,
                    choices=['cosine', 'constant', 'constant_with_warmup', 'linear'],
                    help='override the cosine schedule pinned in CFG. Cosine drove the LR to '
                         '1.16e-07 by step 840 of 857, so the last third of a run barely '
                         'trains and duration cannot be separated from decay. '
                         'constant_with_warmup holds the rate flat.')
    ap.add_argument('--warmup-steps', dest='warmup_steps', type=int, default=0,
                    help='absolute warmup, overriding warmup_ratio. The ratio is taken against the '
                         'CONFIGURED schedule, so a run configured for 10 epochs and stopped at 2 '
                         'spends its whole useful life inside warmup -- which is exactly what '
                         'chemdfm_lit9k did.')
    a = ap.parse_args()

    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

    class SegmentTrainer(Trainer):
        """Per-token segment weights, and an eval loss reported per segment.

        THE WEIGHT. A row's rationale tokens are scaled by `reason_w` and its molecule tokens by
        `smiles_w`. With `--reason-weight inv_k` the rationale scale is 1/k, k being the number of
        training rows sharing that rationale: the SUMMED text gradient over a group of 7 rows then
        equals one unique rationale, while all 7 molecules still contribute in full. That is the
        difference from deleting the duplicate rows, which throws the molecules away with them.

        THE NORMALISER IS THE WEIGHT SUM, not the token count, so changing a weight changes which
        tokens the gradient listens to and NOT the size of the step. Dividing by the token count
        instead would make `--smiles-weight 0.3` a stealth learning-rate cut and the arm would not
        be interpretable.

        THE EVAL SPLIT is reported as `eval_reason_loss` and `eval_smiles_loss`, unweighted, so the
        two segments can be read against each other across checkpoints. The scalar `eval_loss` that
        early stopping selects on is left exactly as it was.
        """

        seg_cfg = {'reason_w': 1.0, 'smiles_w': 1.0, 'inv_k': False, 'row': False}

        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            # reason nll/n, smiles nll/n, bridge nll/n
            self._seg = [0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0]
            # multi-reference diagnostics: best-worst spread, and recorded-only nll
            self._mref = [0.0, 0, 0.0, 0]

        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            seg = inputs.pop('seg')
            kvec = inputs.pop('k')
            rwvec = inputs.pop('rw')
            gid = inputs.pop('gid', None)
            isrec = inputs.pop('is_recorded', None)
            labels = inputs.pop('labels')

            # --- MARGINAL LIKELIHOOD (tau > 0): use every reference, weighted ---------
            # Scores the group without gradients to get softmax weights, then does one
            # weighted forward/backward per reference. Exact gradient of -log sum_j P(y_j|x).
            if (bool(self.seg_cfg.get('mref', False))
                    and gid is not None
                    and float(self.seg_cfg.get('mref_tau', 0.0) or 0.0) > 0.0
                    and model.training
                    and int(gid.max().item()) + 1 < gid.numel()):
                tau = float(self.seg_cfg['mref_tau'])
                nrow = labels.shape[0]
                with torch.no_grad():
                    per = []
                    for i in range(nrow):
                        one = {k: (v[i:i + 1] if torch.is_tensor(v)
                                   and v.shape[0] == nrow else v)
                               for k, v in inputs.items()}
                        lg = model(**one).logits[:, :-1]
                        t1 = labels[i:i + 1, 1:]
                        m1 = t1.ne(-100)
                        ce = torch.nn.functional.cross_entropy(
                            lg.reshape(-1, lg.shape[-1]).float(),
                            t1.reshape(-1).clamp(min=0),
                            reduction='none').view(t1.shape)
                        per.append(((ce * m1).sum() / m1.sum().clamp(min=1)).item())
                        del lg, ce
                    pt = torch.tensor(per, device=labels.device)
                    # weights are softmax(-loss/tau) WITHIN each group, and sum to 1 per group
                    w = torch.zeros_like(pt)
                    for g in range(int(gid.max().item()) + 1):
                        idx = (gid == g).nonzero(as_tuple=True)[0]
                        if idx.numel():
                            w[idx] = torch.softmax(-pt[idx] / tau, dim=0)
                    ngroup = int(gid.max().item()) + 1
                total = torch.zeros((), device=labels.device)
                for i in range(nrow):
                    if float(w[i]) < 1e-4:
                        continue            # negligible weight, skip the forward entirely
                    one = {k: (v[i:i + 1] if torch.is_tensor(v)
                               and v.shape[0] == nrow else v)
                           for k, v in inputs.items()}
                    lg = model(**one).logits[:, :-1]
                    t1 = labels[i:i + 1, 1:]
                    m1 = t1.ne(-100)
                    ce = torch.nn.functional.cross_entropy(
                        lg.reshape(-1, lg.shape[-1]).float(),
                        t1.reshape(-1).clamp(min=0),
                        reduction='none').view(t1.shape)
                    li = (ce * m1).sum() / m1.sum().clamp(min=1)
                    # mean over GROUPS, so the scale matches a one-row-per-group step
                    total = total + (w[i].detach() * li) / max(1, ngroup)
                with torch.no_grad():
                    wmax, wperp = [], []
                    for g in range(ngroup):
                        idx = (gid == g).nonzero(as_tuple=True)[0]
                        if idx.numel() < 2:
                            continue
                        wi = w[idx].clamp(min=1e-12)
                        wmax.append(float(wi.max()))
                        ent = float(-(wi * wi.log()).sum())
                        wperp.append(float(torch.exp(torch.tensor(ent))))
                self.log({'mref_marginal_groups': float(ngroup),
                          'mref_w_max': (sum(wmax) / len(wmax)) if wmax else 1.0,
                          'mref_w_perp': (sum(wperp) / len(wperp)) if wperp else 1.0,
                          'mref_multi_groups': float(len(wmax))})
                return (total, None) if return_outputs else total

            # --- two-pass hard min -------------------------------------------------------
            # For a hard min the gradient flows only through the argmin reference, so score the
            # group without gradients first and then recompute just the winner. Exact, and it
            # keeps peak memory at roughly one training sequence instead of k.
            if (bool(self.seg_cfg.get('mref', False))
                    and gid is not None
                    and float(self.seg_cfg.get('mref_tau', 0.0) or 0.0) == 0.0
                    and model.training
                    and int(gid.max().item()) + 1 < gid.numel()):
                with torch.no_grad():
                    # one row per forward: scoring the whole group at once and taking
                    # log_softmax over k x L x vocab in float32 was itself the OOM.
                    pr = []
                    for i in range(labels.shape[0]):
                        one = {k: (v[i:i + 1] if torch.is_tensor(v)
                                   and v.shape[0] == labels.shape[0] else v)
                               for k, v in inputs.items()}
                        lg = model(**one).logits[:, :-1]
                        t1 = labels[i:i + 1, 1:]
                        m1 = t1.ne(-100)
                        ce = torch.nn.functional.cross_entropy(
                            lg.reshape(-1, lg.shape[-1]).float(),
                            t1.reshape(-1).clamp(min=0),
                            reduction='none').view(t1.shape)
                        pr.append(((ce * m1).sum() / m1.sum().clamp(min=1)).item())
                        del lg, ce
                    per0 = torch.tensor(pr, device=labels.device)
                keep = []
                for g in range(int(gid.max().item()) + 1):
                    idx = (gid == g).nonzero(as_tuple=True)[0]
                    if idx.numel():
                        keep.append(int(idx[per0[idx].argmin()].item()))
                if keep:
                    sel = torch.tensor(sorted(keep), device=labels.device)
                    inputs = {k: (v[sel] if torch.is_tensor(v) and v.shape[0] == labels.shape[0]
                                  else v) for k, v in inputs.items()}
                    labels, seg = labels[sel], seg[sel]
                    kvec, rwvec = kvec[sel], rwvec[sel]
                    gid = torch.arange(sel.numel(), device=labels.device)
                    if isrec is not None:
                        isrec = isrec[sel]
            # -----------------------------------------------------------------------------
            out = model(**inputs)
            logits = out.logits[:, :-1].float()
            tgt, sg = labels[:, 1:], seg[:, 1:]
            keep = tgt.ne(-100)
            lp = torch.log_softmax(logits, dim=-1)
            nll = -lp.gather(2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            c = self.seg_cfg
            if c.get('row'):
                rw = rwvec.to(kvec.dtype)
            elif c['inv_k']:
                rw = 1.0 / kvec.clamp(min=1.0)
            else:
                rw = torch.ones_like(kvec)
            rw = rw.to(nll.dtype) * c['reason_w']
            w = torch.where(sg == 1, rw[:, None].expand_as(nll),
                            torch.full_like(nll, float(c['smiles_w'])))
            # the computed bridge trains at full weight whatever the rationale weighting is
            w = torch.where(sg == 3, torch.ones_like(nll), w)
            # SITE auxiliary: the prefix, and the rationale tokens that echo it
            w = torch.where(sg == 4, torch.full_like(nll, float(c.get('site_w', 1.0))), w)
            w = torch.where(sg == 5, torch.full_like(nll, float(c.get('site_echo_w', 1.0))), w)
            w = w * keep
            mref = float(self.seg_cfg.get('mref_tau', 0.0) or 0.0) >= 0 \
                and bool(self.seg_cfg.get('mref', False))
            tau_cfg = float(self.seg_cfg.get('mref_tau', 0.0) or 0.0)
            if mref and gid is not None:
                # per-sequence, LENGTH-NORMALISED loss: min over summed nll would always pick the
                # shortest reference, which is not the same as picking the best one.
                num = (nll * w).sum(dim=1)
                den = w.sum(dim=1).clamp(min=1e-6)
                per = num / den
                ng = int(gid.max().item()) + 1
                tau = float(self.seg_cfg.get('mref_tau', 0.0) or 0.0)
                big = torch.full((ng,), 1e9, dtype=per.dtype, device=per.device)
                gmin = big.scatter_reduce(0, gid, per, reduce='amin', include_self=True)
                if tau > 0:
                    # soft-min: -tau * log sum_j exp(-per_j / tau), computed per group in a way
                    # that keeps the gradient on every reference rather than only the argmin.
                    ex = torch.exp(-(per - gmin[gid]) / tau)
                    den_g = torch.zeros((ng,), dtype=per.dtype, device=per.device) \
                        .scatter_add(0, gid, ex)
                    red = gmin - tau * torch.log(den_g.clamp(min=1e-9))
                else:
                    red = gmin
                red = red[torch.isfinite(red) & (red < 1e8)]
                loss = red.mean() if red.numel() else (nll * w).sum() / w.sum().clamp(min=1e-6)
                if not model.training:
                    gmax = torch.full((ng,), -1e9, dtype=per.dtype, device=per.device) \
                        .scatter_reduce(0, gid, per, reduce='amax', include_self=True)
                    sel = (gmax - gmin)
                    sel = sel[torch.isfinite(sel) & (sel.abs() < 1e8)]
                    if sel.numel():
                        self._mref[0] += float(sel.sum()); self._mref[1] += int(sel.numel())
            else:
                loss = (nll * w).sum() / w.sum().clamp(min=1e-6)
            if not model.training and isrec is not None:
                # the cross-arm number: plain nll against the RECORDED rationale only
                m = keep & (seg[:, 1:] == 1) & (isrec[:, None].bool())
                self._mref[2] += float((nll * m).sum()); self._mref[3] += int(m.sum())
            if not model.training:
                for i, which in ((1, 0), (2, 2), (3, 4), (4, 6), (5, 8)):
                    m = keep & (sg == i)
                    self._seg[which] += float((nll * m).sum())
                    self._seg[which + 1] += int(m.sum())
            return (loss, out) if return_outputs else loss

        def evaluate(self, *args, **kw):
            self._seg = [0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0, 0.0, 0]
            self._mref = [0.0, 0, 0.0, 0]
            m = super().evaluate(*args, **kw)
            r, rn, sm, sn, br, bn, st, stn, se, sen = self._seg
            pref = kw.get('metric_key_prefix', 'eval')
            if rn:
                m['%s_reason_loss' % pref] = r / rn
            if sn:
                m['%s_smiles_loss' % pref] = sm / sn
            if bn:
                m['%s_bridge_loss' % pref] = br / bn
                m['%s_bridge_tokens' % pref] = bn
            # the SITE auxiliary, reported so the new objective is measured and not just applied
            if stn:
                m['%s_site_loss' % pref] = st / stn
                m['%s_site_tokens' % pref] = stn
            if sen:
                m['%s_siteecho_loss' % pref] = se / sen
                m['%s_siteecho_tokens' % pref] = sen
            if self._mref[1]:
                # a collapse onto one easy reference shows up as this spread growing
                m['%s_mref_spread' % pref] = self._mref[0] / self._mref[1]
                m['%s_mref_groups' % pref] = self._mref[1]
            if self._mref[3]:
                # COMPARABLE ACROSS ARMS: nll against the recorded rationale, unweighted
                m['%s_recorded_loss' % pref] = self._mref[2] / self._mref[3]
            m['%s_reason_tokens' % pref], m['%s_smiles_tokens' % pref] = rn, sn
            self.log({k: v for k, v in m.items()
                      if 'reason' in k or 'smiles' in k or 'bridge' in k
                      or 'site' in k or 'mref' in k or 'recorded' in k})
            return m

    from peft import LoraConfig, get_peft_model

    set_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    model_path = MODELS[a.model]
    set_special_ids(a.model)      # before anything tokenises or pads
    path = os.path.join(a.data_dir, 'sft_%s.jsonl' % a.arm)
    tr_rows, va_rows = load_rows_jsonl(path, a.arm)

    tok = build_tokenizer(model_path, a.model)
    max_len = a.max_length or CFG['max_length']
    if max_len != CFG['max_length']:
        print('max_length overridden: %d (CFG default %d)' % (max_len, CFG['max_length']))
        CFG['max_length'] = max_len          # so the dumped CFG records what actually ran
    # Multiplicity is counted on the TRAINING half only, and the same table is handed to the
    # validation set so an eval row's weight cannot depend on the val split's own composition.
    import collections as _c
    mult = _c.Counter(r.get('sentence') for r in tr_rows)
    _k = sorted(mult.values())
    # `tag` is not built until after the model is loaded, which is below this point: naming it
    # here killed six queued arms in ninety seconds with UnboundLocalError.
    print('rationales: %d distinct over %d rows | multiplicity mean %.2f median %d max %d'
          % (len(mult), len(tr_rows), sum(_k) / max(1, len(_k)), _k[len(_k) // 2], _k[-1]))
    train_ds = AlpacaSFT(tr_rows, tok, max_len, multiplicity=mult)
    if getattr(a, 'mref', False):
        _n0 = len(train_ds)
        train_ds = GroupedSFT(train_ds, max_refs=a.mref_max_refs)
        print('[mref] %d rows -> %d groups, cap %d refs/group; val left ungrouped so '
              'eval_recorded_loss stays comparable'
              % (_n0, len(train_ds), a.mref_max_refs))
    if a.val_limit and len(va_rows) > a.val_limit:
        # deterministic stride, not the head: val is ordered by target, so the first N rows are
        # a handful of targets and the loss would track those rather than the split
        step = len(va_rows) / float(a.val_limit)
        va_rows = [va_rows[int(i * step)] for i in range(a.val_limit)]
        # `tag` is built later in main(); printing it here crashed every launch
        print('val subsampled to %d rows for model selection' % len(va_rows))
    val_ds = AlpacaSFT(va_rows, tok, max_len, multiplicity=mult, is_val=True)
    tag = '%s/%s/s%d' % (a.model, a.arm, a.seed)
    print('[%s] train %d  val %d  label tokens train=%d val=%d  (0 truncated by construction)'
          % (tag, len(train_ds), len(val_ds), train_ds.n_label_tokens, val_ds.n_label_tokens))

    model = load_model(model_path, CFG['bf16'])
    model.config.use_cache = False
    if CFG['gradient_checkpointing']:
        model.enable_input_require_grads()
    if a.lr:
        CFG['lr'] = a.lr
    if a.grad_accum:
        CFG['grad_accum'] = a.grad_accum
    if a.lora_r:
        CFG['lora_r'], CFG['lora_alpha'] = a.lora_r, 2 * a.lora_r
    if a.init_adapter:
        from peft import PeftModel
        src = os.path.expanduser(a.init_adapter)
        if not os.path.exists(os.path.join(src, 'adapter_model.safetensors')):
            raise SystemExit('--init-adapter %s holds no adapter_model.safetensors' % src)
        # is_trainable=True or the loaded weights come back frozen and the run trains nothing
        # while reporting a falling loss from the base model alone.
        model = PeftModel.from_pretrained(model, src, is_trainable=True)
        pc = model.peft_config[model.active_adapter]
        print('[init] continuing %s: r=%s alpha=%s dropout=%s modules=%s'
              % (src, pc.r, pc.lora_alpha, pc.lora_dropout, sorted(pc.target_modules)))
        if a.lora_r and a.lora_r != pc.r:
            print('[init] --lora-r %d IGNORED: the adapter is rank %d' % (a.lora_r, pc.r))
    else:
        model = get_peft_model(model, LoraConfig(
            r=CFG['lora_r'], lora_alpha=CFG['lora_alpha'], lora_dropout=CFG['lora_dropout'],
            bias='none', task_type='CAUSAL_LM', target_modules=CFG['target_modules']))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print('[%s] trainable %d / %d (%.3f%%)' % (tag, trainable, total, 100 * trainable / total))

    # Evaluation cadence. `eval_every` is in epochs; the trainer counts OPTIMIZER steps, so the
    # conversion goes through grad_accum. A quarter-epoch cadence on 9,453 rows at an effective
    # batch of 8 is every 295 optimizer steps.
    steps_per_epoch = max(1, len(train_ds) // (CFG['per_device_batch'] * CFG['grad_accum']))
    stepwise = a.eval_every < 1.0 or a.eval_every_steps > 0
    eval_steps = (a.eval_every_steps if a.eval_every_steps
                  else (max(1, int(round(a.eval_every * steps_per_epoch))) if stepwise else None))
    patience = a.patience if a.patience is not None else CFG['early_stopping_patience']
    if stepwise:
        print('[%s] eval+save every %d optimizer steps (%.2f epoch, %d per epoch); patience %d '
              'evaluations = %.2f epochs'
              % (tag, eval_steps, a.eval_every, steps_per_epoch, patience,
                 patience * a.eval_every))

    targs = dict(
        output_dir=a.out,
        num_train_epochs=a.epochs or CFG['max_epochs'],
        per_device_train_batch_size=CFG['per_device_batch'],
        per_device_eval_batch_size=CFG['per_device_batch'],
        gradient_accumulation_steps=CFG['grad_accum'],
        learning_rate=CFG['lr'],
        lr_scheduler_type=(a.lr_scheduler or CFG['lr_scheduler']),
        warmup_ratio=CFG['warmup_ratio'] if not a.warmup_steps else 0.0,
        bf16=CFG['bf16'],
        logging_steps=20,
        save_strategy='steps' if stepwise else 'epoch',
        # Every checkpoint is kept when the cadence is sub-epoch. Not thrift: this project has one
        # measured case -- the sarlitA arm in the --select docstring above -- where the LOWEST
        # eval_loss checkpoint was the worst checkpoint the run produced, 45% of its claims correct
        # against 77% for a checkpoint with a worse loss. Four readings an epoch make that trap
        # finer-grained, not rarer, so the checkpoints have to survive long enough to be scored by
        # generation rather than by loss. The supervisor strips optimizer state after scoring.
        save_total_limit=(a.save_total_limit if a.save_total_limit
                          else (None if (stepwise or a.select == 'keep_all') else 2)),
        load_best_model_at_end=a.select in ('val_loss', 'smiles_loss'),
        # Selecting on the SMILES segment rather than the total. The total is dominated by
        # rationale tokens -- 2.2 nats each against the SMILES line's 0.18, at roughly equal token
        # counts -- so a prose term that saturates early ends training even if the molecule
        # objective is still improving. This makes that testable rather than assumed.
        metric_for_best_model=('eval_smiles_loss' if a.select == 'smiles_loss' else 'eval_loss'),
        greater_is_better=False,
        report_to=[],
        gradient_checkpointing=CFG['gradient_checkpointing'],
        seed=a.seed,
        data_seed=a.seed,
        remove_unused_columns=False,
    )
    if a.warmup_steps:
        targs['warmup_steps'] = a.warmup_steps
    if a.save_total_limit:
        # load_best_model_at_end would reload a checkpoint this policy may already have deleted
        targs['save_only_model'] = True
        targs['load_best_model_at_end'] = False
    if stepwise:
        targs['save_steps'] = eval_steps
        targs['eval_steps'] = eval_steps
    strategy = 'steps' if stepwise else 'epoch'
    try:
        args = TrainingArguments(eval_strategy=strategy, **targs)
    except TypeError:
        args = TrainingArguments(evaluation_strategy=strategy, **targs)

    tr_kwargs = dict(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                     data_collator=collate)
    if a.select == 'val_loss':
        tr_kwargs['callbacks'] = [EarlyStoppingCallback(early_stopping_patience=patience)]
    SegmentTrainer.seg_cfg = {'reason_w': 1.0, 'smiles_w': a.smiles_weight,
                              'mref': a.mref,
                              'mref_tau': a.mref_tau,
                              'site_w': a.site_weight,
                              'site_echo_w': a.site_echo_weight,
                              'inv_k': a.reason_weight == 'inv_k',
                              'row': a.reason_weight == 'row'}
    print('[%s] reason weight %s | smiles weight %.2f | eval every %s steps | warmup %s | lr %g '
          '| lora r %d' % (tag, a.reason_weight, a.smiles_weight, eval_steps,
                           a.warmup_steps or ('%.0f%%' % (100 * CFG['warmup_ratio'])),
                           CFG['lr'], CFG['lora_r']))
    try:
        trainer = SegmentTrainer(processing_class=tok, **tr_kwargs)
    except TypeError:
        trainer = SegmentTrainer(tokenizer=tok, **tr_kwargs)

    ckpts, bad_ckpts = usable_checkpoints(a.out)
    resume = bool(ckpts) and a.resume == 'auto'
    json.dump({'model': a.model, 'model_path': model_path, 'arm': a.arm, 'seed': a.seed,
               'cfg': CFG, 'eval_every_epochs': a.eval_every, 'eval_steps': eval_steps,
               'early_stopping_patience_evaluations': patience,
               'early_stopping_patience_epochs': patience * a.eval_every,
               'pad_token_id': PAD_ID, 'eos_token_id': EOS_ID, 'data': path,
               'n_train': len(train_ds), 'n_val': len(val_ds),
               'n_label_tokens_train': train_ds.n_label_tokens,
               'n_label_tokens_val': val_ds.n_label_tokens, 'n_truncated': 0,
               'trainable_params': trainable, 'total_params': total,
               'resumed_from_checkpoint': resume, 'checkpoints_found': sorted(ckpts),
               'checkpoints_discarded_as_corrupt': bad_ckpts,
               'val_is_model_selection_not_test': True,
               'val_rows_used': len(va_rows), 'val_limit_flag': a.val_limit},
              open(os.path.join(a.out, 'train_config.json'), 'w'), indent=2)

    t0 = time.time()
    out = trainer.train(resume_from_checkpoint=resume or None)
    dt = time.time() - t0
    final_eval = trainer.evaluate()

    # Which epoch actually won, and what every epoch scored. The stopping epoch is a REPORTED
    # quantity, not an implementation detail, precisely because it was selected on val.
    # Coerce to float before comparing. transformers 5.x renders these metrics as STRINGS in its
    # log output, and `min()` over strings is a lexicographic compare: '10.5' sorts below '9.8', so
    # a run whose loss crossed a digit boundary would report the wrong stopping epoch -- and the
    # stopping epoch is a reported quantity here, not a detail, because it was selected on val.
    def _f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    per_epoch = [{'epoch': _f(h.get('epoch')), 'eval_loss': _f(h.get('eval_loss'))}
                 for h in trainer.state.log_history if 'eval_loss' in h]
    per_epoch = [h for h in per_epoch if h['eval_loss'] is not None]
    best = min(per_epoch, key=lambda h: h['eval_loss']) if per_epoch else None

    model.save_pretrained(os.path.join(a.out, 'adapter'))
    tok.save_pretrained(os.path.join(a.out, 'adapter'))
    json.dump({'model': a.model, 'arm': a.arm, 'seed': a.seed,
               'train_runtime_s': round(dt, 1),
               'train_loss': out.metrics.get('train_loss'),
               'best_val_loss': best['eval_loss'] if best else None,
               'stopping_epoch': best['epoch'] if best else None,
               'epochs_ran': trainer.state.epoch,
               'select': a.select,
               'max_epochs_requested': a.epochs or CFG['max_epochs'],
               'early_stopped': (trainer.state.epoch or 0) < (a.epochs or CFG['max_epochs']),
               'per_epoch_val_loss': per_epoch,
               'final_eval': final_eval,
               'global_step': trainer.state.global_step,
               'resumed_from_checkpoint': resume,
               'val_is_model_selection_not_test': True,
               'val_rows_used': len(va_rows), 'val_limit_flag': a.val_limit},
              open(os.path.join(a.out, 'run_state.json'), 'w'), indent=2)
    print('[%s] done in %.1f min  best_val_loss=%s at epoch %s  (ran %.2f epochs)'
          % (tag, dt / 60, best and round(best['eval_loss'], 4), best and best['epoch'],
             trainer.state.epoch or 0))


if __name__ == '__main__':
    main()
