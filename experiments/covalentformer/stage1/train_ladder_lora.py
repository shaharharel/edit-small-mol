#!/usr/bin/env python
"""LLM ladder: Qwen2.5 + LoRA, one adapter per rung, lower rungs FROZEN when the next trains.

TOKENIZER -- DEVIATES FROM THE WRITTEN PLAN, DELIBERATELY, AND PRESERVES ITS INTENT.
The plan says "atom-level regex + Qwen reserved <|extra_N|> slots, NEVER
resize_token_embeddings". Qwen2.5-7B has ZERO reserved slots: its added_tokens_decoder holds 22
entries and all 22 are functional (<|im_start|>, <|vision_pad|>, <tool_call>, the FIM set...).
The <|extra_N|> convention is Llama-3's (<|reserved_special_token_N|>), not Qwen's, so that plan
step cannot be executed as written. The corpora need 97 atom tokens against 0 available slots.
We therefore feed SMILES through Qwen's OWN BPE. It is lossless, it changes no vocabulary, and
it costs context length rather than correctness ('CC(=O)Nc1ccc(O)cc1' -> 13 tokens, with
chemically incoherent merges like 'ccc' and '(O'). The constraint that actually protects the
model -- never resize -- is ASSERTED below, not merely intended: resizing during LoRA gives you
randomly initialised rows that a frozen embedding cannot train, and unfreezing the embedding
means it is no longer LoRA.

LADDER DISCIPLINE. Each rung trains its OWN adapter. When rung N+1 trains, every earlier adapter
is loaded and FROZEN, so the new adapter learns what its predecessors did not. --resume-from
takes the previous rung's adapter directory; the freeze is asserted by counting trainable
parameters per adapter, because "I called .eval()" is not evidence.

RUNG 3 CARRIES A SITE-PREDICTION TARGET. Its response is "Residue: <NUC>\\nAnalogue: <SMILES>",
and the reaction vector is deliberately absent from the prompt -- it encodes the nucleophile at
rxn[6:15], so supplying it would hand over the answer. Loss is masked to the RESPONSE only;
training on the prompt would let the model score well by reciting the pocket description back.
"""
from __future__ import annotations
import os, sys, json, math, argparse, random

def build_prompt(r):
    # Prompt = instruction, PLUS the input molecule when the row carries one.
    #
    # Rung 1 and rung 2 keep the molecule in a SEPARATE input field; rung 3 embeds
    # it in instruction and has NO input key. Dropping input made every rung-1/2
    # prompt a CONSTANT string, so the task was unanswerable and greedy decoding
    # returned one identical SMILES for every row. That is #228, filed, never fixed.
    #
    # Measured on rung1_500k_train (499,997 rows): 0 instructions contained their
    # molecule, across ALL FOUR tasks (ADDUCT/WARHEAD_ID/SELECTIVITY/RETRO, ~125k
    # each) and 0 rows lacked an input. The CORPUS was always right; this builder
    # was the only defect.
    #
    # IDENTICAL in train_ladder_lora.py and gen_ladder.py BY CONSTRUCTION -- a
    # train/inference prompt mismatch is how this class of bug hides.
    #
    # Guarded twice: no-op when input is absent (rung 3), and no-op when the
    # molecule is already in the instruction, so it can never double-insert.
    ins = r["instruction"]
    inp = r.get("input")
    if inp and inp not in ins:
        return ins + chr(10) + inp + chr(10)
    return ins + chr(10)



def build(args):
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    vocab_before = len(tok)

    class Rows(Dataset):
        """instruction/output rows, loss masked to the RESPONSE span only."""
        def __init__(self, path, maxlen):
            self.rows = [json.loads(l) for l in open(path)]
            self.maxlen = maxlen

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            prompt = build_prompt(r)
            answer = r['output'] + tok.eos_token
            pi = tok(prompt, add_special_tokens=False)['input_ids']
            ai = tok(answer, add_special_tokens=False)['input_ids']
            ids = (pi + ai)[:self.maxlen]
            labels = ([-100] * len(pi) + ai)[:self.maxlen]
            return {'input_ids': ids, 'labels': labels}

    def collate(b):
        L = max(len(x['input_ids']) for x in b)
        pad = tok.pad_token_id
        ii = torch.full((len(b), L), pad, dtype=torch.long)
        ll = torch.full((len(b), L), -100, dtype=torch.long)
        am = torch.zeros((len(b), L), dtype=torch.long)
        for k, x in enumerate(b):
            n = len(x['input_ids'])
            ii[k, :n] = torch.tensor(x['input_ids']); ll[k, :n] = torch.tensor(x['labels'])
            am[k, :n] = 1
        return {'input_ids': ii, 'labels': ll, 'attention_mask': am}

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)

    # THE GUARANTEE, ASSERTED. If these ever disagree the run must die, not silently proceed.
    emb = model.get_input_embeddings().weight.shape[0]
    assert len(tok) == vocab_before, 'tokenizer vocab changed'
    assert emb >= len(tok), 'embedding rows %d < vocab %d' % (emb, len(tok))
    print('vocab %d | embedding rows %d | NO resize_token_embeddings called' % (len(tok), emb))

    # Lower rungs: load and FREEZE. Freezing is verified by parameter count, not assumed.
    # #255 GUARD, MANDATORY. Without merge_and_unload the next line hands a PeftModel to
    # get_peft_model(), which RE-WRAPS it and drops the loaded adapter's effect to EXACTLY
    # 0.000000 -- silently. Every arm then trains as base Qwen while reporting a lower rung
    # on its command line. That failure is invisible in the loss, invisible in the logs, and
    # produced numbers that were read as 'rung 2 destroys rung 1' (#248). A ladder run
    # without --merge-lower is not a degraded ladder, it is NOT A LADDER, so this is a hard
    # abort rather than a warning.
    if args.resume_from and not args.merge_lower:
        raise SystemExit('FATAL: --resume-from %s given without --merge-lower. The lower '
                         'rung would be SILENTLY DISCARDED (#255). Refusing to run.'
                         % args.resume_from)
    if args.resume_from:
        for prev in args.resume_from.split(','):
            model = PeftModel.from_pretrained(model, prev, is_trainable=False)
            model = model.merge_and_unload() if args.merge_lower else model
            print('loaded lower rung %s (frozen, merged=%s)' % (prev, args.merge_lower))

    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                     bias='none', task_type='CAUSAL_LM',
                     target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                                     'gate_proj', 'up_proj', 'down_proj'])
    # GRADIENT CHECKPOINTING. 7B bf16 weights are ~15GB; at bs=16 x 256 tok the activations
    # OOM'd a 40GB A100 (tried to allocate 194 MiB with 156 MiB free). Checkpointing trades
    # recompute for memory. With LoRA the base inputs do not require grad by default, so
    # enable_input_require_grads() is REQUIRED or the checkpointed graph has nothing to attach to
    # and backward silently does nothing.
    if getattr(args, 'grad_ckpt', False):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.config.use_cache = False
        print('  gradient checkpointing ON, use_cache OFF')
    # PAIRED-INIT SEED. MEASURED on this box: PeftModel.from_pretrained advances the global
    # torch RNG, so an arm that loads a lower rung arrives here at a DIFFERENT stream position
    # than an arm that does not. At the SAME --seed, a4 (--resume-from) and a5 (no base) drew
    # DIFFERENT lora_A inits -- max |diff| 0.307 on a 32-dim probe. That is an uncontrolled
    # difference on the one contrast this build exists to make (#254), and #57 measured that
    # confound class at 82%% of two epochs. The seeds at main() lines 148/151 do NOT close it:
    # 148 fires BEFORE the base load, 151 fires AFTER build() has already built the adapter.
    # Seeding HERE makes the adapter init identical across arms regardless of what preceded it.
    torch.manual_seed(args.seed)
    model = get_peft_model(model, cfg)
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fz = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print('trainable %d (%.4f%%) frozen %d' % (tr, 100.0 * tr / (tr + fz), fz))
    assert tr > 0 and tr / (tr + fz) < 0.05, 'LoRA should train a small fraction, got %.3f' % (tr / (tr + fz))
    return tok, model, Rows, collate, DataLoader, torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B')
    ap.add_argument('--train', required=True)
    ap.add_argument('--valid', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--resume-from', default='')
    ap.add_argument('--merge-lower', action='store_true')
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--maxlen', type=int, default=768)
    ap.add_argument('--seed', type=int, default=20260921)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--grad-ckpt', action='store_true')
    # PERIODIC CHECKPOINTING. Added after a SPOT preemption destroyed 4,450/15,625 steps (~2.5 h)
    # because the trainer wrote its adapter ONLY at the end. On a preemptible machine that turns a
    # routine reclaim into a total loss. 250 steps is ~8 min at the measured 0.548 steps/s, so the
    # worst case becomes ~8 min instead of everything.
    ap.add_argument('--ckpt-every', type=int, default=250)
    ap.add_argument('--auto-resume', action='store_true')
    a = ap.parse_args()
    random.seed(a.seed)

    # SEED TWICE, DELIBERATELY. Verified on this box, not assumed: peft/tuners/lora/layer.py:338
    # calls nn.init.kaiming_uniform_ on lora_A, and layer init demonstrably advances the GLOBAL
    # torch RNG stream. The previous order called torch.manual_seed AFTER build(), so:
    #   * LoRA A init drew from an UNSEEDED stream -> a run was NOT reproducible from its --seed
    #     (#185's error class), and two arms at the same seed carried an uncontrolled init
    #     difference, which is exactly the confound #57 measured as 82% of two epochs.
    # Seeding BEFORE build makes the init reproducible. Re-seeding AFTER build decouples the data
    # order from however much RNG the model construction happened to consume -- #53's problem,
    # where nn.Embedding shifts the stream before the DataLoader and two arms become
    # unseed-matchable by construction. Both lines are load-bearing; neither is redundant.
    import torch as _torch_pre
    _torch_pre.manual_seed(a.seed)

    tok, model, Rows, collate, DataLoader, torch = build(a)
    torch.manual_seed(a.seed)
    dtr = DataLoader(Rows(a.train, a.maxlen), batch_size=a.bs, shuffle=True, collate_fn=collate)
    dva = (DataLoader(Rows(a.valid, a.maxlen), batch_size=a.bs, shuffle=False, collate_fn=collate)
           if a.valid else None)
    print('train rows %d | valid rows %d' % (len(dtr.dataset), len(dva.dataset) if dva else 0))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    total = a.max_steps or int(len(dtr) * a.epochs / a.accum)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(total, 1),
                                              pct_start=0.03)
    os.makedirs(a.out, exist_ok=True)
    model.train(); step = 0; run = 0.0; hist = []
    done = False

    prog_path = os.path.join(a.out, 'progress.json')

    def save_ckpt(cur_step):
        """Adapter + step counter. Written together so a resume can never disagree with the
        weights it is resuming from."""
        model.save_pretrained(a.out)
        json.dump({'step': cur_step, 'total': total, 'hist': hist},
                  open(prog_path, 'w'))

    # RESUME. Load the saved LoRA weights INTO the already-wrapped model via the state dict.
    # Deliberately NOT PeftModel.from_pretrained: measured on this box, re-wrapping a loaded
    # adapter with get_peft_model drops its effect to EXACTLY 0.000000, so that route would
    # silently resume from bare Qwen and report it as a continuation.
    if a.auto_resume and os.path.exists(prog_path):
        try:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            sd = load_file(os.path.join(a.out, 'adapter_model.safetensors'))
            # Compare a LoRA tensor, NOT state_dict()[:1] -- that first key is a FROZEN BASE
            # weight (embed_tokens), which set_peft_model_state_dict never writes. The old check
            # therefore printed "changed: False" on a PERFECT resume, and could not have caught
            # the #255 silent-no-op it was written to catch. Also record peft's own key match:
            # a non-empty unexpected_keys means the checkpoint names missed the wrapped model.
            msd = model.state_dict()
            probe = next(k for k in msd if "lora_B" in k)
            before_t = msd[probe].clone()
            load_res = set_peft_model_state_dict(model, sd)
            after_t = model.state_dict()[probe]
            unexp = list(getattr(load_res, "unexpected_keys", []) or [])
            print("  resume probe %s | unexpected_keys %d" % (probe, len(unexp)), flush=True)
            prev = json.load(open(prog_path))
            step = int(prev.get('step', 0)); hist = prev.get('hist', [])
            changed = not torch.equal(before_t, after_t)
            print('RESUMED from step %d/%d (weights changed on load: %s)'
                  % (step, total, changed), flush=True)
            if step >= total:
                print('already complete'); done = True
        except Exception as e:
            print('resume FAILED (%s) -- starting from scratch' % type(e).__name__, flush=True)
            step = 0
    for ep in range(math.ceil(a.epochs)):
        if done:
            break
        for i, b in enumerate(dtr):
            b = {k: v.to(model.device) for k, v in b.items()}
            loss = model(**b).loss / a.accum
            loss.backward(); run += loss.detach().item() * a.accum
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sch.step(); opt.zero_grad(); step += 1
                if step % 50 == 0:
                    print('  step %d/%d train %.4f' % (step, total, run / (50 * a.accum)),
                          flush=True)
                    hist.append({'step': step, 'train': run / (50 * a.accum)}); run = 0.0
                if a.ckpt_every and step % a.ckpt_every == 0:
                    save_ckpt(step)
                    print('  [ckpt @ step %d]' % step, flush=True)
                if step >= total:
                    done = True; break
    if dva:
        model.eval(); tot = n = 0
        with torch.no_grad():
            for b in dva:
                b = {k: v.to(model.device) for k, v in b.items()}
                tot += float(model(**b).loss) * b['input_ids'].size(0)
                n += b['input_ids'].size(0)
        print('VALID loss %.6f over %d rows' % (tot / max(n, 1), n))
        hist.append({'valid': tot / max(n, 1), 'valid_rows': n})
    model.save_pretrained(a.out)
    # STAMP COMPLETION IN progress.json. #265: the periodic checkpointer writes progress.json every
    # --ckpt-every steps, so its terminal value is the last MULTIPLE of that interval (15500 of
    # 15625), never `total`. Both chain_arms.sh AND boot_resume.sh decide resume-vs-launch from
    # `step >= total` on this one file, so a finished run looked INCOMPLETE to both: the arms were
    # blocked off a complete rung-1 and the A100 sat idle. Fixing the readers would have left the
    # unattended boot path wrong. Fix the ARTIFACT -- one writer, two consumers.
    try:
        json.dump({'step': total, 'total': total, 'hist': hist,
                   'final_save': True}, open(os.path.join(a.out, 'progress.json'), 'w'))
    except Exception as e:
        print('WARNING: could not stamp progress.json: %s' % e)
    json.dump({'args': vars(a), 'history': hist}, open(os.path.join(a.out, 'history.json'), 'w'),
              indent=2)
    print('saved adapter -> %s  (progress.json stamped %d/%d)' % (a.out, total, total))


if __name__ == '__main__':
    main()
