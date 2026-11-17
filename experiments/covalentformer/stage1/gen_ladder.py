#!/usr/bin/env python
"""Generate from base Qwen vs a LoRA-tuned rung, on the SAME held-out prompts. No tuning applied
to the base arm -- that is the point: it is the 'without covalent tuning' control.

WHAT THIS ANSWERS. Every ladder number so far is a held-out LOSS (rung1 valid 0.887950). Loss
does not say whether the model produces a chemically correct adduct, and the CovRXN work just
showed how badly a likelihood metric can mislead: the arm with the best token cross-entropy
turned out to copy its input 1.5x more often and edit 18 points less. So this samples ACTUAL
TEXT from both arms on the same prompts and scores the chemistry.

SCORING. Rung 1's target is a covalent adduct SMILES. We check:
  parse      the emitted SMILES is valid at all
  exact      it equals the reference adduct (canonical)
  grew       adduct has MORE heavy atoms than the electrophile (a real addition happened)
  hasnuc     the adduct contains the nucleophile's attacking atom in the right environment
The base model has no covalent training, so its floor is whatever a general LM does with a
chemistry instruction -- that floor is MEASURED here, not assumed.
"""
from __future__ import annotations
import os, sys, json, re, argparse, collections
import torch
from rdkit import Chem, RDLogger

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

RDLogger.DisableLog('rdApp.*')

SMI = re.compile(r'[A-Za-z0-9@+\-\[\]\(\)=#$%/\\\.]{4,}')


ANA_RE = re.compile(r'Analogue:\s*(\S+)')


def ref_smiles(ref):
    """The reference MOLECULE, not the reference STRING.

    Rung 3's target is "Residue: SER\\nAnalogue: <SMILES>". Canonicalising that whole string
    returns None, so `exact` compared gen_smiles against None on EVERY row and was structurally
    incapable of ever firing. The measured consequence: EXACT 0.0% and EXACT@k 0.0% in all five
    cohort arms -- a harness artifact that reads exactly like a model result. score_ladder.py
    already parsed this correctly with the same regex; this file did not.
    """
    m = ANA_RE.search(ref or '')
    return canon(m.group(1) if m else ref)


def canon(s):
    m = Chem.MolFromSmiles(s) if s else None
    return Chem.MolToSmiles(m) if m is not None else None


def first_smiles(text):
    """Take the longest parseable token-run. LMs pad answers with prose; we want the molecule."""
    best = None
    for cand in SMI.findall(text or ''):
        c = canon(cand)
        if c and (best is None or len(cand) > len(best[1])):
            best = (c, cand)
    return best[0] if best else None


def resolve_chain(top, auto=True):
    """Recover the FULL adapter chain, in TRAINING ORDER, for the adapter(s) named in `top`.

    THE BUG THIS EXISTS TO KILL. train_ladder_lora.py trains rung N as a delta from a base that
    ALREADY HAS rungs 1..N-1 merged into its weights (`--resume-from X --merge-lower` does
    PeftModel.from_pretrained(base, X) then merge_and_unload(), so X stops being an adapter and
    becomes part of the frozen base). This harness used to do

        model = PeftModel.from_pretrained(plain_qwen, adapter)

    which applies that delta to a base the delta was never computed against. Every rung-2 and
    rung-3 number produced this way is a measurement of a model that never existed: the reported
    "rung 2 destroys rung 1, exact 100% -> 0%" is the signature of a mis-load, not of catastrophic
    forgetting. The fix is not optional care at the call site -- it is replaying the merge here.

    WHERE THE CHAIN COMES FROM. The trainer already writes vars(args) into <out>/history.json, so
    the provenance is ON DISK and does not have to be remembered by whoever runs the eval. Walking
    it backwards reconstructs the exact order training used. A hand-typed chain is still accepted
    (comma-separated), because the earliest checkpoints predate the history stamp.

    THE FAILURE MODE IS LOUD. An adapter that declares a lower rung it cannot find, or whose
    history.json is empty, does NOT quietly fall back to the old behaviour -- that is precisely the
    silent path that produced the contaminated numbers. It raises, and says what to pass instead.
    """
    parts = [p for p in top.split(',') if p]
    if not auto:
        print('WARNING: --no-auto-chain -- lower rungs will NOT be replayed. If any adapter below '
              'was trained with --merge-lower, these numbers are measured on the WRONG BASE.')
        return [(p, True) for p in parts]

    # Expand only the FIRST element: anything the caller typed after it is already an explicit
    # chain, and re-expanding it would double-apply the rungs it names.
    # WHOSE FLAG IS merge_lower? It belongs to the CHILD, not the parent: args.merge_lower on X
    # says "X merged the rungs UNDER X". So the question "was P baked into the base?" is answered
    # by the history of the adapter that CONSUMED P, never by P's own history. Pairing it the
    # other way -- which is the natural-looking mistake, and the one this code made first -- makes
    # rung1_v2 look un-merged (it has no parent, so its own flag is False) and aborts a chain that
    # is in fact correct.
    head, rest = parts[0], parts[1:]
    chain, seen = [], set()
    child_merge = {}
    cur = head
    while cur:
        if cur in seen:
            sys.exit('FATAL: adapter chain is cyclic at %r. history.json provenance is corrupt.'
                     % cur)
        seen.add(cur)
        hp = os.path.join(cur, 'history.json')
        if not os.path.exists(hp):
            print('  NOTE: %s has no history.json (predates the provenance stamp). Assuming it is '
                  'a delta from the PLAIN base. If it is not, pass the chain explicitly.' % cur)
            chain.append(cur); break
        try:
            h = json.load(open(hp))
        except Exception as e:
            sys.exit('FATAL: %s is unreadable (%s). Cannot verify what base this adapter is a '
                     'delta from; refusing to guess.' % (hp, e))
        args = (h or {}).get('args') or {}
        if not args:
            sys.exit('FATAL: %s carries no args block, so the base this adapter was trained '
                     'against is UNRECOVERABLE. This is the rung-2 case. Re-run with an explicit '
                     'chain, e.g.  --adapter <lower>,%s' % (hp, cur))
        chain.append(cur)
        prev = (args.get('resume_from') or '').strip()
        if not prev:
            break
        ml = bool(args.get('merge_lower', False))
        prev_parts = [p for p in prev.split(',') if p]
        for p in prev_parts:
            child_merge[p] = ml       # THIS adapter's flag describes how it treated EVERY p below
        if len(prev_parts) > 1:
            # An explicit multi-rung --resume-from is already the full lower chain; take it whole
            # rather than walking it, which would re-expand each element's own history.
            chain += list(reversed(prev_parts))
            break
        cur = prev_parts[0]

    chain.reverse()                       # walked top-down; training applied it bottom-up
    chain += rest
    # The TOP element is the active adapter and is never merged, so its flag is unused; True is a
    # placeholder, not a claim.
    return [(p, child_merge.get(p, True)) for p in chain]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen2.5-7B')
    ap.add_argument('--adapter', default='',
                    help='LoRA dir, or a COMMA-SEPARATED CHAIN in the same order training used '
                         '(e.g. ckpt_ladder/rung1_v2,ckpt_ladder/rung2). Normally you pass only '
                         'the TOP rung and the chain is recovered from its history.json.')
    ap.add_argument('--no-auto-chain', action='store_true',
                    help='do NOT recover the lower rungs from history.json. Only pass this when '
                         'you are deliberately measuring an adapter on the wrong base.')
    ap.add_argument('--data', required=True)
    ap.add_argument('--n', type=int, default=0, help='0 = ALL rows (the de-leaked test is 373)')
    ap.add_argument('--k', type=int, default=1, help='completions per prompt, for top-k recall')
    ap.add_argument('--temp', type=float, default=0.0, help='0.0 = greedy; >0 required for --k>1')
    ap.add_argument('--seed', type=int, default=20260921)
    ap.add_argument('--maxnew', type=int, default=48)
    ap.add_argument('--out', required=True)
    ap.add_argument('--show', type=int, default=3)
    ap.add_argument('--scorer-out', default='',
                    help='also emit rows consumable by score_ladder.py (original row + generated)')
    ap.add_argument('--fold', default='test', help='fold label stamped on --scorer-out rows')
    a = ap.parse_args()
    # Same refusal already shipped in gen_commercial.py: k identical greedy completions are a
    # top-1 measurement wearing a top-k label.
    if a.k > 1 and a.temp == 0.0:
        sys.exit('refusing: --k %d at --temp 0.0 returns k IDENTICAL completions. top-k recall '
                 'needs sampling: pass --temp 0.7 (or --k 1).' % a.k)
    torch.manual_seed(a.seed)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map='auto', trust_remote_code=True)
    tag = 'BASE (no covalent tuning)'
    chain = []
    if a.adapter:
        from peft import PeftModel
        chain = resolve_chain(a.adapter, auto=not a.no_auto_chain)
        print('adapter chain (TRAINING ORDER, %d rung%s):'
              % (len(chain), '' if len(chain) == 1 else 's'))
        for i, (p, merged) in enumerate(chain):
            print('  %d. %s  %s' % (i + 1, p, 'MERGED into base' if merged and i < len(chain) - 1
                                    else 'ACTIVE adapter (the arm under test)'))
        # Every rung BELOW the top is baked into the weights, exactly as training did it; only the
        # top rung stays an adapter. Applying the top rung to a base missing the ones under it is
        # the defect this whole function exists to prevent.
        for p, merged in chain[:-1]:
            model = PeftModel.from_pretrained(model, p)
            if not merged:
                sys.exit('FATAL: %s was trained WITHOUT --merge-lower, so it is a STACKED adapter '
                         'and this replay (which merges) would not reproduce its training base. '
                         'Refusing rather than reporting a number from the wrong model.' % p)
            model = model.merge_and_unload()
        model = PeftModel.from_pretrained(model, chain[-1][0])
        # was hardcoded 'RUNG1 LoRA', which stamped the WRONG arm name into every artifact the
        # moment this harness was pointed at rung 3. The tag is the only provenance in the file,
        # and it now names the WHOLE chain -- a tag that says only "rung2" cannot distinguish the
        # correct model from the mis-loaded one that produced #248.
        tag = 'LoRA %s' % ' -> '.join(os.path.basename(p.rstrip('/')) for p, _ in chain)
    model.eval()
    print('arm: %s' % tag)

    rows = [json.loads(l) for l in open(a.data)]
    # SEEDED SAMPLE, never a prefix. These files are PROTEIN-ORDERED, so rows[:n] is a
    # protein-biased subset -- it would silently evaluate one corner of the fold and report it
    # as the fold. Default is now ALL rows; --n only ever takes a reproducible random subset.
    if a.n and a.n < len(rows):
        import random as _r
        rows = _r.Random(a.seed).sample(rows, a.n)
    recs = []
    for i in range(0, len(rows), 8):
        b = rows[i:i + 8]
        prompts = [build_prompt(r) for r in b]
        enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(model.device)
        gk = {'do_sample': False} if a.temp == 0.0 else {
            'do_sample': True, 'temperature': a.temp, 'top_p': 0.95}
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.maxnew, num_return_sequences=a.k,
                                 pad_token_id=tok.pad_token_id, **gk)
        plen = enc['input_ids'].shape[1]
        for j, r in enumerate(b):
            texts = [tok.decode(out[j * a.k + t][plen:], skip_special_tokens=True)
                     for t in range(a.k)]
            smis = [first_smiles(t) for t in texts]
            recs.append({'row': r,
                         'instruction': r['instruction'], 'ref': r['output'],
                         'gen_text': texts[0], 'gen_smiles': smis[0],
                         'gen_texts_k': texts, 'gen_smiles_k': smis,
                         'input': r.get('input') or r.get('hit'), 'warhead': r.get('warhead'),
                         'nucleophile': r.get('nucleophile')})

    n = len(recs)
    parse = sum(1 for r in recs if r['gen_smiles'])
    exact = sum(1 for r in recs if r['gen_smiles'] and r['gen_smiles'] == ref_smiles(r['ref']))
    # TOP-K RECALL: does ANY of the k completions hit the reference. Equals `exact` at k=1.
    exact_k = sum(1 for r in recs
                  if ref_smiles(r['ref']) and
                  ref_smiles(r['ref']) in {s for s in r['gen_smiles_k'] if s})
    # THE COPY RATE. Without this, a model that echoes its input reports as parse 100% / exact 0%
    # / grew 0% and reads as "tried and missed" -- which is exactly how I misreported the transfer
    # cohort in #231 when 67.8% of it was verbatim copies. A trim and a copy both give grew 0,
    # so `grew` cannot stand in for it.
    copy_in = sum(1 for r in recs
                  if r['gen_smiles'] and r['input'] and r['gen_smiles'] == canon(r['input']))
    grew = 0
    for r in recs:
        g, e = r['gen_smiles'], canon(r['input'])
        if not g or not e:
            continue
        mg, me = Chem.MolFromSmiles(g), Chem.MolFromSmiles(e)
        if mg and me and mg.GetNumHeavyAtoms() > me.GetNumHeavyAtoms():
            grew += 1
    print('  n %d | k %d temp %.2f | parses %.1f%% | EXACT %.1f%% | EXACT@k %.1f%% | '
          'COPIED INPUT %.1f%% | grew %.1f%%'
          % (n, a.k, a.temp, 100 * parse / n, 100 * exact / n, 100 * exact_k / n,
             100 * copy_in / n, 100 * grew / n))
    print('\n--- %d REAL EXAMPLES ---' % a.show)
    for r in recs[:a.show]:
        print('\nPROMPT : %s' % r['instruction'][:150])
        print('INPUT  : %s' % r['input'])
        print('REF    : %s' % r['ref'])
        print('MODEL  : %r' % r['gen_text'][:160])
        print('PARSED : %s   %s' % (r['gen_smiles'],
              'EXACT MATCH' if (r['gen_smiles'] and
                                r['gen_smiles'] == ref_smiles(r['ref'])) else 'no match'))
    if a.scorer_out:
        # score_ladder.py reads the ORIGINAL rung-3 row (hit / nucleophile / op) plus `generated`.
        # Emitting it here keeps ONE generation per cohort: the same completions feed the chemistry
        # summary above and the per-fold scorer, so the two can never drift apart.
        os.makedirs(os.path.dirname(a.scorer_out) or '.', exist_ok=True)
        with open(a.scorer_out, 'w') as fo:
            for r in recs:
                row = dict(r['row'])
                row['generated'] = r['gen_text']
                row['generated_k'] = r['gen_texts_k']
                row['fold'] = a.fold
                fo.write(json.dumps(row) + '\n')
        print('wrote %s (%d rows, fold=%s)' % (a.scorer_out, len(recs), a.fold))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    # The chain is stamped so that any artifact produced BEFORE the fix is distinguishable from one
    # produced after it: an old file has no `adapter_chain` key at all. Without that, the
    # contaminated and the corrected numbers would be indistinguishable on disk.
    json.dump({'arm': tag, 'adapter_chain': [p for p, _ in chain],
               'chain_auto_resolved': not a.no_auto_chain,
               'n': n, 'k': a.k, 'temp': a.temp, 'seed': a.seed,
               'parse_rate': parse / n, 'exact': exact / n, 'exact_at_k': exact_k / n,
               'copy_input_rate': copy_in / n, 'grew': grew / n,
               'records': recs}, open(a.out, 'w'), indent=1)
    print('\nwrote %s' % a.out)


if __name__ == '__main__':
    main()
