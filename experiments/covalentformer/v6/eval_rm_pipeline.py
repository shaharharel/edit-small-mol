#!/usr/bin/env python3
"""Score the R -> M architecture end to end, in rows that drop straight into section 3's big table.

    # the architecture result: R proposes, M builds
    python eval_rm_pipeline.py --arm-kind pipeline --k 8 \
        --r-adapter /mnt/aigpu/covf_rm/chemdfm_R_14k/adapter \
        --m-adapter /mnt/aigpu/covf_rm/chemdfm_M_14k/adapter \
        --out runs/rm_pipeline

    # the two controls that make the pipeline number readable, same M checkpoint
    python eval_rm_pipeline.py --arm-kind oracle   --m-adapter .../adapter --out runs/rm_oracle
    python eval_rm_pipeline.py --arm-kind mismatch --m-adapter .../adapter --out runs/rm_mismatch

    # R alone, prose only
    python eval_rm_pipeline.py --arm-kind r_only --r-adapter .../adapter --out runs/rm_r_only

WHY THIS FILE EXISTS RATHER THAN A FLAG ON eval_sft.py. eval_sft scores ONE model emitting
`<sentence>\\nSMILES: <mol>` in one pass. The whole point of R -> M is that two models each emit half
of that, and the molecule is conditioned on the sentence the FIRST model actually produced -- which
is not in any corpus, so it cannot be a stored prompt. The generation loop is therefore different in
kind, not in configuration.

THE OUTPUT IS DELIBERATELY THE SINGLE-NETWORK SHAPE. Each row's R sentence and M molecule are
re-joined into `<sentence>\\nSMILES: <mol>` and handed to eval_sft.score() unchanged. Nothing is
reimplemented: groundedness, selectivity, validity, echo and format compliance are computed by the
same code that produced every existing row of the big table, so a new row means exactly what the old
ones mean. It also sidesteps M's extraction problem for free -- M's prompt ENDS in `SMILES:`, so its
raw completion is a bare molecule with no marker, and eval_sft's `extract_smiles` would fall through
to `last_line` and score format_compliance 0.000 on every row. Reassembling the canonical shape is
not a workaround for that bug; it is what the pipeline's output actually is.

THREE THINGS THIS GETS RIGHT THAT ARE EASY TO GET WRONG SILENTLY
----------------------------------------------------------------
R IS SAMPLED, NEVER DECODED GREEDILY. R's prompt holds the input and its pocket but not the
analogue, so one input with k analogues is one prompt with k different correct sentences: 2,489 train
prompts carry >1 gold, covering 92% of rows, and in val 38 of 203 prompts do. Greedy decoding of a
~3.5-modal conditional returns the hedged average of the modes, which is the exact failure the split
exists to remove -- section 8.3 measured it, forcing R's own greedy sentence on all 8 samples scored
0.016, WORSE than free-running 0.188, because it destroyed rationale diversity. `--k 1 --greedy` is
available only to reproduce that negative control.

R IS SCORED MULTI-REFERENCE. A val prompt's references are every gold sentence sharing that prompt,
and sentence metrics take the max over them. Against a single reference a correct alternative
rationale scores as a miss, and R would be punished for the diversity it is for.

ONE ROW PER PAIR REACHES THE BIG TABLE. `metrics()` keys on the 262 val pairs and takes n as the
number of rows, so k samples per pair would silently redefine uniqueness and validity against a
denominator 8x larger than every published row. generations.jsonl therefore carries sample 0 only --
one honest first draw per pair. The k-sample file sits beside it for recovery@k, and the best-of-k
file is written separately and labelled, because selecting the best of 8 against the reference is an
ORACLE: nothing at inference time knows which sample was best.
"""
import argparse
import json
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sft_data import load_rows_jsonl, residue_tokens          # noqa: E402
import train_sft                                              # noqa: E402
from train_sft import (CFG, MODELS, build_tokenizer,          # noqa: E402
                       load_model, set_special_ids)
from eval_sft import canon, extract_sentence, score, reference_ceiling   # noqa: E402

MARK = '\nSMILES:'


def load_adapter(model, path):
    """Active, not merged. merge_and_unload() folds BA into W and rounds to bf16's ~8 mantissa
    bits, which training never did -- on v4's checkpoint that moved reward by 0.080."""
    from peft import PeftModel
    return PeftModel.from_pretrained(model, path)


@torch.no_grad()
def gen_batch(model, tok, prompts, device, max_new, do_sample, temperature, top_p, seed):
    """One completion per prompt. Batch 1: the prompts differ in length by hundreds of tokens and
    left-padding a 14B decoder for a handful of rows buys nothing but a chance to get the mask
    wrong."""
    outs = []
    for i, p in enumerate(prompts):
        if do_sample:
            # Per-row seed, so a row's sample j is reproducible without regenerating the rows
            # before it, and so two arms sharing a seed do not share a sampling trajectory.
            torch.manual_seed(seed * 100003 + i)
        ids = torch.tensor([tok(p, add_special_tokens=True)['input_ids']], device=device)
        kw = dict(max_new_tokens=max_new, pad_token_id=train_sft.PAD_ID,
                  eos_token_id=train_sft.EOS_ID)
        if do_sample:
            kw.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            kw.update(do_sample=False)
        g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
        outs.append(tok.decode(g[0][ids.shape[1]:], skip_special_tokens=True))
    return outs


def sentence_only(text):
    """R's completion is prose by construction, but a checkpoint can still emit a SMILES line --
    R's instruction asks it not to, and whether it obeys is a measurement, not an assumption. Any
    such line is cut here and counted separately."""
    s = extract_sentence(text)
    return ' '.join(s.split()).strip()


def tok_f1(a, b):
    """Unigram F1 on lower-cased word tokens. A crude sentence overlap, used ONLY to rank which of
    a prompt's several golds a generated sentence is closest to. It is not reported as a quality
    metric: the chemist-facing judgement of a rationale is the blind panel, and no n-gram score has
    ever tracked it in this programme."""
    A, B = a.lower().split(), b.lower().split()
    if not A or not B:
        return 0.0
    import collections
    ca, cb = collections.Counter(A), collections.Counter(B)
    ov = sum((ca & cb).values())
    if not ov:
        return 0.0
    p, r = ov / len(A), ov / len(B)
    return 2 * p * r / (p + r)


def r_sentence_metrics(rows, sents, golds_by_prompt):
    """Sentence-side scoring for R, multi-reference.

    `groundedness` and `selectivity` are recomputed here rather than taken from score(), because
    score() reads them off a reassembled completion and R has no molecule to reassemble with. The
    definitions are identical: groundedness is named residues that appear in that pair's own contact
    table, selectivity is overlap with the residues the reference sentence names -- except that
    selectivity is maxed over the prompt's golds.
    """
    g_hit = g_tot = n_named = 0
    sel, f1, emitted_smiles = [], [], 0
    for r, s in zip(rows, sents):
        if MARK.strip() in (r.get('_raw') or ''):
            emitted_smiles += 1
        named = residue_tokens(s)
        tbl = set(r['table_residues'])
        if named:
            n_named += 1
            g_hit += sum(1 for x in named if x in tbl)
            g_tot += len(named)
        refs = golds_by_prompt.get(r['prompt']) or [r['reference_sentence']]
        best_sel, best_f1 = None, 0.0
        for ref in refs:
            rres = residue_tokens(ref)
            if rres and named is not None:
                v = len(named & rres) / len(rres)
                best_sel = v if best_sel is None else max(best_sel, v)
            best_f1 = max(best_f1, tok_f1(s, ref))
        if best_sel is not None:
            sel.append(best_sel)
        f1.append(best_f1)
    m = lambda x: round(statistics.mean(x), 4) if x else None   # noqa: E731
    return {'n_rows': len(rows),
            'sentences_naming_a_residue': round(n_named / len(rows), 4) if rows else None,
            'grounded': round(g_hit / g_tot, 4) if g_tot else None,
            'selectivity_multiref': m(sel),
            'token_f1_multiref': m(f1),
            'n_references_per_prompt': round(
                statistics.mean([len(golds_by_prompt.get(r['prompt'], [1])) for r in rows]), 2)
            if rows else None,
            'rows_emitting_a_smiles_line': emitted_smiles}


def recovery_at_k(samples_by_pair, ref_by_pair):
    """Fraction of pairs where ANY of the k samples canonically equals the crystallised analogue.

    This is section 8.3's "recovery EXACT" column, so the figures it must be compared against
    are 0.078 free running, 0.453 with the chemists' sentence forced, 0.000 with a mismatched
    one and 0.016 with its own greedy sentence.

    NOT 0.188/0.703, which this docstring used to quote. Those are 8.3's "recovery NEAR"
    column, and comparing this metric against them understates the arm by a factor of about
    2.4 -- an error that was actually made when the first pipeline result came in and read as
    16x worse than the joint network rather than roughly 2x. Both columns exist in 8.3; only
    one of them is this.

    Reported at every k up to the k generated, so the curve is visible rather than one point.
    """
    ks = sorted({len(v) for v in samples_by_pair.values()})
    kmax = max(ks) if ks else 0
    out = {}
    for k in range(1, kmax + 1):
        hit = tot = 0
        for pair, smis in samples_by_pair.items():
            ref = ref_by_pair.get(pair)
            if not ref:
                continue
            tot += 1
            hit += any(s and s == ref for s in smis[:k])
        out['recovery_at_%d' % k] = round(hit / tot, 4) if tot else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm-kind', dest='arm_kind', required=True,
                    choices=['pipeline', 'oracle', 'mismatch', 'r_only'],
                    help='pipeline: R proposes then M builds. oracle: the chemists sentence into '
                         'M, reproducing 8.3 upper bound. mismatch: another pair sentence into M, '
                         'reproducing 8.3 floor. r_only: R prose scored alone.')
    ap.add_argument('--model', default='chemdfm', choices=sorted(MODELS))
    ap.add_argument('--arm', default='pocket', choices=['pocket', 'blind'])
    ap.add_argument('--r-adapter', dest='r_adapter', default=None)
    ap.add_argument('--m-adapter', dest='m_adapter', default=None)
    ap.add_argument('--r-data', dest='r_data', default='sft_out_R_14k')
    ap.add_argument('--src-data', dest='src_data', default='sft_out_g3g4_intent_int_ext',
                    help="the single-network corpus. M's prompt is built from ITS prompt, not from "
                         "R's: build_rm_corpora swaps the two SMILES-demanding instruction clauses "
                         'out for R, and M must keep them to stay byte-identical to the 8.3 probe.')
    ap.add_argument('--split', default='val')
    ap.add_argument('--k', type=int, default=8, help='samples per prompt from R')
    ap.add_argument('--greedy', action='store_true',
                    help='decode R greedily. A NEGATIVE CONTROL only -- 8.3 measured this at 0.016 '
                         'against 0.078 free-running exact. Forces --k 1.')
    ap.add_argument('--temperature', type=float, default=0.9)
    ap.add_argument('--top-p', dest='top_p', type=float, default=0.95)
    ap.add_argument('--max-new-sentence', dest='max_new_sentence', type=int, default=192)
    ap.add_argument('--max-new-smiles', dest='max_new_smiles', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    if a.greedy:
        a.k = 1
    if a.arm_kind in ('pipeline', 'r_only') and not a.r_adapter:
        ap.error('--r-adapter is required for %s' % a.arm_kind)
    if a.arm_kind != 'r_only' and not a.m_adapter:
        ap.error('--m-adapter is required for %s' % a.arm_kind)
    # oracle and mismatch read their sentence from the corpus, so sampling R is meaningless there
    # and k>1 would just regenerate the same molecule k times under different seeds.
    if a.arm_kind in ('oracle', 'mismatch'):
        a.k = 1
    os.makedirs(a.out, exist_ok=True)

    src = load_rows_jsonl(os.path.join(a.src_data, 'sft_%s.jsonl' % a.arm), a.arm, split=a.split)
    rrows = load_rows_jsonl(os.path.join(a.r_data, 'sft_%s.jsonl' % a.arm), a.arm, split=a.split)
    # `pair` is NOT unique in this corpus overall -- 2,285 train rows share one with another row,
    # and an earlier verification that keyed on it silently collapsed 2,399 rows into false
    # mismatches. It IS unique within val, which is what makes the join below sound, so assert that
    # rather than trusting it.
    if len({r['pair'] for r in src}) != len(src):
        raise ValueError('pair is not unique in %s split of %s; cannot join R to source by pair'
                         % (a.split, a.src_data))
    by_pair = {r['pair']: r for r in src}
    if {r['pair'] for r in rrows} != set(by_pair):
        raise ValueError('R and source corpora cover different pairs on split %s' % a.split)
    rrows.sort(key=lambda r: r['pair'])
    if a.limit:
        rrows = rrows[:a.limit]

    # Every gold sentence sharing a prompt is a reference for that prompt.
    golds = {}
    for r in load_rows_jsonl(os.path.join(a.r_data, 'sft_%s.jsonl' % a.arm), a.arm, split=a.split):
        golds.setdefault(r['prompt'], []).append(r['completion'])

    set_special_ids(a.model)
    tok = build_tokenizer(MODELS[a.model], a.model)
    base = load_model(MODELS[a.model], CFG['bf16'], device_map='cuda')
    device = next(base.parameters()).device

    # ---- stage R: sentences -------------------------------------------------------------------
    sent_samples = {}           # pair -> [sentence, ...]
    raw_r = {}
    if a.arm_kind in ('pipeline', 'r_only'):
        model = load_adapter(base, a.r_adapter)
        model.eval(); model.config.use_cache = True
        for j in range(a.k):
            outs = gen_batch(model, tok, [r['prompt'] for r in rrows], device,
                             a.max_new_sentence, not a.greedy, a.temperature, a.top_p, a.seed + j)
            for r, text in zip(rrows, outs):
                sent_samples.setdefault(r['pair'], []).append(sentence_only(text))
                raw_r.setdefault(r['pair'], []).append(text)
        # Unload R before M. Two 14B adapter stacks on one 40GB card is not worth the risk of an
        # OOM eight hours into a queue.
        model = model.unload()
        del model
        torch.cuda.empty_cache()
    elif a.arm_kind == 'oracle':
        for r in rrows:
            sent_samples[r['pair']] = [r['completion']]
    elif a.arm_kind == 'mismatch':
        # Rotate by one over pairs sorted by name: every row gets a sentence that is a real
        # chemist's sentence for a DIFFERENT input. 8.3 measured this at 0.000 recovery, and it is
        # the control that shows the molecule head follows the sentence rather than the pocket.
        order = [r['pair'] for r in rrows]
        for i, r in enumerate(rrows):
            sent_samples[r['pair']] = [by_pair[order[(i + 1) % len(order)]]['completion']
                                       .split(MARK)[0].rstrip()]

    # ---- stage M: molecules -------------------------------------------------------------------
    mol_samples = {}
    if a.arm_kind != 'r_only':
        model = load_adapter(base, a.m_adapter)
        model.eval(); model.config.use_cache = True
        for j in range(a.k):
            prompts, keys = [], []
            for r in rrows:
                s = sent_samples[r['pair']][j] if j < len(sent_samples[r['pair']]) else None
                if s is None:
                    continue
                # Byte-identical to build_rm_corpora's M prompt and to 8.3's forced prefix.
                prompts.append('%s%s%s' % (by_pair[r['pair']]['prompt'], s, MARK))
                keys.append(r['pair'])
            outs = gen_batch(model, tok, prompts, device, a.max_new_smiles,
                             False, a.temperature, a.top_p, a.seed + j)
            for pair, text in zip(keys, outs):
                mol_samples.setdefault(pair, []).append(text.strip().split('\n')[0].strip())

    # ---- reassemble into the single-network shape and score with the shared scorer ------------
    def row_for(pair, j):
        s = sent_samples[pair][j] if j < len(sent_samples.get(pair, [])) else ''
        if a.arm_kind == 'r_only':
            return s
        mol = mol_samples.get(pair, [])
        m = mol[j] if j < len(mol) else ''
        return '%s%s %s' % (s, MARK, m)

    ordered = [r for r in rrows]
    nsamp = max((len(v) for v in sent_samples.values()), default=0)

    # one row per pair -> the big table
    first = [row_for(r['pair'], 0) for r in ordered]
    summary, recs = score([by_pair[r['pair']] for r in ordered], first)
    with open(os.path.join(a.out, 'generations.jsonl'), 'w') as f:
        for x in recs:
            f.write(json.dumps(x) + '\n')

    # every sample -> recovery@k and diversity
    with open(os.path.join(a.out, 'generations_samples.jsonl'), 'w') as f:
        for j in range(nsamp):
            rows_j = [by_pair[r['pair']] for r in ordered]
            _, recs_j = score(rows_j, [row_for(r['pair'], j) for r in ordered])
            for x, r in zip(recs_j, ordered):
                x['sample_index'] = j
                x['r_raw'] = (raw_r.get(r['pair']) or [None] * nsamp)[j] if raw_r else None
                f.write(json.dumps(x) + '\n')

    ref_by_pair = {r['pair']: canon(by_pair[r['pair']]['analogue_smiles']) for r in ordered}
    can_by_pair = {}
    for j in range(nsamp):
        for r in ordered:
            txt = row_for(r['pair'], j)
            from eval_sft import extract_smiles
            s, _ = extract_smiles(txt)
            can_by_pair.setdefault(r['pair'], []).append(canon(s))

    summary.update({'arm_kind': a.arm_kind, 'model': a.model, 'arm': a.arm, 'split': a.split,
                    'k': a.k, 'greedy_R': bool(a.greedy), 'temperature': a.temperature,
                    'top_p': a.top_p, 'seed': a.seed,
                    'r_adapter': a.r_adapter, 'm_adapter': a.m_adapter,
                    'r_data': a.r_data, 'src_data': a.src_data,
                    'val_is_model_selection_not_held_out': True})
    summary.update(recovery_at_k(can_by_pair, ref_by_pair))
    summary['reference_ceiling'] = reference_ceiling([by_pair[r['pair']] for r in ordered])
    if a.arm_kind in ('pipeline', 'r_only'):
        for r, pair in zip(ordered, [r['pair'] for r in ordered]):
            r['_raw'] = (raw_r.get(pair) or [''])[0]
        summary['R_sentence'] = r_sentence_metrics(
            ordered, [sent_samples[r['pair']][0] for r in ordered], golds)

    json.dump(summary, open(os.path.join(a.out, 'eval_rm_summary.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != 'extraction_methods'}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
