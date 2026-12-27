#!/usr/bin/env python3
"""DIAGNOSTIC CONDITIONAL LIKELIHOOD: does the plan change the product's likelihood?

TEACHER-FORCED ONLY. No generation, no sampling, no decoding budget. One forward pass per
(query, condition) over a FIXED reference product, using the EXISTING M3-M generator checkpoint.

THIS IS NOT AUTONOMOUS GENERATION PERFORMANCE AND MUST NEVER BE REPORTED AS IT. The two have
already diverged once in this project: validation cross-entropy plateaued while the question of
whether generation kept improving was never tested, and every checkpoint selection rests on the
untested assumption that one predicts the other. A conditional-likelihood gain is evidence that
the model CONDITIONS on the plan. It is not evidence that it designs better molecules.

FOUR CONDITIONS, identical reference products and matched queries throughout:

    gold        the literature plan for this pair
    autonomous  the plan M3-R generated for this query (model's own reasoning)
    shuffled    a plan from a DIFFERENT query -- the permutation null, a derangement
    empty       no plan text at all -- the floor

MEASURED: mean negative log-likelihood PER PRODUCT TOKEN, over the product field's token span
only. Prompt tokens are not scored; including them would dilute the contrast with text that is
identical across conditions by construction, and the dilution would scale with prompt length.

PAIRED DIFFERENCES WITH UNCERTAINTY, clustered on the PUBLICATION. Queries from one publication
are not independent, and per-query resampling would understate the interval.

THE CONTROL THAT DECIDES WHETHER THE RESULT MEANS ANYTHING. A plan that NAMES the product is not
testing conditioning -- it is testing copying, and it would produce a large, clean, meaningless
gold-over-shuffled gap. Every plan is screened for product-revealing content and the headline is
computed on the SCREENED subset, with the unscreened figure printed beside it so the size of the
correction is visible rather than hidden.
"""
import argparse, json, os, random, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

CONDITIONS = ('gold', 'autonomous', 'shuffled', 'empty')


def canon(s):
    try:
        from rdkit import Chem, RDLogger
        # The screen canonicalizes every plan token, so most inputs are ordinary English words
        # and RDKit prints a parse error for each. Left on, a real run's log is unreadable and
        # the genuine messages are buried.
        RDLogger.DisableLog('rdApp.*')
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m) if m else None
    except Exception:
        return None


def reveals_product(plan_text, product_smiles):
    """Does the plan give the answer away?

    Three ways a plan can reveal the product, each checked rather than assumed absent:
      1. the product SMILES appears verbatim
      2. its CANONICAL form appears (a different writing of the same molecule)
      3. a long SMILES-shaped substring of the plan canonicalizes to the product

    Returns (bool, reason). A plan with no text cannot reveal anything, which is why `empty`
    is always screened as clean rather than skipped -- skipping would remove it from the
    denominator and change the matched population between conditions.
    """
    if not plan_text:
        return False, 'no_plan_text'
    if not product_smiles:
        return False, 'no_product_to_reveal'
    if product_smiles in plan_text:
        return True, 'verbatim_product_smiles'
    cp = canon(product_smiles)
    if cp and cp in plan_text:
        return True, 'canonical_product_smiles'
    # Any whitespace token that CANONICALIZES to the product, at length >= 3.
    #
    # A 12-character threshold was the first attempt and it FAILED on a real case: 'OCC' is
    # 'CCO' written differently, so a short product named in another valid SMILES form escaped
    # every check and scored as clean. Caught by testing the screen rather than assuming it.
    #
    # The threshold is deliberately loose, and it errs toward FALSE POSITIVES: wrongly screening
    # a clean plan only costs statistical power, while admitting one revealing plan corrupts the
    # contrast the diagnostic exists to measure. Every exclusion carries its reason, so a false
    # positive is auditable rather than invisible.
    for tok in re.split(r'\s+', plan_text):
        tok = tok.strip('.,;:()[]"\'')
        if len(tok) < 3:
            continue
        ct = canon(tok)
        if ct and cp and ct == cp:
            return True, 'token_canonicalizes_to_product'
    for tok in re.findall(r'[A-Za-z0-9@+\-\[\]\(\)=#$%/\\.]{12,}', plan_text):
        ct = canon(tok)
        if ct and cp and ct == cp:
            return True, 'smiles_shaped_substring_canonicalizes_to_product'
    return False, 'clean'


def paired_bootstrap(by_pub, b=20000, seed=20261227):
    """Publication-clustered paired bootstrap over per-publication mean differences."""
    import statistics as st
    rng = random.Random(seed)
    pubs = sorted(by_pub)
    if len(pubs) < 3:
        return None
    per = [sum(by_pub[p]) / len(by_pub[p]) for p in pubs]
    n = len(per)
    means = sorted(sum(per[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return {'mean': sum(per) / n, 'lo': means[int(0.025 * b)], 'hi': means[int(0.975 * b)],
            'n_publications': n, 'excludes_zero':
                bool(means[int(0.025 * b)] > 0 or means[int(0.975 * b)] < 0)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--adapter', required=True, help='the EXISTING M3-M generator checkpoint')
    ap.add_argument('--records', required=True, help='dev panel: gold plans + reference products')
    ap.add_argument('--autonomous-plans', default=None,
                    help='JSON of {query_id: {hypothesis, strategy}} from M3-R. ABSENT means '
                         'the autonomous condition is reported UNAVAILABLE, never as zero.')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=20261227)
    ap.add_argument('--max-queries', type=int, default=0)
    a = ap.parse_args(argv)

    import torch
    from sarsmith_model.backbone import load_backbone          # noqa
    from sarsmith_model.tasks import Record, render_prompt_body, render_completion
    from sarsmith_model.plan_intervention import assign_plans

    rows = [json.loads(l) for l in open(a.records) if l.strip()]
    rows = [r for r in rows if r.get('hypothesis') and r.get('strategy') and r.get('product')]
    if a.max_queries:
        rows = rows[:a.max_queries]
    recs = [Record(parent_smiles=r['parent_smiles'], objective=r['objective'],
                   hypothesis=r['hypothesis'], strategy=r['strategy'], product=r['product'],
                   paper_id=r.get('paper_id'), pair_uid=r.get('pair_uid'),
                   plan_id=r.get('plan_id')) for r in rows]
    auto = json.load(open(a.autonomous_plans)) if a.autonomous_plans else None

    shuf = assign_plans(recs, 'shuffled', seed=a.seed)
    model, tok = load_backbone(a.model, adapter_path=a.adapter)
    model.eval()

    out = []
    for i, rec in enumerate(recs):
        plans = {
            'gold': (rec.hypothesis, rec.strategy),
            'shuffled': (shuf[i].hypothesis, shuf[i].strategy),
            'empty': ('', ''),
        }
        if auto is not None:
            k = rec.pair_uid
            plans['autonomous'] = ((auto.get(k) or {}).get('hypothesis'),
                                   (auto.get(k) or {}).get('strategy'))
        row = {'pair_uid': rec.pair_uid, 'paper_id': rec.paper_id, 'nll': {}, 'screen': {}}
        for cond, (h, s) in plans.items():
            if h is None or s is None:
                # ABSENT, not zero: a missing autonomous plan must not score as a bad one.
                row['nll'][cond] = None
                row['screen'][cond] = 'plan_unavailable'
                continue
            rev, why = reveals_product('%s %s' % (h, s), rec.product)
            row['screen'][cond] = why
            r2 = Record(parent_smiles=rec.parent_smiles, objective=rec.objective,
                        hypothesis=h, strategy=s, product=rec.product)
            prompt = render_prompt_body(r2, 'M3-M')
            completion, spans = render_completion(r2, 'M3-M')
            pid = tok(prompt, return_tensors='pt')
            full = tok(prompt + completion, return_tensors='pt')
            n_prompt = pid['input_ids'].shape[1]
            with torch.no_grad():
                logits = model(**{k2: v.to(model.device) for k2, v in full.items()}).logits
            ids = full['input_ids'].to(logits.device)
            lp = torch.log_softmax(logits[:, :-1].float(), -1)
            tgt = ids[:, 1:]
            tokll = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)[0]
            # PRODUCT TOKENS ONLY: everything before the completion is identical across
            # conditions except the plan itself, and scoring it would dilute the contrast.
            prod = tokll[n_prompt - 1:]
            row['nll'][cond] = float(-prod.mean().item()) if prod.numel() else None
            row['n_product_tokens'] = int(prod.numel())
        out.append(row)
        if (i + 1) % 25 == 0:
            print('[nll] %d/%d' % (i + 1, len(recs)), flush=True)

    res = {'n_queries': len(out), 'conditions': list(CONDITIONS),
           'adapter': a.adapter, 'records': a.records,
           'autonomous_available': auto is not None,
           'measurement': 'mean NLL per PRODUCT token, teacher-forced',
           'NOT_A_GENERATION_RESULT': (
               'This is diagnostic conditional likelihood. It is evidence about whether the '
               'model CONDITIONS on the plan, not about whether it designs better molecules. '
               'Autonomous generation performance is a separate measurement and the two have '
               'already diverged once in this project.'),
           'rows': out}

    for base in ('shuffled', 'empty'):
        for cond in ('gold', 'autonomous'):
            for screened in (True, False):
                bp = {}
                for r in out:
                    x, y = r['nll'].get(cond), r['nll'].get(base)
                    if x is None or y is None:
                        continue
                    if screened and r['screen'].get(cond) not in ('clean', 'no_plan_text'):
                        continue
                    bp.setdefault(r['paper_id'], []).append(y - x)   # >0 = plan HELPS
                st = paired_bootstrap(bp) if bp else None
                res.setdefault('contrasts', {})['%s_vs_%s%s' % (
                    cond, base, '_SCREENED' if screened else '_unscreened')] = (
                    st or {'status': 'no_population',
                           'note': 'no query had both conditions measured'})
    json.dump(res, open(a.out, 'w'), indent=1, sort_keys=True)
    print('wrote %s' % a.out)
    for k, v in sorted(res.get('contrasts', {}).items()):
        if isinstance(v, dict) and 'mean' in v:
            print('  %-34s %+0.4f [%+0.4f,%+0.4f] pubs=%d excl0=%s'
                  % (k, v['mean'], v['lo'], v['hi'], v['n_publications'], v['excludes_zero']))
        else:
            print('  %-34s %s' % (k, v.get('status')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
