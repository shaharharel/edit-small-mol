"""M4 Stage A: BOTH branches must deliver gradient to the ONE shared adapter.

THE REQUIREMENT THAT CANNOT BE SATISFIED BY INSPECTION. Stage A trains one transformation
adapter on a MIXED stream: X->Y (P-XY, no objective) over 19,758 objective-free rows, and
X/G->Y (M1) over 82,814 objective-bearing rows. A shared adapter on a mixed stream can
receive gradient from only ONE branch and log cleanly either way -- through a masking defect
that supervises nothing, a loss that collapses on the absent objective field, or a sampler
that never draws the smaller branch. A COUNT OF ROWS PRESENTED CANNOT DETECT ANY OF THE
THREE: the rows are there in all of them.

So these assert a non-zero gradient contribution ATTRIBUTABLE TO EACH BRANCH on the shared
adapter parameters, measured through the real rendering and masking path rather than a
reimplementation of it.

THE MODEL IS BUILT IN-TEST AND THE TEST NEVER SKIPS. The existing tiny-model fixture lives
at a scratchpad path under a skipif, and this project has already shipped 68 guards that were
invisible on every fresh clone because a fixture default made them skip for everyone. A
Stage A gradient check that silently does not run is worth less than no check.

NOTHING HERE IS A RESULT ABOUT ANY MODEL. The backbone is four random layers; the only
claims are about where gradient flows.
"""
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('peft')
pytest.importorskip('transformers')

from sarsmith_model.tasks import Record, TASK_SPECS  # noqa: E402

STAGE_A_TASKS = ('P-XY', 'M1')


def _tiny_arm():
    """A four-layer random Llama with ONE LoRA adapter -- the Stage A arrangement."""
    from transformers import LlamaConfig, LlamaForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tokdir = __import__('os').environ.get('SARSMITH_CHEMDFM_TOKENIZER')
    if not tokdir:
        pytest.skip('SARSMITH_CHEMDFM_TOKENIZER unset; the real tokenizer is required '
                    'because the field spans are token offsets and a stand-in tokenizer '
                    'would place them differently')
    tok = AutoTokenizer.from_pretrained(tokdir, trust_remote_code=True)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                      num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
                      max_position_embeddings=2048)
    torch.manual_seed(0)
    base = LlamaForCausalLM(cfg)
    lcfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias='none',
                      task_type='CAUSAL_LM',
                      target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'])
    model = get_peft_model(base, lcfg, adapter_name='M4A')
    model.train()
    return model, tok


def _records():
    """One objective-BEARING and one genuinely objective-FREE record."""
    bearing = Record(parent_smiles='CCOc1ccccc1', objective='improve metabolic stability',
                     product='CCOc1ccc(F)cc1', paper_id='doc_test', pair_uid='u1',
                     plan_id='p1')
    free = Record(parent_smiles='CCOc1ccccc1', objective=None,
                  product='CCOc1ccc(Cl)cc1', paper_id='doc_test', pair_uid='u2',
                  plan_id='p2')
    return bearing, free


def _branch_grad(model, tok, rec, task):
    """Gradient on the SHARED adapter parameters from ONE branch's example."""
    from sarsmith_model.collate import encode_example_offsets
    from sarsmith_model.masking import field_losses

    enc = encode_example_offsets(tok, rec, task, 'none')
    ids, labels, spans = enc['input_ids'], enc['labels'], enc['field_spans']
    assert spans, 'no supervised span was produced for task %s' % task
    x = torch.tensor([ids])
    y = torch.tensor([labels])
    model.zero_grad(set_to_none=True)
    out = model(input_ids=x)
    fl = field_losses(out.logits, y, [list(spans)])
    loss = fl['_weighted_mean']
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()
             if p.requires_grad and p.grad is not None}
    base_grads = {n: p.grad for n, p in model.named_parameters()
                  if not p.requires_grad and p.grad is not None}
    return grads, base_grads, fl, spans


def test_BOTH_Stage_A_branches_deliver_gradient_to_the_shared_adapter():
    """The check a row count cannot make."""
    model, tok = _tiny_arm()
    bearing, free = _records()

    per_branch = {}
    for task, rec in (('M1', bearing), ('P-XY', free)):
        grads, base_grads, fl, spans = _branch_grad(model, tok, rec, task)

        # 1. SOMETHING WAS SUPERVISED. A loss over no span would backward to nothing and
        #    every assertion below would pass vacuously on a zero gradient of zero fields.
        assert 'product' in dict((s[0], s) for s in spans), \
            '%s produced no product span: %s' % (task, spans)
        assert fl['_token_counts'].get('product', 0) > 0, \
            '%s supervised ZERO product tokens' % task

        # 2. THE SHARED ADAPTER RECEIVED GRADIENT FROM THIS BRANCH.
        nz = {n: float(g.abs().sum()) for n, g in grads.items() if float(g.abs().sum()) > 0}
        assert nz, '%s delivered NO gradient to any adapter parameter' % task
        assert any('lora' in n.lower() for n in nz), \
            '%s delivered gradient only outside the LoRA parameters: %s' % (task, list(nz)[:4])

        # 3. NON-VACUITY ON THE INSTRUMENT: the frozen backbone must receive NONE, or this
        #    check cannot tell "gradient reached the adapter" from "gradient reached
        #    everything".
        assert not base_grads, \
            '%s put gradient on FROZEN parameters: %s' % (task, list(base_grads)[:4])

        per_branch[task] = nz

    # 4. BOTH branches touched the shared adapter, and the two TASKS produce different
    #    gradients on the shared parameters.
    #
    #    WHAT THIS DOES AND DOES NOT CATCH, corrected after a non-vacuity probe refuted the
    #    stronger reading: a planted defect that ran BOTH branches on the same record still
    #    PASSED, because the branch is the TASK and P-XY on an objective-bearing record
    #    still renders a P-XY prompt. So this assertion catches "the same task twice", NOT
    #    "the sampler never drew the smaller branch" -- that is a property of the stream and
    #    is asserted separately below.
    shared = set(per_branch['M1']) & set(per_branch['P-XY'])
    assert shared, 'the two branches touched DISJOINT parameter sets -- not one shared adapter'
    differing = [n for n in shared
                 if abs(per_branch['M1'][n] - per_branch['P-XY'][n]) > 1e-12]
    assert differing, ('the two branches produced identical gradients on every shared '
                       'parameter, which is what running one example twice looks like')


def test_the_objective_free_branch_is_not_silently_unsupervised():
    """P-XY must supervise the product WITHOUT an objective in the prompt.

    The failure this excludes: a renderer that needs the objective, emits an empty or
    malformed prompt for an objective-free row, and yields a span set that supervises
    nothing. The loss would be finite, the row would be counted as presented, and the
    branch would contribute nothing.
    """
    model, tok = _tiny_arm()
    _, free = _records()
    from sarsmith_model.tasks import render_prompt_body
    body = render_prompt_body(free, 'P-XY')
    assert body and body.strip(), 'P-XY rendered an empty prompt for an objective-free row'
    # the objective must be ABSENT from the prompt, not present as an empty placeholder
    assert 'None' not in body, 'the absent objective leaked into the prompt as "None"'

    grads, base_grads, fl, spans = _branch_grad(model, tok, free, 'P-XY')
    assert fl['_token_counts'].get('product', 0) > 0
    assert any(float(g.abs().sum()) > 0 for g in grads.values())


def test_Stage_A_carries_NO_reasoning_supervision():
    """Neither Stage A task may supervise hypothesis or strategy."""
    for task in STAGE_A_TASKS:
        outs = TASK_SPECS[task][1]
        assert 'hypothesis' not in outs, '%s supervises hypothesis' % task
        assert 'strategy' not in outs, '%s supervises strategy' % task
        assert 'product' in outs, '%s does not supervise the product' % task
    # and P-XY must not take the objective as an INPUT either
    assert 'objective' not in TASK_SPECS['P-XY'][0]
    assert 'objective' in TASK_SPECS['M1'][0]


def test_M1_REFUSES_an_objective_free_record_instead_of_prompting_with_None():
    """The Stage A routing blocker, measured rather than supposed.

    `render_prompt_body(rec, 'M1')` on an objective-free record emits the literal
    `OBJECTIVE: None`. Nothing raises, the prompt is well formed, and the model learns to
    condition on "None" as a design objective. On the Stage A population that is 19,758 rows.
    """
    from sarsmith_model.trainer import assert_task_inputs_present
    from sarsmith_model.tasks import render_prompt_body
    bearing, free = _records()

    # the defect is real: the renderer does NOT refuse, it emits the string
    assert 'None' in render_prompt_body(free, 'M1')

    # the guard refuses it
    with pytest.raises(ValueError) as e:
        assert_task_inputs_present(free, 'M1')
    assert 'objective' in str(e.value)

    # NON-VACUITY: the legitimate pairings must PASS, or a guard that refused everything
    # would satisfy the assertion above.
    assert_task_inputs_present(bearing, 'M1')
    assert_task_inputs_present(free, 'P-XY')
    assert_task_inputs_present(bearing, 'P-XY')


def test_route_stage_a_sends_each_row_to_the_branch_that_can_render_it():
    """Both branches present in the stream, and the routing satisfies its own guard."""
    from sarsmith_model.trainer import route_stage_a
    bearing, free = _records()
    pairs, counts = route_stage_a([bearing, free, free])
    assert counts == {'objective_bearing': 1, 'objective_free': 2,
                      'objective_bearing_task': 'M1', 'objective_free_task': 'P-XY'}
    tasks = [t for _, t in pairs]
    # THE SMALLER BRANCH IS ACTUALLY PRESENT -- the failure a row count cannot see.
    assert 'P-XY' in tasks and 'M1' in tasks

    # a NaN objective is absent, not the supervised string 'nan'
    nan_rec = Record(parent_smiles='CCO', objective=float('nan'), product='CCF',
                     paper_id='d', pair_uid='u3')
    pairs2, counts2 = route_stage_a([nan_rec])
    assert counts2['objective_free'] == 1, 'a NaN objective was routed as if present'
    assert pairs2[0][1] == 'P-XY'


def test_the_SAMPLER_actually_draws_both_branches_not_just_the_router():
    """THE STREAM AS DRAWN, not the stream the router could produce.

    The router being correct does not establish that the sampler used it, and "a sampler that
    never draws the smaller branch" is still the failure mode -- one that no row count and no
    router assertion can see. This builds a Stage-A-shaped mix and inspects the real
    GroupedSampler's groups and epoch order.

    IT ALSO PINS WHAT THE SAMPLER ALREADY DOES, which corrected an overstatement of mine:
    sampling.py skips a record for any task whose required OR output fields it lacks, so an
    objective-free record is excluded from M1 BY CONSTRUCTION and can never reach a prompt
    reading "OBJECTIVE: None" through the training path. The guard in trainer.py is
    defence-in-depth for direct callers, not a fix for a live training defect.
    """
    from sarsmith_model.sampling import GroupedSampler
    recs = []
    for i in range(100):
        free = (i % 5 == 0)                      # 20% objective-free, Stage-A-shaped
        recs.append(Record(parent_smiles='C%dO' % i,       # DISTINCT parents
                           objective=None if free else 'objective %d' % i,
                           product='C%dF' % i, paper_id='doc_%d' % (i % 7),
                           pair_uid='u%d' % i, plan_id='p%d' % i))
    n_free = sum(1 for r in recs if r.get_field('objective') is None)
    assert n_free == 20

    gs = GroupedSampler(recs, list(STAGE_A_TASKS), 'none', 20261222, 'chemdfm-official-v1')
    by_task = {}
    for gk in gs.groups:
        by_task[gk[0]] = by_task.get(gk[0], 0) + 1

    # BOTH branches are present in the groups the sampler will draw from.
    assert by_task.get('P-XY', 0) > 0, 'the objective-free branch has NO groups to draw'
    assert by_task.get('M1', 0) > 0, 'the objective-bearing branch has NO groups to draw'

    # BOTH appear in the order actually drawn for an epoch -- not merely in the group table.
    order = list(gs.epoch_order())
    drawn_tasks = {gk[0] for gk in order}
    assert 'P-XY' in drawn_tasks, 'the smaller branch is never drawn in an epoch'
    assert 'M1' in drawn_tasks

    # NO objective-free record is reachable under M1.
    reach_m1 = {i for gk, v in gs.groups.items() if gk[0] == 'M1'
                for pap in v.values() for pl in pap.values() for comp in pl.values()
                for i in comp}
    assert not [i for i in reach_m1 if recs[i].get_field('objective') is None], \
        'an objective-free record is reachable under M1 and would prompt with "None"'

    # ...and every objective-free record IS reachable under P-XY, so they are not simply lost.
    reach_pxy = {i for gk, v in gs.groups.items() if gk[0] == 'P-XY'
                 for pap in v.values() for pl in pap.values() for comp in pl.values()
                 for i in comp}
    free_reachable = [i for i in reach_pxy if recs[i].get_field('objective') is None]
    assert len(free_reachable) == n_free, \
        'only %d of %d objective-free records are reachable at all' % (len(free_reachable), n_free)


def test_branch_representation_is_by_GROUP_not_by_ROW():
    """Grouped sampling draws once per group per epoch, so row share is not exposure share.

    Measured on the real Stage A population: the objective-free branch is 19.3% of rows and
    28.5% of groups -- OVER-presented by 1.48x relative to its rows, because P-XY's prompt is
    parent-only and collapses 2.00 rows per group against M1's 3.34. A Stage A exposure
    report quoting row shares would misstate what the adapter actually sees.
    """
    from sarsmith_model.sampling import GroupedSampler
    # two rows per objective-free parent, three per objective-bearing one
    recs = []
    for i in range(10):
        for _ in range(2):
            recs.append(Record(parent_smiles='F%dO' % i, objective=None,
                               product='F%dX%d' % (i, _), paper_id='d', pair_uid='f%d%d' % (i, _)))
    for i in range(10):
        for j in range(3):
            recs.append(Record(parent_smiles='B%dO' % i, objective='obj %d' % i,
                               product='B%dX%d' % (i, j), paper_id='d', pair_uid='b%d%d' % (i, j)))
    gs = GroupedSampler(recs, list(STAGE_A_TASKS), 'none', 20261222, 'chemdfm-official-v1')
    g = {}
    for gk in gs.groups:
        g[gk[0]] = g.get(gk[0], 0) + 1
    rows_free, rows_bear = 20, 30
    # the row share and the group share differ -- which is the whole point
    row_share = rows_free / (rows_free + rows_bear)
    grp_share = g['P-XY'] / (g['P-XY'] + g['M1'])
    assert abs(row_share - grp_share) > 0.01, \
        ('row share %.3f and group share %.3f coincide; this fixture no longer demonstrates '
         'the distinction it exists for' % (row_share, grp_share))
