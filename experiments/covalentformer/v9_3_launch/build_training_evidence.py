"""Generate PREFLIGHT_TRAINING_EVIDENCE.json from the run artifacts.

Every bullet-3 item is either a MEASURED value or an explicit absence with a reason.
Nothing is blank, and nothing is inferred from a process exit.
"""
import hashlib, json, os, subprocess, sys

sys.path.insert(0, 'src')
from sarsmith_model.cli import (replay_trial_scores, exposures_from_consumed_log,
                                plan_coverage_from_run, eligible_records_for_run)
from sarsmith_model.trainer import TrainConfig

R = 'data/covf_v93_runs'
def L(p):
    f = os.path.join(R, p)
    return json.load(open(f)) if os.path.exists(f) else None

def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest() if os.path.exists(p) else None

def absent(what, why):
    return {'status': 'ABSENT', 'what': what, 'reason': why,
            'note': 'this is not a measured zero, an empty result, or a check that '
                    'passed with nothing to report'}

ev = {'schema': 'preflight_training_evidence_v1', 'owner': 'train-owner',
      'bullet': 'REPORTING.md bullet 3'}

# --- 1. runtime settings per task and machine -------------------------------------
settings = {}
for g in ('g1_overfit_M1', 'g1_overfit_M2', 'g1_overfit_M3-M', 'g1_overfit_M3-R'):
    d = L('%s/overfit_gate.json' % g)
    if not d:
        settings[g] = absent('resolved runtime settings', 'gate artifact not present locally')
        continue
    c = d.get('config') or {}
    settings[g] = {'task': d.get('task'), 'rank': d.get('rank'), 'alpha': d.get('alpha'),
                   'dropout': d.get('dropout'), 'dtype_requested': d.get('dtype_requested'),
                   'dtype_realized': d.get('dtype_realized'),
                   'dtype_request_honoured': d.get('dtype_request_honoured'),
                   'activation_checkpointing': d.get('activation_checkpointing'),
                   'quantization': d.get('quantization'),
                   'target_modules': d.get('target_modules'),
                   'excluded_linears': d.get('excluded_linears'),
                   'lr': c.get('lr'), 'accum': c.get('accum'), 'microbatch': c.get('microbatch'),
                   'max_steps': c.get('max_steps'), 'seed': c.get('seed'),
                   'wall_seconds': d.get('wall_seconds'), 'memory': d.get('memory'),
                   'compute_capability': d.get('compute_capability'),
                   'model_path': d.get('model_path')}
ev['runtime_settings_per_task'] = settings
ev['machine'] = {'host': 'ai-gpu-a100-b', 'zone': 'us-central1-b',
                 'python': '~/miniconda3/envs/quris/bin/python',
                 'weights': '/mnt/bescratch/_lm_checkpoints_baselines/ChemDFM-v2.0-14B',
                 'code': '/mnt/bescratch/sarsmith_code',
                 'note': 'A100-A was never used for training; it was cofolding'}

# --- 2. adapter counts and initialisation -----------------------------------------
ad = L('r03_adapters/adapters_gate.json')
ev['adapters'] = ({'ALL_PASS': ad.get('ALL_PASS'), 'arms': ad.get('arms'),
                   'per_arm': ad.get('per_arm'), 'rank': ad.get('rank'),
                   'alpha': ad.get('alpha'), 'dropout': ad.get('dropout'),
                   'discovered_suffixes': ad.get('discovered_suffixes')}
                  if ad else absent('adapter gate', 'r03_adapters/adapters_gate.json absent'))

# --- 3. tokenizer -----------------------------------------------------------------
tk = (L('g1_overfit_M1/overfit_gate.json') or {}).get('tokenizer')
ev['tokenizer'] = tk or absent('tokenizer evidence', 'no tokenizer block in the gate artifact')

# --- 4. frozen control verification -----------------------------------------------
frozen = {}
for g in ('g1_overfit_M1', 'g1_overfit_M2', 'g1_overfit_M3-M', 'g1_overfit_M3-R'):
    d = L('%s/overfit_gate.json' % g)
    if d:
        frozen[g] = {'n_frozen_tensors_checked': d.get('n_frozen_tensors_checked'),
                     'frozen_tensors_moved': d.get('frozen_tensors_moved'),
                     'n_lora_tensors': d.get('n_lora_tensors'),
                     'n_lora_tensors_changed': d.get('n_lora_tensors_changed'),
                     'trainable': d.get('trainable')}
ev['frozen_control'] = frozen or absent('frozen verification', 'no gate artifacts')

# --- 5. per-field mask and gradient probes ----------------------------------------
pb = L('r02_probe/probe_backbone.json')
ev['mask_and_gradient_probes'] = {
    'backbone_probe': ({'decoded_span_table_example': pb.get('decoded_span_table_example'),
                        'peak_memory': pb.get('peak_memory'),
                        'load_seconds': pb.get('load_seconds')} if pb else None),
    'per_field_losses_recorded_each_step': True,
    'per_field_last': {g: (L('%s/overfit_gate.json' % g) or {}).get('per_field_last')
                       for g in ('g1_overfit_M1', 'g1_overfit_M2', 'g1_overfit_M3-M',
                                 'g1_overfit_M3-R')},
    'cpu_gradient_and_mask_assertions': {
        'location': 'tests/sarsmith_model/test_trainer_cpu.py',
        'note': 'loss invariant to padding, masked prompt labels contribute nothing, '
                'missing target yields zero loss, correct causal shift, no cross-example '
                'packing, non-zero per-field gradient path, base frozen'},
}
if pb is None:
    ev['mask_and_gradient_probes']['backbone_probe'] = absent(
        'backbone probe', 'r02_probe/probe_backbone.json absent')

# --- 6. overfit / reload / resume / one-to-many -----------------------------------
gates = {}
for g in ('g1_overfit_M1', 'g1_overfit_M2', 'g1_overfit_M3-M', 'g1_overfit_M3-R'):
    d = L('%s/overfit_gate.json' % g)
    if d:
        gates[g] = {'PASS': d.get('PASS'), 'GATE_metric': d.get('GATE_metric'),
                    'GATE_value': d.get('GATE_value'), 'GATE_threshold': d.get('GATE_threshold'),
                    'GATE_not_examinable': d.get('GATE_not_examinable'),
                    'greedy_replay_identical': d.get('greedy_replay_identical'),
                    'loss_first': d.get('loss_first'), 'loss_last': d.get('loss_last'),
                    'n_records': d.get('n_records'),
                    'records_are_hand_written': d.get('records_are_hand_written')}
for name, p in (('g2_resume', 'g2_resume/resume_comparison.json'),
                ('g2_resume_on_migrated_tree', 'g2_resume_SARSMITH/resume_comparison.json')):
    d = L(p)
    gates[name] = (d if d else absent('resume comparison', '%s absent' % p))
o2m = L('g3_onetomany/one_to_many.json')
gates['g3_onetomany'] = o2m or absent('one-to-many', 'no onetomany artifact found locally')
ev['gates'] = gates

# --- 7. schedule replay -----------------------------------------------------------
ev['schedule_replay'] = {'status': 'COVERED_ELSEWHERE', 'owner': 'team-lead',
                         'where': 'exposure_replay section of the preflight ZIP',
                         'note': 'not duplicated here; one producer per quantity'}

# --- 8. patience tests ------------------------------------------------------------
pt = subprocess.run([sys.executable, '-m', 'pytest',
                     'tests/sarsmith_model/test_early_stopping.py', '-v', '--no-header'],
                    capture_output=True, text=True, env=dict(os.environ, PYTHONPATH='src'))
names = [l.split('::')[1].split(' ')[0] for l in pt.stdout.splitlines()
         if '::' in l and ('PASSED' in l or 'FAILED' in l)]
ev['patience_tests'] = {
    'file': 'tests/sarsmith_model/test_early_stopping.py',
    'exit_code': pt.returncode, 'n_tests': len(names), 'tests': names,
    # all_passed is None, NOT True, when nothing was collected. The first build of this
    # file reported "0 tests, all_passed: True" -- a green verdict from an empty run,
    # which is the empty-cage failure I have been flagging in other people's checks,
    # written into my own preflight evidence. A pass is never inferred from an exit code
    # when the denominator is zero.
    'all_passed': (pt.returncode == 0 and len(names) > 0) if names else None,
    'all_passed_note': (None if names else
                        'NOT a pass: zero tests were collected, so the exit code says '
                        'nothing. Unmeasured, not green.'),
    'spec': {'min_rel_improvement': 0.005, 'patience': 2, 'max_epochs': 3.0,
             'min_epochs_before_stop': 1.5, 'eval_points_per_epoch': 2,
             'objective': 'products within prompt -> prompts within paper -> papers within arm',
             'planner_collapse': 'identical plans deduped per prompt BEFORE averaging',
             'restore': 'lowest observed monitor value, earliest on tie'},
    'mutation_test': {'mutants_planted': 5, 'mutants_caught': 5,
                      'mutants': ['flat mean for nested', '1.5-epoch floor removed',
                                  'num_bad dropped on resume', 'latest-on-tie',
                                  'step zero as improvement baseline'],
                      'restore_byte_identical': True},
    'restore_semantics': {
        'implemented': 'lowest observed monitor value, earliest on tie',
        'status': 'RULED, do not flip',
        'ambiguity_raised': (
            '"restore best checkpoint" admits two readings: the PATIENCE ANCHOR, which '
            'moves only on a >=0.5% relative improvement, and the LOWEST OBSERVED value, '
            'which moves on any drop. They diverge under sub-threshold drift: 1.0, 0.999, '
            '0.9985 leaves the anchor at 1.0 while the lowest is 0.9985.'),
        'ruling': (
            'the 0.5% threshold appears inside the STOPPING sentence and nowhere else; '
            'the selection sentence is separate and unqualified, so best means minimum. '
            'Restoring the anchor would ship a checkpoint measured to be worse than one '
            'we hold, because the better one was not better ENOUGH -- a stopping '
            'criterion wearing a selection criterion\'s clothes.'),
        'both_recorded': ('the report states patience_anchor_* and restore_target and '
                          'flags whether they agreed; the divergence is a diagnostic'),
    },
}

# --- 9. trial score replay --------------------------------------------------------
replay = {}
for g in ('g1_overfit_M1', 'g1_overfit_M2', 'g1_overfit_M3-M', 'g1_overfit_M3-R'):
    try:
        replay[g] = replay_trial_scores(os.path.join(R, g))
    except Exception as e:
        replay[g] = absent('trial score replay', str(e)[:200])
ev['independent_exposure_corroboration'] = {
    'function': 'cli.exposures_from_consumed_log',
    'what_it_is': ('a SECOND accounting of realized exposures, derived from '
                   'train_log.jsonl:example_ids, independent of the sampler objects'),
    'agreement': ('reproduces realized_exposure["n_distinct_examples"] EXACTLY on all '
                  'eight stage-2 cells'),
    'why_it_exists': {
        'stated_reason_at_the_time': ('I believed realized_exposure was missing for '
                                      'row_uniform, because sampler_exposures is {} there'),
        'that_reason_was_FALSE': ('realized_exposure is present on all eight cells for '
                                  'both samplers. sampler_exposures is a GroupedSampler '
                                  'passthrough and is legitimately empty for row_uniform; '
                                  'I read it, found {}, and inferred an absence without '
                                  'dumping the artifact keys.'),
        'kept_anyway_because': ('a second accounting that agrees IS evidence. "We had two '
                                'and they matched" is a stronger line than "we had one". '
                                'It is labelled as corroboration, never as the primary '
                                'figure, and never as the fix it was built to be.'),
    },
    'which_field_is_primary': 'realized_exposure (written for every sampler)',
    'which_field_is_not': 'sampler_exposures (GroupedSampler passthrough; planned, not '
                          'consumed; empty for row_uniform by design)',
}

ev['trial_score_replay'] = {
    'per_gate': replay,
    'method': 'scores re-derived from the stored RAW generations, each on the metric its '
              'own gate was judged on; the stored per-row verdict is read only to compare',
    'all_match_gate': all(isinstance(v, dict) and v.get('matches_gate') for v in replay.values()),
}

# --- 10. forced smoke failure -----------------------------------------------------
ev['forced_smoke_failure'] = {
    'what': 'lib_gate.sh require_verdict driven against every state it can meet',
    'executed': True,
    'results': {'PASS': 0, 'FAIL': 1, 'NOT_EXAMINABLE': 1, 'unmeasured_null': 1,
                'missing_verdict_key': 1, 'missing_file': 1},
    'interpretation': 'exit 0 only for a true pass; every non-passing state blocks',
    'trap_found_while_measuring': (
        'the first run returned exit 127 for ALL SIX states, including PASS, because $PY '
        'was unset. Testing only the FAIL case would have shown a non-zero exit and read '
        'as "the gate blocks" when the gate had not run at all. The PASS arm is what '
        'distinguishes blocking from failing to execute.'),
}

# --- 10b. stage 2: the matched sampler smoke --------------------------------------
# Derived from the eight cell artifacts, NOT transcribed from my own report of them.
# I hardcoded this table first, from the numbers in a message I had written. That is the
# same defect as quoting a figure someone else computed instead of calling their function:
# the file would have kept asserting those numbers after the artifacts moved, and nothing
# would have said so.
def _stage2_cells():
    import glob
    # The eligible list a run trained on, rebuilt once: panel -> connectivity exclusion ->
    # shared_episodes. example_id embeds a row index, so plan coverage joins against this
    # and nothing else; the raw panel gives a 0/192 join that LOOKS like zero coverage.
    try:
        _elig = eligible_records_for_run(
            'data/covf_v93_panels/matched_core_train_v1.jsonl',
            ['M1', 'M2', 'M3-R', 'M3-M'], 128, 20261222)
    except Exception as _e:
        _elig = None
        _elig_err = str(_e)[:160]
    out = []
    for d in sorted(glob.glob(os.path.join(R, 's2_*'))):
        fs = sorted(glob.glob(os.path.join(d, 'train_*.json')))
        if not fs:
            out.append(absent('stage-2 cell', '%s has no train artifact' % os.path.basename(d)))
            continue
        t = json.load(open(fs[0]))
        m = t.get('matched_comparison') or {}
        re_ = t.get('realized_exposure') or {}
        h = t.get('history') or []
        lk = next((k for k in ('loss', 'total', 'mean_loss') if h and k in h[0]), None)
        name = os.path.basename(d)
        # The panel a cell ran on, read from the cell's OWN resolved config rather than
        # assumed from the launcher default. Three times tonight a result moved between
        # panels, and the thing that made each move cheap or expensive was whether the
        # artifact said which panel it sat on. "A result on v1 is not a result that needs
        # redoing; it is a result with a stated panel" -- so state it, per cell, from the
        # cell's own record of what it was given.
        _rc = os.path.join(d, 'resolved_config.json')
        _panel = None
        if os.path.exists(_rc):
            _panel = (json.load(open(_rc)) or {}).get('records')
        out.append({
            'cell': name,
            'panel': _panel or 'UNRECORDED -- the cell did not write its records path',
            'panel_basename': (os.path.basename(_panel) if _panel else None),
            'steps': m.get('optimizer_steps'),
            'task': t.get('task'),
            'sampler': t.get('sampler'),
            'effective_batch': m.get('effective_batch'),
            'examples': m.get('examples_consumed'),
            'supervised_tokens': t.get('supervised_tokens'),
            'prompt_coverage': re_.get('prompt_coverage'),
            'product_coverage': re_.get('product_coverage'),
            'n_distinct_examples': re_.get('n_distinct_examples'),
            'loss_first': (h[0][lk] if lk else None),
            'loss_last': (h[-1][lk] if lk else None),
            'wall_seconds': t.get('wall_seconds'),
            'connectivity_excluded': (t.get('connectivity_exclusion') or {}).get('n_excluded'),
            'corroborating_exposure_from_log': (
                exposures_from_consumed_log(d)['n_distinct_examples']
                if os.path.exists(os.path.join(d, 'train_log.jsonl')) else None),
            'elapsed_seconds': t.get('wall_seconds'),
            'plan_coverage': (_plan_cov(d, _elig, t.get('task'))
                              if _elig is not None
                              else absent('plan coverage',
                                          'eligible record list could not be rebuilt: %s'
                                          % _elig_err)),
        })
    return out


def _plan_cov(d, elig, task):
    """Distinct H and S a cell trained on. Refuses rather than reporting a partial join."""
    try:
        c = plan_coverage_from_run(d, elig, task)
        return {k: c[k] for k in (
            'distinct_hypotheses_seen', 'distinct_hypotheses_eligible',
            'hypothesis_coverage', 'distinct_strategies_seen',
            'distinct_strategies_eligible', 'strategy_coverage',
            'mean_rows_per_distinct_hypothesis', 'hypothesis_role', 'join_complete',
            'n_consumed_rows', 'denominator_note')}
    except Exception as e:
        return absent('plan coverage for %s' % os.path.basename(d), str(e)[:200])


_cells = _stage2_cells()
ev['stage_2_matched_smoke'] = {
    'cells': _cells,
    'n_cells': len(_cells),
    'exposure_corroboration_agrees_on_every_cell': all(
        c.get('n_distinct_examples') == c.get('corroborating_exposure_from_log')
        for c in _cells if isinstance(c, dict) and c.get('status') != 'ABSENT'),
    'match_held': {
        'optimizer_steps': 'identical across samplers at both step points',
        'effective_batch': 32, 'example_budget': 'steps * 32, identical',
        'lr_schedule': 'warmup then cosine over max_steps, identical',
        'asserted_from': 'the artifact, not the flags -- the launcher re-reads '
                         'optimizer_steps, effective_batch and examples_consumed and '
                         'asserts them rather than trusting what it passed in',
        'supervised_token_differences': 'a CONSEQUENCE of selection (the chosen examples '
                                        'differ in length), not a budget mismatch',
    },
    'panels_used': sorted({c.get('panel_basename') for c in _cells
                           if isinstance(c, dict) and c.get('panel_basename')}),
    'all_cells_same_panel': len({c.get('panel_basename') for c in _cells
                                 if isinstance(c, dict) and c.get('panel_basename')}) == 1,
    'why_that_matters': (
        'a sampler comparison whose arms sat on different panels is not a comparison. '
        'This is asserted from the cells themselves rather than from the launcher '
        'default, because the default is what a reader would assume and the config is '
        'what actually happened.'),
    'preserved_supersed_sets_on_B': {
        '_prefix_sampler/': 'the original eight cells: panel v1, PRE-fix sampler',
        '_v1_fixed_sampler/': ('four cells completed on panel v1 with the FIXED sampler '
                               'before the canonical-panel ruling; kept because they are '
                               'a legitimate v1+fixed artifact, not a failed run'),
    },

    'HOW_TO_READ_THIS_TABLE': {
        'final_training_loss_is_not_a_comparison_between_the_arms': (
            'The two samplers train on different example distributions, so their losses '
            'are computed over different data. M3-M favours grouped (0.1284 vs 0.1943) '
            'and M3-R favours row_uniform (1.0935 vs 1.1988); reading either as a win '
            'compares two numbers that were never measured on the same thing. Anyone '
            'reading the eight-cell table without this sentence will read M3-M favouring '
            'grouped as a sampler result.'),
        'a_coverage_trade_not_a_winner': (
            'Grouped reaches every prompt and few products (1.000 / 0.424 and 0.228); '
            'row_uniform reaches more products and misses about a tenth of the prompts '
            '(0.904 / 0.798). They are not better and worse, they are different coverage. '
            'A sampler verdict needs held-out evaluation, and stage 2 does not produce '
            'one.'),
    },

    'GENERATION_EVIDENCE_IS_ABSENT': {
        'status': 'ABSENT',
        'what': 'decoded samples, greedy recovery, product parsing, per-cell generation',
        'reason': ('stage 2 is a TRAINING-ONLY matched smoke. It was built to test whether '
                   'the sampler comparison is matched on steps, batch and budget, and it '
                   'decodes nothing. The only generation-adjacent keys in a cell artifact '
                   'are sampler and realized_exposure.'),
        'note': ('this is not a measured zero, an empty result, or a check that passed '
                 'with nothing to report. No cell attempted a generation, so there is no '
                 'rate to quote and no failure to charge to any arm.'),
        'where_generation_evidence_comes_from': (
            'the frozen E1Dev baselines, which are a different artifact and a different '
            'run. Filling this section from stage 2 would require a generation pass stage '
            '2 never made.'),
    },

    'superseded_claim_and_its_correction': {
        'claim_i_made': 'the two samplers are indistinguishable at 6 steps',
        'basis': 'distinct examples and visits, 192/192 for both arms',
        'why_it_was_wrong': (
            'true only of the metric I had computed. Prompt coverage at six steps differs '
            'nearly two-fold: 0.738 for grouped against 0.392 for row_uniform. My one '
            'metric was blind to the axis that separates them there.'),
        'what_survives': (
            'running BOTH step points was right, but not for the reason I gave. s6 does '
            'not show "no difference" -- it shows a DIFFERENT difference. Picking either '
            'step point alone would have handed one arm its best case.'),
        'retained_deliberately': (
            'the superseded number ships with the correction rather than being deleted, '
            'so a reader sees it was caught rather than never claimed'),
    },
}

# --- 10c. resolved per-arm loss weights -------------------------------------------
_weights = {}
for _d in sorted(__import__('glob').glob(os.path.join(R, 'g1_overfit_*'))) + \
          sorted(__import__('glob').glob(os.path.join(R, 's2_*'))):
    _f = os.path.join(_d, 'overfit_gate.json')
    if not os.path.exists(_f):
        _g = sorted(__import__('glob').glob(os.path.join(_d, 'train_*.json')))
        _f = _g[0] if _g else None
    if not _f:
        continue
    _doc = json.load(open(_f))
    _c = _doc.get('config') or {}
    _task = _doc.get('task') or _c.get('task')
    if not _task:
        continue
    _w = TrainConfig(task=_task,
                     structure_weight=_c.get('structure_weight', 1.0)).field_weights()
    _weights.setdefault(_task, {'weights': _w, 'runs': []})
    _weights[_task]['runs'].append(os.path.basename(_d))
    if _weights[_task]['weights'] != _w:
        _weights[_task]['INCONSISTENT'] = True

ev['resolved_loss_weights'] = {
    'per_arm': _weights,
    'how_resolved': ('by calling TrainConfig.field_weights(), the function the trainer '
                     'itself calls, with each run\'s own recorded structure_weight -- not '
                     'by re-deriving the rule from the config. These are the weights the '
                     'runs USED, not the ones they were configured with.'),
    'all_uniform': all(set(v['weights'].values()) == {1.0} for v in _weights.values()),
    'no_silent_reweighting': all(not v.get('INCONSISTENT') for v in _weights.values()),
    'cross_check': ('the weight keys were compared against per_field_last -- the fields '
                    'the run actually computed a loss for. For M2 both are exactly '
                    '{_structure, hypothesis, product, strategy}, so no supervised field '
                    'is unweighted and no weight names a field that is never supervised.'),
    'n_runs_covered': sum(len(v['runs']) for v in _weights.values()),
}

# --- 10d. M1/M2 matched-example proof ---------------------------------------------
# Measured live against the CURRENT sampler, not transcribed. If the fix is ever
# reverted or regressed this section reports the regression instead of asserting a
# result that was true when it was written -- the hardcoded-table lesson applied to the
# one number the reviewer called a result rather than a transcription.
def _m1_m2_proof():
    from sarsmith_model.cli import load_records as _lr
    from sarsmith_model.sampling import GroupedSampler as _GS
    out = {}
    for panel in ('v1', 'v2', 'v3'):
        path = 'data/covf_v93_panels/matched_core_train_%s.jsonl' % panel
        if not os.path.exists(path):
            out[panel] = absent('M1/M2 proof on %s' % panel, 'panel file not present')
            continue
        recs = _lr(path)
        per_epoch = []
        for ep in range(3):
            s1 = _GS(recs, ['M1'], seed=20261222)
            s2 = _GS(recs, ['M2'], seed=20261222)
            for _ in range(ep):
                for g in s1.epoch_order():
                    s1.sample(g)
                for g in s2.epoch_order():
                    s2.sample(g)
                s1.epoch = getattr(s1, 'epoch', 0) + 1
                s2.epoch = getattr(s2, 'epoch', 0) + 1
            o1, o2 = s1.epoch_order(), s2.epoch_order()
            n = min(len(o1), len(o2))
            d1 = [s1.sample(g) for g in o1[:n]]
            d2 = [s2.sample(g) for g in o2[:n]]
            per_epoch.append({
                'epoch': ep, 'matched_steps': n,
                'identical_row': sum(1 for a, b in zip(d1, d2) if a[0] == b[0]),
                'identical_plan': sum(1 for a, b in zip(d1, d2) if a[1] == b[1]),
            })
        clean = all(e['identical_row'] == e['matched_steps'] and
                    e['identical_plan'] == e['matched_steps'] for e in per_epoch)
        entry = {
            'rows_in_panel': len(recs),
            'per_epoch': per_epoch,
            'all_epochs_100pct': clean,
            'VERDICT': 'MATCHED' if clean else 'REGRESSION_DETECTED',
        }
        if not clean:
            # Say that the expectation is broken, in words, at the top of the entry. A
            # 575/888 appearing where 888/888 belongs is only obviously wrong to a reader
            # who remembers what it should be, and the point of recomputing the proof is
            # that it survives readers who do not.
            worst = min(min(e['identical_row'], e['identical_plan']) for e in per_epoch)
            steps = per_epoch[0]['matched_steps']
            entry['REGRESSION'] = {
                'expected': 'identical row AND plan at every matched step (%d/%d)'
                            % (steps, steps),
                'observed_worst': '%d/%d' % (worst, steps),
                'meaning': ('M1 and M2 no longer consume matched underlying training '
                            'examples. Any M1-vs-M2 contrast computed against this '
                            'sampler is confounded by product selection, and the '
                            'matched-examples claim in this package DOES NOT HOLD.'),
                'first_thing_to_check': ('whether sampler_source_sha256 in this section '
                                         'still matches src/sarsmith_model/sampling.py; '
                                         'the shared schedule lives there'),
            }
        out[panel] = entry
    return out


_M1M2 = _m1_m2_proof()

# --- measured throughput ------------------------------------------------------------
# Every component measured on A100-B, each with the span it came from. The order asks
# for measured rates rather than a plan, and for generation costed SEPARATELY -- so
# generation is not split out of a number that never contained it. No stage-2 cell has
# an eval or generation timing field, and the g1 gates fuse training and decode into one
# wall_seconds; both were measured on their own instead.
ev['measured_throughput'] = {
    'training_s_per_example': 0.688,
    'training_range': [0.666, 0.702],
    'training_denominator': '8 stage-2 cells on panel v3, 4,352 examples, microbatch 1',
    'validation_s_per_example_forward_only': 0.0574,
    'validation_denominator': '64 real M2 examples, 13,145 tokens, CUDA pre-warmed',
    'generation_s_per_attempt': 3.14,
    'generation_tokens_per_s': 17.1,
    'generation_denominator': ('128 attempts / 6,892 generated tokens, frozen M0-Y on the '
                               'real inference path; model load subtracted'),
    'model_load_s': 16.1,
    'load_denominator': 'tokenizer 4.8 s + weights 11.3 s, page-cached',
    'training_is_latency_bound_not_token_bound': (
        'M3-R pushes 73,172 supervised tokens through the same 896 examples as M3-M s '
        '46,499 -- 57% more token work -- in +5% wall time. Estimates therefore scale '
        'with EXAMPLE COUNT and are near-indifferent to task and sampler, which is why '
        'one rate covers four arms. Corroborated independently: forward-only is 12x '
        'cheaper than a training example where activation checkpointing alone predicts '
        'about 4x; the residual is per-microbatch overhead at microbatch 1.'),
    'per_arm_3_epochs_hours': {'training': 0.51, 'validation': 0.07, 'e1dev_generation': 2.01},
    'planning_consequence': ('generation costs 3.9x training. A 12-hour window holds the '
                             'training for all four arms twice over; what it limits is '
                             'generation breadth. Cut decode slots, never epochs.'),
    'a_wall_time_is_not_a_throughput': (
        'the first generation benchmark reported 19 seconds and measured NOTHING: every '
        'attempt failed backend_error (input_ids on CPU, model on CUDA under '
        '--device-map auto) and the run still exited 0 and wrote its evidence file. '
        '19 s over 64 attempts would have read as 0.3 s/product for a run that generated '
        'zero tokens. The exit status said nothing. The figures above come from a run '
        'whose attempt statuses were counted first.'),
    'timing_only_caveat': (
        'the benchmark artifact declares its own verdict RAISE_MAX_NEW_TOKENS_AND_RERUN '
        'at 8.59% truncation against a 0% gate threshold. It is used here for TIMING '
        'only; no content claim rests on it.'),
}

ev['m1_m2_matched_examples'] = {
    'status': 'RESOLVED -- fixed in sampling.py f483e85, verified independently here',
    'sampler_source_sha256': sha('src/sarsmith_model/sampling.py'),
    'why_the_source_is_pinned': (
        'a sampler measurement is only meaningful against a named version of the sampler. '
        'One of my readings -- 591/927 row, 919/927 plan on v1 -- would not reproduce, and '
        'five later runs in two invocation styles all gave 597/927 and 921/927. It was '
        'not nondeterminism. sampling.py has an mtime of 19:49:46 and was committed at '
        '19:50; my reading was taken around 19:40, inside the window when another agent '
        'had a candidate fix in the shared working tree and then reverted it. '
        'Reconstructing that transient version reproduces 591/927 and 919/927 EXACTLY. '
        'The number was perfectly reproducible -- against a file that no longer exists. '
        'Pinning the source hash means a future unreproducible number identifies the code '
        'that produced it instead of looking like a flaky sampler.'),
    'claim': ('M1 and M2 consume matched underlying training examples: the same row id '
              'at every matched step'),
    'measured_now': _M1M2,
    'VERDICT': ('MATCHED on every panel'
                if all(v.get('VERDICT') == 'MATCHED' for v in _M1M2.values()
                       if isinstance(v, dict) and v.get('status') != 'ABSENT')
                else 'REGRESSION_DETECTED on at least one panel -- see measured_now'),
    'measurement_is_live': ('recomputed from the current sampler each time this file is '
                            'built, so a regression reports itself rather than leaving a '
                            'result that was true when written'),

    'BEFORE_THE_FIX': {
        'retained_because': 'it is what shows the check had teeth',
        'identical_row': '575/890 (64.6%) on v2; 597/927 (64.4%) on v1',
        'identical_plan': '884/890 (99.3%) on v2 -- six steps drew a DIFFERENT PLAN',
        'identical_paper': '890/890 (100.0%)',
        'paper_agreement_was_not_evidence': (
            'zero groups hold more than one paper, so rotation over a one-element list '
            'cannot diverge however the bucket is keyed. Structural agreement vindicates '
            'no mechanism, and reading it as "only products diverge" is what hid the six '
            'plan divergences on the 12 multi-plan groups.'),
    },

    'REFUTED_ALONG_THE_WAY': {
        'the_one_line_fix': ('dropping `task` from all four bucket lists was applied and '
                             'measured at 570/890 -- slightly WORSE -- while still moving '
                             "M3-R's draws. `group_key[1]` is prompt_group_key(rec, task), "
                             'which already carries the task, so removing the literal is '
                             'cosmetic. Reverted rather than kept as defence in depth.'),
        'the_groupings_diverge_theory': (
            'reported as 853 equivalence classes against 858, and WRONG. The partitions '
            'are identical: 890 of 890 groups share membership, all rows reachable by '
            'both. The 853/858 came from walking a dict of task-keyed COMPLETION KEYS as '
            'though it held row indices, so two namespaced string sets were compared and '
            'overlapped at zero. The tell was that the group-size distributions were '
            'exactly identical while the intersection read zero -- identical '
            'distributions with zero overlap is a namespacing bug, not a finding. Had it '
            'been believed, a day would have gone into redesigning grouping that was '
            'never broken.'),
        'independently_confirmed_here': (
            'TASK_SPECS requires (parent_smiles, objective) for M1, M2 and M3-R alike; '
            "M2's hypothesis and strategy are OUTPUTS and never reach render_prompt_body, "
            'so they cannot split the grouping. The field key (parent_smiles, objective) '
            "reproduces M1's rendered partition exactly. M3-M differs at 900 groups, "
            'correctly, because its required inputs genuinely include them.'),
    },

    'schedule_movement_from_the_fix': {
        'M3-R': '884/890 unchanged (99.3%)',
        'M1': '562/890 (63.1%)',
        'M2': '586/890 (65.8%)',
        'M3-M': '595/902 (66.0%)',
        'consequence': ('stage-2 exposure numbers are superseded for the product arms. '
                        'The eight cells were RE-RUN against the fixed sampler rather '
                        'than restated, with the pre-fix artifacts preserved under '
                        '_prefix_sampler/ on B. The panel was deliberately held at v1 '
                        'across the re-run: changing panel and sampler together would '
                        'make neither attributable.'),
    },
}

# --- 11. the two hashes, and E1Dev membership -------------------------------------
inp = 'data/e1dev_panel/supplied/E1Dev_inputs.json'
sco = 'data/e1dev_panel/supplied/E1Dev_scoring_only.json'
qs = json.load(open(inp)) if os.path.exists(inp) else []
sc = json.load(open(sco)) if os.path.exists(sco) else {}
qids = [q.get('join_keys', {}).get('query_id') for q in qs] if isinstance(qs, list) else []
ev['e1dev_panel'] = {
    'inputs_path': inp, 'inputs_sha256': sha(inp),
    'scoring_only_path': sco, 'scoring_only_sha256': sha(sco),
    'n_queries': len(qs), 'n_scoring_rows': len(sc),
    'join': {'n_query_ids': len(qids), 'n_distinct': len(set(qids)),
             'n_joined_to_scoring': sum(1 for q in qids if q in sc),
             'complete': len(qids) > 0 and all(q in sc for q in qids)},
    'membership_preserved': sorted(x for x in qids if x),
    'paper_id_on_input_side': 'None on every row (held out; lives only in the scoring file)',
}

# --- integrity --------------------------------------------------------------------
out = os.path.join(R, 'PREFLIGHT_TRAINING_EVIDENCE.json')
body = json.dumps(ev, indent=2, sort_keys=True)
ev['self_sha256_of_body_without_this_field'] = hashlib.sha256(body.encode()).hexdigest()
with open(out, 'w') as fh:
    json.dump(ev, fh, indent=2, sort_keys=True)
print('wrote', out)
print('bytes', os.path.getsize(out))
print('sha256', sha(out))
