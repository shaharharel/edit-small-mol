"""Tests for the OPTIONAL, DISABLED edit region E.

Two things these tests exist to catch, above everything else:

1. A disabled feature that is not actually disabled.  ``test_disabled_is_bit_identical``
   checks OBJECT IDENTITY of the returned loss, which is a stronger claim than numeric
   equality: nothing was added, so nothing could round differently.

2. An unassigned atom quietly becoming a negative.  Several tests here assert on the
   ``masked`` set directly rather than on a metric, because a wrong masked/negative
   split shows up in the metric as "excellent precision" and in nothing else.

Chemistry fixtures are tiny and hand-checked; the atom indices in the assertions were
read off the RDKit atom order of the written SMILES, not copied from the output.
"""
import pytest

rdkit = pytest.importorskip('rdkit')
torch = pytest.importorskip('torch')

from covalentformer_model import edit_region as E
from covalentformer_model.edit_region import (EditRegionConfig, EditRegionLabel,
                                              derive_edit_region,
                                              derive_edit_region_table,
                                              edit_region_metrics,
                                              masked_balanced_bce,
                                              smiles_atom_char_spans,
                                              build_parent_atom_span_map,
                                              verify_parent_atom_span_map,
                                              EditRegionHead, apply_aux,
                                              edit_region_aux_loss,
                                              assert_no_true_e_at_eval)


# ---------------------------------------------------------------------------
# 1. DISABLED BY DEFAULT -- the governing constraint.
# ---------------------------------------------------------------------------

def test_default_config_is_disabled():
    cfg = EditRegionConfig()
    assert cfg.enabled is False
    assert cfg.condition_generation_on_predicted is False


def test_disabled_is_bit_identical():
    """The default configuration must be incapable of touching the matched comparison.

    Identity, not equality: ``apply_aux`` returns the very same tensor object, so the
    trainer's total loss is not merely numerically equal to the no-E case -- it IS the
    no-E case.
    """
    cfg = EditRegionConfig()
    total = torch.tensor(1.2345, requires_grad=True)
    aux = edit_region_aux_loss(cfg, [torch.zeros(4, requires_grad=True)],
                               [[1.0, 0, 0, 0]], [[1.0, 1, 1, 1]])
    assert aux is None, 'a disabled head must return None, not a zero tensor'
    out = apply_aux(total, cfg, aux)
    assert out is total, 'apply_aux must return the SAME object while E is disabled'
    assert out.grad_fn is total.grad_fn


def test_enabled_actually_adds_a_term():
    """The off-switch is only meaningful if the on-switch does something."""
    cfg = EditRegionConfig(enabled=True, aux_weight=0.1)
    logits = [torch.tensor([2.0, -2.0, -2.0, -2.0], requires_grad=True)]
    aux = edit_region_aux_loss(cfg, logits, [[1.0, 0, 0, 0]], [[1.0, 1, 1, 1]])
    assert aux is not None
    total = torch.tensor(1.0, requires_grad=True)
    out = apply_aux(total, cfg, aux)
    assert out is not total
    assert float(out.detach()) > 1.0


def test_cannot_condition_generation_while_disabled():
    with pytest.raises(ValueError):
        EditRegionConfig(condition_generation_on_predicted=True)


def test_true_e_never_reaches_eval():
    lab = derive_edit_region('c1ccccc1CCO', 'c1ccccc1CCN')
    with pytest.raises(AssertionError):
        assert_no_true_e_at_eval({'parent_smiles': 'CCO', 'edit_region': lab})
    with pytest.raises(AssertionError):
        assert_no_true_e_at_eval({'parent_smiles': 'CCO', 'whatever': lab})
    assert_no_true_e_at_eval({'parent_smiles': 'CCO', 'objective': 'raise potency'})


# ---------------------------------------------------------------------------
# 2. The masked / negative distinction lives in the data structure.
# ---------------------------------------------------------------------------

def test_label_requires_a_full_partition():
    """No constructor path leaves an atom's status unstated."""
    with pytest.raises(ValueError, match='partition'):
        EditRegionLabel(n_parent_atoms=4, positive=frozenset({0}),
                        negative=frozenset({1}), masked=frozenset(),
                        deleted_parent_atoms=frozenset(), added_product_atoms=frozenset(),
                        changed_bonds=(), n_regions=1, scored=True, unscored_reason=None,
                        deleted_policy='mask', map_source='bounded_mcs', n_mapped_atoms=4)


def test_label_refuses_overlapping_sets():
    with pytest.raises(ValueError, match='overlap'):
        EditRegionLabel(n_parent_atoms=2, positive=frozenset({0, 1}),
                        negative=frozenset({1}), masked=frozenset(),
                        deleted_parent_atoms=frozenset(), added_product_atoms=frozenset(),
                        changed_bonds=(), n_regions=1, scored=True, unscored_reason=None,
                        deleted_policy='mask', map_source='bounded_mcs', n_mapped_atoms=2)


def test_unscored_label_has_no_negatives():
    """An unassigned atom is NOT a negative -- the whole molecule is masked."""
    lab = derive_edit_region('CCN.Cl', 'CCO.Cl')
    assert lab.scored is False
    assert lab.unscored_reason == 'multi_fragment'
    assert lab.negative == frozenset()
    assert lab.positive == frozenset()
    assert lab.masked == frozenset(range(lab.n_parent_atoms))
    target, mask = lab.as_target()
    assert mask == [0.0] * lab.n_parent_atoms, 'an unscored label must contribute nothing'
    assert sum(target) == 0.0


def test_deleted_atoms_are_masked_not_negative():
    """A deleted parent atom is obviously touched, so it cannot be a negative; the spec
    labels only RETAINED adjacent atoms positive, so it is masked and recorded
    separately."""
    lab = derive_edit_region('c1ccc(Cl)cc1C(=O)O', 'c1ccccc1C(=O)O')
    assert lab.scored
    assert lab.deleted_parent_atoms, 'the chlorine should be recorded as deleted'
    for i in lab.deleted_parent_atoms:
        assert i in lab.masked
        assert i not in lab.negative
        assert i not in lab.positive
    assert lab.deleted_policy == 'mask'


def test_deleted_policy_positive_is_available_and_recorded():
    cfg = EditRegionConfig(deleted_policy='positive')
    lab = derive_edit_region('c1ccc(Cl)cc1C(=O)O', 'c1ccccc1C(=O)O', cfg)
    assert lab.deleted_policy == 'positive'
    assert lab.deleted_parent_atoms <= lab.positive


def test_bad_deleted_policy_refused():
    with pytest.raises(ValueError):
        EditRegionConfig(deleted_policy='negative')


# ---------------------------------------------------------------------------
# 3. The seven required chemistry cases.
# ---------------------------------------------------------------------------

def test_addition():
    """Benzoic acid -> 3-chlorobenzoic acid.  The two meta carbons are interchangeable
    by the ring's own symmetry, so this lands as an equivalence CLASS, not a guess."""
    lab = derive_edit_region('c1ccccc1C(=O)O', 'c1ccc(Cl)cc1C(=O)O')
    assert lab.scored
    assert lab.added_product_atoms, 'the added chlorine must be recorded'
    assert lab.equivalence_classes, 'the two meta positions are symmetry-equivalent'
    cls = set().union(*lab.equivalence_classes)
    # Indices are in the CANONICAL frame the label names: O=C(O)c1ccccc1, where the ring
    # runs 3..8, ipso is 3 and the two meta carbons are 5 and 7.
    assert lab.parent_canonical_smiles == 'O=C(O)c1ccccc1'
    assert cls == {5, 7}, 'the meta carbons of O=C(O)c1ccccc1 are atoms 5 and 7'
    assert cls <= lab.masked, 'ambiguous atoms are masked, never guessed'
    assert not (cls & lab.negative)


def test_addition_unambiguous_site():
    """An asymmetric parent gives a single confident site, no class."""
    lab = derive_edit_region('Oc1ccc(C)cc1C(=O)O', 'Oc1ccc(C)cc1C(=O)OC')
    assert lab.scored
    assert lab.positive, 'an asymmetric addition must yield a confident positive atom'
    assert lab.equivalence_classes == ()


def test_deletion():
    lab = derive_edit_region('c1ccc(Cl)cc1C(=O)O', 'c1ccccc1C(=O)O')
    assert lab.scored
    assert lab.parent_canonical_smiles == 'O=C(O)c1cccc(Cl)c1'
    assert lab.positive == frozenset({7}), 'the ipso carbon that bore the Cl'
    assert lab.deleted_parent_atoms == frozenset({8}), 'the Cl itself, recorded separately'
    assert lab.n_regions == 1


def test_substitution():
    """2-phenylethanol -> 2-phenylethylamine: O leaves, N arrives at the same carbon."""
    lab = derive_edit_region('c1ccccc1CCO', 'c1ccccc1CCN')
    assert lab.scored
    assert lab.parent_canonical_smiles == 'OCCc1ccccc1'
    assert lab.positive == frozenset({1}), 'the carbon bearing the swapped heteroatom'
    assert lab.deleted_parent_atoms == frozenset({0}), 'the hydroxyl oxygen'
    # A DIFFERENT FRAME: added atoms index the canonical product NCCc1ccccc1, where the
    # incoming nitrogen is atom 0.
    assert lab.added_product_atoms == frozenset({0})
    assert lab.change_size == 2
    assert lab.n_regions == 1


def test_bond_change():
    """An internal alkyne reduced to an alkene.  Both endpoints are positive and the
    bond itself is recorded; no atom is added or removed."""
    lab = derive_edit_region('CCCC#CCCC', 'CCCC=CCCC')
    assert lab.scored, lab.unscored_reason
    assert lab.positive == frozenset({3, 4})
    assert lab.deleted_parent_atoms == frozenset()
    assert lab.added_product_atoms == frozenset()
    kinds = {k for _, _, k in lab.changed_bonds}
    assert kinds == {'bond_order_changed'}
    assert lab.map_source == 'bounded_mcs_any_bond', (
        'a bond-order change only survives the relaxed pass; the strict pass would '
        'split the molecule and throw it out as a scaffold replacement')


def test_bond_change_strict_pass_alone_would_lose_it():
    """Regression for the rule that picks the LARGER core, not the first acceptable one."""
    cfg = EditRegionConfig(allow_any_bond_retry=False)
    lab = derive_edit_region('CCCC#CCCC', 'CCCC=CCCC', cfg)
    assert lab.scored is False, 'without the relaxed retry this pair is unmappable'


def test_symmetry():
    """Benzene -> chlorobenzene: every ring carbon is interchangeable, so ALL SIX are
    one equivalence class, all masked, and none is a negative."""
    lab = derive_edit_region('c1ccccc1', 'Clc1ccccc1')
    assert lab.scored
    assert len(lab.equivalence_classes) == 1
    assert set(lab.equivalence_classes[0]) == set(range(6))
    assert lab.masked == frozenset(range(6))
    assert lab.negative == frozenset()
    assert lab.positive == frozenset()


def test_two_disjoint_regions():
    """4-chlorophenethyl alcohol -> 4-fluorophenethylamine: two separate edits."""
    lab = derive_edit_region('Clc1ccc(CCO)cc1', 'Fc1ccc(CCN)cc1')
    assert lab.scored
    assert lab.n_regions == 2, 'two disjoint regions must be counted, not merged'
    assert lab.positive == frozenset({1, 6})
    assert lab.deleted_parent_atoms == frozenset({0, 7})


def test_timeout():
    """A non-positive budget is a timeout, and a cancelled MCS is a timeout."""
    lab = derive_edit_region('c1ccccc1CCO', 'c1ccccc1CCN',
                             EditRegionConfig(mcs_timeout_s=0.0))
    assert lab.scored is False
    assert lab.unscored_reason == 'mapping_timeout'
    assert lab.masked == frozenset(range(lab.n_parent_atoms))


def test_timeout_from_cancelled_mcs(monkeypatch):
    class _Cancelled:
        canceled = True
        smartsString = ''
        numAtoms = 0
        numBonds = 0
    monkeypatch.setattr(E, '_find_mcs', lambda *a, **k: _Cancelled())
    lab = derive_edit_region('c1ccccc1CCO', 'c1ccccc1CCN')
    assert lab.scored is False
    assert lab.unscored_reason == 'mapping_timeout'
    assert lab.negative == frozenset()


# ---------------------------------------------------------------------------
# 4. The other deliberately-unscored cases.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('a,b,reason', [
    ('N[C@@H](C)C(=O)O', 'N[C@H](C)C(=O)O', 'pure_stereo_change'),
    ('CCN.Cl',           'CCO.Cl',          'multi_fragment'),
    ('CCO',              'OCC',             'null_edit'),
    ('c1ccccc1C(=O)O',   'C1CCCCCCCCC1NCCCCCC', 'little_common_core'),
    ('not a smiles',     'CCO',             'parse_failure'),
])
def test_unscored_reasons(a, b, reason):
    lab = derive_edit_region(a, b)
    assert lab.scored is False
    assert lab.unscored_reason == reason
    assert lab.positive == frozenset() and lab.negative == frozenset()


def test_stereo_is_not_reported_as_no_change():
    """site_of_change was stereo-blind and returned zero site rows for stereo-only
    pairs, which reads as 'nothing was edited'.  Here it reads as 'not scored'."""
    lab = derive_edit_region('N[C@@H](C)C(=O)O', 'N[C@H](C)C(=O)O')
    assert lab.unscored_reason == 'pure_stereo_change'
    assert lab.unscored_reason != 'no_change_detected'


# ---------------------------------------------------------------------------
# 5. Every otherwise-valid example is preserved for the other losses.
# ---------------------------------------------------------------------------

def test_every_example_is_preserved_for_other_losses():
    rows = [
        {'parent_smiles': 'c1ccccc1CCO',      'product_smiles': 'c1ccccc1CCN'},
        {'parent_smiles': 'CCN.Cl',           'product_smiles': 'CCO.Cl'},
        {'parent_smiles': 'N[C@@H](C)C(=O)O', 'product_smiles': 'N[C@H](C)C(=O)O'},
    ]
    out = derive_edit_region_table(rows)
    rep = out['report']
    assert rep['n_pairs'] == 3
    assert rep['preserved_for_other_losses'] == 3, (
        'a pair that cannot be E-labelled is still a valid M1/M2/M3 example')
    assert len(out['labels']) == 3
    assert rep['n_scored'] == 1
    assert rep['map_coverage_denominator'] == 3
    assert rep['reason_counts']['multi_fragment'] == 1
    assert rep['reason_counts']['pure_stereo_change'] == 1


def test_coverage_report_separates_trainable_from_class_only():
    """Symmetry-class labels carry no per-atom positive, so counting them as covered
    would overstate what the loss can use."""
    rows = [{'parent_smiles': 'c1ccccc1', 'product_smiles': 'Clc1ccccc1'},
            {'parent_smiles': 'c1ccccc1CCO', 'product_smiles': 'c1ccccc1CCN'}]
    rep = derive_edit_region_table(rows)['report']
    assert rep['n_scored'] == 2
    assert rep['n_scored_class_only'] == 1
    assert rep['n_scored_with_atom_positives'] == 1
    assert rep['trainable_label_coverage'] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 6. Verified parent-atom span map.
# ---------------------------------------------------------------------------

class FastCharTok:
    """Character-level stub that reports offsets, so a one-token span error is a
    one-character span error and the assertions below can see it."""
    is_fast = True
    eos_token_id = 1114112

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {'input_ids': [ord(c) for c in text]}
        if return_offsets_mapping:
            out['offset_mapping'] = [(i, i + 1) for i in range(len(text))]
        return out


def test_smiles_atom_char_spans_basic():
    from rdkit import Chem
    smi = Chem.MolToSmiles(Chem.MolFromSmiles('c1ccccc1CCO'))
    mol = Chem.MolFromSmiles(smi)
    spans = smiles_atom_char_spans(smi, mol)
    assert len(spans) == mol.GetNumAtoms()
    assert [a for a, _, _ in spans] == list(range(mol.GetNumAtoms()))
    for a, c0, c1 in spans:
        assert c1 > c0
        assert smi[c0:c1].strip('[]').lstrip('+-0123456789')  # non-empty atom text


def test_smiles_atom_char_spans_bracket_atoms():
    from rdkit import Chem
    mol = Chem.MolFromSmiles('[NH3+]CC[O-]')
    smi = Chem.MolToSmiles(mol)
    mol = Chem.MolFromSmiles(smi)
    spans = smiles_atom_char_spans(smi, mol)
    assert len(spans) == 4
    texts = {smi[c0:c1] for _, c0, c1 in spans}
    assert '[NH3+]' in texts and '[O-]' in texts


def test_smiles_atom_char_spans_refuses_non_canonical():
    with pytest.raises(ValueError, match='canonical'):
        smiles_atom_char_spans('OCC')          # canonical is 'CCO'


def test_build_and_verify_span_map():
    from rdkit import Chem
    mol = Chem.MolFromSmiles('c1ccccc1CCO')
    smi = Chem.MolToSmiles(mol)
    mol = Chem.MolFromSmiles(smi)
    prompt = 'INPUT SMILES: %s\nOBJECTIVE: raise potency\n' % smi
    tok = FastCharTok()
    span_map = build_parent_atom_span_map(tok, prompt, smi, mol)
    verify_parent_atom_span_map(span_map, mol.GetNumAtoms(), len(prompt))
    # Character-level stub: one token per character, so each atom's span width equals
    # the width of its atom text.
    for atom_idx, t0, t1 in span_map:
        assert prompt[t0:t1] in smi


def test_span_map_refuses_two_occurrences():
    from rdkit import Chem
    smi = Chem.MolToSmiles(Chem.MolFromSmiles('CCO'))
    prompt = 'INPUT SMILES: %s\nalso %s\n' % (smi, smi)
    with pytest.raises(ValueError, match='occurs 2 times'):
        build_parent_atom_span_map(FastCharTok(), prompt, smi)


def test_span_map_refuses_slow_tokenizer():
    class Slow:
        is_fast = False
    with pytest.raises(ValueError, match='fast'):
        build_parent_atom_span_map(Slow(), 'INPUT SMILES: CCO', 'CCO')


def test_verify_refuses_span_reaching_into_the_completion():
    """E is predicted from X and permitted context only; a span past the prompt would
    be reading the answer."""
    with pytest.raises(ValueError, match='past the'):
        verify_parent_atom_span_map([(0, 0, 2), (1, 2, 3), (2, 3, 99)], 3, 10)


def test_verify_refuses_missing_atom():
    with pytest.raises(ValueError, match='atom 0..2 in that order'):
        verify_parent_atom_span_map([(0, 0, 1), (2, 1, 2)], 3, 10)


def test_verify_accepts_atom_index_order_that_is_not_string_order():
    """_smilesAtomOutputOrder means atom 2 can be WRITTEN before atom 1.

    An earlier version asserted monotonic token starts in atom-index order; measured
    against the pinned Qwen2TokenizerFast it rejected 5 of 300 real D5K parents for no
    reason.  This is the regression.
    """
    verify_parent_atom_span_map([(0, 5, 6), (1, 7, 8), (2, 2, 3)], 3, 10)
    # ROW order, however, is load-bearing: pooled vectors are matched to atoms by row.
    with pytest.raises(ValueError, match='in that order'):
        verify_parent_atom_span_map([(2, 2, 3), (0, 5, 6), (1, 7, 8)], 3, 10)


def test_verify_refuses_empty_and_negative_spans():
    with pytest.raises(ValueError, match='empty token span'):
        verify_parent_atom_span_map([(0, 3, 3)], 1, 10)
    with pytest.raises(ValueError, match='negative token start'):
        verify_parent_atom_span_map([(0, -1, 2)], 1, 10)


# ---------------------------------------------------------------------------
# 7. Loss and head.
# ---------------------------------------------------------------------------

def test_masked_bce_ignores_masked_atoms():
    """A confidently wrong prediction on a MASKED atom must cost exactly nothing."""
    # Atom 2 is a negative the head gets HALF wrong, so unmasking it genuinely moves
    # the loss -- two identically-scored negatives would not, because balancing
    # averages them.
    good = torch.tensor([5.0, -5.0, 0.0])
    tgt = [1.0, 0.0, 0.0]
    all_scored = masked_balanced_bce([good], [tgt], [[1.0, 1.0, 1.0]])['loss']
    masked = masked_balanced_bce([good], [tgt], [[1.0, 1.0, 0.0]])['loss']
    # Flip the masked atom to a confident, wrong prediction: the loss must not move.
    flipped = torch.tensor([5.0, -5.0, 50.0])
    masked_flipped = masked_balanced_bce([flipped], [tgt], [[1.0, 1.0, 0.0]])['loss']
    assert float(masked) == pytest.approx(float(masked_flipped), abs=1e-6)
    assert float(all_scored) != pytest.approx(float(masked_flipped), abs=1e-6)
    # And the masked run really did drop that atom, rather than scoring it as correct.
    assert masked_balanced_bce([good], [tgt], [[1.0, 1.0, 0.0]])['n_neg'] == 1
    assert masked_balanced_bce([good], [tgt], [[1.0, 1.0, 1.0]])['n_neg'] == 2


def test_masked_bce_is_class_balanced():
    """One positive among many negatives must not be drowned.  Adding easy negatives
    leaves the positive's share of the loss unchanged."""
    def loss_with(n_neg):
        lg = torch.tensor([0.0] * (1 + n_neg))
        tgt = [1.0] + [0.0] * n_neg
        mk = [1.0] * (1 + n_neg)
        return float(masked_balanced_bce([lg], [tgt], [mk])['loss'])
    assert loss_with(1) == pytest.approx(loss_with(40), abs=1e-6)


def test_masked_bce_skips_examples_without_both_classes():
    lg = torch.tensor([1.0, 1.0])
    out = masked_balanced_bce([lg], [[1.0, 1.0]], [[1.0, 1.0]])   # no negatives
    assert out['n_scored'] == 0 and out['n_skipped'] == 1
    assert float(out['loss']) == 0.0


def test_masked_bce_gradient_flows():
    lg = torch.tensor([0.5, -0.5, -0.5], requires_grad=True)
    out = masked_balanced_bce([lg], [[1.0, 0.0, 0.0]], [[1.0, 1.0, 1.0]])
    out['loss'].backward()
    assert lg.grad is not None
    assert torch.isfinite(lg.grad).all()
    assert float(lg.grad.abs().sum()) > 0


def test_head_uses_the_plan_state():
    """A causal parent token cannot see a later hypothesis, so the plan state is an
    explicit input -- and changing it MUST change the per-atom scores."""
    torch.manual_seed(0)
    head = EditRegionHead(hidden_size=16, proj_dim=8)
    hidden = torch.randn(1, 12, 16)
    span_map = [(0, 0, 1), (1, 1, 3), (2, 3, 4)]
    a = head(hidden, [span_map], plan_positions=[10])
    b = head(hidden, [span_map], plan_positions=[11])
    assert a[0].shape == (3,)
    assert not torch.allclose(a[0], b[0]), 'the head ignored the plan state'
    no_plan = head(hidden, [span_map], plan_positions=[None])
    assert not torch.allclose(a[0], no_plan[0])


def test_head_pools_over_the_atom_span():
    head = EditRegionHead(hidden_size=4, proj_dim=4)
    hidden = torch.zeros(1, 6, 4)
    hidden[0, 2] = 1.0
    hidden[0, 3] = 3.0
    pooled = head.pool_atoms(hidden[0], [(0, 2, 4)])
    assert torch.allclose(pooled[0], torch.full((4,), 2.0))


# ---------------------------------------------------------------------------
# 8. Metrics: scale and localization stay separate, denominators always printed.
# ---------------------------------------------------------------------------

def _label(n, pos, neg, masked, size_bonus=0):
    return EditRegionLabel(
        n_parent_atoms=n, positive=frozenset(pos), negative=frozenset(neg),
        masked=frozenset(masked), deleted_parent_atoms=frozenset(masked),
        added_product_atoms=frozenset(range(size_bonus)), changed_bonds=(),
        n_regions=1, scored=True, unscored_reason=None, deleted_policy='mask',
        map_source='bounded_mcs', n_mapped_atoms=n - len(masked))


def test_metrics_perfect_and_denominators():
    lab = _label(5, {0, 1}, {2, 3, 4}, set())
    m = edit_region_metrics([lab], [[9.0, 9.0, -9.0, -9.0, -9.0]])
    assert m['all']['atom_precision'] == 1.0
    assert m['all']['atom_recall'] == 1.0
    assert m['all']['region_overlap_iou'] == 1.0
    assert m['all']['top_site_accuracy'] == 1.0
    assert m['all']['top_site_denominator'] == 1
    assert m['all']['atom_precision_denominator'] == 2
    assert m['all']['n_pairs'] == 1


def test_metrics_separate_scale_from_localization():
    """A head that gets the SIZE right and the PLACE wrong must score well on scale and
    at zero on localization, with no single number hiding the difference."""
    lab = _label(6, {0, 1}, {2, 3, 4, 5}, set())
    # Predicts exactly two atoms, both wrong.
    m = edit_region_metrics([lab], [[-9.0, -9.0, 9.0, 9.0, -9.0, -9.0]])
    assert m['all']['scale_mean_predicted_atoms'] == 2.0
    assert m['all']['scale_mean_true_atoms'] == 2.0
    assert m['all']['region_overlap_iou'] == 0.0
    assert m['all']['top_site_accuracy'] == 0.0
    assert m['all']['atom_precision'] == 0.0


def test_metrics_exclude_masked_atoms_from_every_count():
    lab = _label(4, {0}, {1}, {2, 3})
    m = edit_region_metrics([lab], [[9.0, -9.0, 9.0, 9.0]])
    assert m['all']['fp'] == 0, 'a prediction on a masked atom is neither right nor wrong'
    assert m['all']['atom_precision'] == 1.0
    assert m['all']['tn'] == 1


def test_metrics_score_the_equivalence_class():
    lab = derive_edit_region('c1ccccc1', 'Clc1ccccc1')
    scores = [[-1.0] * 6]
    scores[0][2] = 5.0
    m = edit_region_metrics([lab], scores)
    assert m['all']['top_site_accuracy_class'] == 1.0
    assert m['all']['top_site_class_denominator'] == 1
    assert m['all']['top_site_denominator'] == 0, (
        'there is no unambiguous positive atom, so strict top-site has no denominator')
    assert m['all']['n_with_equivalence_classes'] == 1


def test_metrics_stratify_by_change_size():
    small = _label(6, {0}, {1, 2, 3, 4, 5}, set())
    large = EditRegionLabel(
        n_parent_atoms=6, positive=frozenset({0, 1}), negative=frozenset({2, 3, 4, 5}),
        masked=frozenset(), deleted_parent_atoms=frozenset(),
        added_product_atoms=frozenset(range(9)), changed_bonds=(), n_regions=1,
        scored=True, unscored_reason=None, deleted_policy='mask',
        map_source='bounded_mcs', n_mapped_atoms=6)
    assert small.change_stratum == 'small_1_2'
    assert large.change_stratum == 'large_7plus'
    m = edit_region_metrics([small, large],
                            [[9.0, -9, -9, -9, -9, -9], [9.0, 9.0, -9, -9, -9, -9]])
    assert m['small_1_2']['n_pairs'] == 1
    assert m['large_7plus']['n_pairs'] == 1
    assert m['all']['n_pairs'] == 2


def test_metrics_skip_unscored_labels():
    bad = derive_edit_region('CCN.Cl', 'CCO.Cl')
    m = edit_region_metrics([bad], [[0.0] * bad.n_parent_atoms])
    assert 'all' not in m or m.get('all', {}).get('n_pairs', 0) == 0


def test_metrics_refuse_mismatched_rows():
    lab = _label(4, {0}, {1, 2, 3}, set())
    with pytest.raises(ValueError):
        edit_region_metrics([lab], [[0.0, 0.0]])


def test_span_map_collisions_are_reported_not_hidden():
    """Two atoms sharing a BPE token cannot be told apart; that is a ceiling on
    per-atom precision and it has to be visible."""
    from covalentformer_model.edit_region import span_map_collisions
    clean = [(0, 0, 1), (1, 1, 2), (2, 2, 3)]
    assert span_map_collisions(clean) == []
    merged = [(0, 0, 2), (1, 0, 2), (2, 2, 3)]      # 'CC' became one token
    groups = span_map_collisions(merged)
    assert groups == [frozenset({0, 1})]
    chain = [(0, 0, 2), (1, 1, 3), (2, 2, 4), (3, 9, 10)]
    assert span_map_collisions(chain) == [frozenset({0, 1, 2})]


def test_collisions_bound_what_the_head_can_do():
    """Atoms in one collision group get the same pooled vector, hence the same logit."""
    head = EditRegionHead(hidden_size=8, proj_dim=4)
    hidden = torch.randn(1, 6, 8)
    merged = [(0, 1, 3), (1, 1, 3), (2, 3, 4)]
    out = head(hidden, [merged], plan_positions=[5])[0].detach()
    assert float(out[0]) == pytest.approx(float(out[1]), abs=1e-6)
    assert float(out[0]) != pytest.approx(float(out[2]), abs=1e-6)


def test_mmp_fast_path_agrees_with_the_mcs_path():
    """When MMP fragmentation is available the repo's existing mapper supplies the
    core; it must reach the same answer as the bounded MCS, and its removed-atom split
    is cross-checked rather than trusted."""
    mmp = {'core_smiles': 'c1ccccc1C(=O)O', 'removed_fragment': '[*:1]Cl',
           'added_fragment': '[*:1][H]', 'num_cuts': 1}
    fast = derive_edit_region('c1ccc(Cl)cc1C(=O)O', 'c1ccccc1C(=O)O', mmp=mmp)
    slow = derive_edit_region('c1ccc(Cl)cc1C(=O)O', 'c1ccccc1C(=O)O')
    assert fast.map_source == 'mmp_core' and slow.map_source == 'bounded_mcs'
    assert fast.parent_canonical_smiles == slow.parent_canonical_smiles
    assert fast.positive == slow.positive
    assert fast.deleted_parent_atoms == slow.deleted_parent_atoms
    assert not any('mmp mapper removed' in n for n in fast.notes), (
        'the two mappers disagreed on which atoms left')


def test_mmp_path_falls_back_rather_than_failing():
    lab = derive_edit_region('c1ccc(Cl)cc1C(=O)O', 'c1ccccc1C(=O)O',
                             mmp={'core_smiles': 'NOT_A_SMILES'})
    assert lab.scored
    assert lab.map_source == 'bounded_mcs'


def test_masked_atom_with_a_nonfinite_logit_does_not_poison_the_loss():
    """0 * nan is nan.  A masked atom is exactly the one nothing else constrains, so
    its logit is the most likely place for a non-finite value to appear."""
    lg = torch.tensor([2.0, -2.0, float('nan')], requires_grad=True)
    out = masked_balanced_bce([lg], [[1.0, 0.0, 0.0]], [[1.0, 1.0, 0.0]])
    assert torch.isfinite(out['loss']), 'a masked non-finite logit reached the loss'
    out['loss'].backward()
    assert torch.isfinite(lg.grad[:2]).all()


@pytest.mark.parametrize('name,a,b,expected', [
    ('adamantane', 'C1C2CC3CC1CC(C2)C3', 'OC12CC3CC(CC(C3)C1)C2', [[1, 3, 5, 7]]),
    # Hexamethyl -> pentamethylbenzene: the six RING carbons are the positive-derived
    # class.  The six methyls are the DELETION disagreement; they stay masked and out
    # of equivalence_classes, because deleted_policy='mask' says a deleted atom is not
    # a positive and the class metric credits anything inside a class.
    ('hexamethylbenzene', 'Cc1c(C)c(C)c(C)c(C)c1C', 'Cc1c(C)c(C)c(C)c(C)c1',
     [[1, 2, 4, 6, 8, 10]]),
    ('triazine', 'c1ncncn1', 'Cc1ncncn1', [[0, 2, 4]]),
])
def test_highly_symmetric_parents_give_the_right_orbits(name, a, b, expected):
    """The equivalence classes must be the molecule's actual automorphism orbits.

    Adamantane's four bridgehead carbons, hexamethylbenzene's ring carbons and its
    methyls as two separate orbits, triazine's three equivalent carbons.  A wrong
    symmetry treatment would merge or split these.
    """
    lab = derive_edit_region(a, b)
    assert lab.scored, lab.unscored_reason
    assert [sorted(c) for c in lab.equivalence_classes] == expected
    assert lab.negative == frozenset() or not (set().union(*lab.equivalence_classes)
                                               & lab.negative)


@pytest.mark.parametrize('cap', [2, 4, 8, 24, 128])
def test_a_tighter_match_cap_never_gives_a_wrong_answer(cap):
    """Truncation must produce UNSCORED, never a wrong intersection.

    ``GetSubstructMatches(maxMatches=cap+1)`` returning cap+1 means more maps exist, so
    the pair goes unscored; returning <= cap means the set is complete and the
    intersection over it is sound.  Were the cap applied as a silent truncation the
    intersection would be taken over too few maps and come out TOO LARGE, i.e. false
    positives -- so the two outcomes here are 'unscored' or 'the same answer the
    generous cap gives', never a third one.
    """
    args = ('C1C2CC3CC1CC(C2)C3', 'OC12CC3CC(CC(C3)C1)C2')
    tight = derive_edit_region(*args, EditRegionConfig(max_matches_per_side=cap,
                                                      max_candidate_maps=cap * cap))
    generous = derive_edit_region(*args, EditRegionConfig(max_matches_per_side=256,
                                                          max_candidate_maps=65536))
    assert generous.scored
    if tight.scored:
        assert tight.positive == generous.positive
        assert tight.masked == generous.masked
        assert [sorted(c) for c in tight.equivalence_classes] == \
               [sorted(c) for c in generous.equivalence_classes]
    else:
        assert tight.unscored_reason == 'ambiguous_map_unbounded'
        assert tight.negative == frozenset()


def test_disabled_changes_nothing_a_trainer_can_observe():
    """Integration-level version of the off-switch claim, for E ALONE.

    (Deliberately not combined with the contrastive term: the handoff says to test the
    two independently and not to combine them in this sprint. This asserts E is off,
    which is the opposite of combining.)

    Beyond the loss value: the gradients must match, the disabled head must receive no
    gradient of its own, and the RNG stream must be at the same position afterwards --
    a feature that merely adds zero would still have drawn from the generator and
    silently desynchronised every later sample from the control arm.
    """
    def step(use_feature):
        torch.manual_seed(1234)
        w = torch.nn.Parameter(torch.randn(8))
        total = (w ** 2).mean()
        if use_feature:
            cfg = EditRegionConfig()                      # DEFAULT, i.e. disabled
            # A fixed tensor, not torch.randn: drawing here would consume RNG in the
            # feature arm only and the test would be measuring its own artifact. A real
            # trainer runs no head forward at all while E is disabled.
            logits = [torch.tensor([0.4, -0.2, 0.1, -0.9, 0.3], requires_grad=True)]
            aux = edit_region_aux_loss(cfg, logits, [[1., 0, 0, 0, 0]], [[1., 1, 1, 1, 1]])
            total = apply_aux(total, cfg, aux)
            total.backward()
            return float(total.detach()), w.grad.clone(), torch.rand(3), logits[0].grad
        total.backward()
        return float(total.detach()), w.grad.clone(), torch.rand(3), None

    with_f = step(True)
    without = step(False)
    assert with_f[0] == without[0], 'loss value differs'
    assert torch.equal(with_f[1], without[1]), 'gradients differ'
    assert torch.equal(with_f[2], without[2]), 'the RNG stream diverged'
    assert with_f[3] is None, 'the disabled head received a gradient'


def test_deletion_disagreement_alone_is_non_equivalent(monkeypatch):
    """The rank signature must cover the DELETION disagreement, not only positives.

    Regression for a real defect: the signature was built from the positive sets alone,
    so two candidate maps that agreed on every positive atom while deleting differently
    RANKED atoms produced one signature trivially, passed the gate, and emitted
    scored=True with the deletion set intersected down to whatever they happened to
    share -- wrong change_size, wrong stratum, and a negative set derived from an
    unvetted map family.

    No real pair produces this cheaply (the product fixes the retained element multiset,
    so disagreeing deletions are usually symmetry images), so the gate is driven
    directly: two crafted candidate labels, identical positives, deletions on atoms of
    different canonical rank.
    """
    calls = {'n': 0}
    real = E._label_from_map

    def fake(mol_a, mol_b, amap):
        calls['n'] += 1
        # Same positive atom both times; deletions differ and are NOT symmetry images
        # (atom 0 is the carbonyl oxygen, atom 4 a ring carbon, in O=C(O)c1ccccc1).
        deleted = {0} if calls['n'] == 1 else {4}
        return ({6}, deleted, set(), [])

    monkeypatch.setattr(E, '_label_from_map', fake)
    lab = derive_edit_region('c1ccccc1C(=O)O', 'c1ccc(Cl)cc1C(=O)O')
    assert calls['n'] >= 2, 'the fixture needs at least two candidate maps to disagree'
    assert lab.scored is False
    assert lab.unscored_reason == 'ambiguous_map'
    assert lab.negative == frozenset(), 'an unvetted map family must not produce negatives'
    assert any('non-equivalently' in n for n in lab.notes)
    monkeypatch.setattr(E, '_label_from_map', real)


def test_symmetry_equivalent_deletions_still_pass_the_gate(monkeypatch):
    """The counterpart: deletions that differ but share a canonical rank ARE symmetry
    images, and must still be scored rather than thrown away by the stricter gate."""
    calls = {'n': 0}

    def fake(mol_a, mol_b, amap):
        calls['n'] += 1
        # Atoms 5 and 7 are the two meta carbons of O=C(O)c1ccccc1: same rank.
        return ({6}, {5} if calls['n'] == 1 else {7}, set(), [])

    monkeypatch.setattr(E, '_label_from_map', fake)
    lab = derive_edit_region('c1ccccc1C(=O)O', 'c1ccc(Cl)cc1C(=O)O')
    assert lab.scored is True, lab.unscored_reason
    assert lab.positive == frozenset({6})
    assert {5, 7} <= lab.masked, 'the disagreeing deletions stay masked'
    assert not (set().union(*lab.equivalence_classes) & {5, 7}) \
        if lab.equivalence_classes else True, (
        'deletion-derived ambiguity must not enter equivalence_classes')
