"""M5 contract tests: the ADDITIVE M5-S entry, and proof it touched nothing else.

M5-S is X,G,H -> S: given a hypothesis, propose the strategy that TESTS it. The hazard this
file exists for is that `P-S` is X,G -> S -- the same output, WITHOUT the hypothesis as an
input -- so the two differ by exactly the field M5 exists to condition on. A field tuple that
looks close is not the same contract, and collapsing them would silently train the stage on
the wrong conditioning.

THE GOLDEN TABLE IS THE NON-VACUITY HALF. Without it, a change to tasks.py that broke another
arm's prompt would pass this file while M5-S's own test stayed green. The literals were
GENERATED from the tree and verified byte-identical against the pre-change tasks.py taken from
git -- 10 of 10 pre-existing tasks unchanged, M5-S added, none removed -- rather than pinned
after the fact and assumed correct.
"""
import pytest

from sarsmith_model.tasks import (TASK_SPECS, INSTRUCTIONS, Record, instruction_for,
                                  render_completion, render_prompt_body)

REC = dict(parent_smiles='CCO', objective='improve potency', hypothesis='add a methyl group',
           strategy='homologate the chain', product='CCCO', paper_id='d', pair_uid='u')

# instruction_for() is INCLUDED because render_prompt_body EXCLUDES the instruction:
# the first version of this table pinned only body+completion and was VACUOUS for the
# instruction text -- a perturbed arm instruction passed it. Measured, not assumed.
GOLDEN = {
    'M1': {
        'instruction':
            'Propose one analogue of the input ligand that serves the stated objective.\nReply in exactly this format, with no text outside the tags:\n<product>SMILES</product>\nGive exactly one <product> tag containing one SMILES and nothing else inside it.',
        'body': 'INPUT SMILES: CCO\nOBJECTIVE: improve potency',
        'completion': '<product>CCCO</product>',
    },
    'M2': {
        'instruction':
            'Propose a testable hypothesis, a strategy for testing it, and one analogue of the input ligand that serves the stated objective.\nReply in exactly this format, with no text outside the tags:\n<hypothesis>one sentence</hypothesis><strategy>one sentence</strategy><product>SMILES</product>\nGive exactly one <product> tag containing one SMILES and nothing else inside it.',
        'body': 'INPUT SMILES: CCO\nOBJECTIVE: improve potency',
        'completion': '<hypothesis>add a methyl group</hypothesis><strategy>homologate the chain</strategy><product>CCCO</product>',
    },
    'M3-R': {
        'instruction':
            'Propose a testable hypothesis and a strategy for testing it, for the stated objective on the input ligand. Do not propose a product.\nReply in exactly this format, with no text outside the tags:\n<hypothesis>one sentence</hypothesis><strategy>one sentence</strategy>',
        'body': 'INPUT SMILES: CCO\nOBJECTIVE: improve potency',
        'completion': '<hypothesis>add a methyl group</hypothesis><strategy>homologate the chain</strategy>',
    },
    'M3-M': {
        'instruction':
            'Given the input ligand, the objective, and a hypothesis and strategy already chosen, propose one analogue that carries out that plan.\nReply in exactly this format, with no text outside the tags:\n<product>SMILES</product>\nGive exactly one <product> tag containing one SMILES and nothing else inside it.',
        'body': 'INPUT SMILES: CCO\nOBJECTIVE: improve potency\nHYPOTHESIS: add a methyl group\nSTRATEGY: homologate the chain',
        'completion': '<product>CCCO</product>',
    },
    'P-XY': {
        'instruction':
            'Propose one analogue of the input ligand. No objective is supplied for this molecule, so do not assume one.\nReply in exactly this format, with no text outside the tags:\n<product>SMILES</product>\nGive exactly one <product> tag containing one SMILES and nothing else inside it.',
        'body': 'INPUT SMILES: CCO',
        'completion': '<product>CCCO</product>',
    },
    'P-H': {
        'instruction':
            'Propose a testable hypothesis for the stated objective on the input ligand.\nReply in exactly this format, with no text outside the tags:\n<hypothesis>one sentence</hypothesis>',
        'body': 'INPUT SMILES: CCO\nOBJECTIVE: improve potency',
        'completion': '<hypothesis>add a methyl group</hypothesis>',
    },
    'P-S': {
        'instruction':
            'Propose a strategy for the stated objective on the input ligand.\nReply in exactly this format, with no text outside the tags:\n<strategy>one sentence</strategy>',
        'body': 'INPUT SMILES: CCO\nOBJECTIVE: improve potency',
        'completion': '<strategy>homologate the chain</strategy>',
    },
    'P-HY': {
        'instruction':
            'Propose a testable hypothesis and one analogue of the input ligand that serves the stated objective.\nReply in exactly this format, with no text outside the tags:\n<hypothesis>one sentence</hypothesis><product>SMILES</product>\nGive exactly one <product> tag containing one SMILES and nothing else inside it.',
        'body': 'INPUT SMILES: CCO\nOBJECTIVE: improve potency',
        'completion': '<hypothesis>add a methyl group</hypothesis><product>CCCO</product>',
    },
    'P-MH': {
        'instruction':
            'Given the input ligand, the objective and a hypothesis already chosen, propose one analogue consistent with it.\nReply in exactly this format, with no text outside the tags:\n<product>SMILES</product>\nGive exactly one <product> tag containing one SMILES and nothing else inside it.',
        'body': 'INPUT SMILES: CCO\nOBJECTIVE: improve potency\nHYPOTHESIS: add a methyl group',
        'completion': '<product>CCCO</product>',
    },
    'P-MS': {
        'instruction':
            'Given the input ligand, the objective and a strategy already chosen, propose one analogue consistent with it.\nReply in exactly this format, with no text outside the tags:\n<product>SMILES</product>\nGive exactly one <product> tag containing one SMILES and nothing else inside it.',
        'body': 'INPUT SMILES: CCO\nOBJECTIVE: improve potency\nSTRATEGY: homologate the chain',
        'completion': '<product>CCCO</product>',
    },
}


def test_M5_S_prompt_carries_the_HYPOTHESIS_and_supervises_the_STRATEGY():
    """The rendered contract, not the field tuple: the thing that reaches the model."""
    assert TASK_SPECS['M5-S'] == (('parent_smiles', 'objective', 'hypothesis'), ('strategy',))
    r = Record(**REC)
    body = render_prompt_body(r, 'M5-S', 'none')
    # the hypothesis is an INPUT and must appear in the prompt
    assert 'add a methyl group' in body, body
    assert 'HYPOTHESIS' in body, body
    # the strategy is the SUPERVISED OUTPUT and must NOT be given away in the prompt
    assert 'homologate the chain' not in body, 'the supervised target leaked into the prompt'
    text, spans = render_completion(r, 'M5-S')
    assert text == '<strategy>homologate the chain</strategy>', text
    assert [f for f, _, _ in spans] == ['strategy'], spans


def test_M5_S_is_NOT_P_S_and_the_difference_is_the_hypothesis_INPUT():
    """P-S has the same OUTPUT and omits the input that defines M5-S."""
    assert TASK_SPECS['P-S'][1] == TASK_SPECS['M5-S'][1] == ('strategy',)
    assert 'hypothesis' in TASK_SPECS['M5-S'][0]
    assert 'hypothesis' not in TASK_SPECS['P-S'][0]
    r = Record(**REC)
    assert 'add a methyl group' not in render_prompt_body(r, 'P-S', 'none')
    assert 'add a methyl group' in render_prompt_body(r, 'M5-S', 'none')
    # and it carries its OWN instruction rather than reusing P-S's
    assert INSTRUCTIONS['M5-S'] != INSTRUCTIONS['P-S']
    assert 'hypothesis' in INSTRUCTIONS['M5-S'].lower()


@pytest.mark.parametrize('task', sorted(GOLDEN))
def test_every_PRE_EXISTING_task_still_renders_byte_identically(task):
    """THE NON-VACUITY HALF. An additive entry must change no other arm's prompt.

    Verified against the pre-change tasks.py from git at the time M5-S was added: 10 of 10
    pre-existing tasks rendered identically. These literals pin that state so any later edit
    that perturbs another arm fails HERE rather than in a training run.
    """
    r = Record(**REC)
    want = GOLDEN[task]
    # the INSTRUCTION is pinned too. The first version of this table pinned only the body and
    # the completion, and a probe showed it PASSED while another arm's instruction was
    # perturbed -- render_prompt_body excludes the instruction, so the table was vacuous for
    # exactly the text the model is steered by.
    assert instruction_for(task) == want['instruction'], task
    assert render_prompt_body(r, task, 'none') == want['body'], task
    text, _ = render_completion(r, task)
    assert text == want['completion'], task


def test_the_addition_removed_nothing():
    for t in GOLDEN:
        assert t in TASK_SPECS, 'pre-existing task %s disappeared' % t
        assert t in INSTRUCTIONS, 'pre-existing instruction %s disappeared' % t
    assert 'M5-S' in TASK_SPECS and 'M5-S' in INSTRUCTIONS
