"""Task serialization and completion-only loss masks for M1, M2, M3-R and M3-M.

TEMPLATE. The pinned backbone's OWN chat template, applied through
tokenizer.apply_chat_template, not the Alpaca format v6/v6cap3 used. That costs
comparability with every v6/v7/v8 number and the roadmap requires a tokenizer
round-trip check before anything here is trusted -- see assert_round_trip below,
which is why it exists and why it is not optional.

POCKET. pocket_mode is a logged CONDITION, not three code paths:
    none      -- P0. The default for the first comparison.
    residues   -- the one-line residue block, ~40 tokens:
                  "POCKET RESIDUES WITHIN 5.0 A of any ligand atom, with closest approach:"
                  (experiments/covalentformer/add_residue_block_to_corpus.py:50)
    contacts   -- the v6cap3 per-atom table, ~960 prompt tokens against ~100 for
                  the answer, so it dominates context and cost:
                  "MEASURED POCKET CONTACTS of the input ligand, one row per heavy
                   atom (nearest protein atom within 5.0 A):" with the
                  atom/el/faces/chain/dist/ang/interaction columns
                  (experiments/covalentformer/build_w3_pocket_prompts.py:294)
Both strings are reproduced verbatim from those emitters so a v6cap3 prompt and a
v9.3 prompt are byte-comparable. Neither representation is extended or optimized
here.

MISSING FIELDS NEVER BECOME TARGETS. A field that is absent contributes no
completion tokens and no loss. It is never serialized as an empty tag, never
filled with a placeholder, and never reconstructed from a quote in another field.
build_example raises rather than emitting a supervised empty string.
"""
from dataclasses import dataclass, field as _field
from typing import Dict, List, Optional, Sequence, Tuple

# Verbatim from the two existing emitters. Do not reword: v6cap3 prompts carry these bytes.
POCKET_RESIDUE_HDR = ('POCKET RESIDUES WITHIN %.1f A of any ligand atom, '
                      'with closest approach:\n%s\n')
POCKET_CONTACT_HDR = ('MEASURED POCKET CONTACTS of the input ligand, one row per heavy atom '
                      '(nearest protein atom within %.1f A):\n'
                      '%-5s %-2s %-15s %-6s %5s  %4s | %s\n%s')
POCKET_CONTACT_COLS = ('atom', 'el', 'faces', 'chain', 'dist', 'ang', 'interaction')
POCKET_MODES = ('none', 'residues', 'contacts')
DEFAULT_POCKET_CUTOFF = 5.0

# Field markers. Existing tokens only -- no vocabulary additions, so no new embedding
# or output row has to be proven to train, save and reload.
TAGS = {'hypothesis': ('<hypothesis>', '</hypothesis>'),
        'strategy': ('<strategy>', '</strategy>'),
        'product': ('<product>', '</product>')}

# task -> (required input fields, supervised output fields in emission order)
TASK_SPECS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    # The four complete paths. These alone carry the matched first comparison.
    'M1':    (('parent_smiles', 'objective'), ('product',)),
    'M2':    (('parent_smiles', 'objective'), ('hypothesis', 'strategy', 'product')),
    'M3-R':  (('parent_smiles', 'objective'), ('hypothesis', 'strategy')),
    'M3-M':  (('parent_smiles', 'objective', 'hypothesis', 'strategy'), ('product',)),
    # Partial tasks. DISABLED BY DEFAULT -- they must not enter the matched comparison,
    # which uses the same complete-record population for M1, M2 and M3.
    # P-XY is the transformation warm-up and the only task with NO objective: it asks
    # what a chemist did to this molecule, not what they were trying to achieve. It
    # therefore needs its own prompt -- reusing the M1 instruction would imply a goal
    # the record does not carry, and an absent objective must not be read as a blank one.
    'P-XY':  (('parent_smiles',), ('product',)),
    'P-H':   (('parent_smiles', 'objective'), ('hypothesis',)),
    'P-S':   (('parent_smiles', 'objective'), ('strategy',)),
    'P-HY':  (('parent_smiles', 'objective'), ('hypothesis', 'product')),
    'P-MH':  (('parent_smiles', 'objective', 'hypothesis'), ('product',)),
    'P-MS':  (('parent_smiles', 'objective', 'strategy'), ('product',)),
    # M5-S is the hierarchical partial-supervision strategy stage: X,G,H -> S.
    #
    # IT IS NOT 'P-S', AND THE DIFFERENCE IS THE WHOLE CONTRACT. P-S is ('parent_smiles',
    # 'objective') -> ('strategy',): it asks for a strategy WITHOUT being given a hypothesis.
    # M5-S is given the hypothesis as an INPUT and asked for the strategy that tests it. A
    # field tuple that looks close is not the same contract -- the two differ by exactly the
    # field M5 exists to condition on, and collapsing them would silently train the stage on
    # the wrong conditioning.
    #
    # M5-S trains on COMPLETE records only. A missing hypothesis is never invented to fill
    # this input, which is why M5-H carries the hypothesis-only population and M5-S does not.
    'M5-S':  (('parent_smiles', 'objective', 'hypothesis'), ('strategy',)),
}
COMPLETE_TASKS = ('M1', 'M2', 'M3-R', 'M3-M')
PARTIAL_TASKS = ('P-XY', 'P-H', 'P-S', 'P-HY', 'P-MH', 'P-MS')

# Each partial task states its OWN expected outputs. A generator asked for a product
# given only a hypothesis is a different instruction from one given a full plan;
# sharing one instruction would teach the model to guess which fields it was denied.
INSTRUCTIONS = {
    'M1':   'Propose one analogue of the input ligand that serves the stated objective.',
    'M2':   'Propose a testable hypothesis, a strategy for testing it, and one analogue '
            'of the input ligand that serves the stated objective.',
    'M3-R': 'Propose a testable hypothesis and a strategy for testing it, for the stated '
            'objective on the input ligand. Do not propose a product.',
    'M3-M': 'Given the input ligand, the objective, and a hypothesis and strategy already '
            'chosen, propose one analogue that carries out that plan.',
    'P-XY': 'Propose one analogue of the input ligand. No objective is supplied for this '
            'molecule, so do not assume one.',
    'P-H':  'Propose a testable hypothesis for the stated objective on the input ligand.',
    'P-S':  'Propose a strategy for the stated objective on the input ligand.',
    'P-HY': 'Propose a testable hypothesis and one analogue of the input ligand that '
            'serves the stated objective.',
    'P-MH': 'Given the input ligand, the objective and a hypothesis already chosen, propose '
            'one analogue consistent with it.',
    'P-MS': 'Given the input ligand, the objective and a strategy already chosen, propose '
            'one analogue consistent with it.',
    # Its own instruction, not P-S's: this one is GIVEN the hypothesis and must test THAT
    # hypothesis rather than propose a strategy for the objective in general.
    'M5-S': 'Given the input ligand, the objective and a hypothesis already chosen, propose '
            'a strategy for testing that hypothesis. Do not propose a product.',
}

# =================================================================================================
# OUTPUT CONTRACT
#
# THE DEFECT THIS CLOSES. The instructions above state what to answer and never state HOW. The
# parser requires `<product>...</product>`. A frozen arm therefore obeyed "Answer with the product
# only", emitted a bare SMILES, and was failed for it: 2,187 of 2,300 attempts (95.1%) were valid
# untagged SMILES and 0 of 2,300 parsed. Trained arms pass because training installs the tag --
# so the comparison measured whether training installs an unstated output contract, which is a
# fact about our pipeline and not about chemistry.
#
# WHY IT IS DERIVED AND NOT WRITTEN OUT. The contract is generated from TASK_SPECS[task][1], the
# same tuple the parser is given as `expected`. Prompt and parser therefore cannot disagree about
# which fields or which spelling: a task that gains a field gains it in both places at once. A
# hand-written contract string would be a second source of truth and would drift exactly as the
# missing one did.
#
# WHAT IT DELIBERATELY DOES NOT CONTAIN: no chemical example, no sample answer, no scientific
# guidance of any kind. It states the format and stops. An example molecule in the prompt would
# contaminate every arm's output distribution and would make a recovery metric unreadable.
OUTPUT_CONTRACT_VERSION = "contract_v2_2026-12-25"

#: Per-field placeholder. Says what goes in the slot, in format terms only.
_SLOT = {
    "product": "SMILES",
    "hypothesis": "one sentence",
    "strategy": "one sentence",
}


def output_contract(task: str) -> str:
    """The format instruction for `task`, derived from its supervised completion fields."""
    _, produced = TASK_SPECS[task]
    tags = "".join("<%s>%s</%s>" % (f, _SLOT.get(f, "text"), f) for f in produced)
    one = ("Give exactly one <product> tag containing one SMILES and nothing else inside it."
           if "product" in produced else "")
    return ("Reply in exactly this format, with no text outside the tags:\n"
            "%s%s" % (tags, ("\n" + one) if one else ""))


def instruction_for(task: str, *, with_contract: bool = True) -> str:
    """The full user instruction: what to answer, then how to format it.

    `with_contract=False` reproduces the pre-contract prompt EXACTLY, so an existing run can be
    re-rendered as it was actually issued. Engineering runs made before the contract are preserved
    and never retrofitted -- a prompt is part of a run's identity.
    """
    base = INSTRUCTIONS[task]
    if not with_contract:
        return base
    return base + "\n" + output_contract(task)


IGNORE_INDEX = -100


class FieldMissing(ValueError):
    """A task asked for a field the record does not have.

    Raised rather than emitting an empty tag: a supervised empty string teaches the
    model that absence is a valid answer, and a fabricated value is worse.
    """


@dataclass
class Record:
    parent_smiles: str
    objective: str
    hypothesis: Optional[str] = None
    strategy: Optional[str] = None
    product: Optional[str] = None
    pocket_residues: Optional[Sequence[Tuple[str, float]]] = None
    pocket_contacts: Optional[str] = None
    # Provenance travels with the record and NEVER enters the prompt.
    paper_id: Optional[str] = None
    episode_uid: Optional[str] = None
    pair_uid: Optional[str] = None
    plan_id: Optional[str] = None
    engine: Optional[str] = None
    meta: dict = _field(default_factory=dict)

    def get_field(self, name: str) -> Optional[str]:
        """Normalize to a present string or None. NEVER to the text of a missing value.

        float('nan') used to become the supervised string 'nan' -- str() on a scalar
        missing value produces a plausible-looking token and nothing downstream could
        tell it from a real answer. pandas.NA, numpy.nan and None all arrive here from
        the corpus, so each is normalized BEFORE any string conversion.

        A non-string, non-scalar value (list, dict, Record) is a structural error in the
        caller, not a field value, and is refused rather than stringified.
        """
        v = getattr(self, name, None)
        if v is None:
            return None
        if isinstance(v, (list, dict, tuple, set)):
            raise TypeError('%s is %s; a field value must be a string or a missing '
                            'scalar, never a container' % (name, type(v).__name__))
        if isinstance(v, bool):
            raise TypeError('%s is a bool; a text field must not carry a flag' % name)
        if not isinstance(v, str):
            # float('nan'), numpy.nan, pandas.NA, Decimal('NaN'): all missing.
            try:
                if v != v:                      # NaN is the only value unequal to itself
                    return None
            except (TypeError, ValueError):
                return None                     # pandas.NA raises on comparison
            if v is NotImplemented:
                return None
            try:
                import pandas as _pd            # optional; corpus loads bring it anyway
                if _pd.isna(v):
                    return None
            except Exception:
                pass
            v = str(v)
        v = v.strip()
        # Whitespace-only is ABSENT, not present-and-empty. The corpus carries both.
        return v or None


def render_pocket(rec: Record, pocket_mode: str, cutoff: float = DEFAULT_POCKET_CUTOFF) -> str:
    if pocket_mode not in POCKET_MODES:
        raise ValueError('pocket_mode must be one of %r, got %r' % (POCKET_MODES, pocket_mode))
    if pocket_mode == 'none':
        return ''
    if pocket_mode == 'residues':
        if not rec.pocket_residues:
            return ''
        body = ', '.join('%s %.1f' % (name, dist)
                         for name, dist in sorted(rec.pocket_residues, key=lambda kv: kv[1]))
        return '\n' + POCKET_RESIDUE_HDR % (cutoff, body)
    if not rec.pocket_contacts:
        return ''
    return '\n' + POCKET_CONTACT_HDR % ((cutoff,) + POCKET_CONTACT_COLS + (rec.pocket_contacts,))


def render_prompt_body(rec: Record, task: str, pocket_mode: str = 'none',
                       cutoff: float = DEFAULT_POCKET_CUTOFF) -> str:
    """The user-turn content. No product bytes, no quotes, no paper text, no engine."""
    required, _ = TASK_SPECS[task]
    parts = ['INPUT SMILES: %s' % rec.get_field('parent_smiles')]
    if 'objective' in required:
        parts.append('OBJECTIVE: %s' % rec.get_field('objective'))
    for name in ('hypothesis', 'strategy'):
        if name in required:
            v = rec.get_field(name)
            if v is None:
                raise FieldMissing('%s requires %s as INPUT and the record has none' % (task, name))
            parts.append('%s: %s' % (name.upper(), v))
    return '\n'.join(parts) + render_pocket(rec, pocket_mode, cutoff)


def render_completion(rec: Record, task: str) -> Tuple[str, List[Tuple[str, int, int]]]:
    """Returns the completion string and [(field, start_char, end_char)] spans of the
    VALUES only -- tags excluded, so per-field loss never averages over markup."""
    _, outputs = TASK_SPECS[task]
    out, spans = [], []
    pos = 0
    for name in outputs:
        v = rec.get_field(name)
        if v is None:
            raise FieldMissing('%s supervises %s and the record has none; '
                               'an absent field is not an empty target' % (task, name))
        open_t, close_t = TAGS[name]
        out.append(open_t)
        pos += len(open_t)
        spans.append((name, pos, pos + len(v)))
        out.append(v)
        pos += len(v)
        out.append(close_t)
        pos += len(close_t)
    return ''.join(out), spans


def eligible_tasks(rec: Record, include_partial: bool = False) -> List[str]:
    """Which tasks this record can supply WITHOUT inventing anything."""
    names = list(COMPLETE_TASKS) + (list(PARTIAL_TASKS) if include_partial else [])
    ok = []
    for t in names:
        required, outputs = TASK_SPECS[t]
        if all(rec.get_field(f) is not None for f in required) and \
           all(rec.get_field(f) is not None for f in outputs):
            ok.append(t)
    return ok
