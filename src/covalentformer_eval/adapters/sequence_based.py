"""Adapters for the three remaining baselines: Mol2Mol, incremental-CLM and PROBE.

These are the rows the readiness matrix recorded as implementation NOT_STARTED. They are grouped
here because none of them is a 3D structure method (``structure_based``) and none is a chat
language model (``baselines.lm``): Mol2Mol and incremental-CLM are sequence models over SMILES,
and PROBE is an agent that drives one. They share an applicability/accounting contract with the
other eight and differ in what they consume.

WHAT IS REAL HERE, STATED FIRST
-------------------------------
``Mol2MolAdapter`` **has been run against its real checkpoint on CPU and has produced
molecules.** It is the first and so far only baseline in this benchmark for which that is true.
The other two adapters in this module are interface-complete and CPU-tested against fixtures,
with their blockers recorded; neither has been run, and ``run`` refuses rather than pretending.

THE GOAL-BLINDNESS DISCLOSURE, WHICH IS THIS MODULE'S VERSION OF THE ANCHOR PROBLEM
-----------------------------------------------------------------------------------
Mol2Mol and incremental-CLM consume a SMILES and nothing else. They cannot read ``goal_text``.
Asked a mode-B or mode-C query, they answer mode A's question while being scored against a
goal-conditioned reference, so a mode-B number for these methods is not a goal-conditioned
result -- it is an unconditioned result in a goal-conditioned column.

That is exactly the shape of the anchor problem in ``structure_based``: a property of how the
harness had to pose the question, not of the method's chemistry, and invisible in a results
table unless it is carried. It is carried the same way -- a ``policy_disclosure`` string on every
attempt and a composed scored id -- so ``mol2mol`` in mode A and ``mol2mol+goal_blind`` in mode B
cannot be pooled by a consumer that keys on the bare name. Unlike the anchor policy this one is
NOT a choice the harness made: there is no way to give these methods a goal. It is disclosed
rather than fixed, because the alternative -- dropping them from modes B and C -- removes the
comparison the benchmark exists to make.

ATTEMPT ACCOUNTING
------------------
One attempt is one sampled sequence, as in ``baselines.lm``. K scheduled attempts produce exactly
K records with a status, whatever happened, and ``assert_attempt_accounting`` re-checks before
anything is returned. Deduplication is OFF by default: Mol2Mol's sampler can collapse duplicate
sequences, and a stream whose budget was 20 and whose denominator became 14 because the model
repeated itself would report a validity rate over the surviving subset. Duplicates are counted
and reported instead (``n_duplicate_draws``), never removed from the denominator.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from ..generation.interface import GenerationQuery, Mode
from .structure_based import Applicability, RepoProvenance


# =============================================================================================
# Provenance
# =============================================================================================

REINVENT4_REPO = RepoProvenance(
    url="https://github.com/MolecularAI/REINVENT4",
    revision="priors/mol2mol_mmp.prior",
    licence="Apache-2.0",
    pushed_at="unrecorded",
)

#: CORRECTED 2026-12-24: the url recorded here was `ETHmodlab/incremental-clm`, which RETURNS 404
#: -- there is no such repository. The real one is `AkMerk/incremental-clm`, which is what the
#: local clone's `origin` points at and what the clone's own README tells the reader to clone.
#: The licence is MIT, read from the clone's LICENSE file, not "unrecorded-upstream".
#: A revision is only retrievable through a url that resolves, so a wrong url makes a full sha
#: decorative.
INCREMENTAL_CLM_REPO = RepoProvenance(
    url="https://github.com/AkMerk/incremental-clm",
    revision="9e472acd2e96cb000166eab014a9d634320d36f3",
    licence="MIT",
    pushed_at="2026-04-09",
)

PROBE_REPO = RepoProvenance(
    url="https://github.com/PROBE",
    revision="45f91f78b70804315170b39da7db13bb9c9b3e05",
    licence="unrecorded-upstream",
    pushed_at="2026-11-08",
)

#: Mol2Mol's prior, identified the only way it honestly can be.
#:
#: Upstream ships no checksum for it, and REINVENT's OWN integrity check on this file FAILS with
#: "has invalid hash". That failure is an environment artifact, not a corrupted file, and the
#: reason is worth recording because the error text is alarming and will be met again:
#: ``meta_data.check_valid_hash`` hashes ``pickle.dumps(save_dict)`` with numpy arrays inside it,
#: and pickle bytes are not stable across Python or numpy versions. The file records creation
#: under ``uuid.uuid4 3.10.12`` and ``xxhash.xxh3_128_hex 3.4.1``; this environment is Python
#: 3.11.11 with xxhash 3.6.0 and numpy 2.4.6, so the recomputed digest cannot match whatever the
#: publisher computed. The model loads and generates valid chemistry, which is the evidence that
#: the weights are intact; the hash mismatch is evidence about pickle, not about the weights.
#:
#: So the file is pinned by a sha256 computed HERE. That authenticates the local copy against
#: later modification. It does NOT authenticate it against upstream, because upstream published
#: nothing to compare with, and that is the weakest provenance row in this benchmark.
MOL2MOL_PRIOR_SHA256 = "840dcd7c3ecf2dff999a93315524831e38ef0d0c802857a069d0d961f872f0b1"
MOL2MOL_PRIOR_BYTES = 80191445
MOL2MOL_PRIOR_RELPATH = "priors/mol2mol_mmp.prior"

#: Mol2Mol's own recorded metadata, read off the loaded checkpoint, kept so a later file claiming
#: to be this prior can be checked against more than its name.
MOL2MOL_RECORDED_METADATA = {
    "model_id": "173b363880e44b309a8e2d88eb648f7a",
    "hash_id": "5444bf9f95ab74d33d90ecf60a6c09e9",
    "hash_id_format": "xxhash.xxh3_128_hex 3.4.1",
    "origina_data_source": "ChEMBL 28",   # upstream's spelling, kept verbatim
}


def mol2mol_prior_path() -> Optional[str]:
    """Where the prior is, resolved from the environment and never hardcoded.

    A developer's home directory is not provenance and resolves to nothing on another machine,
    so the absolute path is composed from ``REINVENT4_ROOT`` at call time. Returns None when the
    variable is unset, which makes it an applicability ``missing`` entry rather than a crash.
    """
    root = os.environ.get("REINVENT4_ROOT")
    if not root:
        return None
    return os.path.join(root, MOL2MOL_PRIOR_RELPATH)


# =============================================================================================
# Policy disclosure
# =============================================================================================

GOAL_BLIND_DISCLOSURE = (
    "method consumes the parent SMILES only and cannot read the design goal; a mode-B/C score "
    "for it is an UNCONDITIONED result reported in a goal-conditioned column, not a "
    "goal-conditioned result"
)

GOAL_BLIND_POLICY_ID = "goal_blind"


# =============================================================================================
# Attempts
# =============================================================================================

@dataclass
class SequenceAttempt:
    """One sampled sequence, whatever became of it. Mirrors ``lm.adapters.LMAttempt``."""

    query_id: str
    method_id: str
    checkpoint: str
    condition_id: str
    seed: int
    attempt_index: int
    status: str
    product_smiles_raw: Optional[str] = None
    tokens: Optional[int] = None
    runtime: Optional[float] = None

    # ---- diagnostics: raw log only, never a scored row
    parse_reason: str = ""
    raw_text: Optional[str] = None
    is_parent_copy: bool = False
    note: str = ""
    policy_disclosure: str = ""
    #: AGENT EPISODES ONLY. How much work one attempt actually cost. Diagnostics, so they go to
    #: the raw log and never to a scored row -- but they are recorded, because an attempt that
    #: took eight model calls and one that took one are not the same attempt, and an agent whose
    #: internal spend is invisible cannot be compared with a single-call baseline at all.
    n_model_calls: int = 0
    n_tool_calls: int = 0

    @property
    def attempt_uid(self) -> str:
        return (f"{self.method_id}|{self.checkpoint}|{self.condition_id}|{self.seed}"
                f"|{self.query_id}|{self.attempt_index}")


class AttemptAccountingError(RuntimeError):
    pass


def assert_attempt_accounting(attempts: Sequence[SequenceAttempt], k: int) -> None:
    """Exactly K attempts, indices 0..K-1 each once, every status in the contract.

    Deliberately a copy of the rule in ``lm.adapters`` rather than an import of it: the two
    module families are allowed to diverge, and a shared helper would let a change made for one
    silently redefine the budget for the other.
    """
    from ..io.predictions import VALID_STATUS

    if len(attempts) != k:
        raise AttemptAccountingError(
            f"{len(attempts)} attempts emitted against a scheduled budget of {k}. Every "
            "scheduled attempt must be emitted with a status; a missing one shrinks the "
            "denominator and flatters this method.")
    idx = sorted(a.attempt_index for a in attempts)
    if idx != list(range(k)):
        raise AttemptAccountingError(
            f"attempt indices {idx[:8]}... are not exactly 0..{k - 1}")
    bad = sorted({a.status for a in attempts} - set(VALID_STATUS))
    if bad:
        raise AttemptAccountingError(
            f"statuses {bad} are not in the prediction contract {sorted(VALID_STATUS)}")
    uids = [a.attempt_uid for a in attempts]
    if len(set(uids)) != len(uids):
        raise AttemptAccountingError("duplicate attempt uid within one stream")


def attempt_summary(attempts: Sequence[SequenceAttempt]) -> dict:
    from collections import Counter
    st = Counter(a.status for a in attempts)
    smis = [a.product_smiles_raw for a in attempts if a.product_smiles_raw]
    return {
        "n_attempts": len(attempts),
        "by_status": dict(sorted(st.items())),
        "n_parent_copies": sum(1 for a in attempts if a.is_parent_copy),
        "n_duplicate_draws": len(smis) - len(set(smis)),
        "note": ("An invalid or duplicate draw consumed an attempt. These counts are the "
                 "denominator; they are never the surviving subset. Duplicates are reported, "
                 "not removed: removing them would shrink the denominator."),
    }


# =============================================================================================
# Base adapter
# =============================================================================================

class SequenceBaselineAdapter:
    """Shared contract: applicability, input construction, sampling, accounting."""

    base_id: str = ""
    repo: RepoProvenance
    #: True when the method cannot consume a design goal, which makes modes B and C disclosures.
    goal_blind: bool = True
    requires_gpu: bool = False

    @property
    def id(self) -> str:
        """Scored identity in MODE A, where goal-blindness is not a limitation."""
        return self.base_id

    def scored_id(self, mode: Mode) -> str:
        """Scored identity for a given mode, composed so it cannot drift from the policy.

        In mode A the method is asked exactly the question it can answer, so the id is bare. In
        modes B and C a goal was supplied and discarded, so the id carries the qualifier, by the
        same rule the structure adapters apply to the anchor policy: change the policy and the
        id changes with it.
        """
        if self.goal_blind and mode in (Mode.B, Mode.C):
            return f"{self.base_id}+{GOAL_BLIND_POLICY_ID}"
        return self.base_id

    def stream_disclosure(self, mode: Mode) -> str:
        """The disclosure a PredictionStream must declare for this method in this mode."""
        if self.goal_blind and mode in (Mode.B, Mode.C):
            return GOAL_BLIND_DISCLOSURE
        return ""

    def applicability(self, query: GenerationQuery) -> Applicability:
        raise NotImplementedError

    def build_inputs(self, query: GenerationQuery) -> dict:
        raise NotImplementedError

    def run(self, query: GenerationQuery, *, k: int, seed: int,
            condition_id: str = "control") -> List[SequenceAttempt]:
        raise NotImplementedError

    # ---- shared helpers -------------------------------------------------------------

    @staticmethod
    def _canonical(smiles: str) -> Optional[str]:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        try:
            return Chem.MolToSmiles(m, isomericSmiles=True)
        except Exception:
            return None

    def _classify(self, raw: Optional[str], parent_canonical: Optional[str]):
        """(status, canonical_smiles, reason, is_parent_copy) for one raw draw.

        A draw that reproduces the parent is ``ok`` and flagged, NOT filtered. It is a real
        thing the model did -- returning the input unchanged is a known failure mode of
        generative baselines on this task -- and dropping it would hide it while improving the
        validity rate. The flag is what lets the analysis separate the two.
        """
        if raw is None or not str(raw).strip():
            return "empty", None, "model emitted no sequence", False
        canon = self._canonical(str(raw))
        if canon is None:
            return "invalid", None, "rdkit could not parse the generated SMILES", False
        return "ok", canon, "", bool(parent_canonical and canon == parent_canonical)


# =============================================================================================
# 1. Mol2Mol -- REAL, runs on CPU, has produced molecules
# =============================================================================================

class Mol2MolAdapter(SequenceBaselineAdapter):
    """REINVENT4's Mol2Mol MMP prior: parent SMILES in, analogue SMILES out.

    This is the one baseline in the benchmark that has produced a molecule from a real
    checkpoint. It is also the cheapest: 80 MB, CPU, no toolchain, no served endpoint, no GPU.

    NO ANCHOR POLICY IS NEEDED, and that is a genuine difference from Delete and Diffleop rather
    than an oversight. Mol2Mol consumes the whole parent and decides for itself where to change
    it, so the harness supplies no part of the answer. The only disclosure it carries is
    goal-blindness, which applies in modes B and C.

    DEDUPLICATION IS OFF. ``unique_sequences=False`` is passed deliberately: the sampler can
    collapse repeated sequences, and a budget of K that returns fewer than K rows is no longer a
    budget. Duplicates are counted in ``attempt_summary`` instead.
    """

    base_id = "mol2mol"
    repo = REINVENT4_REPO
    goal_blind = True
    requires_gpu = False

    def __init__(self, prior_path: Optional[str] = None, device: str = "cpu"):
        self.prior_path = prior_path if prior_path is not None else mol2mol_prior_path()
        self.device = device
        self._adapter = None          # lazily loaded; loading is 80 MB and a pickle

    # ---- provenance -------------------------------------------------------------------

    @property
    def checkpoint_id(self) -> str:
        return f"MolecularAI/REINVENT4@{MOL2MOL_PRIOR_RELPATH}"

    def verify_prior(self) -> dict:
        """Size and sha256 of the prior as it is on disk now, against the pinned values.

        Separate from loading, and callable without loading, because the point of a checksum is
        to be checkable before the pickle is executed.
        """
        p = self.prior_path
        if not p or not os.path.exists(p):
            return {"present": False, "path": p, "matches": False,
                    "reason": "prior not present; set REINVENT4_ROOT"}
        size = os.path.getsize(p)
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        return {
            "present": True, "path": p, "size_bytes": size, "sha256": digest,
            "expected_size_bytes": MOL2MOL_PRIOR_BYTES,
            "expected_sha256": MOL2MOL_PRIOR_SHA256,
            "matches": (size == MOL2MOL_PRIOR_BYTES and digest == MOL2MOL_PRIOR_SHA256),
            "upstream_checksum_published": False,
            "note": ("sha256 computed here; upstream publishes none, so this authenticates the "
                     "local copy and not its origin. REINVENT's own hash check fails for an "
                     "environment reason -- see MOL2MOL_PRIOR_SHA256's docstring."),
        }

    # ---- applicability ----------------------------------------------------------------

    def applicability(self, query: GenerationQuery) -> Applicability:
        missing: List[str] = []
        notes: List[str] = []

        if not query.parent_smiles or self._canonical(query.parent_smiles) is None:
            missing.append("parent_smiles (unparseable or absent)")

        if not self.prior_path:
            missing.append("REINVENT4_ROOT (environment variable is unset)")
        elif not os.path.exists(self.prior_path):
            missing.append(f"mol2mol prior at {MOL2MOL_PRIOR_RELPATH}")

        try:
            import reinvent  # noqa: F401
        except Exception:
            missing.append("the reinvent package (pip install -e the REINVENT4 checkout)")

        if query.mode in (Mode.B, Mode.C):
            notes.append(GOAL_BLIND_DISCLOSURE)
        if query.mode is Mode.C:
            notes.append("pocket context is discarded: Mol2Mol is a 2D sequence model")

        return Applicability(ok=not missing, missing=missing, notes=notes)

    # ---- inputs -----------------------------------------------------------------------

    def build_inputs(self, query: GenerationQuery) -> dict:
        """Exactly what reaches the model. One field, which is the point.

        Built from ``as_model_input`` so the leakage boundary is the same one every other
        adapter crosses, then reduced to the single field Mol2Mol can consume. The discarded
        keys are recorded rather than dropped silently, so a reader can see that a goal was
        supplied and ignored.
        """
        payload = query.as_model_input()
        parent = payload["parent_smiles"]
        discarded = sorted(set(payload) - {"parent_smiles", "query_id", "mode"})
        return {
            "smiles": [parent],
            "parent_smiles": parent,
            "query_id": payload["query_id"],
            "mode": payload["mode"],
            "discarded_inputs": discarded,
            "policy_disclosure": self.stream_disclosure(query.mode),
        }

    # ---- the model --------------------------------------------------------------------

    def load(self):
        """Load the prior onto CPU. Loading executes a pickle, so it is explicit and lazy."""
        if self._adapter is not None:
            return self._adapter
        if not self.prior_path or not os.path.exists(self.prior_path):
            raise RuntimeError(
                f"mol2mol prior not found at {self.prior_path!r}. Set REINVENT4_ROOT to the "
                "REINVENT4 checkout; this adapter will not download anything.")
        import torch
        from reinvent.runmodes.create_adapter import create_adapter
        # REINVENT logs "has invalid hash" here. It is an environment artifact and not a
        # corrupted file -- see MOL2MOL_PRIOR_SHA256. Deliberately NOT silenced: a provenance
        # warning that this harness hides is a provenance warning nobody sees.
        adapter, _save_dict, model_type = create_adapter(
            self.prior_path, "inference", torch.device(self.device))
        if model_type != "Mol2Mol":
            raise RuntimeError(
                f"{self.prior_path} is a {model_type!r} model, not Mol2Mol. Scoring it as "
                "mol2mol would mislabel the row.")
        self._adapter = adapter
        return adapter

    def run(self, query: GenerationQuery, *, k: int, seed: int,
            condition_id: str = "control") -> List[SequenceAttempt]:
        """K draws for one query. Returns exactly K accounted attempts.

        A failure to load or sample becomes K ``error`` attempts, not an exception that loses the
        budget: the attempts were scheduled and the run paid for them.
        """
        if k < 1:
            raise AttemptAccountingError("a budget of fewer than one attempt is not a budget")

        app = self.applicability(query)
        method_id = self.scored_id(query.mode)
        disclosure = self.stream_disclosure(query.mode)
        if not app.ok:
            out = [SequenceAttempt(
                query_id=query.query_id, method_id=method_id, checkpoint=self.checkpoint_id,
                condition_id=condition_id, seed=seed, attempt_index=i, status="refused",
                parse_reason="not applicable: " + "; ".join(app.missing),
                policy_disclosure=disclosure) for i in range(k)]
            assert_attempt_accounting(out, k)
            return out

        bundle = self.build_inputs(query)
        parent_canon = self._canonical(bundle["parent_smiles"])
        t0 = time.time()
        try:
            import torch
            from reinvent.runmodes.samplers.mol2mol import Mol2MolSampler

            # LOAD BEFORE SEEDING, and never inside the sampler's argument list.
            # load() consumes RNG on its first, uncached call. While the load call sat in the
            # constructor's argument list it was evaluated AFTER torch.manual_seed(seed), so the
            # first run() sampled from a post-load RNG state and every later one from a pre-load
            # state -- the same seed and the same k returned DIFFERENT molecules. Measured
            # 2026-12-25 against the real prior: seed-then-load is non-deterministic, load-then-
            # seed is deterministic. Guarded by TestMol2MolIsReproducible.
            model = self.load()
            torch.manual_seed(seed)
            sampler = Mol2MolSampler(
                model=model, batch_size=k, sample_strategy="multinomial",
                isomeric=False, randomize_smiles=False,
                unique_sequences=False,     # see the class docstring: the budget stays the budget
            )
            batch = sampler.sample(bundle["smiles"])
            draws = [str(s) for s in list(batch.output)]
        except Exception as exc:                                      # noqa: BLE001
            runtime = time.time() - t0
            out = [SequenceAttempt(
                query_id=query.query_id, method_id=method_id, checkpoint=self.checkpoint_id,
                condition_id=condition_id, seed=seed, attempt_index=i, status="error",
                runtime=runtime, parse_reason=f"{type(exc).__name__}: {exc}"[:300],
                policy_disclosure=disclosure) for i in range(k)]
            assert_attempt_accounting(out, k)
            return out
        runtime = time.time() - t0

        # The sampler may return fewer or more than K. Fewer -> the missing draws are `empty`
        # attempts, because the budget was K. More -> the extras are DISCARDED from the front of
        # nothing: the first K in the sampler's own order are taken, so the choice is not a
        # quality filter. Both are recorded.
        out: List[SequenceAttempt] = []
        for i in range(k):
            raw = draws[i] if i < len(draws) else None
            status, canon, reason, is_copy = self._classify(raw, parent_canon)
            note = ""
            if raw is None:
                note = (f"sampler returned {len(draws)} sequences for a budget of {k}; this "
                        "attempt is counted as empty rather than dropped")
            out.append(SequenceAttempt(
                query_id=query.query_id, method_id=method_id, checkpoint=self.checkpoint_id,
                condition_id=condition_id, seed=seed, attempt_index=i, status=status,
                product_smiles_raw=canon if status == "ok" else None,
                runtime=runtime / max(k, 1), parse_reason=reason, raw_text=raw,
                is_parent_copy=is_copy, note=note, policy_disclosure=disclosure))

        assert_attempt_accounting(out, k)
        return out


# =============================================================================================
# 2. incremental-CLM -- interface complete, BLOCKED on a usable prior
# =============================================================================================

class IncrementalCLMAdapter(SequenceBaselineAdapter):
    """ETH incremental chemical language model: a SMILES LSTM fine-tuned on a focused set.

    BLOCKER, recorded rather than worked around: **there is no general pretrained prior.** The
    11 ``.h5`` files in the upstream clone (283 MB) are all under ``example_workspace/`` -- the
    repository's own PPARG demo runs (``pparg_2l_rnd.h5``, ``runs/prospective*/models/*.h5``).
    They are a demo artifact for a different target, and scoring them as a baseline would report
    a PPARG-focused model's opinion of a covalent-programme parent. ``REGISTRY.md`` marks this
    method ``READY (asset)``; weights were present and weights were not usable, and that
    distinction is the whole finding.

    Using it as a baseline requires a decision this adapter cannot make on its own: either
    fine-tune on OUR training partition -- which makes it a different method from the published
    one, and cannot happen before the split is frozen -- or obtain a general prior. The
    interface is complete so that whichever is chosen is a configuration change and not a
    rewrite.

    ``run`` therefore refuses. It does not return zero molecules, because "the model generated
    nothing" and "the model was never executed" must not be the same row in a results table.
    """

    base_id = "incremental_clm"
    repo = INCREMENTAL_CLM_REPO
    goal_blind = True
    requires_gpu = False

    #: The blocker, in the matrix's own vocabulary.
    #:
    #: SETTLED 2026-12-24. The question was whether legitimate pretrained weights exist or whether
    #: the published method requires programme-specific training. The answer is BOTH, and it is
    #: established from the repository rather than inferred:
    #:
    #:  1. NO GENERAL PRIOR IS PUBLISHED ANYWHERE. The clone's whole git history has ever added
    #:     exactly 11 .h5 files, all under `example_workspace/`. The single GitHub release
    #:     (AkMerk/incremental-clm v0.1.0, "Release for Zenodo") carries ZERO assets -- it is a
    #:     source snapshot for minting a DOI, not weights. The README contains no Zenodo DOI, no
    #:     figshare link and no download step for a model: `ift pretrain train` is step 4 of the
    #:     pipeline, which is to say the user trains the prior.
    #:  2. `pparg_2l_rnd.h5` IS NOT A GENERAL PRIOR MISNAMED. `ift prepare <target>` runs
    #:     `_assets/queries/query_target.sql`, which selects `canonical_smiles` for compounds with
    #:     an activity against `target_dictionary` rows whose `pref_name LIKE 'Peroxisome%'` and
    #:     `tax_id = 9606`. The pretraining corpus for that filename is therefore PPARgamma ACTIVES
    #:     ONLY -- it is a PPARgamma-focused CLM, not ChEMBL with PPARgamma held out. Scoring it
    #:     would report a PPARgamma model's opinion of a covalent-programme parent, which is the
    #:     mistake this adapter refuses.
    #:  3. THE METHOD IS PROGRAMME-SPECIFIC BY CONSTRUCTION, so a general prior would not by itself
    #:     make it runnable. Its contribution IS the incremental fine-tune on an SAR series ordered
    #:     by increasing potency (steps 5-7). There is no inference mode that consumes a parent
    #:     SMILES without first being fine-tuned on a potency-ordered series, so incremental-CLM
    #:     cannot be a drop-in generator over single-parent queries at all: it needs a SERIES per
    #:     query, with measured values, in increasing order.
    #:
    #: That third point is the one that matters for this benchmark and is not a GPU problem.
    blocker = ("no general pretrained prior: the 11 .h5 files present are the repository's PPARG "
               "demo runs under example_workspace/, and `ift prepare pparg` trains on PPARG "
               "ACTIVES ONLY (query_target.sql filters pref_name LIKE 'Peroxisome%'), so they are "
               "a PPARG-focused CLM and not a general prior. None is published: the one GitHub "
               "release carries zero assets and the README has no model download. Beyond the "
               "prior, the method is programme-specific BY CONSTRUCTION -- it generates only "
               "after an incremental fine-tune on a potency-ordered SAR SERIES, so it needs a "
               "series per query and not a parent SMILES.")
    blocker_class = "external (asset/licence/approval) + method-design mismatch"

    def __init__(self, prior_h5: Optional[str] = None, clone_root: Optional[str] = None):
        self.prior_h5 = prior_h5
        self.clone_root = clone_root

    @property
    def checkpoint_id(self) -> str:
        return f"AkMerk/incremental-clm@{self.repo.revision[:12]}"

    def applicability(self, query: GenerationQuery) -> Applicability:
        missing: List[str] = []
        notes: List[str] = []

        if not query.parent_smiles or self._canonical(query.parent_smiles) is None:
            missing.append("parent_smiles (unparseable or absent)")

        if not self.prior_h5:
            missing.append("a general pretrained prior (.h5) -- none exists upstream")
            notes.append(self.blocker)
        elif not os.path.exists(self.prior_h5):
            missing.append(f"prior file {self.prior_h5}")
        elif "example_workspace" in os.path.abspath(self.prior_h5):
            # Refused on the PATH, deliberately: this is the exact mistake the registry made,
            # and a check that only looked at "is a file present" would make it again.
            missing.append(
                f"a prior that is not a demo artifact: {self.prior_h5} is under "
                "example_workspace/, which holds PPARG demo runs, not a general prior")
            notes.append(self.blocker)

        if query.mode in (Mode.B, Mode.C):
            notes.append(GOAL_BLIND_DISCLOSURE)

        return Applicability(ok=not missing, missing=missing, notes=notes)

    def build_inputs(self, query: GenerationQuery) -> dict:
        payload = query.as_model_input()
        parent = payload["parent_smiles"]
        return {
            "seed_smiles": parent,
            "parent_smiles": parent,
            "query_id": payload["query_id"],
            "mode": payload["mode"],
            "discarded_inputs": sorted(set(payload) - {"parent_smiles", "query_id", "mode"}),
            "policy_disclosure": self.stream_disclosure(query.mode),
            "prior_h5": self.prior_h5,
        }

    def run(self, query: GenerationQuery, *, k: int, seed: int,
            condition_id: str = "control") -> List[SequenceAttempt]:
        raise NotImplementedError(
            "incremental_clm has no general pretrained prior, so it cannot be run as a baseline. "
            f"{self.blocker} Refusing rather than returning an empty result: 'generated nothing' "
            "and 'was never executed' must not look the same in a table.")


# =============================================================================================
# 3. PROBE -- interface complete, BLOCKED on a served backend
# =============================================================================================

class ProbeAdapter(SequenceBaselineAdapter):
    """PROBE: an agent that drives a local OpenAI-compatible endpoint.

    BLOCKER: it has no weights of its own and needs a SERVED model, intended to be Qwen3. The
    readiness matrix classes that ``A100-only`` -- serving an 8B model for an agentic loop is not
    something the 16 GB V100 does alongside anything else, and both A100s are committed.

    A SECOND, SCIENTIFIC BLOCKER, recorded because it will not be solved by finding a GPU: PROBE
    is an agent, so its attempt accounting is not one-call-one-attempt. One scheduled attempt is
    an agent EPISODE that may contain many model calls, retries and tool invocations. Counting
    episodes as attempts while the language-model baselines count calls would compare a method
    that may retry internally against methods that may not, and the retry budget would sit
    inside the agent where this harness cannot see it. ``episode_call_budget`` is therefore part
    of the method's identity here, and the scored id carries it, so two PROBE configurations with
    different internal budgets cannot be pooled.

    ``run`` refuses: no endpoint is configured, and an agent adapter that silently returned
    nothing would be indistinguishable from an agent that gave up.
    """

    base_id = "probe"
    repo = PROBE_REPO
    goal_blind = False        # PROBE CAN read a goal; it is an agent over a chat model
    requires_gpu = True

    blocker = ("needs a served OpenAI-compatible LLM backend (intended: qwen3-8b). No endpoint is "
               "configured and no weights of its own exist.")
    blocker_class = "A100-only"

    #: Nothing has been run against real weights. Kept empty and asserted by a test, so a green
    #: suite of stub tests cannot be mistaken for a working agent.
    verified_against: tuple = ()

    def __init__(self, endpoint: Optional[str] = None, served_model: Optional[str] = None,
                 episode_call_budget: int = 8, tool_call_budget: int = 4,
                 backend=None, temperature: float = 0.7, max_tokens: int = 512):
        self.endpoint = endpoint
        self.served_model = served_model
        self.episode_call_budget = int(episode_call_budget)
        #: Tool turns are budgeted SEPARATELY from model calls. One cap cannot express both "you
        #: may think for eight turns" and "you may not call the validator forty times", and an
        #: agent that spends its whole budget in the tool channel never answers.
        self.tool_call_budget = int(tool_call_budget)
        #: CONFIGURATION, not a code path. A StubChatBackend and an OpenAICompatBackend satisfy
        #: one interface; moving to real weights constructs a different object and edits nothing.
        self.backend = backend
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)

    @property
    def checkpoint_id(self) -> str:
        """The backend's own id when one is configured, so a STUB run is stamped as one."""
        if self.backend is not None:
            return getattr(self.backend, "checkpoint_id",
                           f"PROBE/served:{self.served_model or 'none'}")
        return f"PROBE@{self.repo.revision[:12]}/served:{self.served_model or 'none'}"

    @property
    def id(self) -> str:
        """Carries the internal call budget, because it changes what the method IS."""
        return f"{self.base_id}+calls{self.episode_call_budget}"

    def scored_id(self, mode: Mode) -> str:
        return self.id

    def stream_disclosure(self, mode: Mode) -> str:
        return (f"one attempt is an AGENT EPISODE of up to {self.episode_call_budget} model "
                "calls, not a single generation call; it is not comparable attempt-for-attempt "
                "with the single-call language-model baselines")

    def applicability(self, query: GenerationQuery) -> Applicability:
        missing: List[str] = []
        notes: List[str] = [self.stream_disclosure(query.mode)]

        if not query.parent_smiles or self._canonical(query.parent_smiles) is None:
            missing.append("parent_smiles (unparseable or absent)")
        if not self.endpoint:
            missing.append("a served OpenAI-compatible endpoint")
            notes.append(self.blocker)
        if not self.served_model:
            missing.append("the served model name")
        if self.episode_call_budget < 1:
            missing.append("an episode call budget of at least 1")

        return Applicability(ok=not missing, missing=missing, notes=notes)

    def build_inputs(self, query: GenerationQuery) -> dict:
        """PROBE can consume the goal, so the payload is the full allowed model input.

        Passed through ``as_model_input`` unchanged rather than reassembled, so PROBE crosses
        exactly the same leakage boundary as every other method and no field reaches it that
        ``build_query`` did not allow.
        """
        payload = query.as_model_input()
        return {
            "payload": payload,
            "endpoint": self.endpoint,
            "served_model": self.served_model,
            "episode_call_budget": self.episode_call_budget,
            "policy_disclosure": self.stream_disclosure(query.mode),
        }

    # ---- the episode loop -------------------------------------------------------------

    def _messages(self, query: GenerationQuery) -> List[dict]:
        """The opening turn. Crosses the SAME leakage boundary as every other method.

        Built from ``build_inputs``, which is built from ``as_model_input``, so no field reaches
        PROBE that ``build_query`` did not allow. PROBE may read a goal -- it is an agent over a
        chat model and goal-blindness is not claimed for it -- but it may not read anything else.
        """
        payload = self.build_inputs(query)["payload"]
        lines = [f"Starting molecule (SMILES): {payload['parent_smiles']}"]
        if payload.get("goal_text"):
            lines.append(f"\nDesign goal: {payload['goal_text']}")
            if payload.get("goal_class"):
                lines.append(f"Goal category: {payload['goal_class']}")
        if payload.get("hypothesis_text"):
            lines.append(f"\nDesign hypothesis: {payload['hypothesis_text']}")
        lines.append(
            "\nYou may call the available tools to check your work. When you are ready, answer "
            "in exactly this format and nothing else:\nPRODUCT: <a single SMILES string>\n"
            "Propose ONE molecule. Do not list alternatives and do not repeat the starting "
            "molecule unchanged.")
        return [
            {"role": "system",
             "content": "You are a medicinal chemist proposing the next analogue in a lead "
                        "optimisation campaign."},
            {"role": "user", "content": "\n".join(lines)},
        ]

    def _episode(self, query: GenerationQuery, *, seed: int):
        """Run ONE episode. Returns (status, smiles, reason, n_model_calls, n_tool_calls, text).

        Budgets are hard ceilings checked BEFORE each call, so the loop can never call past them;
        the tests assert the backend's own call count, not just the number this reports.
        """
        from ..baselines import probe_backend as pb

        messages = self._messages(query)
        n_calls = n_tools = 0
        last_text = ""

        while n_calls < self.episode_call_budget:
            resp = self.backend.chat(
                messages, max_tokens=self.max_tokens, temperature=self.temperature,
                seed=seed, tools=pb.TOOL_SCHEMAS)
            n_calls += 1
            last_text = resp.text or last_text

            if resp.tool_calls:
                if n_tools >= self.tool_call_budget:
                    return ("empty", None,
                            f"tool call budget of {self.tool_call_budget} exhausted after "
                            f"{n_calls} model calls; the episode never produced an answer",
                            n_calls, n_tools, last_text)
                messages = list(messages) + [
                    {"role": "assistant", "content": resp.text or "",
                     "tool_calls": [{"type": "function",
                                     "function": {"name": c.name,
                                                  "arguments": json.dumps(c.arguments)}}
                                    for c in resp.tool_calls]}]
                for call in resp.tool_calls:
                    if n_tools >= self.tool_call_budget:
                        break
                    n_tools += 1
                    # The result goes back as a `tool` turn, so the model SEES what it asked for.
                    # Without this the tool channel is decorative and the agent is just sampling.
                    messages.append({"role": "tool", "name": call.name,
                                     "content": pb.run_tool(call)})
                continue

            smi, reason = self._parse_answer(resp.text or "")
            if smi is not None:
                return ("ok", smi, "", n_calls, n_tools, last_text)
            if n_calls >= self.episode_call_budget:
                break
            # Not an answer and not a tool call: tell it so and let it spend another turn.
            messages = list(messages) + [
                {"role": "assistant", "content": resp.text or ""},
                {"role": "user",
                 "content": f"That was not usable ({reason}). Answer with exactly one line: "
                            "PRODUCT: <SMILES>"}]

        if last_text.strip():
            smi, reason = self._parse_answer(last_text)
            if smi is not None:
                return ("ok", smi, "", n_calls, n_tools, last_text)
            return ("invalid", None,
                    f"episode call budget of {self.episode_call_budget} exhausted; last reply "
                    f"unusable ({reason})", n_calls, n_tools, last_text)
        return ("empty", None,
                f"episode call budget of {self.episode_call_budget} exhausted with no answer",
                n_calls, n_tools, last_text)

    @staticmethod
    def _parse_answer(text: str):
        """Find the single PRODUCT: molecule. Refuses to CHOOSE among several.

        Taking the best of several candidates would give PROBE K draws inside one attempt while
        its budget says one -- retrospective selection, and the same error the rule baselines are
        forbidden from making by re-drawing.
        """
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        if not text or not text.strip():
            return None, "no text"
        marked = [ln.split("PRODUCT:", 1)[1].strip()
                  for ln in text.splitlines() if "PRODUCT:" in ln]
        if not marked:
            return None, "no PRODUCT: marker"
        if len(marked) > 1:
            return None, f"{len(marked)} PRODUCT: lines; refusing to choose among candidates"
        cand = marked[0].split()[0] if marked[0].split() else ""
        if not cand:
            return None, "marker present but empty"
        if "*" in cand:
            return None, "contains_dummy_atom"
        m = Chem.MolFromSmiles(cand)
        if m is None or m.GetNumHeavyAtoms() == 0:
            return None, "marker_present_but_unusable"
        return Chem.MolToSmiles(m), ""

    def run(self, query: GenerationQuery, *, k: int, seed: int,
            condition_id: str = "control") -> List[SequenceAttempt]:
        """K EPISODES for one query. Returns exactly K accounted attempts.

        One attempt is one EPISODE, which may contain several model calls and tool turns. That is
        disclosed on every row, because an episode and a single generation call are not
        comparable attempt-for-attempt.
        """
        if k < 1:
            raise AttemptAccountingError("a budget of fewer than one attempt is not a budget")

        method_id = self.scored_id(query.mode)
        disclosure = self.stream_disclosure(query.mode)

        if self.backend is None:
            # Unchanged behaviour when nothing is configured: refuse rather than return an empty
            # result, which would be indistinguishable from an agent that gave up.
            raise NotImplementedError(
                f"probe cannot be run: {self.blocker} Configure a backend "
                "(baselines.probe_backend.OpenAICompatBackend, or StubChatBackend for the "
                "loop tests). Refusing rather than returning an empty result, which would be "
                "indistinguishable from an agent that gave up.")

        app = self.applicability(query)
        if not app.ok:
            out = [SequenceAttempt(
                query_id=query.query_id, method_id=method_id, checkpoint=self.checkpoint_id,
                condition_id=condition_id, seed=seed, attempt_index=i, status="refused",
                parse_reason="not applicable: " + "; ".join(app.missing),
                policy_disclosure=disclosure) for i in range(k)]
            assert_attempt_accounting(out, k)
            return out

        out: List[SequenceAttempt] = []
        for i in range(k):
            # One stream per (query, condition, seed, attempt): two episodes must not share a
            # seed, or they are not independent draws.
            ep_seed = (abs(hash((query.query_id, condition_id, seed, i))) % (2 ** 31 - 1)) or 1
            t0 = time.time()
            try:
                status, smi, reason, n_calls, n_tools, raw = self._episode(query, seed=ep_seed)
            except Exception as exc:                                      # noqa: BLE001
                # A failing backend must cost the attempt, not the accounting.
                out.append(SequenceAttempt(
                    query_id=query.query_id, method_id=method_id, checkpoint=self.checkpoint_id,
                    condition_id=condition_id, seed=seed, attempt_index=i, status="error",
                    runtime=time.time() - t0,
                    parse_reason=f"{type(exc).__name__}: {exc}"[:300],
                    policy_disclosure=disclosure))
                continue
            out.append(SequenceAttempt(
                query_id=query.query_id, method_id=method_id, checkpoint=self.checkpoint_id,
                condition_id=condition_id, seed=seed, attempt_index=i, status=status,
                product_smiles_raw=smi, runtime=time.time() - t0, parse_reason=reason,
                raw_text=raw, policy_disclosure=disclosure,
                is_parent_copy=bool(smi and self._canonical(query.parent_smiles) == smi),
                n_model_calls=n_calls, n_tool_calls=n_tools))
        assert_attempt_accounting(out, k)
        return out


# =============================================================================================
# Registry
# =============================================================================================

REGISTRY: Dict[str, Callable[[], SequenceBaselineAdapter]] = {
    "mol2mol": Mol2MolAdapter,
    "incremental_clm": IncrementalCLMAdapter,
    "probe": ProbeAdapter,
}


def get(method_id: str) -> SequenceBaselineAdapter:
    try:
        return REGISTRY[method_id]()
    except KeyError:
        raise KeyError(
            f"no sequence/agent baseline {method_id!r}; known: {sorted(REGISTRY)}") from None
