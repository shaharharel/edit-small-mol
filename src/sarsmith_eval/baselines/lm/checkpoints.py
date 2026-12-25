"""Checkpoint provenance for the language-model baselines.

A model name is not provenance. "ChemDFM-v2.0-14B" names a repository whose contents change:
the same name served different weights before and after 2026-01-14. For a benchmark number to be
reproducible by somebody who was not here, the record has to be enough to fetch THE SAME BYTES --
repository, revision, per-file sha256 and size -- and enough to know whether those bytes may be
redistributed at all, which is a licence question that cannot be answered later from a model name.

Everything in ``REGISTRY`` below was read from the HuggingFace API on 2026-12-24, not copied from
a handoff or from an earlier registry. The revisions are the commit each repository's ``main``
resolved to on that date; the sha256 values are the LFS object hashes, which is what
``huggingface_hub`` verifies a download against.

WHAT A ``checkpoint_id`` IS AND WHY IT IS SHAPED THIS WAY

``repo_id@revision[:12]``. It is written into every prediction row, so two streams produced by
different revisions of the same repository cannot be pooled by accident: the strings differ, and
``writers.PredictionStream`` refuses a stream whose rows disagree. A bare "chemdfm" would have
made that error invisible.

THE STAND-IN FLAG

``is_stand_in`` marks a checkpoint that exists only to exercise plumbing -- the tiny random GPT-2
used by the CPU tests. Its outputs are noise by construction. The flag is propagated into the run
record and forces the evaluation manifest's ``source`` to ``fixture``, because a report built from
a random 112k-parameter model rendering the same tables as a real one is precisely the failure
the CLI's source stamp exists to prevent.

NOTHING HERE DOWNLOADS ANYTHING. Acquisition is a separate, approved task; this module only
records what would have to be fetched, where it must be staged, and what blocks it.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

#: Where large weights go. The V100 (ai-gpu) has ~1.2 GB free on / and cannot host any of these
#: even before VRAM is considered; machine B's scratch volume had 173 GB free on 2026-12-24.
STAGING_ROOT = "/mnt/bescratch/_lm_checkpoints_baselines"


class CheckpointProvenanceError(RuntimeError):
    pass


@dataclass(frozen=True)
class WeightFile:
    """One file that must be fetched, with the hash a download is verified against."""

    path: str
    size_bytes: int
    sha256: str

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointProvenance:
    """Everything needed to fetch exactly these weights again, and to know if we may."""

    key: str                       # short handle used in code and in the readiness matrix
    source: str                    # "huggingface" | "git" | "local_file"
    repo_id: str
    revision: str                  # full commit sha; the ONLY thing that pins the bytes
    revision_observed: str         # when the revision was read, as an ISO date
    license: Optional[str]
    gated: bool
    weight_files: Tuple[WeightFile, ...] = ()
    #: Files that are NOT weights but are still part of the checkpoint's behaviour. A chat
    #: template in a separate ``chat_template.jinja`` changes the prompt, so it pins the result
    #: as surely as a weight shard does.
    aux_files: Tuple[str, ...] = ()
    staging_path: Optional[str] = None
    fetch_command: str = ""
    notes: str = ""
    #: True for the fine-tuning base, whose unmodified weights and settings must survive.
    preserve_unmodified: bool = False
    #: True for a plumbing stand-in whose output is not a result.
    is_stand_in: bool = False
    #: Present on disk here, now. Verified, not assumed.
    local_path: Optional[str] = None

    @property
    def checkpoint_id(self) -> str:
        """The string written into prediction rows."""
        if not self.revision:
            raise CheckpointProvenanceError(
                f"checkpoint {self.key!r} has no revision recorded. A prediction row stamped with "
                "an unpinned checkpoint cannot be reproduced, and two different revisions would "
                "pool silently."
            )
        return f"{self.repo_id}@{self.revision[:12]}"

    @property
    def total_weight_bytes(self) -> int:
        return sum(f.size_bytes for f in self.weight_files)

    @property
    def total_weight_gb(self) -> float:
        return round(self.total_weight_bytes / 1e9, 2)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["checkpoint_id"] = self.checkpoint_id
        d["total_weight_gb"] = self.total_weight_gb
        return d

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(self.as_dict(), sort_keys=True).encode()
        ).hexdigest()[:16]


def _hf(repo: str, rev: str, lic: str, files: Dict[str, Tuple[int, str]], **kw
        ) -> CheckpointProvenance:
    return CheckpointProvenance(
        key=kw.pop("key"),
        source="huggingface",
        repo_id=repo,
        revision=rev,
        revision_observed="2026-12-24",
        license=lic,
        gated=False,
        weight_files=tuple(WeightFile(p, s, h) for p, (s, h) in sorted(files.items())),
        fetch_command=(
            f"huggingface-cli download {repo} --revision {rev} "
            f"--local-dir {STAGING_ROOT}/{repo.replace('/', '__')}"
        ),
        staging_path=f"{STAGING_ROOT}/{repo.replace('/', '__')}",
        **kw,
    )


# ---------------------------------------------------------------------------------------------
# The four language-model checkpoints. Revisions read from the HF API on 2026-12-24.
# ---------------------------------------------------------------------------------------------

CHEMDFM_BASE = _hf(
    key="chemdfm_base",
    repo="OpenDFM/ChemDFM-v2.0-14B",
    rev="b3b1d2143bb3e307e6b6dae794f6e9b0a83a45ef",
    lic="agpl-3.0",
    files={
        "model-00001-of-00006.safetensors": (4986211280, "9e7ec9412c3eaccfe61c2fb05e3f19116df88a4a7dce7fa9408385b8c4389cf1"),
        "model-00002-of-00006.safetensors": (4954847344, "dcb71757abd05e63d7d36246fb4884c3459212711ff7f45dea2ac00ad3669483"),
        "model-00003-of-00006.safetensors": (4954847392, "0a5079d11b1995320f17c7e5b53f6522ff620a9314059485e52430960e2571ae"),
        "model-00004-of-00006.safetensors": (4954847392, "03fda60347498171b7be5e8b54ba7eaf52c2eaf0be7dedd442605324258071e6"),
        "model-00005-of-00006.safetensors": (4954847392, "72c4b1b11ab7f56ac5b47c496e4c4826a0ec154519beddf5501f0a8b42e849e8"),
        "model-00006-of-00006.safetensors": (4734533160, "d0cccc18c42a18ce8d22a83f12487318d10549909f12a1ca76174896ac1929aa"),
    },
    aux_files=("config.json", "generation_config.json", "tokenizer_config.json",
               "tokenizer.json", "special_tokens_map.json", "model.safetensors.index.json"),
    preserve_unmodified=True,
    notes=(
        "THE FINE-TUNING BASE. Its unmodified weights, chat template and decoding settings are "
        "recorded so a later fine-tune can be compared against the same base rather than against "
        "a differently-sampled version of it. Licence is AGPL-3.0, which is not the apache-2.0 "
        "the others carry and constrains redistribution of anything derived from it. "
        "GOTCHA, verified 2026-12-24: the shipped generation_config.json declares "
        "eos_token_id=151643 (<|endoftext|>) while the chat template ends an assistant turn with "
        "<|im_end|> (151645). Generating with the shipped config alone therefore runs past the "
        "turn boundary to max_new_tokens; the upstream README overrides it with "
        "tokenizer.eos_token_id. decoding.CHEMDFM_DECODING pins the README's behaviour."
    ),
)

QWEN3 = _hf(
    key="qwen3",
    repo="Qwen/Qwen3-8B",
    rev="b968826d9c46dd6066d109eabc6255188de91218",
    lic="apache-2.0",
    files={
        "model-00001-of-00005.safetensors": (3996250744, "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f"),
        "model-00002-of-00005.safetensors": (3993160032, "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282"),
        "model-00003-of-00005.safetensors": (3959604768, "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836"),
        "model-00004-of-00005.safetensors": (3187841392, "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a"),
        "model-00005-of-00005.safetensors": (1244659840, "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff"),
    },
    aux_files=("config.json", "generation_config.json", "tokenizer_config.json",
               "tokenizer.json", "model.safetensors.index.json"),
    notes=(
        "Needed twice: as a baseline in its own right and as PROBE's local OpenAI-compatible "
        "backend, so fetching it unblocks two rows. Qwen3 has a thinking mode that is ON by "
        "default in the chat template; which mode is used changes both the prompt and the "
        "recommended sampling settings, so it is pinned explicitly rather than defaulted."
    ),
)

DRUGASSIST = _hf(
    key="drugassist",
    repo="blazerye/DrugAssist-7B",
    rev="83337f83d30caca6c1dae77dccf8f3f13e119cb7",
    lic="llama2",
    files={
        "pytorch_model-00001-of-00002.bin": (9976634558, "634478181496732d2207e8fd725711c5a3d95f0e86dbfd6218f201ede0743ea8"),
        "pytorch_model-00002-of-00002.bin": (3500315539, "b3836b89682fcb83bd24ff31f0b14a54d9dfb12ece20674bac0d2062bebc55f9"),
    },
    aux_files=("config.json", "generation_config.json", "tokenizer_config.json",
               "tokenizer.model", "pytorch_model.bin.index.json"),
    notes=(
        "CORRECTION to REGISTRY.md, which records 17.3 GB. The fp16 weights are 13.48 GB: the "
        "17.3 GB figure adds the separate DrugAssist-7B-4bit.gguf (3.83 GB), which is a "
        "DIFFERENT model and under this benchmark's rules would need its own method id and its "
        "own approval before scoring. The gguf is deliberately NOT registered here. "
        "Licence is the Llama 2 community licence, inherited from the base model. "
        "DOWNLOADED AND VERIFIED 2026-12-24. Staged on ai-gpu (us-central1-c, "
        "braided-course-312015) at ~/_lm_checkpoints_baselines/blazerye__DrugAssist-7B -- NOT at "
        "`staging_path` above, which names the machine-B volume the other three are destined for. "
        "Both shards match their pinned size and sha256, checked with sha256sum before the model "
        "was loaded. Only the 8 files listed here were fetched: the download was given an explicit "
        "--include list, because `hf download` with no filter pulls the 4-bit GGUF too and that is "
        "a different model. `local_path` stays None because it describes THIS machine and the "
        "weights are on ai-gpu; a remote staging location is recorded in prose, not as a path that "
        "would fail to open here. "
        "CORRECTED PREDICTION, recorded because it was wrong in two directions: this note "
        "previously said 13.48 GB 'leaves under 2.5 GB for KV cache and activations, and ai-gpu "
        "has no disk to hold the download at all'. ai-gpu's root volume had 20 GB free, which was "
        "enough, and the MEASURED peak was 12.669 GiB allocated / 12.691 GiB reserved of 15.77 "
        "GiB, leaving about 3 GiB -- so the model fits a V100 at batch 1 with a short prompt. The "
        "arithmetic was close enough to be worth measuring rather than predicting."
    ),
)

MOLACT = _hf(
    key="molact",
    repo="little1d/MolOptAgent-7B",
    rev="9873d2660155212f6a31042466a53b21cca5eeeb",
    lic="apache-2.0",
    files={
        "model-00001-of-00004.safetensors": (4896074728, "4829b4153a62f44bcdc79af7df8612d6f7d54dac03bb82737ac0be4b36c8a807"),
        "model-00002-of-00004.safetensors": (4932694784, "ba7dd6f006216bc5e1826a50709fcce167e619ba611f22b537e633e610d57a6e"),
        "model-00003-of-00004.safetensors": (4929030560, "07b3e8fbfb6776217297f2f82441ae33b74c68207c0048f798b05bb87aa9598b"),
        "model-00004-of-00004.safetensors": (473471776, "f83e389cd8876b013c6669720e9f9aaa97c3a92d1e3292197c73e07b5150f34f"),
    },
    aux_files=("config.json", "generation_config.json", "tokenizer_config.json",
               "tokenizer.json", "chat_template.jinja", "model.safetensors.index.json"),
    notes=(
        "Qwen2ForCausalLM, fine-tuned from little1d/MolEditAgent-7B. "
        "GOTCHA, verified 2026-12-24: its chat template ships as a standalone "
        "chat_template.jinja, a format transformers only reads from 4.49 onward. Under the "
        "installed transformers 4.46.3 the tokenizer loads with chat_template=None, so "
        "apply_chat_template would raise or fall back to a default and the prompt would silently "
        "stop being the one the model was trained on. prompts.CHATML is pinned here instead and "
        "is byte-identical to the shipped template for a system+user turn."
    ),
)

#: The CPU stand-in. 112k parameters of noise; it exists to exercise plumbing, never to produce a
#: number. Everything downstream treats a stream carrying it as fixture output.
TINY_STAND_IN = CheckpointProvenance(
    key="tiny_stand_in",
    source="huggingface",
    repo_id="hf-internal-testing/tiny-random-gpt2",
    revision="71034c5d8bde858ff824298bdedc65515b97d2b9",
    revision_observed="2026-12-24",
    license=None,
    gated=False,
    weight_files=(WeightFile("model.safetensors", 453864,
                             "8111d5afb0715dbf5a31396d31432cb56370ba23f6650a035ea0fc8a20b4e500"),),
    aux_files=("config.json", "tokenizer_config.json", "vocab.json", "merges.txt"),
    is_stand_in=True,
    fetch_command="huggingface-cli download hf-internal-testing/tiny-random-gpt2",
    notes=(
        "A randomly initialised 2-layer GPT-2 with a 1000-token vocabulary. It cannot emit a "
        "valid SMILES and is not expected to: the tests assert that the adapter ACCOUNTS for "
        "that correctly, not that it succeeds. is_stand_in forces the manifest source to "
        "'fixture' downstream."
    ),
)

def _resolved_local_path(relative: str) -> Optional[str]:
    """Where a locally-staged checkpoint sits, resolved from the environment.

    A registry is meant to be checked out and used by somebody who was not here, so one
    developer's home directory cannot be part of it: an absolute per-developer home path is not
    provenance, it is an accident of whose laptop the file was verified on, and it resolves to
    nothing anywhere else. The RELATIVE path inside the checkout is the durable fact and is
    recorded; the root comes from ``REINVENT4_ROOT`` at call time.

    Returns None when the variable is unset or the file is not there, which is the same thing the
    registry says about a checkpoint that was never staged -- so an unset variable reads as "not
    on this machine", never as a path that merely fails to open later.
    """
    root = os.environ.get("REINVENT4_ROOT")
    if not root:
        return None
    candidate = os.path.join(root, relative)
    return candidate if os.path.exists(candidate) else None


#: Mol2Mol is not a language model, but its prior is a checkpoint and the matrix tracks it, so its
#: provenance belongs in the same place rather than in prose.
MOL2MOL_PRIOR = CheckpointProvenance(
    key="mol2mol",
    source="local_file",
    repo_id="MolecularAI/REINVENT4",
    revision="priors/mol2mol_mmp.prior",
    revision_observed="2026-12-24",
    license="apache-2.0",
    gated=False,
    local_path=_resolved_local_path("priors/mol2mol_mmp.prior"),
    notes=(
        "REGISTRY.md records this as PENDING / 'upstream download'. The prior is in fact already "
        "on disk, verified 2026-12-24, at priors/mol2mol_mmp.prior under the REINVENT4 checkout. "
        "The absolute location is MACHINE-SPECIFIC and is resolved from the REINVENT4_ROOT "
        "environment variable rather than hardcoded here: one developer's home directory is not "
        "provenance, and a registry that ships someone's absolute path cannot be checked out and "
        "used by anyone else. Its sha256 is not recorded because it has not been hashed yet; "
        "until it is, the file is identified by relative path alone, which is weaker provenance "
        "than the HuggingFace rows above and is marked as such in READINESS.md."
    ),
)

REGISTRY: Dict[str, CheckpointProvenance] = {
    c.key: c for c in (CHEMDFM_BASE, QWEN3, DRUGASSIST, MOLACT, TINY_STAND_IN, MOL2MOL_PRIOR)
}

#: The language-model rows, in the order the A100 waiting list runs them.
LM_ORDER = ("chemdfm_base", "qwen3", "drugassist", "molact")


def get(key: str) -> CheckpointProvenance:
    try:
        return REGISTRY[key]
    except KeyError:
        raise CheckpointProvenanceError(
            f"no checkpoint registered under {key!r}; known: {sorted(REGISTRY)}"
        ) from None


def export(path: str) -> dict:
    """Write the registry as JSON, for the readiness matrix and for an acquisition task."""
    payload = {
        "recorded": "2026-12-24",
        "staging_root": STAGING_ROOT,
        "checkpoints": {k: v.as_dict() for k, v in sorted(REGISTRY.items())},
    }
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
    return payload
