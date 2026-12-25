"""Loading a best-checkpoint snapshot for GENERATION, without resume semantics.

Fixtures only: a hand-built checkpoint directory and a two-parameter module. Nothing here is a
model result. The point is the boundary -- a snapshot must be loadable for inference and must
still be REFUSED as a resume source.
"""
import json
import os

import pytest
import torch
from safetensors.torch import save_file

from sarsmith_model.checkpoint import load_adapter_weights, load_trainer_state

ADAPTER = "M1"
LIVE_KEY = "base_model.model.layer.lora_A.%s.weight" % ADAPTER
FILE_KEY = "base_model.model.layer.lora_A.weight"


class _Mod(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(2, 2))

    def named_parameters(self, *a, **kw):            # noqa: D102
        yield LIVE_KEY, self.p


def _mk_ckpt(d, *, resumable, step=27, trainer_state=False, consumed=False, weights=None):
    os.makedirs(os.path.join(d, "adapter", ADAPTER), exist_ok=True)
    meta = {"format": "sarsmith.trainer/1", "step": step, "adapter_name": ADAPTER,
            "template_id": "t1"}
    if consumed:
        meta["consumed_example_ids"] = ["e1"]
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    json.dump({"kind": "snapshot" if not resumable else "resumable",
               "resumable": resumable},
              open(os.path.join(d, "CHECKPOINT_KIND.json"), "w"))
    w = torch.full((2, 2), 0.5) if weights is None else weights
    save_file({FILE_KEY: w}, os.path.join(d, "adapter", ADAPTER, "adapter_model.safetensors"))
    if trainer_state:
        torch.save({"optimizer": None, "scheduler": None, "scaler": None, "rng": None},
                   os.path.join(d, "trainer_state.pt"))
    return d


def test_a_snapshot_loads_for_generation(tmp_path):
    """THE BLOCKER. Every best checkpoint declares resumable: false, so generation from any of
    them was impossible -- the guard fired on a call that was not resuming anything."""
    d = _mk_ckpt(str(tmp_path / "snap"), resumable=False)   # no trainer_state, no consumed ids
    m = _Mod()
    info = load_adapter_weights(d, m, ADAPTER)
    assert info["step"] == 27
    assert info["n_adapter_tensors"] == 1, info
    # POSITIVE CONTROL: the weights actually arrived. "Did not raise" is not "loaded".
    assert torch.allclose(m.p.detach(), torch.full((2, 2), 0.5)), m.p


def test_the_same_snapshot_is_STILL_refused_as_a_resume_source(tmp_path):
    """The guard the coordinator would not let me weaken, asserted unchanged.

    Resuming from an adapter-only snapshot restores the weights and silently restarts the
    optimizer moments, the LR schedule and the example stream from zero while reporting a
    continuation. Permitting the weight load must not permit that.
    """
    d = _mk_ckpt(str(tmp_path / "snap2"), resumable=False)
    with pytest.raises(ValueError, match="refusing to resume"):
        load_trainer_state(d, _Mod(), ADAPTER, optimizer=object())


def test_a_resumable_checkpoint_still_resumes(tmp_path):
    """The accept path of the guard, so it cannot become refuse-only."""
    d = _mk_ckpt(str(tmp_path / "res"), resumable=True, trainer_state=True, consumed=True)
    info = load_trainer_state(d, _Mod(), ADAPTER)
    assert info["step"] == 27 and info["consumed_example_ids"] == ["e1"]


def test_the_weight_load_never_opens_trainer_state(tmp_path):
    """A snapshot carries no trainer_state.pt, so gating only the kind guard would have passed
    the blocker into a FileNotFoundError one line later."""
    d = _mk_ckpt(str(tmp_path / "snap3"), resumable=False)
    assert not os.path.exists(os.path.join(d, "trainer_state.pt"))
    load_adapter_weights(d, _Mod(), ADAPTER)        # must not raise


def test_a_partial_adapter_is_still_refused(tmp_path):
    """The missed-tensor check must survive the extraction: a partial restore is a silently
    different model."""
    d = _mk_ckpt(str(tmp_path / "bad"), resumable=False)
    save_file({"base_model.model.NOPE.lora_A.weight": torch.zeros(2, 2)},
              os.path.join(d, "adapter", ADAPTER, "adapter_model.safetensors"))
    with pytest.raises(ValueError, match="could not place"):
        load_adapter_weights(d, _Mod(), ADAPTER)


def test_the_checkpoint_dir_is_the_snapshot_not_the_peft_subdir(tmp_path):
    """The coordinator's failure 2: meta.json is read at ckpt_dir and adapter/<name> navigated to
    from there, so handing it the PEFT subdirectory fails on meta.json."""
    d = _mk_ckpt(str(tmp_path / "snap4"), resumable=False)
    with pytest.raises(FileNotFoundError):
        load_adapter_weights(os.path.join(d, "adapter", ADAPTER), _Mod(), ADAPTER)
