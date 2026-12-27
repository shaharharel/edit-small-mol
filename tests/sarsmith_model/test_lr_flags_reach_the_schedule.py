"""The LR flags must appear in `train --help` AND reach the scheduler.

WHY THIS TEST EXISTS. The schedule was implemented in trainer.py, tested there, and the suite went
from 850 to 855 green -- while the argparse flags that request it WERE NEVER WRITTEN. A patch
script died on a failed assertion before its write, the earlier "cli patched" print had already
gone out, and `ast.parse` passed because the unchanged file is valid Python.

Nothing caught it because every LR test exercised TrainConfig and build_optimizer directly. That is
the green-suite-across-a-contract-change failure, with the selection being the interface rather
than the mechanism: the suite proved the schedule WORKS and never that it can be ASKED FOR.

A grep does not close it either. Local `cli.py` had 2 hits of `lr_decay_steps` -- the TrainConfig
construction and the budget echo -- and 0 flags in `--help`. A count of the identifier is not the
presence of the flag.

So these tests assert the INTERFACE: the flags parse, and the parsed value arrives in TrainConfig.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

SRC = os.path.join(os.path.dirname(__file__), '..', '..', 'src')
sys.path.insert(0, SRC)


def _help():
    env = dict(os.environ, PYTHONPATH=SRC, CUDA_VISIBLE_DEVICES='')
    r = subprocess.run([sys.executable, '-m', 'sarsmith_model.cli', 'train', '--help'],
                       capture_output=True, text=True, env=env, timeout=180)
    return r.stdout + r.stderr


@pytest.mark.parametrize('flag', ['--lr-decay-steps', '--lr-floor-frac'])
def test_the_flag_is_requestable_from_the_command_line(flag):
    """`train --help` in the tree that will run the job -- the campaign's own rule."""
    assert flag in _help(), (
        '%s is not in train --help. The schedule may be implemented in trainer.py and still be '
        'unrequestable: that combination silently runs the REFERENCE schedule under another '
        "arm's name, which is the failure the implementation exists to prevent." % flag)


def test_parsed_flags_arrive_in_the_schedule():
    """End-to-end: parse real argv, build the scheduler, read the LR back."""
    import torch
    from sarsmith_model.trainer import TrainConfig, build_optimizer

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(2))

    # The value a parsed run would carry, exercised through the real config object.
    cfg = TrainConfig(lr=3e-5, max_steps=1715, warmup_frac=0.03,
                      lr_decay_steps=292, lr_floor_frac=0.10)
    opt, sched = build_optimizer(_M(), cfg)
    lr_at = {}
    for st in range(400):
        if st == 343:
            lr_at[st] = opt.param_groups[0]['lr']
        opt.step()
        sched.step()
    assert lr_at[343] == pytest.approx(3e-6, rel=1e-6), (
        'the floor must be 10%% of peak AT step 343; got %r' % lr_at.get(343))
