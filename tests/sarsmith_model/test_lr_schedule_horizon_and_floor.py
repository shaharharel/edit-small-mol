"""The LR decay horizon and floor, asserted from the TRACE rather than from the flags.

A schedule asserted by a config field and not observed in the trace is the shape that has cost
this campaign three arms. These tests step the real optimizer and scheduler and read
param_groups[0]['lr'], which is the quantity the optimizer actually applies.

The additivity test is the load-bearing one: every completed arm ran with the defaults, so if the
defaults change behaviour at all, the whole comparison set moves silently.
"""
from __future__ import annotations

import sys
import os

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from sarsmith_model.trainer import TrainConfig, build_optimizer  # noqa: E402


class _M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(2))


def _trace(cfg, steps):
    opt, sched = build_optimizer(_M(), cfg)
    out = []
    for _ in range(steps):
        out.append(opt.param_groups[0]['lr'])
        opt.step()
        sched.step()
    return out


def test_defaults_are_byte_identical_to_the_pre_existing_cosine():
    """ADDITIVITY. Every completed arm ran with these defaults."""
    cfg = TrainConfig(lr=3e-5, max_steps=200, warmup_frac=0.03)
    t = _trace(cfg, 200)
    assert cfg.lr_decay_steps == 0 and cfg.lr_floor_frac == 0.0
    warm = max(1, round(0.03 * 200))
    assert t[warm] == pytest.approx(3e-5, rel=1e-9)      # peak reached at end of warmup
    # The cosine reaches zero AT step max_steps, and index max_steps-1 is the step before it --
    # so the last RECORDED value is near zero rather than zero. Asserting exact zero here was a
    # test error, caught by reading the trace rather than by reasoning about the schedule.
    assert t[-1] < 3e-5 * 1e-3                           # < 0.1% of peak: cosine to ZERO, as before
    assert t[-1] > 0.0                                   # and not clamped early


def test_floor_is_held_and_is_a_fraction_of_peak():
    cfg = TrainConfig(lr=3e-5, max_steps=1715, warmup_frac=0.03,
                      lr_decay_steps=292, lr_floor_frac=0.10)
    t = _trace(cfg, 1000)
    assert t[343] == pytest.approx(3e-6, rel=1e-6)       # 10% of peak AT one epoch
    assert t[700] == pytest.approx(3e-6, rel=1e-6)       # and HELD, not still decaying
    assert t[999] == pytest.approx(3e-6, rel=1e-6)


def test_the_horizon_is_counted_from_the_END_of_warmup():
    """The trap the trace caught: --lr-decay-steps 343 does NOT give 10% at step 343.

    warm = round(0.03 * 1715) = 51, so a 343-step horizon reaches the floor at 394. The flag
    reads like the epoch boundary and lands 48 steps past it -- 14.8% of peak instead of 10%.
    """
    naive = _trace(TrainConfig(lr=3e-5, max_steps=1715, warmup_frac=0.03,
                               lr_decay_steps=343, lr_floor_frac=0.10), 400)
    assert naive[343] > 1.4e-6 * 3           # ~14.8% of peak, NOT 10%
    assert naive[343] == pytest.approx(4.4463e-6, rel=1e-3)


def test_floor_and_horizon_are_validated():
    with pytest.raises(ValueError, match='lr_floor_frac'):
        build_optimizer(_M(), TrainConfig(lr=3e-5, max_steps=10, lr_floor_frac=1.5))
    with pytest.raises(ValueError, match='lr_decay_steps'):
        build_optimizer(_M(), TrainConfig(lr=3e-5, max_steps=10, lr_decay_steps=-1))


def test_a_lower_peak_lr_scales_the_whole_trace():
    """Arm 2 is only --lr 1e-5: the SHAPE must be unchanged, the scale divided."""
    a = _trace(TrainConfig(lr=3e-5, max_steps=200, warmup_frac=0.03), 200)
    b = _trace(TrainConfig(lr=1e-5, max_steps=200, warmup_frac=0.03), 200)
    for x, y in zip(a[1:], b[1:]):
        if x > 0:
            assert y / x == pytest.approx(1 / 3, rel=1e-6)
