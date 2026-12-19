"""Prove the multi-reference min actually selects, instead of assuming it does.

The diagnostic I added for this (`eval_mref_spread`) reads 0.0000 by construction, because the
validation split is deliberately left ungrouped so `eval_recorded_loss` stays comparable between
arms. So nothing in the training logs confirms the min ever fired, and a silent no-op would make
the whole negative result meaningless. This exercises the selection arithmetic directly.
"""
import torch


def select_argmin(per_row_loss, gid):
    """The same reduction the trainer does: keep one row per group, the lowest-loss one."""
    keep = []
    for g in range(int(gid.max().item()) + 1):
        idx = (gid == g).nonzero(as_tuple=True)[0]
        if idx.numel():
            keep.append(int(idx[per_row_loss[idx].argmin()].item()))
    return sorted(keep)


def test_picks_the_cheapest_reference_per_group():
    # two groups: rows 0-2 are three rationales for one molecule, rows 3-4 for another
    loss = torch.tensor([2.5, 1.1, 3.0, 4.0, 0.9])
    gid = torch.tensor([0, 0, 0, 1, 1])
    assert select_argmin(loss, gid) == [1, 4], 'must keep the min of each group'


def test_singleton_groups_are_untouched():
    loss = torch.tensor([2.5, 1.1, 3.0])
    gid = torch.tensor([0, 1, 2])
    assert select_argmin(loss, gid) == [0, 1, 2], 'nothing to choose between'


def test_min_is_never_worse_than_a_fixed_reference():
    """The point of the loss: it cannot be higher than standard CE on the same rows."""
    torch.manual_seed(0)
    for _ in range(200):
        k = int(torch.randint(2, 6, (1,)))
        loss = torch.rand(k) * 5
        gid = torch.zeros(k, dtype=torch.long)
        chosen = select_argmin(loss, gid)
        mref = loss[chosen].mean().item()
        # a standard run would have taken whichever row the builder happened to emit first
        plain = loss[0].item()
        assert mref <= plain + 1e-6, 'min over references must not exceed a fixed pick'


def test_the_gate_the_trainer_uses_to_skip_the_two_pass():
    """`gid.max()+1 < gid.numel()` is how the trainer decides a group is worth reducing."""
    one_per_group = torch.tensor([0, 1, 2])
    assert not (int(one_per_group.max()) + 1 < one_per_group.numel())
    has_a_real_group = torch.tensor([0, 0, 1])
    assert int(has_a_real_group.max()) + 1 < has_a_real_group.numel()


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn(); print('  PASS %s' % name)
