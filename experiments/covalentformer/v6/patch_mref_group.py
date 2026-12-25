"""Make one dataset ITEM carry a whole multi-reference group.

THE BUG THIS FIXES. per_device_batch=1 with grad_accum=8, so the DataLoader hands collate() a
single row. The gid scatter-reduce added earlier groups rows WITHIN a micro-batch, so every group
had exactly one member and min-over-references silently reduced to the plain loss. It would have
trained, logged believable numbers, and tested nothing.

THE FIX. A GroupedSFT wrapper indexes the examples by mref_gid and returns the whole group as a
list from __getitem__; collate flattens any nested list. Every reference of a group therefore
lands in the same forward pass whatever the batch size is, which is what the min needs.

MEMORY. A group can hold up to 18 references on v6, and 18 x 2816 tokens in one forward will OOM
a 40GB A100 on a 14B model. --mref-max-refs caps the group (default 4, keeping the recorded
reference plus the first three alternatives), which bounds peak memory at 4 sequences per step --
the same as per_device_batch=4, which this GPU already handles.
"""
import sys
p = sys.argv[1]
s = open(p).read()

anchor = "def collate(batch, pad_id=None):"
grouped = '''class GroupedSFT(Dataset):
    """One item = one multi-reference group, so min-over-references sees all of them at once."""

    def __init__(self, base, max_refs=4):
        self.base = base
        self.groups = []
        by = {}
        for i, e in enumerate(base.ex):
            by.setdefault(e.get('gid'), []).append(i)
        for gid, idxs in by.items():
            # keep the recorded reference first, then alternatives, then cap
            idxs = sorted(idxs, key=lambda i: 0 if base.ex[i].get('is_recorded') else 1)
            self.groups.append(idxs[:max_refs])
        self.n_label_tokens = base.n_label_tokens

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, i):
        return [self.base[j] for j in self.groups[i]]


''' + anchor
assert anchor in s, 'collate anchor missing'
s = s.replace(anchor, grouped, 1)

old = """    pad_id = PAD_ID if pad_id is None else pad_id
    n = max(len(b['input_ids']) for b in batch)"""
new = """    pad_id = PAD_ID if pad_id is None else pad_id
    # GroupedSFT yields a LIST per item; flatten so a group's references share one forward pass
    flat = []
    for b in batch:
        flat.extend(b) if isinstance(b, list) else flat.append(b)
    batch = flat
    n = max(len(b['input_ids']) for b in batch)"""
assert old in s, 'collate head not found'
s = s.replace(old, new)

old = """    ap.add_argument('--mref-tau', dest='mref_tau', type=float, default=0.0,"""
new = """    ap.add_argument('--mref-max-refs', dest='mref_max_refs', type=int, default=4,
                    help='cap references per group (default 4). A v6 group can hold 18, and 18 '
                         'sequences of 2816 tokens in one forward OOMs a 40GB A100 on a 14B '
                         'model. The recorded reference is always kept first.')
    ap.add_argument('--mref-tau', dest='mref_tau', type=float, default=0.0,"""
assert old in s, 'cli anchor missing'
s = s.replace(old, new)
open(p, 'w').write(s)
print('GroupedSFT added; collate flattens groups; --mref-max-refs added')
