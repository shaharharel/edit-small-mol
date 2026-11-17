import sys, pandas as pd
sys.path.insert(0,'/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer')
import steer_params as SP
P = pd.read_csv('/Users/shaharharel/Documents/github/edit-small-mol/experiments/covalentformer/data/steer_smoke2/steer_pairs.csv')
print('N_CONF', SP.N_CONF, 'ETKDG_SEED', SP.ETKDG_SEED, 'MMFF_MAXITERS', SP.MMFF_MAXITERS)
rows = P.head(6)
mx = 0.0
for _, r in rows.iterrows():
    ep = SP.fragment_extent(r.parent)
    ev = SP.fragment_extent(r.variant)
    d = (ev - ep) if (ep is not None and ev is not None) else None
    print(f"P shipped={r.extent_parent:.6f} recomp={ep:.6f} | V shipped={r.extent_variant:.6f} recomp={ev:.6f} | dshipped={r.extent_delta:+.6f} drecomp={d:+.6f}")
    mx = max(mx, abs(ep-r.extent_parent), abs(ev-r.extent_variant))
print('MAX ABS DIFF (default seed):', mx)
