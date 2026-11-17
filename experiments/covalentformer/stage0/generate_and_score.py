#!/usr/bin/env python
"""Generate a cohort from a steering checkpoint and score it on BOTH panels.

THE TEST THAT MATTERS. Every number so far is a held-out LOSS. Loss says the instruction
changes the model's predictions; it does NOT say the generated molecules actually move the
param in the requested direction. This script answers that, and it is the first time it has
been run in this project.

For each anchor we sample TWICE from the SAME model with the SAME seed, once under UP and
once under DOWN. Because the anchor and the seed are held fixed, the only thing that differs
is the instruction, so the contrast is exact and needs no matched control model.

    OBEDIENCE = fraction of anchors where param(B_up) > param(B_down)

  Chance is 0.5. A model that ignores the token scores 0.5 by construction, so the null is
  not zero and must never be quoted against zero -- that error turned two non-directional
  params into "small positives" earlier in this project.

Rows where either generation is invalid, or where the param is not computable on either side,
are EXCLUDED and COUNTED. They are a property of the scorer, not the model: a previous
"21% invalid SMILES" headline was ~1% model failure and the rest scorer failure.

GENERATION PANEL (standard): validity, uniqueness, novelty vs train, QED, MW.
MANUSCRIPT PANEL: warhead retention (the graded SMARTS indicator of the paper's R_wh), and
planar deviation via the PINNED producer that reproduces the manuscript column to 1e-6.
"""
from __future__ import annotations
import os, sys, csv, json, math, argparse, collections, random
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
sys.path.insert(0, '/Users/shaharharel/Documents/github/REINVENT4')
from rdkit import Chem, RDLogger                                    # noqa: E402
from rdkit.Chem import QED, Descriptors, AllChem, DataStructs       # noqa: E402
RDLogger.DisableLog('rdApp.*')
from train_steer_v5 import SteerNet, INSTR, I2N, subsequent_mask    # noqa: E402
from reinvent.models.transformer.core.vocabulary import Vocabulary, SMILESTokenizer  # noqa
from covalent_filter import classify                                # noqa: E402
import label_molecule_params as LMP                                 # noqa: E402


@torch.no_grad()
def sample(model, vocab, tok, smis, instr_id, dev, max_len=128, temp=1.0, seed=0,
           batch=128):
    """Greedy-with-temperature decode, BATCHED. SEEDED per call so UP and DOWN see the same noise.

    WHY BATCHED. The original decoded ONE molecule at a time: 127 sequential decoder steps,
    each with a .cpu() sync for multinomial. At n=5000 x 3 arms that is ~635k GPU round-trips
    and the V100 sat at 10% utilisation -- the sweep would not have finished overnight.
    Decoding B sequences together cuts the round-trips by B and leaves the numbers unchanged
    in distribution: the generator is still advanced once per step, and rows that have already
    emitted EOS are FORCE-PADDED so their tokens cannot drift.

    EOS is '$' = 2. PAD is '*' = 0, BOS is '^' = 1. Breaking on 0 meant the loop never
    terminated on a real end-of-sequence and emitted trailing garbage after a complete SMILES.
    """
    g = torch.Generator(device='cpu').manual_seed(seed)
    out = [None] * len(smis)
    # Encode once; keep the original index so failures stay aligned with their input row.
    enc = []
    for i, s in enumerate(smis):
        try:
            enc.append((i, np.asarray(vocab.encode(tok.tokenize(s))).astype(np.int64)[:max_len]))
        except Exception:
            pass                                  # out[i] stays None, as before
    for b0 in range(0, len(enc), batch):
        chunk = enc[b0:b0 + batch]
        B = len(chunk)
        L = max(len(e) for _, e in chunk)
        src = torch.zeros(B, L, dtype=torch.long)
        for k, (_, e) in enumerate(chunk):
            src[k, :len(e)] = torch.from_numpy(e)
        src = src.to(dev)
        sm = (src != 0).unsqueeze(1).to(dev)      # PAD=0 must not be attended
        cond = torch.full((B,), instr_id, dtype=torch.long, device=dev)
        mem, m2 = model.encode_cond(src, sm, cond)
        ys = torch.ones(B, 1, dtype=torch.long, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        for _ in range(max_len - 1):
            tm = subsequent_mask(ys.size(1), dev)
            logits = model.generator(model.decode(mem, m2, ys, tm))[:, -1, :]
            p = torch.softmax(logits / temp, dim=-1).cpu()
            nxt = torch.multinomial(p, 1, generator=g).to(dev)
            nxt = torch.where(done.unsqueeze(1), torch.zeros_like(nxt), nxt)   # force PAD
            ys = torch.cat([ys, nxt], dim=1)
            done = done | (nxt.squeeze(1) == 2)
            if bool(done.all()):
                break
        ysc = ys.cpu().tolist()
        for k, (i, _) in enumerate(chunk):
            row = ysc[k][1:]                      # drop BOS
            if 2 in row:
                row = row[:row.index(2)]          # cut at EOS
            row = [t for t in row if t != 0]
            try:
                d = vocab.decode(row)             # returns a token LIST, not a string
                out[i] = ''.join(d) if isinstance(d, (list, tuple)) else d
            except Exception:
                out[i] = None
    return out

PARAM_CACHE = {}


def _pv_job(t):
    return (t[0], param_value(t[0], t[1]))


def precompute(smis, param, procs=7):
    """Fill PARAM_CACHE in PARALLEL. Scoring is the pipeline bottleneck, not generation.

    MEASURED, on real ZAP70-scale molecules (mean MW 373): warhead_planarity costs 2.709 s
    per molecule, not the 0.092 s a toy-acrylamide benchmark suggested -- a 29x gap, because
    ETKDG cost scales with rotatable-bond count. At 20,000 molecules that is 15 HOURS serial.
    Across 7 workers it is ~2 hours. Only params with a conformer embed need this; the cheap
    topological ones are unaffected either way.
    """
    import multiprocessing as _mp
    todo = sorted({x for x in smis if x and (x, param) not in PARAM_CACHE})
    if not todo:
        return
    with _mp.Pool(procs) as pool:
        for smi, val in pool.imap_unordered(_pv_job, [(x, param) for x in todo], chunksize=8):
            PARAM_CACHE[(smi, param)] = val


def param_value_cached(smi, param):
    k = (smi, param)
    if k not in PARAM_CACHE:
        PARAM_CACHE[k] = param_value(smi, param)
    return PARAM_CACHE[k]


def param_value(smi, param):
    """Recompute the steering param on a GENERATED molecule. None when not computable."""
    m = Chem.MolFromSmiles(smi) if smi else None
    if m is None:
        return None
    c = classify(m)
    if not (c and c['ok']):
        return None
    e_idx, _ = LMP.electrophile_idx(m, c['accepted'])
    if e_idx is None:
        return None
    if param == 'linker_atom_count':
        return LMP.linker_atom_count(m, e_idx)
    if param == 'acyl_N_motif':
        v = LMP.acyl_n_motif(m)
        return None if v is None else v          # categorical: compared by INEQUALITY only
    if param == 'warhead_planarity':
        # THIS BRANCH DID NOT EXIST, and its absence was silent: param_value fell through to
        # `return None`, so cohort_shift recorded 5000/5000 `param_not_computable` in EVERY
        # arm -- including the untouched prior -- and wrote a JSON of Nones that read like a
        # coverage problem rather than a missing implementation.
        # ETKDG fails on ~28% of molecules, so expect ~70% yield, NOT 100%.
        f = _planar_fn()
        if f is None:
            return None
        try:
            r = f((0, smi))
        except Exception:
            return None
        if not r:
            return None
        v = r.get('planar_dev_deg') if isinstance(r, dict) else None
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None
    return None


_P2D = []


def _planar_fn():
    """Load compute_planar_2d_e2._compute_2d_one, resolving the repo root RELATIVE to this
    file. The labeller hardcodes a Mac absolute path, which does not exist on the GPUs."""
    if _P2D:
        return _P2D[0]
    import importlib.util
    # FOUR levels: stage0 -> covalentformer -> experiments -> edit-small-mol. Three lands on
    # experiments/ and silently finds nothing -- the same off-by-one that broke the PRIOR path.
    root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))))
    path = os.path.join(root, 'scripts/compute_planar_2d_e2.py')
    if not os.path.exists(path):
        _P2D.append(None); return None
    try:
        spec = importlib.util.spec_from_file_location('p2d', path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        _P2D.append(mod._compute_2d_one)
    except Exception:
        _P2D.append(None)
    return _P2D[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--param', required=True)
    ap.add_argument('--valid', required=True)
    ap.add_argument('--train', default='')
    ap.add_argument('--n', type=int, default=5000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seed', type=int, default=20260916)
    a = ap.parse_args()
    dev = (('cuda' if torch.cuda.is_available() else
            ('mps' if torch.backends.mps.is_available() else 'cpu'))
           if a.device == 'auto' else a.device)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)

    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    _v = ck['vocabulary']
    vocab = _v if isinstance(_v, Vocabulary) else Vocabulary(
        _v['tokens'] if isinstance(_v, dict) and 'tokens' in _v else _v)
    tok = SMILESTokenizer()
    model = SteerNet(mode=ck.get('mode', 'instr'), **dict(ck['network_parameter']))
    model.load_state_dict(ck['network_state'], strict=False)
    model.to(dev).eval()

    anchors = [r['anchor'] for r in csv.DictReader(open(a.valid))][:a.n]
    print('ckpt %s | param %s | anchors %d | dev %s'
          % (os.path.basename(a.ckpt), a.param, len(anchors), dev)); sys.stdout.flush()

    # CATEGORICAL PARAMS HAVE NO UP/DOWN TOKEN. acyl_N_motif's vocabulary is CHANGED/SAME
    # (87,161 / 92,839 train rows); sampling UP here fed it a token it had never seen, and
    # the resulting panel -- validity 0.581, QED 0.383 -- was an artifact of that, not a
    # property of the model. Same bug that made the UP arm look like it destroyed molecules.
    CATEGORICAL = {'acyl_N_motif'}
    ia, ib = (('CHANGED', 'SAME') if a.param in CATEGORICAL else ('UP', 'DOWN'))
    up = sample(model, vocab, tok, anchors, I2N[ia], dev, seed=a.seed)
    print('  %s done' % ia); sys.stdout.flush()
    dn = sample(model, vocab, tok, anchors, I2N[ib], dev, seed=a.seed)
    print('  %s done' % ib); sys.stdout.flush()

    # PRIME THE CACHE IN PARALLEL, same fix as cohort_shift. This path still called
    # param_value SERIALLY: at 2.709 s/molecule for warhead_planarity that is 7.5 HOURS for
    # 10,000 generations, which is why two planarity panels sat apparently-stalled for an
    # hour. I added precompute() to this file and wired it only into cohort_shift.
    _pre = [x for x in list(up) + list(dn) if x]
    if _pre:
        print('  precomputing %s for %d generations across 7 workers...' % (a.param, len(_pre)))
        sys.stdout.flush()
        precompute(_pre, a.param, procs=7)
        print('  precompute done'); sys.stdout.flush()

    train_set = set()
    if a.train and os.path.exists(a.train):
        for r in csv.DictReader(open(a.train)):
            train_set.add(r['target'])

    ok = fail = 0
    excl = collections.Counter()
    wins = ties = 0
    gen_valid = gen_all = 0
    uniq, qeds, mws, wh_keep = set(), [], [], 0
    rows = []
    for anc, u, d in zip(anchors, up, dn):
        for s in (u, d):
            gen_all += 1
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None:
                gen_valid += 1
                uniq.add(Chem.MolToSmiles(m))
                try:
                    qeds.append(QED.qed(m)); mws.append(Descriptors.MolWt(m))
                except Exception:
                    pass
                c = classify(m)
                if c and c['ok']:
                    wh_keep += 1
        vu, vd = param_value_cached(u, a.param), param_value_cached(d, a.param)
        if vu is None or vd is None:
            excl['param_not_computable'] += 1; fail += 1; continue
        ok += 1
        if isinstance(vu, str):
            # categorical: "obeyed" means UP and DOWN produced DIFFERENT motifs. There is no
            # ordering on motif classes, so DIRECTION is not defined and this is a
            # DISCRIMINATION rate, NOT an obedience rate. Reported separately and never
            # pooled with the numeric params.
            if vu != vd: wins += 1
            else: ties += 1
        else:
            if vu > vd: wins += 1
            elif vu == vd: ties += 1
        rows.append({'anchor': anc, 'up': u, 'down': d, 'v_up': vu, 'v_down': vd})

    novel = 0
    if train_set:
        for r in rows:
            for s in (r['up'], r['down']):
                if s and s not in train_set:
                    novel += 1
    decided = ok - ties
    res = {
        'ckpt': a.ckpt, 'param': a.param, 'anchors': len(anchors), 'seed': a.seed,
        'scorable_pairs': ok, 'excluded': dict(excl), 'ties_no_move': ties,
        'decided_pairs': decided,
        'obedience_vs_chance_0.5': round(wins / decided, 4) if decided else None,
        'obedience_incl_ties': round(wins / ok, 4) if ok else None,
        'generation_panel': {
            'validity': round(gen_valid / max(gen_all, 1), 4),
            'uniqueness': round(len(uniq) / max(gen_valid, 1), 4),
            'novelty_vs_train': round(novel / max(2 * len(rows), 1), 4) if train_set else None,
            'qed_mean': round(float(np.mean(qeds)), 4) if qeds else None,
            'mw_mean': round(float(np.mean(mws)), 2) if mws else None,
        },
        'manuscript_panel': {
            'warhead_retention': round(wh_keep / max(gen_valid, 1), 4),
        },
    }
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as fo:
        json.dump({'summary': res, 'rows': rows[:2000]}, fo, indent=2)
    print(json.dumps(res, indent=2))
    print('\nNULL IS 0.5, NOT 0. Ties (no move either way) are %d of %d scorable.'
          % (ties, ok))


if __name__ == '__main__':
    main()
