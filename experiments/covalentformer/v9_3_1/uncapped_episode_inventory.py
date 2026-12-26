"""WS2 part two: what the UNCAPPED train-side population actually contains.

The reasoning text for the episodes the 512-cap never picked survives in the recovered
D5K export (data/v93_recovered_episodes/, from archives/CovalentFormer_D5K_review_v1.zip
inside the recovery archive). It is NOT on host B and not in the committed tree -- the
earlier "cannot be built" finding searched both of those and was right about them.

TWO CONTROLS, both of which must hold before any figure here is usable:

  1. COVERAGE ON THE KNOWN SET. Every episode_uid in the capped panel must resolve in the
     recovered table. Perfect coverage on the set we already have is what establishes the
     join key is correct; a partial hit would mean the key is wrong and every count built
     on it is fiction.
  2. THE SENTINEL. These are parquet string columns, and an absent field arrives as '' or
     the literal 'None', not as null. A notna() test passes empty strategies and inflates
     the manifest -- the same shape as sha256('') = e3b0c44298fc1c14 passing the
     completeness test in the waterfall. Emptiness is therefore tested on the VALUE.

The partition is read from SPLIT_ASSIGNMENT.json AND from manifest.csv's own partition
column, and the two are compared rather than one being trusted.
"""
import json
import os
import sys

import pandas as pd

REC = 'data/v93_recovered_episodes'
SCRATCH = '/private/tmp/claude-501/s/705234947086/scratchpad/ws2'
MANIFEST = os.path.join(SCRATCH, 'manifest.csv')
ASSIGN = os.path.join(SCRATCH, 'SPLIT_ASSIGNMENT.json')
CAPPED = 'data/covf_v93_panels/matched_core_train_v1.jsonl'
OUT = sys.argv[1] if len(sys.argv) > 1 else 'data/covf_v93_runs/UNCAPPED_INVENTORY.json'

NULLISH = {'', 'None', 'none', 'nan', 'NaN', 'null'}


def nonempty(s: pd.Series) -> pd.Series:
    """Emptiness tested on the VALUE, not on nullity. See control 2 in the docstring."""
    v = s.astype(str).str.strip()
    return ~v.isin(NULLISH)


def main():
    eps = pd.concat([pd.read_parquet(os.path.join(REC, f))
                     for f in sorted(os.listdir(REC)) if f.endswith('_episodes.parquet')],
                    ignore_index=True)
    print('recovered episodes: %d rows, %d distinct episode_uid'
          % (len(eps), eps.episode_uid.nunique()))

    has_g = nonempty(eps['objective'])
    has_h = nonempty(eps['hypothesis_text'])
    has_s = nonempty(eps['strategy'])
    full = has_g & has_h & has_s
    print('  objective       non-empty %6d   (notna would give %6d)'
          % (has_g.sum(), eps['objective'].notna().sum()))
    print('  hypothesis_text non-empty %6d   (notna would give %6d)'
          % (has_h.sum(), eps['hypothesis_text'].notna().sum()))
    print('  strategy        non-empty %6d   (notna would give %6d)  <-- BINDING FIELD'
          % (has_s.sum(), eps['strategy'].notna().sum()))
    print('  all three                 %6d' % full.sum())

    # ---- control 1: coverage on the capped panel ----
    capped = [json.loads(l) for l in open(CAPPED) if l.strip()]
    capped_eps = {r['episode_uid'] for r in capped}
    known = set(eps.episode_uid)
    resolved = capped_eps & known
    print()
    print('=== CONTROL 1: coverage on the set we already have ===')
    print('  capped panel episodes            %5d' % len(capped_eps))
    print('  resolve in the recovered table   %5d  (%.1f%%)'
          % (len(resolved), 100.0 * len(resolved) / max(1, len(capped_eps))))
    if len(resolved) != len(capped_eps):
        raise AssertionError(
            'the join key is WRONG: %d of %d capped episodes do not resolve. Every '
            'count below would be fiction.' % (len(capped_eps) - len(resolved),
                                               len(capped_eps)))

    # ---- partition, from two sources, compared ----
    assign = json.load(open(ASSIGN))['assignment']
    man = pd.read_csv(MANIFEST, low_memory=False,
                      usecols=['episode_uid', 'paper_id', 'partition',
                               'population_proxy_filtered'])
    man_part = (man.dropna(subset=['partition'])
                   .drop_duplicates('paper_id').set_index('paper_id')['partition']
                   .to_dict())
    shared = set(assign) & set(man_part)
    disagree = [p for p in shared if assign[p] != man_part[p]]
    print()
    print('=== partition sources compared (neither trusted alone) ===')
    print('  SPLIT_ASSIGNMENT papers %5d | manifest papers %5d | shared %5d | DISAGREE %d'
          % (len(assign), len(man_part), len(shared), len(disagree)))

    eps = eps.copy()
    eps['partition'] = eps['paper_id'].map(assign).fillna('unassigned')

    # ---- the train-side uncapped population ----
    tr_full = eps[full & (eps.partition == 'train')]
    tr_eps = set(tr_full.episode_uid)
    unpicked = tr_eps - capped_eps
    print()
    print('=== TRAIN-SIDE FULL-REASONING EPISODES (recovered table, own join) ===')
    print('  train-side full-reasoning episodes   %5d' % len(tr_eps))
    print('  of those, already in the capped panel %5d' % len(tr_eps & capped_eps))
    print('  of those, NEVER PICKED                %5d' % len(unpicked))
    print()
    print('  waterfall said: 1,255 train-side complete episodes, 512 picked -> 743 gap')
    print('  this join says: %d train-side full-reasoning, %d picked -> %d gap'
          % (len(tr_eps), len(tr_eps & capped_eps), len(unpicked)))

    # ---- THE NUMBER A MANIFEST CAN ACTUALLY USE ----
    # 2,130 train-side full-reasoning episodes is NOT the trainable population. It counts
    # episodes whose reasoning is complete, whether or not any of their PAIR rows survived
    # the proxy filter with a parent and a product. A training record needs both: the
    # reasoning AND a usable X/Y pair. The waterfall's 1,255 is the pair-side figure
    # (complete X/G/H/S/Y inside PROXY_FILTERED, train), so the manifest population is the
    # INTERSECTION, and the difference is reported separately rather than folded in.
    man_pf = man[(man['population_proxy_filtered'].astype(str).isin(
        ['True', 'true', '1'])) & (man['partition'] == 'train')]
    pair_eps = set(man_pf.episode_uid.dropna())
    trainable = tr_eps & pair_eps
    reasoning_only = tr_eps - pair_eps
    print()
    print('=== TRAINABLE = full reasoning AND a proxy-filtered train pair row ===')
    print('  train-side full-reasoning episodes       %5d' % len(tr_eps))
    print('  of those WITH a usable pair row          %5d  <-- the manifest population'
          % len(trainable))
    print('  of those with NO usable pair row         %5d  (reasoning only; reported'
          % len(reasoning_only))
    print('  %44s   separately, NOT trainable as-is)' % '')
    print('  trainable AND already picked             %5d' % len(trainable & capped_eps))
    print('  TRAINABLE AND NEVER PICKED               %5d  <-- what the cap cost us'
          % len(trainable - capped_eps))

    by_part = {p: int(((eps.partition == p) & full).sum())
               for p in ['train', 'validation', 'test', 'unassigned']}
    print()
    print('=== full-reasoning episodes by partition ===')
    for p, n in by_part.items():
        print('  %-12s %5d' % (p, n))

    out = {
        'sources': {
            'recovered_episodes_dir': REC,
            'claude_episodes_sha256_16': '43a9f8365c7cde5b',
            'gpt_episodes_sha256_16': '87944593475e2795',
            'split_assignment_sha256_16': 'fad535588f312a56',
            'manifest_sha256_16': 'df53f6192a20a866',
            'note': ('recovered from archives/CovalentFormer_D5K_review_v1.zip inside '
                     'SARsmith_recovery_20261225.zip; absent from host B and from the '
                     'committed tree, which is why the earlier search found nothing'),
        },
        'recovered_rows': int(len(eps)),
        'distinct_episode_uid': int(eps.episode_uid.nunique()),
        'field_presence_value_tested': {
            'objective': int(has_g.sum()), 'hypothesis_text': int(has_h.sum()),
            'strategy': int(has_s.sum()), 'all_three': int(full.sum()),
        },
        'field_presence_notna_would_give': {
            'objective': int(eps['objective'].notna().sum()),
            'hypothesis_text': int(eps['hypothesis_text'].notna().sum()),
            'strategy': int(eps['strategy'].notna().sum()),
        },
        'control_capped_panel_coverage': {
            'capped_episodes': len(capped_eps), 'resolved': len(resolved),
            'complete': len(resolved) == len(capped_eps),
        },
        'partition_sources_disagree_on_papers': len(disagree),
        'full_reasoning_by_partition': by_part,
        'train_side': {
            'full_reasoning_episodes': len(tr_eps),
            'already_picked': len(tr_eps & capped_eps),
            'never_picked_full_reasoning': len(unpicked),
            'TRAINABLE_full_reasoning_and_usable_pair': len(trainable),
            'trainable_already_picked': len(trainable & capped_eps),
            'TRAINABLE_NEVER_PICKED': len(trainable - capped_eps),
            'reasoning_only_no_usable_pair': len(reasoning_only),
            'note': ('full_reasoning_episodes counts complete reasoning whether or not '
                     'any pair row survived the proxy filter; a training record needs '
                     'both, so TRAINABLE is the manifest population and the '
                     'reasoning-only remainder is a separate, larger question'),
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    print('\nwrote %s' % OUT)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
