"""Build a multi-reference corpus: one GROUP per input molecule, all its valid rationales as refs.

WHY THE GROUPING IS BY INPUT. The R task is "given this hit and its pocket, propose a design
rationale". A third of distinct inputs in v6 carry several rationales, because chemists pursued
several directions from the same hit, and those alternatives share only ~11.5% of their words.
Any of them is a valid answer to the task as posed. Plain cross-entropy to whichever one a row
happened to record therefore charges the model for choosing a different valid direction, which is
noise it cannot learn away -- the measured cause of convergence at 0.15-0.47 epoch.

EACH REFERENCE CARRIES ITS OWN SITE. A different rationale for the same hit describes a different
edit, so it has a different site of change. Pairing one row's `SITE:` prefix with another row's
sentence would teach a contradiction, so the prefix travels with its own sentence.

WHAT COMES OUT. One group per (input, target). Rows in the group are (same prompt, different
reference completion), tagged:
    mref_gid           the group -- the trainer reduces per group with min
    mref_is_recorded   true on exactly one row per group, so eval_recorded_loss stays
                       comparable with every non-mref arm
Row count rises by the mean references per group (1.62 on v6) while the number of GROUPS, and so
the number of loss terms per batch, equals the number of distinct inputs.
"""
import json, sys, collections

src, dst = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(src)]

groups = collections.OrderedDict()
for r in rows:
    key = (r.get('input_smiles'), r.get('target_chembl_id'), r.get('split'))
    groups.setdefault(key, []).append(r)

out, stat = [], collections.Counter()
for key, rs in groups.items():
    # distinct (site, sentence) pairs, first occurrence wins so the order is stable
    seen, refs = set(), []
    for r in rs:
        sent = (r.get('sentence') or '').strip()
        site = (r.get('site_aux') or '').strip()
        if not sent or (site, sent) in seen:
            continue
        seen.add((site, sent))
        refs.append((site, sent, r))
    if not refs:
        stat['groups dropped: no rationale'] += 1
        continue
    gid = '%s::g%d' % (refs[0][2].get('doc_id'), len(out))
    base = refs[0][2]
    stat['groups'] += 1
    stat['groups with >1 reference'] += 1 if len(refs) > 1 else 0
    for j, (site, sent, r) in enumerate(refs):
        n = dict(r)
        n['completion'] = ('SITE: %s\n%s' % (site, sent)) if site else sent
        n['prompt'] = base['prompt']              # identical prompt across the group, by construction
        n['sentence'] = sent
        n['site_aux'] = site
        n['mref_gid'] = gid
        n['mref_is_recorded'] = (j == 0)
        n['pair'] = '%s#r%d' % (r.get('pair'), j)
        out.append(n)
        stat['rows'] += 1

with open(dst, 'w') as f:
    for r in out:
        f.write(json.dumps(r) + '\n')

g = stat['groups']
print('%s -> %s' % (src, dst))
print('  %d source rows -> %d groups, %d rows (%.2f refs/group)'
      % (len(rows), g, stat['rows'], stat['rows'] / max(1, g)))
print('  groups with more than one valid rationale: %d (%.1f%%)'
      % (stat['groups with >1 reference'], 100.0 * stat['groups with >1 reference'] / max(1, g)))
for k, v in stat.items():
    if k.startswith('groups dropped'):
        print('  %s: %d' % (k, v))
