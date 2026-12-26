import json, hashlib, collections, sys, copy, os

_HERE = os.path.dirname(os.path.abspath(__file__))
_MAN = os.environ.get('TPV_MANIFEST') or os.path.join(_HERE, 'manifest_hashes.json')
_DAT = os.environ.get('TPV_ATTEMPTS') or (sys.argv[1] if len(sys.argv) > 1 else None)
if not _DAT:
    sys.exit(
        "USAGE: compare_hashes.py <attempts.jsonl>   (or set TPV_ATTEMPTS)\n"
        "The attempts stream is NOT in version control -- it is a large generation\n"
        "artifact. Last known location:\n"
        "  edit-small-mol_RESCUE_20261225_modeB/out/drugassist_modeB.jsonl\n"
        "This script REFUSES to run rather than reporting 0 compared from an absent\n"
        "input: an empty read would print a clean zero and look like agreement.")
for _p, _what in ((_MAN, 'manifest'), (_DAT, 'attempts stream')):
    if not os.path.exists(_p):
        sys.exit("ABSENT %s: %s -- refusing (an absent input is not a passing check)" % (_what, _p))

man = json.load(open(_MAN))
by = collections.defaultdict(set)
for l in open(_DAT):
    if l.strip():
        r = json.loads(l)
        by[r["query_id"]].add(r["prompt"])

obs = {q: {"chars": len(list(ps)[0]),
           "sha256": hashlib.sha256(list(ps)[0].encode()).hexdigest()}
       for q, ps in by.items() if len(ps) == 1}

def compare(manifest, observed, label):
    only_man = sorted(set(manifest) - set(observed))
    only_obs = sorted(set(observed) - set(manifest))
    mism = [(q, manifest[q], observed[q]) for q in sorted(set(manifest) & set(observed))
            if manifest[q]["sha256"] != observed[q]["sha256"]
            or manifest[q]["chars"] != observed[q]["chars"]]
    ok = not (only_man or only_obs or mism)
    print(f"[{label}] compared={len(set(manifest)&set(observed))} "
          f"missing_from_run={only_man} extra_in_run={only_obs} mismatches={len(mism)}")
    for q, m, o in mism[:3]:
        print(f"    {q}: manifest {m['sha256'][:16]}/{m['chars']}c  run {o['sha256'][:16]}/{o['chars']}c")
    print(f"[{label}] VERDICT: {'ALL MATCH' if ok else 'MISMATCH'}")
    return ok

print("queries with a single constant prompt:", len(obs), "of", len(by))
real = compare(man, obs, "REAL")

# NEGATIVE CONTROL: the comparison must FAIL when one hash is corrupted.
# Without this, "ALL MATCH" is unfalsifiable.
bad = copy.deepcopy(obs)
victim = sorted(bad)[0]
bad[victim]["sha256"] = "0" * 64
ctrl_caught = not compare(man, bad, "NEG-CONTROL corrupted " + victim)

# SECOND CONTROL: a dropped query must also be caught.
bad2 = copy.deepcopy(obs); dropped = sorted(bad2)[1]; del bad2[dropped]
ctrl2 = not compare(man, bad2, "NEG-CONTROL dropped " + dropped)

print()
print("INSTRUMENT IS LIVE:", ctrl_caught and ctrl2)
print("RESULT TRUSTWORTHY:", real and ctrl_caught and ctrl2)
sys.exit(0 if (real and ctrl_caught and ctrl2) else 1)
