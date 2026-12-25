"""Regenerate tests/fixtures/corpus_minor_fragments.json from the live v1 matched panels.

Run from the repo root with the panels present:
    PYTHONPATH=src python tests/fixtures/make_counterion_fixture.py

The fixture exists so the two counterion tests in tests/sarsmith_model/test_writer_bridge.py
run in a clean checkout, where data/covf_v93_panels is absent. It is DERIVED, never written by
hand: a hand-written list would assert what someone believed the corpus held, which is the
failure mode the tests it feeds were written to catch in the first place.
"""
import glob
import json
import os

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
from sarsmith_eval.scoring.cascade import _is_formulation_fragment  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
OUT = os.path.join(ROOT, "tests", "fixtures", "corpus_minor_fragments.json")


def derive():
    seen, files = {}, sorted(glob.glob(os.path.join(ROOT, "data", "covf_v93_panels",
                                                    "matched_core_*_v1.jsonl")))
    for f in files:
        for line in open(f):
            r = json.loads(line)
            for field in ("parent_smiles", "product", "product_smiles"):
                frags = [x for x in (r.get(field) or "").split(".") if x]
                if len(frags) < 2:
                    continue
                for x in frags:
                    m = Chem.MolFromSmiles(x, sanitize=False)
                    if m is not None and _is_formulation_fragment(m):
                        seen[x] = seen.get(x, 0) + 1
    return seen, [os.path.relpath(f, ROOT) for f in files]


if __name__ == "__main__":
    species, files = derive()
    if not files:
        raise SystemExit("no panel files found -- the fixture can only be regenerated where "
                         "the live corpus is present")
    doc = json.load(open(OUT))
    doc["species"], doc["_derived_from"] = species, files
    json.dump(doc, open(OUT, "w"), indent=2, sort_keys=False)
    print(f"{len(species)} species from {len(files)} files -> {OUT}")
