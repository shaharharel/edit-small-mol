"""Regenerate tests/fixtures/corpus_multifragment_records.json from the live v1 matched panel.

    PYTHONPATH=src python tests/fixtures/make_counterion_fixture.py

Why this exists. Two tests in tests/sarsmith_model/test_writer_bridge.py read the multi-fragment
records in data/covf_v93_panels. Those panels are gitignored, so in a clean checkout the glob
returns nothing: one test fell under its ">= 5 species" floor, the other under its ">= 50 records
examined" floor. They FAILED rather than skipped, which is the declaration-keyed construction
behaving correctly -- a bare checkout carries no PROVENANCE.json, so nothing declares the
exclusion and nothing excuses them. Order 03 asks for these resolved by shipping a fixture or
restoring the dependency.

Two constraints shape what is shipped.

DERIVED, never hand-written. A hand-written counterion list asserts what someone believed the
corpus held. That is the exact failure the first of these tests was rewritten to catch: an
unmatched vocabulary entry failed OPEN into the size fallback, so the assertion passed while the
behaviour was what it was written to prevent. A fixture written from memory would reintroduce it
one level up.

TRAIN SPLIT ONLY. matched_core_train_v1.jsonl, never the dev panel and never the sealed test
partition. A test fixture is not a rendered model input, but the cheapest way to keep it that way
is to never put held-out material in one.

The species list the other test needs is derived FROM these records at test time rather than
stored separately, so the two cannot drift apart.
"""
import json
import os

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
SRC = os.path.join(ROOT, "data", "covf_v93_panels", "matched_core_train_v1.jsonl")
OUT = os.path.join(ROOT, "tests", "fixtures", "corpus_multifragment_records.json")
FIELDS = ("parent_smiles", "product", "product_smiles")


def derive():
    seen, out = set(), []
    with open(SRC) as fh:
        for line in fh:
            r = json.loads(line)
            for field in FIELDS:
                smi = r.get(field) or ""
                if smi.count(".") < 1 or Chem.MolFromSmiles(smi) is None:
                    continue
                key = (field, smi)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"paper_id": r.get("paper_id"), "field": field, "smiles": smi})
    return out


if __name__ == "__main__":
    if not os.path.exists(SRC):
        raise SystemExit("no train panel at %s -- the fixture can only be regenerated where "
                         "the live corpus is present" % SRC)
    records = derive()
    json.dump({
        "_what": "Distinct multi-fragment SMILES from the v1 matched TRAIN panel, with the field "
                 "they came from and their paper_id (used only in assertion messages).",
        "_why": "See the module docstring of tests/fixtures/make_counterion_fixture.py.",
        "_regenerate": "PYTHONPATH=src python tests/fixtures/make_counterion_fixture.py",
        "_derived_from": os.path.relpath(SRC, ROOT),
        "_split": "train only -- no dev, no sealed test partition",
        "_derived_on": "2026-12-25",
        "records": records,
    }, open(OUT, "w"), indent=1)
    print("%d distinct multi-fragment records -> %s" % (len(records), OUT))
