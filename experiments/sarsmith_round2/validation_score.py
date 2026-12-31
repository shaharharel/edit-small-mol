"""Only validation. Reuse the previous 12K scorer with an explicit Extended adapter."""

import json, sys
from pathlib import Path
from functools import lru_cache
import pandas as pd
from exposure12k import refs12
from official import score, met
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product
from sarsmith_model.round2 import IDS


@lru_cache(None)
def references():
    return refs12("validation")


def run(root):
    paths = sorted((root / "evidence").glob("*/*/*/outputs/*/*.json"))
    if not paths:
        return
    v = pd.read_parquet(root / "dataset/validation.parquet")
    refs = references()
    assert len(refs) == 308 and set(v[v.core].prompt_group_M2) == set(refs)
    rows = []
    calls = []
    absent = []
    for path in paths:
        doc = json.loads(path.read_text())
        q = doc["query_id"]
        m = doc["model"]
        if q in refs:
            source = v[v.prompt_group_M2 == q]
        else:
            source = v[(v["query"] == q) & (v.G == "") & v.eligible]
        assert (
            m in IDS
            and len(source) > 0
            and all((source[k] == doc["inputs"][k]).all() for k in ["X", "G"])
        )
        for key, c in doc["calls"].items():
            calls.append(
                dict(
                    arm=m,
                    source=str(path),
                    query=q,
                    scope="common" if q in refs else "absent",
                    call=key,
                    prompt_tokens=c["n_prompt_tokens"],
                    output_tokens=c["n_new_tokens"],
                    truncated=c["hit_token_limit"],
                    seconds=c["runtime"],
                    strict=bool(c["fields"]),
                    raw=c["raw_text"],
                    prompt=c["prompt"],
                )
            )
        if q in refs:
            for r in score(m, q, doc, refs[q], extended=True):
                rows.append(dict(r, source=str(path)))
        else:
            for a in doc["attempts"]:
                y = (
                    parse_benchmark_product(
                        a.get("raw_text", ""), allow_tier3=True
                    ).smiles
                    or ""
                )
                outcome = met.accept_generated(y)
                absent.append(
                    dict(
                        model=m,
                        source=str(path),
                        query=q,
                        attempt=a["attempt_id"],
                        valid=outcome.ok,
                        hit=outcome.ok and outcome.key in set(source.canonY),
                        status=a["status"],
                    )
                )
    for label, items in [
        ("Core validation", rows),
        ("Generation calls", calls),
        ("Absent objectives", absent),
    ]:
        pd.DataFrame(items).to_json(
            root / (label + ".jsonl"), orient="records", lines=True
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
