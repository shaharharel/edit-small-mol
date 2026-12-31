"""Evidence-only crosswalk, no control sampling."""

import json, hashlib, tarfile
from pathlib import Path
import pandas as pd
from official import met, parse_generation
from wave_watch import BASE

f = BASE.parents[1] / "final"
mapping = lambda fn: {
    r["query_id"]: (r["parent_smiles"], r["goal_text"])
    for r in map(json.loads, (f / fn).read_text().splitlines())
}
panel = mapping("validation_XG.jsonl")
aliases = mapping("validation_inputs.jsonl")
v = pd.read_parquet(BASE.parent / "dataset/validation.parquet")
v = v[v.core]
assert len(panel) == len(set(panel.values())) == 308
assert panel == {r.prompt_group_M2: (r.X, r.G) for r in v.itertuples()}
rev = {v: k for k, v in panel.items()}
rows = []
inventory = []


def examine(model, source, docs):
    hashes = set()
    for q, d in docs.items():
        input_pair = aliases[q] if q in aliases else panel[q]
        key = rev[input_pair]
        hashes.add(key)
        assert all(r["query_id"] == q for r in d["attempts"])
        for r in d["attempts"]:
            raw = r.get("raw_text") or ""
            y = parse_generation(raw, allow_tier3=True).smiles or ""
            rows.append(
                dict(
                    model=model,
                    archive=source.name,
                    query=key,
                    source_id=q,
                    attempt=r["attempt_index"],
                    status=r["status"],
                    strict_product=bool(r.get("product_smiles_raw")),
                    accepted=met.accept_generated(y).ok,
                    truncated=r.get("hit_token_limit"),
                    decode=d["decode"],
                    checkpoint=r["checkpoint"],
                )
            )
    inventory.append(
        dict(
            model=model,
            archive=source.name,
            queries=len(hashes),
            slots=sum(len(d["attempts"]) for d in docs.values()),
            sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        )
    )


for a in ["M1", "M3", "M5", "M0-Y", "M0-HSY"]:
    path = f / "qualification" / (a + ".evidence")
    examine(a, path, json.loads(path.read_text()))
p = BASE / "controls/frozen.tar.gz"
with tarfile.open(p) as t:
    docs = {Path(f.name).stem: json.load(t.extractfile(f)) for f in t if f.isfile()}
examine("M0-HSY", p, docs)
df = pd.DataFrame(rows)
assert not df.duplicated(["archive", "query", "attempt"]).any()
with pd.ExcelWriter(BASE / "Controls.xlsx") as w:
    pd.DataFrame(inventory).to_excel(w, sheet_name="Inventory", index=False)
    df.groupby(["model", "archive", "decode"]).agg(
        queries=("query", "nunique"),
        attempts=("attempt", "size"),
        accepted=("accepted", "sum"),
        truncated=("truncated", "sum"),
    ).to_excel(w, sheet_name="Parser audit")
    df.to_excel(w, sheet_name="Crosswalk", index=False)
print(pd.DataFrame(inventory).iloc[:, :4])
