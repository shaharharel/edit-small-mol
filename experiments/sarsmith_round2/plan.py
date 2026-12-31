"""Offline planning only. No remote calls or submission."""

import json, sys, hashlib
from pathlib import Path
from sarsmith_model.round2 import IDS, Arm
from sarsmith_model.round2_training import digest

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
matrix = json.loads((here / "matrix.json").read_text())
assert len(matrix["biu"]) == 8 and set(
    matrix["gcp"] + matrix["biu"] + list(matrix["dependencies"])
) == set(IDS)
plan = []
for m in IDS:
    location = "GCP-" + ("A" if m == "A4" else "B") if m in matrix["gcp"] else "BIU"
    base = matrix["dependencies"].get(m, [])
    spec = dict(
        arm=m,
        owner=location,
        prerequisites=[
            "approval",
            "dataset_hash",
            "environment",
            "free_space",
            "unique_claim",
            *base,
        ],
        initialization="fresh",
        conditional=m == "D1",
    )
    if not base:
        a = Arm(m)
        spec.update(
            rank=a.rank,
            alpha=2 * a.rank,
            specialists=a.specialized,
            hierarchical=a.hier,
            encoder=a.encoder,
            core=a.core,
        )
    plan.append(spec)
for m in IDS:
    for stage, gate in [
        ("qualification", ["selected_" + m]),
        ("common", ["qualification_" + m, "method_lock", "all_selections"]),
        ("extended", ["common_" + m, "extended_lock"]),
        ("parent_only", ["extended_" + m]),
    ]:
        plan.append(
            dict(
                arm=m,
                stage=stage,
                prerequisites=gate,
                budget=10,
                prefixes=[1, 2, 5, 10],
                queries={
                    "qualification": 308,
                    "common": 520,
                    "extended": 4120,
                    "parent_only": 1566,
                }[stage],
            )
        )
out = root / "plan.json"
out.write_text(
    json.dumps(
        dict(
            released=False,
            matrix=digest(here / "matrix.json"),
            assignment=digest(root / "dataset/SHA256SUMS"),
            stages=plan,
            critic="blocked",
            slots={"regular": 62400, "including_conditional": 67600},
            launch_order=matrix["biu"],
        ),
        indent=2,
    )
)
print(len(plan), "planned stages, zero launches")
