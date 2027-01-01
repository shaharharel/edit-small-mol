"""No subscription or live agent access. Exercise the denied and cached paths."""

import json
from collections import Counter

import pytest
from PIL import Image

from sarsmith_eval.report import judge
from sarsmith_eval.report.judge_report import aggregate, compare


def fixture():
    refs = {}
    panel = []
    records = []
    for n in range(20):
        name = f"paper_{n}"
        refs[str(n)] = {
            "paper_id": name,
            "parent": "CC",
            "objective": f"goal-{n}",
            "plans": [
                {"H": "published idea", "S": "published action", "Y": "CCC"},
                {
                    "H": "published alternative",
                    "S": "published second action",
                    "Y": "CCN",
                },
            ],
        }
        panel.append({"query": str(n), "paper": name})
        for arm in judge.MODELS:
            for a in range(20):
                i = a if arm == "B1" else a % 10
                h = i if arm == "B1" else i % 5
                records.append(
                    {
                        "model": arm,
                        "query": str(n),
                        "paper": name,
                        "parent": "CC",
                        "objective": f"goal-{n}",
                        "plan_index": i,
                        "hypothesis_index": h,
                        "attempt_index": a,
                        "hypothesis": f"idea-{h}",
                        "strategy": f"action-{i}",
                        "smiles": "CO",
                        "checkpoint": "hidden",
                    }
                )
    return refs, panel, records


def test_sample_is_blind_and_balanced():
    refs, sel, data = fixture()
    links, batches = judge.cases(refs, sel, data)
    assert judge.cases(refs, sel, list(reversed(data))) == (links, batches)
    counts = Counter()
    for batch in batches:
        assert len({links[x["id"]]["query"] for x in batch}) == len(batch)
        for z in batch:
            assert not set(z).intersection(
                {
                    "model",
                    "paper",
                    "query",
                    "kind",
                    "checkpoint",
                    "published",
                    "reference",
                }
            )
            link = links[z["id"]]
            if link["kind"] == "candidate":
                counts[link["model"], link["query"]] += 1
                assert len(z["products"]) == (1 if link["model"] == "B1" else 2)
    assert len(counts) == 80 and set(counts.values()) == {3}
    rb = list(judge.reference_batches(batches, refs, links))
    for batch in rb:
        for z in batch:
            assert "products" not in z
            if links[z["id"]]["kind"] == "alternative":
                assert all(t["S"] != z["S"] for t in z["published"])


def test_fail_closed():
    with pytest.raises(ValueError, match="pinned validation"):
        judge.stratify({})
    r, p, d = fixture()
    with pytest.raises(ValueError, match="Incomplete"):
        judge.cases(r, p, d[:-1])
    with pytest.raises(ValueError, match="pilot size"):
        judge.execute(None, [[]] * 46, {}, {})


def test_anchored_responses():
    batch = [{"id": "tag", "products": ["CC", "CO"]}]
    item = {
        "id": "tag",
        "reason": "specific",
        "J1": "0",
        "J2": "IE",
        "J3": "NA",
        "products": [{"J4": "3", "J5": 4, "evidence": "one new atom"}] * 2,
    }
    assert judge.validate([item], batch, "independent")
    for k, v in [("id", "other"), ("J1", 5), ("products", []), ("reason", "")]:
        with pytest.raises(ValueError):
            judge.validate([item | {k: v}], batch, "independent")
    with pytest.raises(ValueError):
        judge.validate(
            [{"id": "tag", "reference": 1, "reason": "specific"}],
            [{"id": "tag", "published": [{}]}],
            "reference",
        )


def test_product_missing_and_alignment(tmp_path):
    batch = [{"id": "x", "parent": "CCC", "products": ["CCN", ""]}]
    path = tmp_path / "panel.png"
    (row,) = judge.geometry(batch, path)
    assert Image.open(path).width > 1000
    assert row["alignment"][0]["product_changed_atoms"]
    assert not row["alignment"][1]["valid_connected"]


def test_aggregation():
    refs, sel, data = fixture()
    links, batches = judge.cases(refs, sel, data)
    items = {t["id"]: t for batch in batches for t in batch}
    ratings = {
        "independent": {
            i: {
                "J1": 1,
                "J2": "IE",
                "J3": "NA",
                "reason": "a",
                "products": [{"J4": 3, "J5": 2}] * len(t["products"]),
            }
            for i, t in items.items()
        }
    }
    plans, products = aggregate(links, items, ratings)
    table = compare(plans, products)["Summary"].query("model=='A5'").set_index("metric")
    assert table.at["J1", "units"] == 60
    assert table.at["J4", "units"] == 120
    assert table.at["J4", "queries"] == 20
    assert table.at["J2", "IE"] == 60 and table.at["J3", "NA"] == 60
    assert table.at["H", "missing"] == 60


def test_resume_detects_changed_content(tmp_path):
    (tmp_path / "pre.json").write_text("{}")
    (tmp_path / "independent").mkdir()
    (tmp_path / "independent-sealed.json").write_text(
        json.dumps({"hashes": {"000.json": "wrong"}})
    )
    (tmp_path / "independent/000.json").write_text("{}")
    with pytest.raises(ValueError, match="sealed"):
        judge.execute(tmp_path, [[]], {}, {})
