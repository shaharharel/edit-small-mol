"""Incremental official suite scoring of verified validation records. No test reader."""

import json, time, os, traceback, hashlib, fcntl
from pathlib import Path
import pandas as pd, numpy as np, torch
from transformers import AutoTokenizer, AutoModel
from sarsmith_model.backbone import load_tokenizer
from sarsmith_model.round2 import Arm
from experiments.sarsmith_round2.infer import verify_saved, qualify, queries
from validation_score import references, score
from wave_factorial import paired, pairs
from v20_dispatch import DEST, ARMS, BASE, prediction_dir
from validation20 import limits_for
from frozen_wave import FrozenArm,MATCH
from sarsmith_model.round2_decode import LIMITS
from official import gen, rc
from functools import lru_cache


@lru_cache(None)
def semantic(folder=None):
    folder = folder or BASE.parents[1] / "ScientificQA/encoder"
    return AutoTokenizer.from_pretrained(
        folder, local_files_only=True
    ), AutoModel.from_pretrained(
        folder, local_files_only=True, use_safetensors=True
    ).eval()


@torch.inference_mode()
def embeddings(texts, folder=None):
    tok, model = semantic(folder)
    b = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    z = (model(**b).last_hidden_state * b.attention_mask[:, :, None]).sum(1)
    return dict(zip(texts, torch.nn.functional.normalize(z).numpy()))


def compare(doc, refs, *, vec=None):
    if not doc["plans"] or not refs:
        return {}
    plans = [(p.get("hypothesis") or "", p.get("strategy") or "") for p in doc["plans"]]
    texts = sorted(
        {s for pair in plans + refs for s in pair if s} | {doc["inputs"]["G"]}
    )
    if vec is None:
        vec = embeddings(texts)

    def sim(a, b):
        return float(vec[a] @ vec[b])

    result = {}
    for i, (h, s) in enumerate(plans):
        if not h or not s:
            continue
        hs, ss = max(((sim(h, x), sim(s, y)) for x, y in refs), key=lambda x: sum(x))
        result[i] = dict(
            pair_similarity=(hs + ss) / 2,
            h_ref_in_pair=hs,
            s_ref_in_pair=ss,
            hs_similarity=sim(h, s),
            s_goal=sim(s, doc["inputs"]["G"]),
            explicit_operation=int(bool(rc.EDIT_VERB.search(s))),
            generic_strategy=int(bool(rc.GENERIC.search(s))),
        )
    return result


def measure(doc, ref, plans, *, prepared=None, training=None):
    q = doc["query_id"]
    agreement = compare(doc, plans) if prepared is None else prepared["agreement"]
    from official import met, parse_generation, strat

    products = prepared["products"] if prepared is not None else [
        parse_generation(at.get("raw_text") or "", allow_tier3=True).smiles or ""
        for at in doc["attempts"]
    ]
    keys = [met.accept_generated(y) for y in products]
    pm = [strat.tan(ref.parent_key, y.key) if y.ok else None for y in keys]
    tm = [max(strat.tan(x, y.key) for x in ref.D) if y.ok else None for y in keys]
    for r in score(doc["model"], q, doc, ref, training=training, extended=True, prepared=prepared):
        ids = sorted({a["plan_index"] for a in doc["attempts"][: r["K"]]})
        k = r["K"]
        r["connected_fraction"] = sum(y.ok for y in keys[:k]) / k
        r["disconnected_count"] = sum(y.reason == "disconnected" for y in keys[:k])
        r["extracted_count"] = sum(bool(x) for x in products[:k])
        r["compliant_fraction"] = r["strict_schema"] / k
        for label, values in [("parent_similarity", pm), ("nearest_reference", tm)]:
            obs = [v for v in values[:k] if v is not None]
            if obs:
                for i in [10, 50, 90]:
                    r[label + "_p" + str(i)] = float(np.percentile(obs, i))
        sub = [agreement[i] for i in ids if i in agreement]
        if sub:
            r.update(pd.DataFrame(sub).mean().to_dict())
        if doc["plans"]:
            r["paired_plans"] = len(sub)
        r.update(checkpoint=doc["checkpoint"], reference_plans=len(plans))
        for flag in ("retain", "change"):
            data = [s["hit"] for s in r["direct_strata"] if s["scaffold"] == flag]
            r[flag + "_hit"] = int(any(data)) if data else None
            r[flag + "_recall"] = np.mean(data) if data else None
        yield r


def run(tok, refs, expected, plans):
    inventory = []
    registry = []
    scores = []
    complete = []
    lengths = []
    for a in ARMS + list(MATCH):
        folder = prediction_dir(a)
        if not (DEST/"gates"/a/"verified").exists():
            registry.append(dict(model=a,queries=0,budget=6160,verified=0))
            continue
        paths = [
            folder / (q + ".json")
            for q in expected
            if (folder / (q + ".json")).is_file()
        ]
        registry.append(dict(model=a, queries=len(paths), budget=6160, verified=0))
        if not paths:
            continue
        if a in MATCH:
            arm=FrozenArm(a,MATCH[a])
            best=json.loads((DEST/"gates"/a/"verified").read_text())["identity"]["checkpoint"]
        else:
            arm=Arm(a)
            event = [
                json.loads(l)
                for l in (BASE / (a + ".metrics.jsonl")).read_text().splitlines()
                if '"event": "best"' in l
            ]
            best = min(event, key=lambda x: x["score"])["sha256"]
        rows = []
        cache = DEST / "scores_2" / a
        cache.mkdir(exist_ok=True, parents=True)
        for p in paths:
            content = p.read_bytes()
            sha = hashlib.sha256(content).hexdigest()
            f = cache / (sha + ".json")
            if not f.exists():
                doc = json.loads(content)
                LIMITS.update(limits_for(expected[p.stem]["X"]))
                verify_saved(doc, arm, expected[p.stem], best, tok, 20)
                data = list(measure(doc, refs[p.stem], plans[p.stem]))
                assert [r["K"] for r in data] == [1, 2, 5, 10, 20]
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, default=lambda v: v.item()))
                tmp.replace(f)
            data = json.loads(f.read_text())
            assert all(r["checkpoint"] == best and r["query"] == p.stem for r in data)
            inventory.append(
                dict(
                    arm=a,
                    query=p.stem,
                    sha256=sha,
                    path=str(p),
                    checkpoint=best,
                    slots=20,
                    score=str(f),
                )
            )
            rows.extend(data)
        df = pd.DataFrame(rows)
        registry[-1].update(
            verified=len(paths) * 20,
            checkpoint=best,
            tokens=int(df[df.K == 20].total_generated_tokens.sum()),
            gpu_s=df[df.K == 20].runtime.sum(),
        )
        sec = registry[-1]["gpu_s"]
        if sec:
            registry[-1].update(
                queries_h=len(paths) * 3600 / sec,
                tokens_s=registry[-1]["tokens"] / sec,
                remaining_gpu_h=(308 - len(paths)) * sec / len(paths) / 3600,
            )
        scores.append(df)
        if len(paths) == 308:
            stats, ok = qualify(paths, list(expected.values()), arm, best, tok, k=20,limits_for=limits_for)
            lengths.append(stats.assign(model=a))
            registry[-1]["qualified"] = ok
            if ok:
                complete.append(df)
                if a in ("A2", "A3", "A4", "A5"):
                    f = BASE / (a + ".qualified.parquet")
                    df.select_dtypes(include="number").assign(
                        model=a, query=df["query"], paper=df.paper, checkpoint=best
                    ).to_parquet(f.with_suffix(".tmp"))
                    f.with_suffix(".tmp").replace(f)
    sheets = {
        "Registry": pd.DataFrame(registry),
        "Slurm": pd.read_csv(DEST / "dispatch.csv"),
    }
    if inventory:
        sheets["Predictions"] = pd.DataFrame(inventory)
        sheets["Predictions"].to_csv(DEST / "predictions.csv", index=False)
    if scores:
        allrows = pd.concat(scores, ignore_index=True)
        grouped = allrows.groupby(["model", "K"])
        sheets["Available only"] = grouped.mean(numeric_only=True).reset_index()
        sheets["Denominators"] = grouped.count().reset_index()
    if complete:
        df = pd.concat(complete, ignore_index=True)
        sheets["Qualified"] = (
            df.groupby(["model", "K"]).mean(numeric_only=True).reset_index()
        )
        sheets["Paired"] = paired(
            df,
            {q: r.paper_id for q, r in refs.items()},
            pairs
            + (
                ("F1","A1"),("F4","A4"),("F5","A5"),("F1","F4"),("F1","F5"),
                ("B1", "A4"),
                ("B2", "A4"),
                ("B3", "A5"),
                ("B4", "A5"),
                ("A6", "A5"),
                ("A6", "A1"),
                ("A4", "A1"),
                ("A5", "A1"),
            ),
        )
    if lengths:
        sheets["Length audit"] = pd.concat(lengths)
    sheets["Protocol"] = pd.DataFrame(
        dict(
            notes=[
                "Validation only. 308 queries, 1124 rows, 112 papers, 205 with alternative reference scaffolds.",
                "Partial coverage is descriptive only. Pairing requires both complete, qualified arms.",
                "20 ordered slots per query. Hierarchical H1–5, two S per H, two products per plan. Failed plans retain allocated slots.",
                "Reference agreement selects the jointly most similar H/S pair per complete plan, using the local semantic encoder. It cannot verify scientific merit.",
                "Counts per query are distinct from rates. Reused hypotheses and strategies are counted at their own draw level. Checker abstentions are separate.",
                "All rows retain their saved attempt identities. Cluster intervals use 10000 draws.",
            ]
        )
    )
    with pd.ExcelWriter(BASE / "Validation.tmp.xlsx", engine="xlsxwriter") as writer:
        for k, d in sheets.items():
            if d.empty:
                continue
            d.to_excel(writer, sheet_name=k, index=False, freeze_panes=(1, 1))
            ws = writer.sheets[k]
            ws.set_column(0, len(d.columns) - 1, 22 if k != "Protocol" else 155)
            ws.autofilter(0, 0, len(d), len(d.columns) - 1)
    os.replace(BASE / "Validation.tmp.xlsx", BASE / "Validation.xlsx")


if __name__ == "__main__":
    from sarsmith_model.round2_decode import LIMITS

    LIMITS.update(Y=768, HSY=1024)
    lock = (DEST / "scores.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(2)
    tok = load_tokenizer(
        str(
            next(
                (
                    Path.home()
                    / ".cache/huggingface/hub/models--OpenDFM--ChemDFM-v2.0-14B/snapshots"
                ).glob("b3b1d21*")
            )
        )
    )
    refs = references()
    expected = {r["query_id"]: r for r in queries(BASE.parent, "qualification")}
    v = pd.read_parquet(BASE.parent / "dataset/validation.parquet")
    plans = {
        q: list(zip(g.H, g.S))
        for q, g in v[v.core]
        .drop_duplicates(["prompt_group_M2", "episode_uid", "H", "S"])
        .groupby("prompt_group_M2")
    }
    assert set(refs) == set(plans) == set(expected)
    while True:
        try:
            run(tok, refs, expected, plans)
            print(time.ctime(), "scored", flush=True)
        except Exception:
            traceback.print_exc()
        time.sleep(180)
