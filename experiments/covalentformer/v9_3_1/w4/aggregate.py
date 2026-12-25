#!/usr/bin/env python3
"""W4: load reader verdicts, join to the unblinded index, compute agreement and estimates.

Nothing here resolves a disagreement. Disagreements are counted and classified; adjudication is
a separate, evidence-based step. An adjudicated rate that silently resolved genuine scientific
disagreement would overstate certainty.
"""
from __future__ import annotations
import csv, glob, json, math, os, sys
from collections import Counter, defaultdict

REPO = "/Users/shaharharel/Documents/github/edit-small-mol"
OUT = os.path.join(REPO, "data", "v93_d5k")

AXES = ["molecular_identity", "parent_comparator_validity", "direction_and_change",
        "objective_support", "hypothesis_support", "strategy_support",
        "mechanistic_claim_support", "pair_vs_series_applicability",
        "prospective_vs_retrospective", "omitted_supported_reasoning"]
SUBAXES = ["values_correct", "units_correct", "endpoint_assay_correct"]
FIVE = {"explicit_pair_specific", "applicable_series_level", "unsupported_inference",
        "retrospective_explanation", "insufficient_evidence", "not_recorded"}
PRESENTISH = {"EXACT", "NORMALISED_WHITESPACE", "NORMALISED_LINEBREAK_HYPHENATION",
              "NORMALISED_UNICODE", "NORMALISED_UNICODE_AND_HYPHENATION",
              "ELIDED_QUOTE_ALL_SEGMENTS_PRESENT", "PRESENT_ONCE_PAGE_FURNITURE_REMOVED"}


def norm(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return "|".join(sorted(str(x).strip().lower() for x in v if x is not None))
    return str(v).strip().lower() or None


def get(obj, key):
    """Readers may nest axis 4 under outcome_unit_assay, or flatten it."""
    if key in obj:
        return obj[key]
    o = obj.get("outcome_unit_assay")
    if isinstance(o, dict) and key in o:
        return o[key]
    if key == "stereo_class":
        m = obj.get("molecular_identity")
        if isinstance(m, dict):
            return m.get("stereo_class")
    return None


def axval(obj, key):
    v = get(obj, key)
    if isinstance(v, dict):
        v = v.get("verdict") or v.get("value") or v.get(key)
    return norm(v)


def reading_blocks(obj, xymap, case_id, sample_engine):
    """Yield (slot, engine, block) for a verdict record.

    A paired case nests its twelve axes inside "X" and "Y". An earlier version of this file read
    axes from the top level only, so every paired reading scored None on every axis and the whole
    S2d stratum -- the centre of the audit after amendment 2 -- would have vanished from the
    agreement statistics and the per-engine distributions without raising anything. Reader A03
    found that; the fix is here, and the control in main() now fails loudly if a paired case
    yields no axis values.

    Engine identity for a paired reading comes from the DO_NOT_SHIP X/Y map, not from the
    sample's `engine` field, which is "both" for these cases and cannot be attributed.
    """
    # Readers spell the two blocks either "X"/"Y" (as the supplement brief asks) or
    # "reading_X"/"reading_Y" (mirroring the packet's own key names). The core readers had no
    # brief, so they mirrored the packet. Accept both rather than silently dropping half.
    alt = {"X": ("X", "reading_X"), "Y": ("Y", "reading_Y")}
    if any(isinstance(obj.get(k), dict) for ks in alt.values() for k in ks):
        m = xymap.get(case_id) or {}
        for slot, keys in alt.items():
            blk = next((obj[k] for k in keys if isinstance(obj.get(k), dict)), None)
            if blk is not None:
                yield slot, m.get(slot), blk
    else:
        yield None, sample_engine, obj


def kappa(pairs):
    """Cohen's kappa over (a, b) label pairs. Returned WITH po and the marginals, because kappa
    collapses toward 0 when one label dominates even at high agreement."""
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    n = len(pairs)
    if not n:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    k = (po - pe) / (1 - pe) if pe < 1 else None
    return {"n": n, "po": round(po, 4), "pe": round(pe, 4),
            "kappa": (round(k, 4) if k is not None else None),
            "modal_label": ca.most_common(1)[0][0],
            "modal_share": round(ca.most_common(1)[0][1] / n, 4)}


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def main():
    sample = {c["case_id"]: c for c in json.load(open(os.path.join(OUT, "w4_sample.json")))["cases"]}
    blind = json.load(open(os.path.join(OUT, "w4_blinding_report.json")))
    span_src = {s["span_id"]: s["src"]
                for v in blind["span_index_DO_NOT_SHIP"].values() for s in v}
    spans_meta = json.load(open(os.path.join(OUT, "w4_quote_spans.json")))["spans"]
    span_verdict = {}
    for s in spans_meta:
        span_verdict[(s["pair_key"], s["field"])] = s["verdict"]

    # Packet membership is checked, not assumed. The sample was redrawn once (S2d), so a
    # verdicts.json written against the earlier draw carries case_ids that still EXIST in the
    # new sample but denote different cases. Accepting it would silently join verdicts to the
    # wrong records. A reading is accepted only if its case_id is in THAT packet's current
    # cases.json.
    members = {}
    for cf in glob.glob(os.path.join(OUT, "w4_packets", "*", "cases.json")):
        d = json.load(open(cf))
        members[os.path.basename(os.path.dirname(cf))] = (
            {c["case_id"] for c in d["cases"]}, d.get("packet_build_id"))

    readings, missing, rejected = [], [], []
    for d in sorted(glob.glob(os.path.join(OUT, "w4_readings", "*"))):
        pk = os.path.basename(d)
        f = os.path.join(d, "verdicts.json")
        if not os.path.exists(f):
            missing.append(pk); continue
        try:
            data = json.load(open(f))
        except Exception as e:
            missing.append(f"{pk}:unparseable:{e}"); continue
        if isinstance(data, dict):
            data = data.get("verdicts") or data.get("cases") or data.get("results") or []
        allowed, _build = members.get(pk, (set(), None))
        n_bad = sum(1 for r in data if r.get("case_id") not in allowed)
        if allowed and n_bad > len(data) * 0.2:
            rejected.append({"packet": pk, "n_rows": len(data), "n_not_in_packet": n_bad,
                             "reason": "majority of case_ids are not in this packet's current "
                                       "cases.json -- stale output from a superseded draw"})
            continue
        for r in data:
            cid = r.get("case_id")
            if cid not in sample or cid not in allowed:
                continue
            readings.append({"packet": pk, "partition": pk[0], "case_id": cid, "obj": r})

    by_case = defaultdict(dict)
    for r in readings:
        by_case[r["case_id"]][r["partition"]] = r["obj"]

    # ---------- reader agreement ----------
    agree = {}
    xymap = {}
    xymap.update(blind.get("paired_case_xy_assignment_DO_NOT_SHIP") or {})
    xymap.update((blind.get("supplement") or {}).get(
        "paired_case_xy_assignment_DO_NOT_SHIP") or {})

    for ax in AXES + SUBAXES + ["stereo_class"]:
        pr = []
        for cid, v in by_case.items():
            if not ("A" in v and "B" in v):
                continue
            ba = {sl: b for sl, _e, b in reading_blocks(
                v["A"], xymap, cid, sample[cid]["engine"])}
            bb = {sl: b for sl, _e, b in reading_blocks(
                v["B"], xymap, cid, sample[cid]["engine"])}
            for sl in ba:
                if sl in bb:
                    pr.append((axval(ba[sl], ax), axval(bb[sl], ax)))
        agree[ax] = kappa(pr)

    # ---------- distributions, per engine x stratum ----------
    dist = defaultdict(lambda: defaultdict(Counter))
    for cid, v in by_case.items():
        c = sample[cid]
        for part, obj in v.items():
            for _slot, eng, blk in reading_blocks(obj, xymap, cid, c["engine"]):
                for ax in AXES + SUBAXES:
                    val = axval(blk, ax)
                    if val is not None:
                        dist[(c["stratum"], eng or c["engine"], ax)][part][val] += 1

    # ---------- CONTROL: paired cases must contribute axis values ----------
    paired_ids = [cid for cid in by_case
                  if any(sl for sl, _e, _b in reading_blocks(
                      next(iter(by_case[cid].values())), xymap, cid, sample[cid]["engine"]))]
    paired_scored = 0
    for cid in paired_ids:
        for obj in by_case[cid].values():
            for _sl, _e, blk in reading_blocks(obj, xymap, cid, sample[cid]["engine"]):
                if any(axval(blk, a) is not None for a in AXES):
                    paired_scored += 1
    controls = {"paired_cases_seen": len(paired_ids),
                "paired_readings_with_axis_values": paired_scored}
    if paired_ids and paired_scored == 0:
        controls["FAIL"] = ("paired cases are present but none contributed an axis value -- the "
                            "nesting is not being read; do NOT believe any S2d number")
        print("CONTROL FAIL:", controls["FAIL"])
    else:
        print(f"CONTROL ok: {len(paired_ids)} paired cases, "
              f"{paired_scored} readings carrying axis values")

    # ---------- span slots vs DISTINCT span texts ----------
    # The packet builder shuffles its chosen spans without deduplicating, so a case can fill all
    # three slots with one byte-identical sentence. Readers A01 and A03 both reported this. Any
    # span-level rate computed on slots has an inflated denominator, so the distinct-text count
    # is carried alongside and is the denominator the report uses.
    slot_text = {}
    for pkd in sorted(os.listdir(os.path.join(OUT, "w4_packets"))):
        cj = os.path.join(OUT, "w4_packets", pkd, "cases.json")
        if not os.path.exists(cj):
            continue
        for cse in json.load(open(cj))["cases"]:
            for holder in (cse, cse.get("reading_X") or {}, cse.get("reading_Y") or {}):
                for sp in (holder.get("quoted_spans_to_judge") or []):
                    slot_text[sp["span_id"]] = sp.get("text")
    by_case_text = defaultdict(set)
    for sid, txt in slot_text.items():
        by_case_text[sid.rsplit("-", 1)[0]].add(txt)
    n_slots = len(slot_text)
    n_distinct = sum(len(v) for v in by_case_text.values())
    controls["span_slots_total"] = n_slots
    controls["span_distinct_texts_total"] = n_distinct
    controls["span_duplicate_slots"] = n_slots - n_distinct
    controls["span_denominator_note"] = (
        "report span rates over distinct texts, not slots; the difference is the builder's "
        "un-deduplicated shuffle, not reader behaviour")
    print(f"spans: {n_slots} slots -> {n_distinct} distinct texts "
          f"({n_slots - n_distinct} duplicate slots)")

    # ---------- quote provenance vs matcher ----------
    prov = defaultdict(Counter)
    prov_rows = []
    for cid, v in by_case.items():
        c = sample[cid]
        for part, obj in v.items():
          for _slot, _eng, blk in reading_blocks(obj, xymap, cid, c["engine"]):
            for s in (blk.get("spans") or obj.get("spans") or []):
                sid = s.get("span_id")
                src = span_src.get(sid)
                if not src:
                    continue
                field = src.split(".")[-1]
                field = {"objective": "objective_quote", "hypothesis": "hypothesis_quote",
                         "strategy": "strategy_quote"}.get(field, field)
                mv = span_verdict.get((c["pair_key"], field))
                bucket = ("ABSENT" if mv == "ABSENT"
                          else "PRESENT" if mv in PRESENTISH
                          else "ELIDED_MISSING" if mv else "UNKNOWN")
                p = norm(s.get("provenance"))
                prov[(c["engine"], bucket)][p] += 1
                prov_rows.append({"case_id": cid, "span_id": sid, "partition": part,
                                  "engine": c["engine"], "field": field,
                                  "matcher_verdict": mv, "matcher_bucket": bucket,
                                  "reader_provenance": p, "note": s.get("note")})

    json.dump({
        "n_packets_with_output": 32 - len(missing), "missing_packets": missing,
        "rejected_packets": rejected,
        "n_readings": len(readings),
        "n_cases_with_two_readers": sum(1 for v in by_case.values() if len(v) == 2),
        "n_cases_with_one_reader": sum(1 for v in by_case.values() if len(v) == 1),
        "controls": controls, "reader_agreement": agree,
        "distributions": {f"{k[0]}|{k[1]}|{k[2]}": {p: dict(c) for p, c in v.items()}
                          for k, v in sorted(dist.items())},
        "quote_provenance_vs_matcher": {f"{e}|{b}": dict(c) for (e, b), c in sorted(prov.items())},
    }, open(os.path.join(OUT, "w4_agreement.json"), "w"), indent=1)

    with open(os.path.join(OUT, "w4_readings.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "partition", "packet", "stratum", "sub_stratum", "engine",
                    "paper_id"] + AXES + SUBAXES + ["stereo_class", "disclosure", "note"])
        for r in sorted(readings, key=lambda z: (z["case_id"], z["partition"])):
            c = sample[r["case_id"]]; o = r["obj"]
            w.writerow([r["case_id"], r["partition"], r["packet"], c["stratum"],
                        c["sub_stratum"], c["engine"], c["paper_id"]]
                       + [axval(o, a) for a in AXES + SUBAXES]
                       + [axval(o, "stereo_class"), norm(o.get("disclosure")),
                          (o.get("note") or "")[:400]])
    with open(os.path.join(OUT, "w4_span_provenance.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(prov_rows[0]) if prov_rows else ["case_id"])
        w.writeheader()
        for r in prov_rows:
            r["note"] = (r.get("note") or "")[:300]
            w.writerow(r)

    print("packets with output:", 32 - len(missing), "missing:", missing)
    print("rejected (stale):", rejected)
    print("readings:", len(readings), "cases with 2 readers:",
          sum(1 for v in by_case.values() if len(v) == 2))
    for ax in AXES + SUBAXES + ["stereo_class"]:
        print(" ", ax, agree[ax])
    return 0


if __name__ == "__main__":
    sys.exit(main())
