#!/usr/bin/env python3
"""Assemble the E1 overnight report from artifacts on disk. Report absence as absence.

Design constraints, each from a failure this project has actually had
---------------------------------------------------------------------
1. An unmeasured quantity is printed as "not measured", never as 0, "-", or an empty cell.
   A blank cell in a results table reads as a measured zero, and four subsystems in one day
   have shipped an absent value dressed as a measurement.

2. Monitor losses are NEVER placed in a shared column across arms. M1 scores product alone,
   M2 sums hypothesis + strategy + product, M3-R scores hypothesis + strategy. Their
   absolute values are not comparable; only each arm's own trajectory is. The table carries
   one row per arm with its own scale stated, and the HTML refuses to sort on it.

3. Hit@50 is always printed beside the parent-baseline column. An MMP parent is by
   construction similar to its product, so ~0.717 MaxTan is what an arm earns for returning
   its input unchanged. Every stored arm's median sits in 0.585-0.737, around that null, so
   MaxTan cannot rank arms at this scale. Exact recovery is the only metric here with a
   meaningful floor.

4. A run directory whose name says do_not_report is excluded, and the exclusion is stated
   in the output rather than silently applied. m0y_k8_UNDERBUDGET_do_not_report exists.

5. A generation artifact carrying @UNSTATED is frozen-backbone output under an adapter's
   name. It is excluded and named, never scored. See scripts/ops/verify_gen_artifact.py.

6. Every number carries its denominator. "0/19" and "0/46" are different claims.
"""
import argparse
import datetime as _dt
import glob
import html
import json
import os
import re

NOT_MEASURED = "not measured"
DO_NOT_REPORT = re.compile(r"do_not_report|UNDERBUDGET", re.I)

FIELD_SCALE = {
    "M1": "product only",
    "M2": "hypothesis + strategy + product (one completion)",
    "M3-R": "hypothesis + strategy",
    "M3-M": "product only, given a plan",
}


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:                                        # noqa: BLE001
        return None


def _read_jsonl(path, limit=None):
    rows = []
    try:
        with open(path, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if limit and i >= limit:
                    break
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except OSError:
        return []
    return rows


def collect_arm(run_dir):
    """One arm's training story, with every absence explicit."""
    name = os.path.basename(run_dir.rstrip("/"))
    arm = {"id": name, "dir": run_dir, "excluded": None}

    if DO_NOT_REPORT.search(name):
        arm["excluded"] = "directory name marks it as not reportable"
        return arm

    cfg = _read_json(os.path.join(run_dir, "resolved_config.json")) or {}
    tasks = cfg.get("tasks") or cfg.get("arms") or []
    arm["task"] = (tasks[0] if isinstance(tasks, list) and tasks else NOT_MEASURED)
    arm["scale"] = FIELD_SCALE.get(arm["task"], NOT_MEASURED)
    arm["epochs"] = cfg.get("epochs", NOT_MEASURED)
    arm["model"] = os.path.basename(str(cfg.get("model", ""))) or NOT_MEASURED

    log = _read_jsonl(os.path.join(run_dir, "train_log.jsonl"))
    if not log:
        arm["steps"] = NOT_MEASURED
        arm["loss_first"] = arm["loss_last"] = NOT_MEASURED
        arm["status"] = "no train_log.jsonl -- not started, or still loading the backbone"
        return arm

    arm["steps"] = len(log)
    arm["loss_first"] = round(log[0].get("loss", float("nan")), 4)
    arm["loss_last"] = round(log[-1].get("loss", float("nan")), 4)
    arm["fields_last"] = {k: round(v, 3)
                          for k, v in (log[-1].get("field_losses") or {}).items()} or None

    es = _read_json(os.path.join(run_dir, "early_stopping.json"))
    if es:
        arm["best_value"] = es.get("best_value", NOT_MEASURED)
        arm["best_epoch"] = es.get("best_epoch", NOT_MEASURED)
        arm["anchor_agrees"] = es.get("anchor_and_restore_agree", NOT_MEASURED)
        arm["anchor_not_minimum"] = es.get(
            "best_value_is_the_anchor_not_the_minimum", NOT_MEASURED)
        arm["status"] = "early-stopped"
        # THE DENOMINATOR. nested_monitor_loss returns its group counts deliberately,
        # "because the value alone cannot tell a reader whether a level collapsed" -- and
        # across these arms it has not collapsed, it has DIVERGED. dedupe_plans=True drops
        # duplicate plan_texts, so the planner arm's monitor is a mean over 39 products where
        # the others average 240. Each is right for its own arm. Putting the two numbers in
        # one column without their denominators would be the pooled-R2 mistake in a new
        # costume: an average whose base changed between the rows being compared.
        hist = es.get("history") or []
        det = (hist[0].get("detail") or {}) if hist else {}
        if det:
            arm["den"] = {
                "rows_scored": det.get("monitor_rows_scored"),
                "papers": det.get("n_papers"),
                "prompts": det.get("n_prompts"),
                "products": det.get("n_products_after_dedupe"),
                "dropped": det.get("n_duplicate_plans_dropped"),
                "dedupe_plans": det.get("dedupe_plans"),
                "excluded": det.get("monitor_rows_excluded"),
                "nesting_delta": det.get("nesting_changes_value_by"),
            }
            arm["den_absent_because"] = None
        else:
            arm["den"] = None
            arm["den_absent_because"] = (
                "early_stopping.json carries no history[0].detail; the denominator is "
                "UNKNOWN, which is not the same as equal to another arm's")
    else:
        arm["best_value"] = arm["best_epoch"] = NOT_MEASURED
        arm["anchor_agrees"] = arm["anchor_not_minimum"] = NOT_MEASURED
        arm["status"] = "training (no early_stopping.json yet)"
        arm["den"] = None
        arm["den_absent_because"] = ("still training; early_stopping.json is written at stop, so the\n            denominator is not yet measurable")

    # The monitor trajectory, which is the only cross-step comparison that is valid.
    traj = []
    console = os.path.join(run_dir, "console.log")
    if os.path.exists(console):
        with open(console, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = re.search(r"\[earlystop\] step (\d+) epoch ([\d.]+) monitor ([\d.]+)"
                              r"(\s+NEW MIN)?(\s+STOP)?", line)
                if m:
                    traj.append({"step": int(m.group(1)), "epoch": float(m.group(2)),
                                 "monitor": float(m.group(3)),
                                 "new_min": bool(m.group(4)), "stop": bool(m.group(5))})
    arm["monitor_trajectory"] = traj or NOT_MEASURED

    snaps = sorted(os.path.basename(p) for p in
                   glob.glob(os.path.join(run_dir, "snapshot_best_step_*")))
    arm["snapshots"] = snaps or NOT_MEASURED
    return arm


def collect_generation(run_dir):
    """Generation artifacts, with @UNSTATED ones excluded BY NAME."""
    out = []
    for p in sorted(glob.glob(os.path.join(run_dir, "**", "infer_*.json"), recursive=True)):
        rec = {"path": p, "file": os.path.basename(p),
               "bytes": os.path.getsize(p) if os.path.exists(p) else 0}
        obj = _read_json(p)
        if obj is None:
            rec["verdict"] = "unreadable -- NOT a zero, and not scoreable"
            out.append(rec)
            continue
        blob = json.dumps(obj)[:200000]
        if "@UNSTATED" in blob:
            rec["verdict"] = ("EXCLUDED: carries @UNSTATED, i.e. frozen-backbone output "
                              "under an adapter's method id. Not a weak result; not a result.")
        elif re.search(r"@step(\d+)", blob):
            steps = sorted({int(m) for m in re.findall(r"@step(\d+)", blob)})
            rec["verdict"] = f"adapter-backed, trained step(s) {steps}"
        else:
            rec["verdict"] = "no checkpoint id -- provenance unverifiable, excluded"
        out.append(rec)
    return out


def _fmt(v):
    if v is None:
        return f'<span class="na">{NOT_MEASURED}</span>'
    if isinstance(v, str) and v == NOT_MEASURED:
        return f'<span class="na">{NOT_MEASURED}</span>'
    if isinstance(v, bool):
        return "yes" if v else "no"
    return html.escape(str(v))


def render_html(arms, gens, baselines, meta):
    rows = []
    for a in arms:
        if a.get("excluded"):
            rows.append(
                f'<tr class="excl"><td>{html.escape(a["id"])}</td>'
                f'<td colspan="7">EXCLUDED: {html.escape(a["excluded"])}</td></tr>')
            continue
        # The denominator belongs BESIDE the value, not in a footnote: m3r's 1.6140 is a mean
        # over 39 products where m1's 0.2370 is a mean over 240, and a reader comparing the two
        # numbers across a row cannot see that unless the row itself says so.
        d = a.get("den")
        if d:
            den = "%s prod / %s prompts / %s papers" % (d["products"], d["prompts"], d["papers"])
            if d.get("dropped"):
                den += ('<br><span class="na">dedupe_plans=True dropped %s of %s rows &mdash; '
                        'NOT comparable to an arm scoring all %s</span>'
                        % (d["dropped"], d["rows_scored"], d["rows_scored"]))
            else:
                den += '<br><span class="na">dedupe_plans=False, all rows scored</span>'
            if d.get("excluded"):
                den += ('<br><span class="na">%s rows EXCLUDED from the panel</span>'
                        % d["excluded"])
        else:
            den = '<span class="na">%s</span>' % html.escape(
                str(a.get("den_absent_because") or NOT_MEASURED))
        traj = a.get("monitor_trajectory")
        if isinstance(traj, list) and traj:
            tj = " &rarr; ".join(
                f'{t["monitor"]:.4f}<sub>s{t["step"]}</sub>'
                + ("<b>*</b>" if t["new_min"] else "")
                + ("<b> STOP</b>" if t["stop"] else "")
                for t in traj)
        else:
            # console.log is block-buffered, so a RUNNING arm's evals are invisible there for
            # minutes after they happen. The snapshots are not: one is written ONLY on a new
            # minimum, so snapshot_best_step_000027 is itself evidence that step 27 improved.
            # Saying "not measured" when that evidence is on disk understates what is known;
            # presenting it as a monitor VALUE would overstate it. So: the steps, named as
            # snapshot-derived, with the value still absent.
            snaps = a.get("snapshots")
            steps = []
            if isinstance(snaps, list):
                steps = sorted({int(m.group(1)) for s in snaps
                                for m in [re.search(r"step_0*(\d+)", s)] if m})
            if steps:
                tj = ('<span class="na">value not measured</span> &mdash; new min at step '
                      + ", ".join(f"<b>{s}</b>" for s in steps)
                      + ' <span class="na">(from snapshots; console.log not yet flushed)</span>')
            else:
                tj = _fmt(NOT_MEASURED)
        rows.append(
            "<tr>"
            f'<td><b>{html.escape(a["id"])}</b></td>'
            f'<td>{_fmt(a.get("task"))}</td>'
            f'<td class="sc">{_fmt(a.get("scale"))}</td>'
            f'<td>{_fmt(a.get("steps"))}</td>'
            f'<td>{_fmt(a.get("loss_first"))} &rarr; {_fmt(a.get("loss_last"))}</td>'
            f'<td class="mon">{tj}</td>'
            f'<td class="sc">{den}</td>'
            f'<td>{_fmt(a.get("best_epoch"))}</td>'
            f'<td>{_fmt(a.get("status"))}</td>'
            "</tr>")

    gen_rows = "".join(
        f'<tr><td>{html.escape(g["file"])}</td><td>{g["bytes"]:,}</td>'
        f'<td>{html.escape(g["verdict"])}</td></tr>' for g in gens) or \
        f'<tr><td colspan="3" class="na">No generation artifacts on disk — ' \
        f'{NOT_MEASURED}, not zero. The trained adapters exist; no arm has generated yet.</td></tr>'

    base_rows = "".join(
        f'<tr><td>{html.escape(b["arm"])}</td><td>{html.escape(b["hit"])}</td>'
        f'<td>{html.escape(b["maxtan"])}</td><td>{html.escape(b["parent"])}</td>'
        f'<td>{html.escape(b["beats"])}</td><td>{html.escape(b.get("note",""))}</td></tr>'
        for b in baselines)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>SARsmith E1 overnight report</title>
<style>
 :root {{ color-scheme: light dark; }}
 body {{ font: 14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
        margin: 0 auto; max-width: 1180px; padding: 28px 20px 64px; }}
 h1 {{ font-size: 23px; margin: 0 0 4px; letter-spacing: -.01em; }}
 h2 {{ font-size: 16px; margin: 32px 0 8px; padding-bottom: 5px;
       border-bottom: 1px solid color-mix(in oklab, currentColor 18%, transparent); }}
 .sub {{ opacity: .62; font-size: 12.5px; margin-bottom: 22px; }}
 table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; margin: 6px 0 4px; }}
 th,td {{ text-align: left; padding: 6px 9px; vertical-align: top;
         border-bottom: 1px solid color-mix(in oklab, currentColor 12%, transparent); }}
 th {{ font-weight: 600; opacity: .72; font-size: 11px; text-transform: uppercase;
      letter-spacing: .04em; }}
 .na {{ opacity: .5; font-style: italic; }}
 .excl td {{ opacity: .6; font-style: italic; }}
 .mon {{ font-variant-numeric: tabular-nums; font-size: 11.5px; }}
 .sc {{ font-size: 11.5px; opacity: .75; }}
 .warn {{ border-left: 3px solid #d08700; padding: 9px 13px; margin: 14px 0;
         background: color-mix(in oklab, #d08700 8%, transparent); font-size: 12.5px; }}
 code {{ font-size: 12px; background: color-mix(in oklab, currentColor 8%, transparent);
        padding: 1px 4px; border-radius: 3px; }}
</style></head><body>
<h1>SARsmith E1 — overnight report</h1>
<div class="sub">Generated {html.escape(meta['generated'])} ·
 commit <code>{html.escape(meta['commit'])}</code> ·
 {len(arms)} run director{'y' if len(arms) == 1 else 'ies'} read</div>

<div class="warn"><b>Monitor losses are not comparable across arms.</b> Each arm's monitor
sums a different set of fields — the scale column says which. Only an arm's own trajectory
carries meaning; a cross-arm ranking of these numbers would be an artefact of how many
fields each one scores.</div>

<h2>Training</h2>
<table><thead><tr><th>Arm</th><th>Task</th><th>Monitor scale</th><th>Steps</th>
<th>Train loss</th><th>Monitor trajectory (* = new min)</th><th>Monitor denominator</th><th>Best epoch</th><th>Status</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table>

<h2>Generation</h2>
<table><thead><tr><th>Artifact</th><th>Bytes</th><th>Provenance verdict</th></tr></thead>
<tbody>{gen_rows}</tbody></table>
<div class="warn">An artifact whose checkpoint id reads <code>@UNSTATED</code> is
frozen-backbone output filed under an adapter's method id — a fresh LoRA has B=0 and is the
identity. Such a file is complete, correctly row-counted and parses normally, so it is
excluded here by provenance rather than by any property of its contents.</div>

<h2>Baselines, against the do-nothing null</h2>
<table><thead><tr><th>Arm</th><th>Hit@50</th><th>MaxTan median</th>
<th>Parent median</th><th>Beats parent</th><th></th></tr></thead>
<tbody>{base_rows}</tbody></table>
<div class="warn"><b>MaxTan cannot rank arms at this scale.</b> An MMP parent is by
construction similar to its product, so ~0.717 is what an arm earns for returning its input
unchanged, and every median above sits in 0.585–0.737 around that null. Exact recovery is
the only metric here with a meaningful floor. Any comparison resting on MaxTan alone is
retroactively weakened, including ones made earlier in this project.</div>
</body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run directories to read")
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default="UNSTATED")
    ap.add_argument("--baselines", default=None,
                    help="JSON list of baseline rows; omitted means the section says "
                         "'not measured' rather than showing an empty table")
    a = ap.parse_args()

    arms, gens = [], []
    for pat in a.runs:
        for d in sorted(glob.glob(pat)):
            if not os.path.isdir(d):
                continue
            arms.append(collect_arm(d))
            gens.extend(collect_generation(d))

    if not arms:
        raise SystemExit("REFUSED: no run directories matched. Writing a report from zero "
                         "inputs would render an empty table that reads as measured zeros.")

    baselines = _read_json(a.baselines) if a.baselines else None
    if baselines is None:
        baselines = [{"arm": NOT_MEASURED, "hit": NOT_MEASURED, "maxtan": NOT_MEASURED,
                      "parent": NOT_MEASURED, "beats": NOT_MEASURED,
                      "note": "no baseline file supplied to this run"}]

    meta = {"generated": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S %Z").strip(),
            "commit": a.commit}
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(render_html(arms, gens, baselines, meta))

    measured = sum(1 for x in arms if x.get("steps") not in (None, NOT_MEASURED))
    print(f"wrote {a.out}")
    print(f"  arms read: {len(arms)}  with training data: {measured}  "
          f"excluded: {sum(1 for x in arms if x.get('excluded'))}")
    print(f"  generation artifacts: {len(gens)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
