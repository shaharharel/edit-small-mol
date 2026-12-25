#!/usr/bin/env python
"""Build the chemist validation panel for the 100-paper double extraction.

THE TWO DECISIONS THIS PANEL EXISTS TO MAKE, and why the design is what it is:

  1. "Can we extract the remaining 1,000 papers with the current approach?"
     -> needs a precision estimate on records the extractors actually emit.

  2. "Do we need two extractors, or is one enough?"
     -> CANNOT be answered by overall precision, because the union is dominated by
        whatever both extractors found. It is answered by comparing records the two
        extractors AGREE on against records only ONE of them found. If a
        single-extractor record is about as likely to be valid as an agreed one, the
        second extractor is buying real yield. If single-extractor records are mostly
        junk, the second pass is buying noise and one extractor will do.

So the sample is STRATIFIED into three strata of equal size -- agreed, unique to the
lab0x pass, unique to the lit_second pass -- rather than drawn uniformly from the union.
A uniform sample would spend most of its items on the agreed stratum and leave the
decision that matters underpowered.

WHY ALL CHEMISTS SEE THE SAME ITEMS. Three reviewers on one shared set gives both an
inter-rater number and the maximum power on the stratum contrast, which is the question
on the clock. Splitting the set across reviewers would trade the contrast for coverage
we do not need at n=150.

BLINDING. The stratum is the answer key for decision 2, so it is NOT in the handed-out
folder -- it goes to a key file written next to the package, never inside it. A reviewer
who knew an item was single-extractor would have every reason to grade it differently.
Items are shuffled with a fixed seed so the three strata are interleaved.

Matching across extractors: a record pair is the SAME record if its quotes overlap
(token Jaccard) or its transformation from/to strings agree. Quotes are the anchor
because both extractors are quoting the same paper text; the transformation is the
fallback for the case where two extractors quote different sentences about one edit.

Usage:
  python scripts/extraction/build_lit_chemist_panel.py \
      --subs ~/Downloads/covalentformer_labelling_task/lit_intent_100 \
      --out  ~/Downloads/covalentformer_labelling_task/lit_chemist_panel \
      --n-per-stratum 50 --reviewers 3
"""
import argparse
import collections
import glob
import html
import json
import os
import random
import re
import sys
from pathlib import Path

EXTRACTOR_2 = 'lit_second'


def norm_tokens(s):
    return set(re.findall(r'[a-z0-9]+', (s or '').lower()))


def jac(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def tstr(rec):
    t = rec.get('transformation') or {}
    return f"{(t.get('from') or '').strip().lower()}>>{(t.get('to') or '').strip().lower()}"


def match_records(ra, rb):
    """Greedy best-match between two extractors' record lists for one paper."""
    qa = [norm_tokens(r.get('quote')) for r in ra]
    qb = [norm_tokens(r.get('quote')) for r in rb]
    ta, tb = [tstr(r) for r in ra], [tstr(r) for r in rb]
    pairs = []
    for i in range(len(ra)):
        for j in range(len(rb)):
            s = jac(qa[i], qb[j])
            # a transformation agreement is strong evidence even on a different sentence
            if ta[i] and ta[i] == tb[j] and ta[i] != '>>':
                s = max(s, 0.75)
            if s >= 0.40:
                pairs.append((s, i, j))
    pairs.sort(reverse=True)
    used_a, used_b, matched = set(), set(), []
    for s, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((i, j, s))
    return matched, used_a, used_b


def load(subs):
    """-> {doc: {extractor_tag: (labeller_id, [records])}}"""
    out = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(subs, 'submissions', '*.json'))):
        b = os.path.basename(f)[:-5]
        lab, doc = b.split('__', 1)
        d = json.loads(Path(f).read_text())
        recs = d.get('records') or d.get('intents') or []
        tag = 'e2' if lab == EXTRACTOR_2 else 'e1'
        # the 3 papers done twice inside extractor 1 are a within-pass control, not a
        # cross-extractor pair; keep only the first so they do not masquerade as one.
        if tag in out[doc]:
            continue
        out[doc][tag] = (lab, recs, d.get('paper') or {})
    return out


ITEM_FIELDS = ('quote', 'purpose', 'transformation', 'intent_type', 'scope',
               'pocket_related', 'residues_verbatim', 'compounds_named',
               'is_design_intent', 'reason_stated', 'matchable', 'evidence_location',
               'confidence', 'from_figure')

QUESTIONS = [
    ('quote_real', 'Is the quote real text from this paper, and does it state this edit?',
     [('yes', 'yes -- the quote is in the paper and it describes this change'),
      ('other_edit', 'the quote is real but it is about a DIFFERENT change'),
      ('not_found', 'I cannot find this quote in the paper'),
      ('garbled', 'the quote is too garbled to judge')]),
    ('purpose_genuine', 'Is the stated purpose a rationale the AUTHORS give, '
     'or the extractor\'s own inference?',
     [('authors', 'the authors say this'),
      ('overreach', 'the authors imply something weaker; this overstates it'),
      ('invented', 'the authors say nothing like this'),
      ('na', 'no purpose claimed')]),
    ('transformation_correct', 'Is the from -> to transformation read correctly?',
     [('correct', 'correct'),
      ('reversed', 'the direction is backwards'),
      ('wrong_chem', 'the chemistry is wrong or mis-assigned'),
      ('too_vague', 'too vague to be usable')]),
    ('keep', 'Would you keep this record to train a model on medicinal-chemistry '
     'design intent?',
     [('keep', 'keep'), ('drop', 'drop')]),
]

CSS = """
body{font:15px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1b1f23}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #dfe3e8;padding:12px 20px;z-index:9}
header b{font-size:17px}
#prog{float:right;font-variant-numeric:tabular-nums;color:#555}
main{max-width:900px;margin:0 auto;padding:18px}
.card{background:#fff;border:1px solid #dfe3e8;border-radius:8px;padding:16px 18px;margin:0 0 16px}
.meta{font-size:12px;color:#6a737d;margin-bottom:8px}
blockquote{margin:0 0 12px;padding:10px 14px;background:#f0f4f8;border-left:3px solid #9bb;
 white-space:pre-wrap;font-size:14px}
dl{display:grid;grid-template-columns:150px 1fr;gap:4px 12px;margin:0 0 14px;font-size:14px}
dt{color:#6a737d}
dd{margin:0}
.q{margin:12px 0 0;padding-top:10px;border-top:1px solid #eef1f4}
.q p{margin:0 0 6px;font-weight:600;font-size:14px}
label{display:block;padding:3px 0;font-size:14px;cursor:pointer}
textarea{width:100%;box-sizing:border-box;font:13px/1.4 inherit;padding:6px;
 border:1px solid #dfe3e8;border-radius:5px}
button{font:15px inherit;padding:9px 18px;border-radius:6px;border:1px solid #0b6;
 background:#0b6;color:#fff;cursor:pointer}
button.sec{background:#fff;color:#0b6}
.done{outline:2px solid #0b6}
"""

JS = """
const KEY='litpanel_'+REVIEWER;
let ans=JSON.parse(localStorage.getItem(KEY)||'{}');
function save(){localStorage.setItem(KEY,JSON.stringify(ans));draw()}
function draw(){
 let n=0;
 ITEMS.forEach(it=>{const a=ans[it.item_id]||{};
  const ok=QKEYS.every(k=>a[k]);if(ok)n++;
  const c=document.getElementById('c_'+it.item_id);if(c)c.classList.toggle('done',ok);});
 document.getElementById('prog').textContent=n+' / '+ITEMS.length+' done';
}
function set(id,q,v){ans[id]=ans[id]||{};ans[id][q]=v;save()}
function note(id,v){ans[id]=ans[id]||{};ans[id].note=v;save()}
function dl(){
 const out={reviewer:REVIEWER,panel:PANEL_ID,answers:ans};
 const b=new Blob([JSON.stringify(out,null,1)],{type:'application/json'});
 const a=document.createElement('a');a.href=URL.createObjectURL(b);
 a.download=REVIEWER+'__lit_panel.json';a.click();
}
window.addEventListener('DOMContentLoaded',()=>{
 ITEMS.forEach(it=>{const a=ans[it.item_id]||{};
  QKEYS.forEach(k=>{if(a[k]){const el=document.querySelector(
    `input[name="${it.item_id}_${k}"][value="${a[k]}"]`);if(el)el.checked=true}});
  if(a.note){const t=document.getElementById('n_'+it.item_id);if(t)t.value=a.note}});
 draw();
});
"""


def render(out_dir, reviewer, items, panel_id):
    rows = []
    for n, it in enumerate(items, 1):
        t = it['record'].get('transformation') or {}
        dl_rows = [
            ('paper', html.escape(f"{it['doc']} — {it['paper_title'][:110]}")),
            ('PDF', f'<a href="pdfs/{html.escape(it["pdf"])}" target="_blank">open</a>'
                    if it['pdf'] else '<i>not in package</i>'),
            ('stated purpose', html.escape(it['record'].get('purpose') or '—')),
            ('from &rarr; to', html.escape(f"{t.get('from') or '—'}  →  {t.get('to') or '—'}")),
            ('position', html.escape(t.get('position') or '—')),
            ('SMARTS', html.escape(f"{t.get('smarts_from') or '—'} >> {t.get('smarts_to') or '—'}")),
            ('compounds named', html.escape(', '.join(it['record'].get('compounds_named') or []) or '—')),
            ('residues quoted', html.escape(', '.join(it['record'].get('residues_verbatim') or []) or '—')),
            ('extractor flags', html.escape(
                f"intent={it['record'].get('is_design_intent')} "
                f"reason_stated={it['record'].get('reason_stated')} "
                f"matchable={it['record'].get('matchable')} "
                f"type={it['record'].get('intent_type')} "
                f"scope={it['record'].get('scope')} "
                f"pocket={it['record'].get('pocket_related')} "
                f"conf={it['record'].get('confidence')}")),
        ]
        qs = []
        for qk, qt, opts in QUESTIONS:
            o = ''.join(
                f'<label><input type="radio" name="{it["item_id"]}_{qk}" value="{v}" '
                f'onchange="set(\'{it["item_id"]}\',\'{qk}\',\'{v}\')"> {html.escape(lbl)}</label>'
                for v, lbl in opts)
            qs.append(f'<div class="q"><p>{n}.{qk} &mdash; {html.escape(qt)}</p>{o}</div>')
        rows.append(
            f'<div class="card" id="c_{it["item_id"]}">'
            f'<div class="meta">item {n} of {len(items)} &middot; {it["item_id"]}</div>'
            f'<blockquote>{html.escape(it["record"].get("quote") or "")}</blockquote>'
            f'<dl>' + ''.join(f'<dt>{k}</dt><dd>{v}</dd>' for k, v in dl_rows) + '</dl>'
            + ''.join(qs)
            + f'<div class="q"><p>{n}.note &mdash; anything we should know (optional)</p>'
              f'<textarea id="n_{it["item_id"]}" rows="2" '
              f'oninput="note(\'{it["item_id"]}\',this.value)"></textarea></div>'
            '</div>')

    slim = [{'item_id': i['item_id']} for i in items]
    doc = (
        '<!doctype html><html><head><meta charset="utf-8">'
        f'<title>Literature extraction review &mdash; {html.escape(reviewer)}</title>'
        f'<style>{CSS}</style></head><body>'
        f'<header><b>Literature extraction review</b> &mdash; {html.escape(reviewer)}'
        f'<span id="prog">0 / {len(items)} done</span></header><main>'
        '<div class="card"><p><b>What this is.</b> Each item is one record an automated '
        'extractor pulled from a medicinal-chemistry paper: a quote, the design intent it '
        'claims the quote states, and the chemical change it claims the authors made. We are '
        'deciding whether this extraction is good enough to run on 1,000 more papers.</p>'
        '<p><b>What we need from you.</b> Judge each record against the paper. The PDF link '
        'opens it. Your answers save in this browser as you go &mdash; you can close the tab '
        'and come back. When the counter reads done, press <b>Download</b> and send us the '
        'file.</p><p><b>The one thing to be strict about:</b> if the authors did not actually '
        'give the reason the record claims, mark it <i>overreach</i> or <i>invented</i> even '
        'when the chemistry is right. A plausible-sounding rationale the paper never states is '
        'the failure we are hunting.</p>'
        '<p>Items are in a fixed random order and carry no grouping. '
        f'Panel <code>{html.escape(panel_id)}</code>.</p></div>'
        + ''.join(rows)
        + '<div class="card"><button onclick="dl()">Download my answers</button> '
          '<button class="sec" onclick="location.reload()">Reload</button></div>'
          '</main><script>'
        f'const REVIEWER={json.dumps(reviewer)};const PANEL_ID={json.dumps(panel_id)};'
        f'const ITEMS={json.dumps(slim)};'
        f'const QKEYS={json.dumps([q[0] for q in QUESTIONS])};'
        f'{JS}</script></body></html>')
    (out_dir / f'review__{reviewer}.html').write_text(doc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-per-stratum', type=int, default=50)
    ap.add_argument('--reviewers', type=int, default=3)
    ap.add_argument('--seed', type=int, default=11)
    a = ap.parse_args()

    subs = Path(os.path.expanduser(a.subs))
    out = Path(os.path.expanduser(a.out))
    if out.exists():
        sys.exit(f'{out} exists -- refusing to overwrite a handed-out package')

    papers = load(str(subs))
    pool = {'agreed': [], 'only_e1': [], 'only_e2': []}
    stats = collections.Counter()
    for doc, d in sorted(papers.items()):
        if 'e1' not in d or 'e2' not in d:
            stats['papers_single_pass'] += 1
            continue
        stats['papers_paired'] += 1
        (_, r1, p1), (_, r2, _) = d['e1'], d['e2']
        title = (p1 or {}).get('title') or ''
        matched, ua, ub = match_records(r1, r2)
        stats['records_e1'] += len(r1)
        stats['records_e2'] += len(r2)
        stats['matched'] += len(matched)
        for i, j, s in matched:
            pool['agreed'].append((doc, title, 'agreed', r1[i], s))
        for i, r in enumerate(r1):
            if i not in ua:
                pool['only_e1'].append((doc, title, 'only_e1', r, 0.0))
        for j, r in enumerate(r2):
            if j not in ub:
                pool['only_e2'].append((doc, title, 'only_e2', r, 0.0))

    rnd = random.Random(a.seed)
    # spread across papers: shuffle, then take at most 2 per paper before allowing more
    items = []
    for st, lst in pool.items():
        rnd.shuffle(lst)
        per_doc = collections.Counter()
        picked, overflow = [], []
        for rec in lst:
            if per_doc[rec[0]] < 2:
                picked.append(rec)
                per_doc[rec[0]] += 1
            else:
                overflow.append(rec)
        picked = (picked + overflow)[:a.n_per_stratum]
        items.extend(picked)
        stats[f'pool_{st}'] = len(lst)
        stats[f'sampled_{st}'] = len(picked)

    pdfs = {}
    pdf_dir = subs / 'pdfs'
    for f in pdf_dir.glob('*') if pdf_dir.exists() else []:
        m = re.search(r'doc_(\d+)', f.name)
        if m:
            pdfs[f'doc_{m.group(1)}'] = f.name
    if not pdfs:  # packets name the pdf
        for f in (subs / 'packets').glob('*.json'):
            try:
                d = json.loads(f.read_text())
            except Exception:
                continue
            p = (d.get('paper') or {}).get('pdf') or d.get('pdf')
            if p:
                pdfs[f.stem] = os.path.basename(p)

    built = []
    for n, (doc, title, st, rec, score) in enumerate(items):
        built.append({
            'item_id': f'it{n:04d}',
            'doc': doc, 'paper_title': title, 'pdf': pdfs.get(doc, ''),
            'record': {k: rec.get(k) for k in ITEM_FIELDS},
            '_stratum': st, '_match_score': round(score, 3),
            '_record_id': rec.get('record_id'),
        })
    rnd.shuffle(built)
    for n, b in enumerate(built):
        b['item_id'] = f'it{n:04d}'

    panel_id = f'lit100_n{len(built)}_seed{a.seed}'
    out.mkdir(parents=True)
    (out / 'returned').mkdir()
    blind = [{k: v for k, v in b.items() if not k.startswith('_')} for b in built]
    (out / 'ITEMS.json').write_text(json.dumps(blind, indent=1))
    reviewers = [f'chem{i+1:02d}' for i in range(a.reviewers)]
    for rv in reviewers:
        render(out, rv, built, panel_id)

    # the stratum IS the answer key for decision 2 -- it lives OUTSIDE the package
    key = out.parent / f'{out.name}__KEY.json'
    key.write_text(json.dumps({
        'panel': panel_id, 'reviewers': reviewers,
        'strata': {b['item_id']: b['_stratum'] for b in built},
        'match_score': {b['item_id']: b['_match_score'] for b in built},
        'record_id': {b['item_id']: b['_record_id'] for b in built},
        'doc': {b['item_id']: b['doc'] for b in built},
        'counts': dict(stats),
    }, indent=1))

    # copy the PDFs the sampled items need, so quotes can actually be checked
    need = {b['pdf'] for b in built if b['pdf']}
    if pdf_dir.exists() and need:
        (out / 'pdfs').mkdir(exist_ok=True)
        for name in need:
            s = pdf_dir / name
            if s.exists():
                os.link(s, out / 'pdfs' / name)

    # ---- QA: verified, not asserted ----
    probs = []
    for f in out.rglob('*'):
        if f.is_file() and ('KEY' in f.name.upper()):
            probs.append(f'answer key inside the package: {f}')
    for f in list(out.glob('*.html')) + [out / 'ITEMS.json']:
        t = f.read_text()
        for bad in ('_stratum', 'only_e1', 'only_e2', 'agreed', 'lit_second', '/Users/'):
            if bad in t:
                probs.append(f'{f.name} leaks "{bad}"')
    seen = collections.Counter(b['item_id'] for b in built)
    if seen and max(seen.values()) > 1:
        probs.append('duplicate item_id')
    got = collections.Counter(b['_stratum'] for b in built)

    print(f'package: {out}')
    print(f'  {len(built)} items, {a.reviewers} reviewers (all see the same items)')
    print(f'  strata sampled: {dict(got)}')
    print(f'  pools available: ' + ', '.join(
        f'{k}={stats["pool_" + k]}' for k in ('agreed', 'only_e1', 'only_e2')))
    print(f'  papers paired {stats["papers_paired"]}, single-pass {stats["papers_single_pass"]}; '
          f'records e1={stats["records_e1"]} e2={stats["records_e2"]} matched={stats["matched"]}')
    print(f'  key (NOT in package): {key}')
    print(f'  pdfs linked: {len(need)}')
    if probs:
        print('\nQA PROBLEMS:')
        for p in probs[:12]:
            print(f'  {p}')
        sys.exit(1)
    print('\nQA: no key inside, no stratum/extractor leak in any handed-out file, '
          'unique item ids. SHIPPABLE.')


if __name__ == '__main__':
    main()
