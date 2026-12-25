"""Mechanical QA for a v7 extraction round.

Six checks, each one a defect class we actually hit in an earlier round:
 1. QUOTE VERBATIM     -- the quote must be a character-for-character substring of paper_text.
                          Paraphrased "quotes" were the first thing v5 got wrong.
 2. SERIES CONSISTENCY  -- pairs sharing one series reasoning must carry byte-identical rationale
                          AND covers. Per-pair rewording hides that it is one statement.
 3. COVERS LABELS       -- every label in covers must appear in the paper. Range-extension
                          ("7a-7f" -> 7d invented) was a real defect.
 4. RESIDUE GROUNDING   -- residues must be numbered identifiers, and must not be ligand residues.
 5. PURPOSE LANGUAGE    -- a rationale with no purpose clause is a restatement of the structures.
 6. FIELD CONSISTENCY   -- covers only with applies_to=series; quote iff rationale; ids match the task.
"""
import json, re, sys, glob, os, collections

# A keyword SCREEN, not a verdict. The narrow version of this list produced ~10 false positives out
# of 12 flags on a 266-rationale round: it missed "with the aim of", "could reach", "as evidence
# that", "directed at", "suggested that". A regex cannot decide whether a sentence states a
# purpose -- the judge does. Keep this only to catch the blatant restatement, and READ every flag.
PURPOSE = re.compile(r'\b(to |in order to|aim(ed|ing)?|the aim|designed|intended|sought|attribut|'
                     r'hypothes|rational|improve|increase|reduce|block|avoid|enhance|exploit|fill|'
                     r'pick up|gain|explore|establish|probe|assess|evaluate|determine|optimi|mimic|'
                     r'restrict|rigidif|lower|raise|minimi|maximi|prevent|retain|maintain|confer|'
                     r'selectivit|potenc|solubilit|clearance|permeabilit|stabilit|expected|'
                     r'anticipat|reasoned|posited|strateg|because|since|so that|thereby|tolerat|'
                     r'could (reach|make|form|pick|access|occupy)|as evidence|directed at|'
                     r'suggested that|predicted|rule for this series|what shifts)', re.I)
# Asking "does the quote contain the word ligand" flags a quote that merely says "ligand
# interactions" while recording a perfectly good protein residue -- 1 flag, 0 real defects. The
# sharp question is whether the span offered as evidence mentions the residue it is evidence FOR.
def quote_supports_residue(q, residues):
    for x in residues:
        bare = re.sub(r'^[A-Za-z]+[- ]?', '', str(x))
        if str(x) in q or (bare and re.search(r'(?<!\d)%s(?!\d)' % re.escape(bare), q)):
            return True
    return not residues
# Residues are accepted in whatever form the paper prints them, because the instructions tell
# extractors to copy the authors' numbering exactly. Real forms seen: Asp478, Tyr-139,
# Ser5.42 (Ballesteros-Weinstein, GPCRs), 105Ala (number first). The only real defect is a
# token with NO number at all -- that is the 'invented an identifier' case.
RESID = re.compile(r'^(?=.*\d)[A-Za-z0-9][A-Za-z0-9.\-]{1,15}$')

def run(task_dir, verdict_dir):
    f = collections.Counter(); n = collections.Counter(); ex = collections.defaultdict(list)
    for vp in sorted(glob.glob(os.path.join(verdict_dir, 'v7_*.jsonl'))):
        doc = os.path.basename(vp)[3:-6]
        tp = os.path.join(task_dir, 'paper_%s.json' % doc)
        if not os.path.exists(tp): ex['no task file'].append(doc); continue
        task = json.load(open(tp))
        text = task.get('paper_text') or ''
        if isinstance(text, dict): text = ' '.join(str(v) for v in text.values())
        task_ids = {str(p['pair_id']) for p in task['pairs']}
        pairlab = {str(p['pair_id']): {str(p[k]) for k in ('label_before', 'label_after') if p.get(k)}
                   for p in task['pairs']}
        absent = {}
        for p in task['pairs']:
            labs = [str(p[k]) for k in ('label_before', 'label_after') if p.get(k)]
            absent[str(p['pair_id'])] = bool(p.get('label_absent')) or (bool(labs) and not all(
                re.search(r'(?<![\w-])%s(?![\w-])' % re.escape(l), text) for l in labs))
        rows = [json.loads(l) for l in open(vp) if l.strip()]
        n['papers'] += 1; n['pairs'] += len(rows)

        # 6. field consistency + id match
        got = {str(r.get('pair_id')) for r in rows}
        if got != task_ids:
            f['id mismatch'] += 1; ex['id mismatch'].append('%s: %d task vs %d answered'
                                                            % (doc, len(task_ids), len(got)))
        for r in rows:
            rat = (r.get('rationale') or '').strip(); q = (r.get('quote') or '').strip()
            if bool(rat) != bool(q):
                f['rationale/quote mismatch'] += 1
                ex['rationale/quote mismatch'].append('%s %s' % (doc, r.get('pair_id')))
            if r.get('covers') and r.get('applies_to') != 'series':
                f['covers without series'] += 1
                ex['covers without series'].append('%s %s' % (doc, r.get('pair_id')))
            # 7. a series statement that covers this pair should name this pair's compounds.
            # When it does not, the extractor has usually reached for a neighbour's reasoning.
            mine = pairlab.get(str(r.get('pair_id')), set())
            if r.get('applies_to') == 'series' and r.get('covers') and mine:
                if not (mine & {str(c) for c in r['covers']}):
                    f['series omits own pair'] += 1
                    ex['series omits own pair'].append('%s: labels %s vs covers %s'
                        % (r.get('pair_id'), sorted(mine), sorted(map(str, r['covers']))[:5]))
            # 8. a pair whose label is nowhere in the text cannot be answered from that text.
            if absent.get(str(r.get('pair_id'))) and (r.get('rationale') or '').strip():
                f['answered despite absent label'] += 1
                ex['answered despite absent label'].append(str(r.get('pair_id')))
            if not rat: n['empty'] += 1; continue
            n['answered'] += 1
            if r.get('applies_to') == 'series': n['series'] += 1

            # 1. quote verbatim
            n['quoted'] += 1
            if q not in text:
                f['quote not verbatim'] += 1
                ex['quote not verbatim'].append('%s %s: %r' % (doc, r.get('pair_id'), q[:70]))

            # 3. covers labels present
            for lab in (r.get('covers') or []):
                n['labels'] += 1
                if not re.search(r'(?<![\w-])%s(?![\w-])' % re.escape(str(lab)), text):
                    f['covers label absent'] += 1
                    ex['covers label absent'].append('%s: %s' % (doc, lab))

            # 5. purpose language
            if not PURPOSE.search(rat):
                f['no purpose clause'] += 1
                ex['no purpose clause'].append('%s %s: %s' % (doc, r.get('pair_id'), rat[:80]))

            # 4. residues
            bs = r.get('binding_site') or {}
            if bs:
                n['binding_site'] += 1
                for res in (bs.get('residues') or []):
                    if not RESID.match(str(res).strip()):
                        f['malformed residue'] += 1
                        ex['malformed residue'].append('%s: %r' % (doc, res))
                bq = (bs.get('quote') or '')
                if bq and bq not in text:
                    f['binding_site quote not verbatim'] += 1
                    ex['binding_site quote not verbatim'].append('%s: %r' % (doc, bq[:60]))
                resl = [str(x) for x in (bs.get('residues') or [])]
                if resl and not quote_supports_residue(bq, resl):
                    f['quote does not support residue'] += 1
                    ex['quote does not support residue'].append(
                        '%s: %s | %r' % (r.get('pair_id'), resl, bq[:90]))

        # 2. series consistency: group by covers-set, require one rationale per group
        grp = collections.defaultdict(set)
        for r in rows:
            if r.get('applies_to') == 'series' and r.get('covers'):
                grp[tuple(sorted(map(str, r['covers'])))].add((r.get('rationale') or '').strip())
        for cov, rs in grp.items():
            n['series groups'] += 1
            if len(rs) > 1:
                f['series reworded'] += 1
                ex['series reworded'].append('%s: %s -> %d phrasings' % (doc, cov[:3], len(rs)))
    return f, n, ex

if __name__ == '__main__':
    f, n, ex = run(sys.argv[1], sys.argv[2])
    print('%d papers, %d pairs | %d answered, %d empty (%.1f%%), %d series, %d binding_site'
          % (n['papers'], n['pairs'], n['answered'], n['empty'],
             100*n['empty']/max(1, n['pairs']), n['series'], n['binding_site']))
    print('%d series groups, %d covers labels\n' % (n['series groups'], n['labels']))
    denom = {'quote not verbatim': n['quoted'], 'covers label absent': n['labels'],
             'no purpose clause': n['answered'], 'series reworded': n['series groups'],
             'series omits own pair': n['series']}
    order = ['quote not verbatim', 'series reworded', 'covers label absent',
             'series omits own pair', 'answered despite absent label', 'no purpose clause',
             'malformed residue', 'quote does not support residue', 'binding_site quote not verbatim',
             'rationale/quote mismatch', 'covers without series', 'id mismatch', 'no task file']
    for k in order:
        c = f.get(k, 0) or len(ex.get(k, [])) if k == 'no task file' else f.get(k, 0)
        d = denom.get(k)
        tag = 'OK  ' if c == 0 else 'FAIL'
        print('%s %-32s %4d%s' % (tag, k, c, '  (%.1f%% of %d)' % (100*c/d, d) if d and c else ''))
        for e in ex.get(k, [])[:4]: print('       %s' % e)
