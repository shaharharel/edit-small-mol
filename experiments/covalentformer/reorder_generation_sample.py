#!/usr/bin/env python3
"""Put the ZAP70 mol1 subsection ahead of the covalent-programmes one inside section 4.

ZAP70 is the case study the report is built around and the stronger of the two blocks, so it leads.
The covalent-programmes block follows it because its rows carry a weaker claim: those five targets
contribute 0 evidence rows to the corpus, every one of their inputs is a deposited covalent adduct,
and no proposal against them matched a known compound for the target.

The swap is a pure move of two contiguous spans, so it is idempotent -- running it when ZAP70
already leads is a no-op -- and it leaves both blocks byte-identical. `build_programme_subsection.py`
inserts before section 5 for the same reason, so the two scripts can run in either order.
"""
import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, 'covalentformer_report.html')
COV = '<h3>Covalent programmes the model has never seen</h3>'
ZAP = '<h3>ZAP70, mol1, candidates and their reasoning</h3>'
END = '<h2><span class="sn">5</span>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', default=REPORT)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    s = open(a.report).read()
    for tag in (COV, ZAP, END):
        if s.count(tag) != 1:
            raise SystemExit('expected exactly one %r, found %d' % (tag[:40], s.count(tag)))
    i_cov, i_zap, i_end = s.index(COV), s.index(ZAP), s.index(END)
    if i_zap < i_cov:
        print('ZAP70 already precedes the covalent block: nothing to do')
        return 0
    if not i_cov < i_zap < i_end:
        raise SystemExit('unexpected layout: cov=%d zap=%d end=%d' % (i_cov, i_zap, i_end))

    cov_block, zap_block = s[i_cov:i_zap], s[i_zap:i_end]
    new = s[:i_cov] + zap_block + cov_block + s[i_end:]
    assert len(new) == len(s), 'reorder must not change length'
    assert new.index(ZAP) < new.index(COV)
    print('covalent block %d bytes, zap70 block %d bytes -> zap70 first' % (len(cov_block), len(zap_block)))
    if a.dry_run:
        print('(dry run, not written)')
        return 0
    open(a.report, 'w').write(new)
    print('wrote %s' % a.report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
