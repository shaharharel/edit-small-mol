"""Generate an auditable calibration-only fork. Keep K, seeds and the full pilot panel."""
from pathlib import Path
import sys
def build(dst):
    r=Path(__file__).parent
    s=(r/'validation20.py').read_text()
    for before,after in [('Y=768, HSY=1024','Y=1536, HSY=1792'),('old = base / "validation20"','old = base / "validation20v2"'),('out = base / "validation20v2"','out = base / "long-v3"'),('"Y": 192, "HSY": 384','"Y": 768, "HSY": 1024')]:
        assert s.count(before)==1
        s=s.replace(before,after)
    dst.mkdir(exist_ok=True)
    (dst/'validation20.py').write_text(s)
    s=(r/'a100_gate.py').read_text().replace('"validation20v2"','"long-v3"')
    (dst/'a100_gate.py').write_text(s)
if __name__=='__main__':build(Path(sys.argv[1]))

def peptide(dst):
    """Recheck the two hierarchical pilots, retaining every completed call."""
    build(dst)
    p=dst/'validation20.py'
    s=p.read_text().replace('out = base / "long-v3"','out = base / "peptide-v4"').replace('Y=1536, HSY=1792','Y=2304, HSY=1792').replace('old = base / "validation20v2"','old = base / ("long-v3" if name=="A3" else "validation20v2")').replace('"Y": 768, "HSY": 1024','"Y": 1536 if name=="A3" else 768, "HSY": 1792 if name=="A3" else 1024')
    p.write_text(s)
    q=dst/'a100_gate.py'
    q.write_text(q.read_text().replace('"long-v3"','"peptide-v4"'))
