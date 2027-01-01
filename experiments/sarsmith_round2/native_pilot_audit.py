"""Read-only validation archive diagnostics. Repetition is a proxy, never a replacement rule."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from rdkit import RDLogger
from sarsmith_eval.baselines.lm.parsing import parse_benchmark_product


def aggregate(base):
    groups=defaultdict(Counter)
    for folder in ("factor","qwen","qwen-long-v2","long-a-v2"):
        for f in sorted((base/folder).glob("*.json")):
            d=json.loads(f.read_bytes())
            if folder=="factor":
                native,bos,helper=map(int,f.stem[-3:])
                assert d["ids"][0]==1 and (d["ids"][1]==1)==bool(bos)
                group=f"native{native}.helper{helper}.doubleBOS{bos}"
                rows=d["rows"]
            else:
                group=folder
                rows=d.get("native",d)["attempts"]
            for row in rows:
                assert not row.get("error") and not row.get("backend_error")
                text=row.get("raw_text") or row.get("text") or ""
                parsed=parse_benchmark_product(text,allow_tier3=True)
                cap=row["hit_token_limit"]
                tail=text[-512:]
                repeats=max(Counter(tail[i:i+48] for i in range(len(tail)-47)).values(),default=0)
                groups[group].update(n=1,valid=int(bool(parsed.smiles)),capped=int(cap),
                                     capped_after_product_marker=int(cap and "PRODUCT:" in text),
                                     capped_repeated_48chars_4plus=int(cap and repeats>=4),
                                     capped_nonempty_thinking=int(cap and parsed.had_think_block and
                                         bool(text.partition("<think>")[2].partition("</think>")[0].strip())))
    return dict(sorted(groups.items()))


if __name__=="__main__":
    RDLogger.DisableLog("rdApp.*")
    parser=argparse.ArgumentParser()
    parser.add_argument("base",type=Path)
    print(json.dumps(aggregate(parser.parse_args().base),indent=2))
