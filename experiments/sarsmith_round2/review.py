import json, sys, html, hashlib, itertools
import pandas as pd
from pathlib import Path
from sarsmith_model.round2 import *
from sarsmith_model.backbone import load_tokenizer


def main(o):
    root = o / "review"
    root.mkdir(exist_ok=True)
    tok = load_tokenizer(
        str(
            Path.home()
            / ".cache/huggingface/hub/models--OpenDFM--ChemDFM-v2.0-14B/snapshots/b3b1d2143bb3e307e6b6dae794f6e9b0a83a45ef"
        )
    )
    t = pd.read_parquet(o / "dataset/train.parquet")
    rows = t[t.eligible].to_dict("records")
    results = []
    for name in ["A1", "A2", "A4"]:
        seen = set()
        for e in range(5):
            sample = epoch(rows, Arm(name), e)
            hh, ss, yy = [[r for r, m in sample if k in m] for k in "HSY"]
            for k, u in zip("HS", [hh, ss]):
                assert len(u) == len({norm(r[k]) for r in u})
            seen.update((r["query"], r["canonY"]) for r in yy)
            results.append(
                dict(
                    name=name,
                    epoch=e + 1,
                    records=len(sample),
                    H=len(hh),
                    S=len(ss),
                    Y=len(yy),
                    XYcovered=len(seen),
                    steps=(len(sample) + 15) // 16,
                    tail=len(sample) % 16,
                    order=hashlib.sha256(
                        json.dumps([(r["pair_uid"], m) for r, m in sample]).encode()
                    ).hexdigest(),
                )
            )
            print(results[-1], flush=True)
    pd.DataFrame(results).to_csv(root / "sampling.csv", index=False)
    gallery = [
        "<meta charset=utf-8><style>body{font:16px system-ui;margin:4%}pre{white-space:pre-wrap}span{border-bottom:2px solid #ddd}</style><h1>Extended v1 · train only</h1><p>Prompt and inactive content grey. H blue, S green, Y red, markers gold and EOS purple. Unit weight per active field and combined formatting. Hover for IDs.</p>"
    ]
    for r in t[t.eligible].drop_duplicates("pattern").to_dict("records"):
        for name in ["A4", "A5"]:
            gallery.append(
                "<h2>" + r["pattern"] + " " + name + " · " + r["pair_uid"] + "</h2>"
            )
            for item in encode(tok, r, Arm(name), "".join(k for k in "HSY" if r[k])):
                gallery.append("<pre>")
                for i, m in zip(item["ids"], item["labels"]):
                    color = {
                        "-": "grey",
                        "H": "blue",
                        "S": "green",
                        "Y": "red",
                        "F": "#a66c00",
                        "E": "purple",
                    }[m]
                    gallery.append(
                        f'<span title="{i} {m}" style="color:{color}">'
                        + html.escape(tok.decode([i]))
                        + "</span>"
                    )
                gallery.append("</pre>")
    (root / "gallery.html").write_text("".join(gallery))
    for split in ("train", "validation", "test"):
        t = pd.read_parquet(o / "dataset" / (split + ".parquet"))
        core = t[t.core][["prompt_group_M2", "query"]].drop_duplicates()
        assert core["query"].is_unique and core.prompt_group_M2.is_unique
        core["any_eligible"] = core["query"].isin(t[t.eligible]["query"])
        core.to_csv(root / (split + "_crosswalk.csv"), index=False)
        print(
            split,
            len(core),
            core.any_eligible.sum(),
            t[t.eligible & (t.G != "")]["query"].nunique(),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
