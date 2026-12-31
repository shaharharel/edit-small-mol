from sarsmith_model.round2_training import Cache
from sarsmith_model.round2 import alignment
from pathlib import Path
import torch, pandas as pd, sys, numpy as np, json

o = Path(sys.argv[1])
torch.set_num_threads(2)
result = []
for enc in ["descriptor", "graph"]:
    cache = Cache(o, enc)
    for split in ["train", "validation"]:
        d = pd.read_parquet(o / "dataset" / (split + ".parquet"))
        d = d[d.eligible]
        baseline = 0.0
        near = 0
        n = 0
        first = None
        for i in range(0, len(d), 512):
            examples = d.iloc[i : i + 512].to_dict("records")
            values = [cache(r) for r in examples]
            z = torch.stack([v for v in values if v is not None])
            if first is None:
                first = examples[0]
                raw = (
                    cache.a[cache.lookup[first["canonY"]]]
                    - cache.a[cache.lookup[first["canonX"]]]
                )
                assert np.allclose((z[0].numpy() * cache.sd + cache.mu), raw, atol=1e-5)
            baseline += len(z) * float(alignment(torch.zeros_like(z), z, enc))
            near += int(
                (
                    torch.linalg.norm(
                        z * torch.tensor(cache.sd) + torch.tensor(cache.mu), dim=1
                    )
                    < 1e-6
                ).sum()
            )
            n += len(z)
        result.append(
            dict(
                encoder=enc,
                split=split,
                dimension=cache.dim,
                finite=n,
                missing=len(d) - n,
                constant_predictor=baseline / n,
                near_zero=near,
            )
        )
        print(result[-1], flush=True)
(o / "alignment.json").write_text(json.dumps(result))
