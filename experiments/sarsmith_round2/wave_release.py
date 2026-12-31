"""Assemble a training-only snapshot from tracked source after the matched checks."""

import json, subprocess, hashlib, shutil, sys
from pathlib import Path
from sarsmith_model.round2_training import digest

R = Path("experiments/sarsmith_round2")
O = Path.home() / "Documents/SARsmith/round2"
W = O / "wave1"
IDS = "A1 A2 A3 A4 A5 A6 B1 B2 B3 B4".split()


def make():
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dst = W / rev[:10]
    dst.mkdir()
    files = [
        R / f
        for f in (
            "train.py",
            "runtime.py",
            "runtime.json",
            "matrix.json",
            "production.sbatch",
            "wave1_gcp.sh",
            "infer.py",
        )
    ]
    files += [
        Path("src/sarsmith_model") / (n + ".py")
        for n in "__init__ backbone trainer early_stopping collate masking sampling tasks round2 round2_training compatibility round2_decode".split()
    ]
    implementation = {}
    for f in files:
        assert (
            subprocess.check_output(["git", "show", rev + ":" + str(f)])
            == f.read_bytes()
        )
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst / f)
        implementation[str(f)] = digest(f)
    config = json.loads((R / "runtime.json").read_text())
    doc = dict(
        approved=True,
        revision=rev,
        prompt="wave1-v4",
        matrix=implementation[str(R / "matrix.json")],
        population=digest(O / "dataset/SHA256SUMS"),
        implementation=implementation,
        generators={k: {} for k in IDS},
        weights=config["weights"],
        encoders={
            k: json.loads((O / k / "ready.json").read_text())
            for k in ("graph", "descriptor")
        },
        reviewed_devices=[
            "NVIDIA A100-SXM4-40GB",
            "NVIDIA A100-SXM4-80GB",
            "NVIDIA A100 80GB PCIe",
            "NVIDIA A100-PCIE-40GB",
            "NVIDIA RTX 6000 Ada Generation",
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "NVIDIA L40S",
        ],
        critic_pass=False,
        test_authorized=False,
    )
    (dst / "release_candidate.json").write_text(
        json.dumps(doc, sort_keys=True, indent=2)
    )
    print(dst)


if __name__ == "__main__":
    make()
