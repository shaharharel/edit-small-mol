"""Immutable local reviewer snapshots. Never collect optimizer/model tensors."""

import sys, hashlib, json, zipfile, subprocess, datetime as dt
from pathlib import Path
from sarsmith_model.round2 import IDS
from acceptance import inspect
from report import report


def git(*args):
    return subprocess.check_output(["git", *args])


def main(root, phase):
    assert phase in ("R2", "R3")
    rev = git("rev-parse", "HEAD").decode().strip()
    status = inspect(root)
    report(root)
    summary = status.set_index("arm").to_dict("index")
    out = root / (
        phase + "-" + rev[:10] + "-" + dt.datetime.now().strftime("%H%M%S") + ".zip"
    )
    checks = []

    def add(name, data):
        if name in z.namelist():
            raise ValueError(name)
        z.writestr(name, data)
        checks.append(hashlib.sha256(data).hexdigest() + "  " + name + "\n")

    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as z:
        add("revision.txt", rev.encode())
        add(
            "source.patch",
            git(
                "diff",
                "--binary",
                "e490cfd795badd796ce3d7b791df1bb616ebca87",
                rev,
                "--",
                "experiments/sarsmith_round2",
                "src/sarsmith_model",
                "tests/sarsmith_model",
                "experiments/sarsmith_takeover/evaluation/official.py",
                "experiments/sarsmith_takeover/evaluation/exposure12k.py",
            ),
        )
        add(
            "cpu-requirements.txt",
            subprocess.check_output(
                [sys.executable, "-m", "pip", "list", "--format=freeze"]
            ),
        )
        for path in sorted(Path(__file__).parent.glob("*")):
            if path.is_file() and path.suffix in (
                ".py",
                ".sh",
                ".md",
                ".sbatch",
                ".json",
            ):
                add("implementation/" + path.name, path.read_bytes())
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(root)
            if (
                any(x.startswith(("R1-", "R2-", "R3-")) for x in rel.parts)
                or path.is_symlink()
                or not path.is_file()
            ):
                continue
            if rel.parts[0] in ("codefmt", "graphlib", "cpu-cycle", "dataset.tmp"):
                continue
            if (
                rel.parts[0] == "dataset"
                and phase == "R2"
                and path.suffix == ".parquet"
            ):
                continue
            if path.name in ("panel.pt", "panel30.pt", "heldout.pt"):
                # Training/validation records and static vectors. No parameters.
                add(str(rel), path.read_bytes())
                continue
            if path.suffix in (
                ".pt",
                ".bin",
                ".npy",
                ".safetensors",
                ".zip",
                ".tmp",
                ".partial",
            ) or path.name in (
                "manifest.csv",
                "watch.log",
                "zenodo.json",
                "chem.log",
                "key.json",
                "regression.log",
                "regression2.log",
            ):
                continue
            if path.stat().st_size > 100 * 1024**2:
                raise ValueError(path)
            add(str(rel), path.read_bytes())
        for path in (root / "cpu-cycle").glob("*/complete.json"):
            add(str(path.relative_to(root)), path.read_bytes())
        lines = [
            "# " + phase + " • internal development only",
            "",
            "Read Development.xlsx and review_matrix.csv first. QA.csv is the original ten-update screen only. The later gates use separate samples and checkpoints. Missing rows are pending. Scripts and hashes are in implementation and source.patch. The CPU exercise uses tiny random weights. It cannot predict chemical quality. Only corresponding GCP logs establish real optimization and inference. No production approval is present.",
            "",
            "## Evidence",
            "",
        ]
        for name in IDS:
            s = summary[name]
            lines.append(
                "* "
                + name
                + " · "
                + str(s.get("overfit"))
                + " repeated fixture · "
                + str(s.get("replay"))
                + " rotating batches · "
                + s["verdict"]
            )
        lines.extend(
            [
                "",
                "## Interpretation",
                "",
                "The original B host lost temporary files on termination. Recovered fixed fixtures use dc1364ec2d-r1. C1 diagnostics were repeated after correcting an assumption about complete labels. The cycle30 checkpoint hashes and persistence receipts are in evidence. The margin stress test is a concentrated development fixture and never a natural exposure estimate. Revision 7ff914d failed before optimization in the reporting denominator. Revision 59e9080 tested wiring with a different objective scale, decay and first LR. Neither is included in scientific comparisons. Corrected runs are 385e157b67 on A with the existing early_stopping.py supplied before execution, dc1364ec2d on B and da7e909a43 for the second cycle. D1 and both C arms have provisional development parents. Use v3 for the revised counterfactual audit. Its released ledger is distinct from the first fixed fixture. The small sample has no power to select a method.",
                "",
                "Common validation and test populations remain fixed. Previous test results informed model design. Only historical M1 is rescored here. See review/reconciliation.csv, coverage.csv and lengths.log. The CPU and GCP sources are versioned separately from the sealed production release.",
            ]
        )
        add("START_HERE.md", ("\n".join(lines) + "\n").encode())
        z.writestr("SHA256SUMS", "".join(checks))
    with zipfile.ZipFile(out) as z:
        for line in z.read("SHA256SUMS").decode().splitlines():
            h, n = line.split("  ", 1)
            assert hashlib.sha256(z.read(n)).hexdigest() == h
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
