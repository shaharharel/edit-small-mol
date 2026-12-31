"""Deploy committed bounded fixtures only. Does not connect to BIU."""

import argparse, io, subprocess, json, hashlib, tarfile
from pathlib import Path
from sarsmith_model.round2 import IDS


def deploy(
    h,
    ids,
    o,
    replay=False,
    diagnostic=False,
    reciprocal=False,
    extended=False,
    heldout=False,
    concise=False,
    margin_check=False,
    tags=False,
):
    if extended:
        assert replay and not reciprocal and not diagnostic
    if reciprocal and (not replay or ids != ["D1"]):
        raise ValueError("only D1")
    assert (
        h in ("a", "b") and ids and set(ids) <= set(IDS) and len(set(ids)) == len(ids)
    )
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert (
        rev
        == subprocess.check_output(
            ["git", "ls-remote", "origin", "refs/heads/research/sarsmith-extended-v1"],
            text=True,
        ).split()[0]
    )
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as tf:
        for file in [
            "__init__",
            "backbone",
            "trainer",
            "early_stopping",
            "plan_intervention",
            "tasks",
            "sampling",
            "masking",
            "collate",
            "round2",
            "round2_decode",
            "round2_training",
            "compatibility",
        ]:
            path = "src/sarsmith_model/" + file + ".py"
            tf.add(path, arcname=path)
        for filename in [
            "margin_check.py",
            "heldout.py",
            "dev.py",
            "replay.py",
            "start.sh",
            "diagnose.py",
            "checkpoint_qa.sh",
        ]:
            tf.add(Path(__file__).parent / filename, arcname=filename)
        if margin_check:
            assert ids in (["C1"], ["C2"])
            tf.add(o / "margin_check.json", arcname="margin_check.json")
        elif heldout:
            tf.add(o / "heldout.pt", arcname="heldout.pt")
        elif replay or diagnostic:
            tf.add(o / ("panel30.pt" if extended else "panel.pt"), arcname="panel.pt")
        for path in [
            o / "fixture.json",
            o / "negative.json",
            o
            / (
                "v3/descriptor/reciprocal.pt"
                if reciprocal or extended
                else "v3/descriptor/critic.pt"
                if replay
                else "descriptor/critic.pt"
            ),
        ]:
            tf.add(
                path, arcname="critic.pt" if path.name == "reciprocal.pt" else path.name
            )
    archive = payload.getvalue()
    launcher = (
        ("checkpoint_qa.sh " + ("385e157b67" if h == "a" else "dc1364ec2d"))
        if diagnostic
        else "start.sh " + ("replay" if replay else "dev")
    )
    if reciprocal:
        launcher = "start.sh reciprocal"
    if extended:
        launcher = "start.sh cycle30"
    if heldout:
        launcher = "start.sh concise" if concise else "start.sh heldout"
    if margin_check:
        launcher = "start.sh margin_check"
    if replay and not extended and not reciprocal:
        launcher = "start.sh wavecheck"
    if tags:
        launcher = "start.sh tags"
    cmd = f"""set -eu
 cd /mnt/covfout/sarsmith/round2
 mkdir {rev[:10]}
 cd {rev[:10]}
 cat >rehearsal.tar.gz
 echo '{hashlib.sha256(archive).hexdigest()}  rehearsal.tar.gz' | sha256sum -c -
 tar xzf rehearsal.tar.gz
 PYTHONPATH=src ~/miniconda3/envs/quris/bin/python -c "import dev,replay,diagnose"
 (nohup bash {launcher} {" ".join(ids)} </dev/null >launcher.log 2>&1 &)
 """
    subprocess.run(
        [
            "gcloud",
            "compute",
            "ssh",
            "ai-gpu-a100" + ("-b" if h == "b" else ""),
            "--zone=us-central1-" + h,
            "--tunnel-through-iap",
            "--command",
            cmd,
        ],
        input=archive,
        check=True,
    )


if __name__ == "__main__":
    import sys

    margin_check = sys.argv[1] == "--margin-check"
    concise = sys.argv[1] == "--concise"
    tags = sys.argv[1] == "--tags"
    heldout = tags or concise or sys.argv[1] == "--heldout"
    reciprocal = sys.argv[1] == "--reciprocal"
    extended = sys.argv[1] == "--cycle30"
    replay = extended or sys.argv[1] == "--replay" or reciprocal
    diagnostic = sys.argv[1] == "--diagnostic"
    args = (
        sys.argv[2:]
        if replay or diagnostic or heldout or margin_check
        else sys.argv[1:]
    )
    deploy(
        args[0],
        args[1:],
        Path.home() / "Documents/SARsmith/round2",
        replay,
        diagnostic,
        reciprocal,
        extended,
        heldout,
        concise,
        margin_check,
        tags,
    )
