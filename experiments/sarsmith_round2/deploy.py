"""Deploy committed bounded fixtures only. Does not connect to BIU."""

import argparse, io, subprocess, json, hashlib, tarfile
from pathlib import Path
from sarsmith_model.round2 import IDS


def deploy(h, ids, o):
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
            "tasks",
            "sampling",
            "masking",
            "collate",
            "round2",
            "compatibility",
        ]:
            path = "src/sarsmith_model/" + file + ".py"
            tf.add(path, arcname=path)
        for filename in ["dev.py", "start.sh"]:
            tf.add(Path(__file__).parent / filename, arcname=filename)
        for path in [
            o / "fixture.json",
            o / "negative.json",
            o / "descriptor/critic.pt",
        ]:
            tf.add(path, arcname=path.name)
    archive = payload.getvalue()
    cmd = f"""set -eu
 cd /mnt/covfout/sarsmith/round2
 mkdir {rev[:10]}
 cd {rev[:10]}
 cat >rehearsal.tar.gz
 echo '{hashlib.sha256(archive).hexdigest()}  rehearsal.tar.gz' | sha256sum -c -
 tar xzf rehearsal.tar.gz
 (nohup bash start.sh {" ".join(ids)} </dev/null >launcher.log 2>&1 &)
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

    deploy(sys.argv[1], sys.argv[2:], Path.home() / "Documents/SARsmith/round2")
