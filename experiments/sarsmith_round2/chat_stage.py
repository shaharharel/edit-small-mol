"""Stage pinned weights in a dedicated cache, with no deletion of any previous model."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import shutil
import subprocess

from chat_pilot import SPECS
from drugassist_client import digest


def stage(method,target):
    ck=SPECS[method].checkpoint
    target.mkdir(mode=0o700,exist_ok=True)
    lock=(target/"download.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    aux=set(ck.aux_files)|{"merges.txt","vocab.json"}
    if method=="molopt":
        aux.update({"added_tokens.json","special_tokens_map.json"})
    weights={w.path:w for w in ck.weight_files}
    need=0
    for name,w in weights.items():
        partial=target/(name+".part")
        if not (target/name).exists():
            need+=max(0,w.size_bytes-(partial.stat().st_size if partial.exists() else 0))
    if shutil.disk_usage(target).free<need+900*1024**2:
        raise OSError("Insufficient storage for pinned checkpoint and reserve")
    def fetch(name):
        dest=target/name
        partial=target/(name+".part")
        if dest.is_symlink() or partial.is_symlink():
            raise ValueError("symlink in model cache")
        if not dest.exists() and not (name in weights and partial.exists() and partial.stat().st_size==weights[name].size_bytes):
            subprocess.run(["curl","-fsSL","--http1.1","--retry","3","--max-time","1800","--limit-rate","65M",
                            "-C","-" if name in weights else "0","-o",str(partial),
                            f"https://huggingface.co/{ck.repo_id}/resolve/{ck.revision}/{name}"],check=True)
        p=dest if dest.exists() else partial
        if name in weights and digest(p)!=weights[name].sha256:
            raise ValueError("checkpoint mismatch "+name)
        if p==partial:
            p.replace(dest)
        print("staged",name,flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch,sorted(weights)+sorted(aux)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("method",choices=SPECS)
    parser.add_argument("target",type=Path)
    stage(**vars(parser.parse_args()))
