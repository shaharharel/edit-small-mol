"""Build a separately versioned Qwen validation release. Preserve the v3 runner."""
from pathlib import Path
import argparse

HERE=Path(__file__).resolve().parent


def build(out):
    out.mkdir(exist_ok=True)
    for name in ("chat_qualification.sh","expand19.py","frozen_wave.py","validation20.py",
                 "drugassist_client.py","chat_pilot.py","chat_validation.py","chat_validation.sbatch"):
        text=(HERE/name).read_text()
        if name in ("chat_pilot.py","chat_validation.py"):
            edits=[
                ('spec=SPECS[method]','assert method=="qwen"\n    spec=SPECS[method]'),
                ('-single-v3','-single-v4'),
                ('-k20-v3','-k20-v4'),
                ('long=len(x)>256','long=g is not None'),
                ('2304 if long else 768','2304 if len(x)>256 else 768'),
                ('Repeated suffix penalty for parents longer than 256 characters.',
                 'Repeated suffix penalty for all validation inputs.'),
            ]
            for old,new in edits:
                if old=='-k20-v3' and name=='chat_pilot.py':
                    continue
                assert text.count(old)==1,(name,old)
                text=text.replace(old,new)
            compile(text,name,'exec')
        if name=="chat_validation.sbatch":
            text=text.replace('chat-v3','qwen-v4')
        (out/name).write_text(text)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    build(**vars(parser.parse_args()))
